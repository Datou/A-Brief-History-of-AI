"""学生训练数据。一个样本 = 一个片段的一个时刻 i（教师渲染过轨道视角的帧）。

输入（真车在 i 时刻能拿到的）：6 路日志相机（480x288 -> 320x192）、雷达距离图像（5 通道）。
目标（每个样本 T 个，混合三种监督，全部表达在 i 时刻的自车系里）：
  orbit   GS 教师的轨道视角伪真值；损失权重 = 置信度图（降到潜变量分辨率）
  holdout 去掉一路输入相机，目标 = 这路相机 i 时刻的真实图像（真像素、真视角），权重 1
  nearby  某路相机 j = i ± 1..5 帧的真实图像；相对位姿用自动标注的位姿；
          运动物体框（i 时刻与 j 时刻两处）投影区域权重置 0（场景编码的是 i 时刻的物体位置）
目标图统一 384x224：日志图上下各裁 4 px（480x280，宽高比与 384x224 相同）再缩 0.8。
潜变量由 encode_latents.py 预先算好（<片段>/student_latents.npz），训练时不跑 VAE。

不读 _audit_labels.json。
"""
import json
import os
import sys

import numpy as np
import torch
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (os.path.join(HERE, "..", "autolabel"), os.path.join(HERE, "..", "teacher"), os.path.join(HERE, "..", "..", "bev-poc")):
    if p not in sys.path:
        sys.path.insert(0, p)

from bev_common import direction_table  # noqa: E402
from clip import Clip  # noqa: E402
from track import boxes_at, moving_tracks  # noqa: E402

TW, TH, LH, LW = 384, 224, 28, 48
CAM_W, CAM_H = 320, 192
CROP = 4                      # 480x288 -> 480x280
SCALE = TW / 480              # 0.8
MIN_FRAMES = 60
TEACHER_MIN = 26.0           # 教师留出 PSNR 门槛（dB），见 RealityDataset.meta


def ego_mat(pose):
    c, s = np.cos(pose[2]), np.sin(pose[2])
    M = np.eye(4)
    M[:2, :2] = [[c, -s], [s, c]]
    M[:2, 3] = pose[:2]
    return M


def K_of(w, h, fov_y):
    f = (h / 2) / np.tan(np.radians(fov_y) / 2)
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], np.float32)


def log_target_K(cal):
    K = K_of(cal["w"], cal["h"], cal["fovY"])
    K[1, 2] -= CROP
    K[:2] *= SCALE
    return K


def crop_resize_log(img):
    """日志相机 480x288 -> 目标 384x224。"""
    return img.crop((0, CROP, img.width, img.height - CROP)).resize((TW, TH), Image.BICUBIC)


# 激光雷达配置：方位半视场（度），None = 360°。量产前向雷达多为 120° 水平视场（±60°）。
# 训练时从 360° 距离图像里截取前向部分来模拟，不用重新采集；"完全没有雷达"由 train.py 的整体丢弃负责。
LIDAR_CONFIGS = {"360": None, "front120": 60.0}
LIDAR_CONFIG_P = {"360": 0.5, "front120": 0.5}


def lidar_tensor(rng_img, tab, lidar, fov_half_deg=None):
    """[128,1024] uint16 -> [5,128,1024]：归一化距离、有效位、自车系 xyz/30。

    xyz 用自车系（right, ahead, up），不是相对雷达挂点：不同车型挂点不同（车顶前沿、保险杠……），
    统一到自车系模型才能跨车型通用。fov_half_deg：只保留车头 ±该角度的方位（前向雷达），其余视为无回波。"""
    rmax = lidar["range"]
    d = rng_img.astype(np.float32) / 65535.0 * rmax
    valid = (rng_img > 0).astype(np.float32)
    if fov_half_deg is not None:
        az = rng_img.shape[1]
        a = (np.arange(az) * 360.0 / az + 180.0) % 360.0 - 180.0       # 0 = 正前方，向右为正（同 direction_table）
        keep = (np.abs(a) <= fov_half_deg).astype(np.float32)[None, :]
        d, valid = d * keep, valid * keep
    xyz = tab.astype(np.float32) * d[..., None]
    xyz[..., 1] += lidar["mountAhead"] * valid
    xyz[..., 2] += lidar["mountHeight"] * valid
    return np.concatenate([(d / rmax)[None], valid[None], (xyz / 30.0).transpose(2, 0, 1)], 0)


def moving_mask(tracks, frames, Mi, c2e, K, w=LW, h=LH, scale=LW / TW):
    """运动物体框在目标相机里的投影区域 -> [h,w] 权重（框内 0，其余 1）。
    tracks 是 W0 中的轨迹；Mi = W0 -> i 时刻自车系的变换；c2e 是目标相机在 i 时刻自车系的位姿。"""
    m = Image.new("L", (w, h), 255)
    dr = ImageDraw.Draw(m)
    V = np.linalg.inv(c2e) @ Mi                      # W0 -> 目标相机
    for f in frames:
        for t, x, y, yaw in boxes_at(tracks, f):
            c, s = np.cos(yaw), np.sin(yaw)
            L, Wd, Hh = t["l"] / 2 + 0.3, t["w"] / 2 + 0.3, t["h"] + 0.3
            P = np.array([[x + a * L * c - b * Wd * s, y + a * L * s + b * Wd * c, z, 1]
                          for a in (-1, 1) for b in (-1, 1) for z in (0, Hh)])
            pc = P @ V.T
            if (pc[:, 2] < 0.3).all():
                continue
            pc = pc[pc[:, 2] > 0.3]
            uv = pc[:, :2] / pc[:, 2:3] @ K[:2, :2].T + K[:2, 2]
            uv *= scale
            x0, y0 = uv.min(0)
            x1, y1 = uv.max(0)
            if x1 < 0 or y1 < 0 or x0 > w or y0 > h:
                continue
            dr.rectangle([x0, y0, x1, y1], fill=0)
    return np.asarray(m, np.float32) / 255.0


class RealityDataset(torch.utils.data.Dataset):
    def __init__(self, root, prefixes=("tr-", "hw-"), targets=4, mix=(2, 1, 1), seed=0, max_dt=5, extra_roots=()):
        self.root, self.T, self.mix, self.max_dt = root, targets, mix, max_dt
        self.clips = []
        roots = list(dict.fromkeys(os.path.normcase(os.path.realpath(r)) for r in (root, *extra_roots)))
        paths = [os.path.join(r, d) for r in roots for d in sorted(os.listdir(r))]
        for p in paths:
            d = os.path.basename(p)
            if not d.startswith(tuple(prefixes)):
                continue
            need = ["index.json", "autolabel.json", "teacher/orbit.json", "student_latents.npz"]
            if not all(os.path.isfile(os.path.join(p, x)) for x in need):
                continue
            with open(os.path.join(p, "index.json"), encoding="utf-8") as f:
                if len(json.load(f)["frames"]) < MIN_FRAMES:
                    continue
            self.clips.append(p)
        self._meta = {}
        self.items = []
        for ci, p in enumerate(self.clips):
            with open(os.path.join(p, "teacher", "orbit.json"), encoding="utf-8") as f:
                frames = sorted({v["frame"] for v in json.load(f)["views"]})
            self.items += [(ci, fr) for fr in frames]
        self.seed = seed

    def meta(self, ci):
        if ci not in self._meta:
            p = self.clips[ci]
            clip = Clip(p)
            with open(os.path.join(p, "autolabel.json"), encoding="utf-8") as f:
                al = json.load(f)
            with open(os.path.join(p, "teacher", "orbit.json"), encoding="utf-8") as f:
                orbit = json.load(f)["views"]
            lat = np.load(os.path.join(p, "student_latents.npz"))
            by_frame = {}
            for j, v in enumerate(orbit):
                by_frame.setdefault(v["frame"], []).append((j, v))
            with open(os.path.join(p, "teacher", "metrics.json"), encoding="utf-8") as f:
                tpsnr = json.load(f)["psnr_heldout"]
            self._meta[ci] = {
                "clip": clip, "poses": np.array(al["poses"]),
                # 片段级质量门：教师留出 PSNR < TEACHER_MIN 的片段（多为高速：车快、每段路只被看到几帧）
                # 不提供轨道伪真值，只贡献真实相机监督。置信度图抓不住整体模糊，所以要有这道门。
                "teacher_ok": tpsnr >= TEACHER_MIN,
                "tracks": moving_tracks(al),
                "orbit": by_frame, "lat_orbit": lat["orbit"], "lat_cams": lat["cams"],
                "tab": direction_table(clip.lidar),
            }
        return self._meta[ci]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        rng = np.random.default_rng((self.seed, idx, np.random.randint(1 << 30)))
        ci, i = self.items[idx]
        M = self.meta(ci)
        clip, poses = M["clip"], M["poses"]
        cals = clip.calib
        cams = np.stack([np.asarray(Image.open(clip.image_path(i, k)).convert("RGB").resize((CAM_W, CAM_H), Image.BILINEAR))
                         for k in range(len(cals))]).astype(np.float32) / 255.0
        names = list(LIDAR_CONFIG_P)
        lcfg = names[int(rng.choice(len(names), p=[LIDAR_CONFIG_P[n] for n in names]))]
        lidar = lidar_tensor(clip.range_image(i), M["tab"], clip.lidar, LIDAR_CONFIGS[lcfg])
        cam_keep = np.ones(len(cals), bool)
        Ei_inv = np.linalg.inv(ego_mat(poses[i]))

        kinds = ["orbit"] * self.mix[0] + ["holdout"] * self.mix[1] + ["nearby"] * self.mix[2]
        if not M["teacher_ok"]:
            kinds = ["holdout"] + ["nearby"] * (len(kinds) - 1)
        lat, c2es, Ks, wts, kind_ids = [], [], [], [], []
        orbit_views = M["orbit"][i]
        held = None
        for kind in kinds[: self.T]:
            if kind == "orbit":
                j, v = orbit_views[rng.integers(len(orbit_views))]
                lat.append(M["lat_orbit"][j])
                c2es.append(np.vstack([np.asarray(v["c2e"]), [0, 0, 0, 1]]))
                Ks.append(K_of(TW, TH, v["fovY"]))
                conf = Image.open(os.path.join(clip.dir, v["conf"])).resize((LW, LH), Image.BOX)
                wts.append(np.asarray(conf, np.float32) / 255.0)
                kind_ids.append(0)
            elif kind == "holdout":
                held = int(rng.integers(len(cals)))
                cam_keep[held] = False
                lat.append(M["lat_cams"][i, held])
                c2es.append(np.vstack([np.asarray(cals[held]["c2e"]), [0, 0, 0, 1]]))
                Ks.append(log_target_K(cals[held]))
                wts.append(np.ones((LH, LW), np.float32))
                kind_ids.append(1)
            else:
                dt = int(rng.integers(1, self.max_dt + 1)) * (1 if rng.random() < 0.5 else -1)
                j = int(np.clip(i + dt, 0, clip.n - 1))
                k = int(rng.integers(len(cals)))
                c2e = Ei_inv @ ego_mat(poses[j]) @ np.vstack([np.asarray(cals[k]["c2e"]), [0, 0, 0, 1]])
                K = log_target_K(cals[k])
                lat.append(M["lat_cams"][j, k])
                c2es.append(c2e)
                Ks.append(K)
                wts.append(moving_mask(M["tracks"], {i, j}, Ei_inv, c2e, K))
                kind_ids.append(2)
        return {
            "cams": torch.from_numpy(cams).permute(0, 3, 1, 2),          # [6,3,192,320]
            "lidar": torch.from_numpy(lidar),                              # [5,128,1024]
            "cam_keep": torch.from_numpy(cam_keep),
            "lat": torch.from_numpy(np.stack(lat).astype(np.float32)),    # [T,4,28,48]
            "c2e": torch.from_numpy(np.stack(c2es).astype(np.float32)),   # [T,4,4]
            "K": torch.from_numpy(np.stack(Ks).astype(np.float32)),       # [T,3,3]
            "w": torch.from_numpy(np.stack(wts)),                          # [T,28,48]
            "kind": torch.tensor(kind_ids),
            "lidar_cfg": torch.tensor(names.index(lcfg)),
        }


def rig_rays(cals, device):
    """固定标定的输入相机 -> [6, 12*20, 6] Plücker。"""
    from model import camera_rays
    c2e = torch.tensor(np.stack([np.vstack([np.asarray(c["c2e"]), [0, 0, 0, 1]]) for c in cals]), dtype=torch.float32, device=device)
    K = torch.tensor(np.stack([K_of(c["w"], c["h"], c["fovY"]) for c in cals]), dtype=torch.float32, device=device)
    K[:, :2] *= CAM_W / cals[0]["w"]
    return camera_rays(c2e, K, CAM_H, CAM_W, CAM_H // 16, CAM_W // 16)
