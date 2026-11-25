"""GS 教师的数据侧：从片段日志 + 自动标注构造训练视角、雷达点、初始化点云。

只读：index.json / ranges.bin / images / autolabel.json。不读 _audit_labels.json。
坐标：W0 = 第 0 帧自车系 (x=right, y=ahead, z=up)；相机 c2w = [自车_i→W0] ∘ c2e（OpenCV 轴）。
"""
import json
import os
import sys

import numpy as np
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "autolabel"))

from clip import Clip  # noqa: E402
from persistence import Persistence  # noqa: E402
from track import boxes_at, moving_tracks, points_in_boxes  # noqa: E402

HOLDOUT = 8    # (帧号 + 相机号) % 8 == 0 的视角留出，不参与重建


def ego_to_w0(pose):
    """(x, y, yaw) -> 4x4。"""
    c, s = np.cos(pose[2]), np.sin(pose[2])
    M = np.eye(4)
    M[:2, :2] = [[c, -s], [s, c]]
    M[:2, 3] = pose[:2]
    return M


def intrinsics(w, h, fov_y):
    f = (h / 2) / np.tan(np.radians(fov_y) / 2)
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], np.float32)


class ClipScene:
    def __init__(self, clip_dir, device="cuda", lidar_per_frame=20000):
        self.dir = clip_dir
        self.clip = Clip(clip_dir)
        with open(os.path.join(clip_dir, "autolabel.json"), encoding="utf-8") as f:
            self.al = json.load(f)
        self.poses = np.array(self.al["poses"])
        self.tracks = moving_tracks(self.al)        # 先拼接断裂轨迹（停-走），再取运动的
        self.n = self.clip.n
        self.ncam = len(self.clip.calib)
        cal = self.clip.calib[0]
        self.W, self.H = cal["w"], cal["h"]
        self.K = torch.from_numpy(intrinsics(self.W, self.H, cal["fovY"])).to(device)
        self.c2e = [np.vstack([np.asarray(c["c2e"]), [0, 0, 0, 1]]) for c in self.clip.calib]
        self.dev = device
        # 所有视角的 c2w / viewmat
        c2w = np.stack([[ego_to_w0(self.poses[i]) @ self.c2e[k] for k in range(self.ncam)] for i in range(self.n)])
        self.c2w = torch.from_numpy(c2w).float().to(device)                    # [n, ncam, 4, 4]
        self.viewmats = torch.linalg.inv(self.c2w)
        self.views = [(i, k) for i in range(self.n) for k in range(self.ncam)]
        self.train_views = [(i, k) for i, k in self.views if (i + k) % HOLDOUT != 0]
        self.test_views = [(i, k) for i, k in self.views if (i + k) % HOLDOUT == 0]
        # 图像（uint8 常驻显存：150 帧 x 6 路 x 480x288 ≈ 370 MB）
        imgs = np.stack([[np.asarray(Image.open(self.clip.image_path(i, k)).convert("RGB")) for k in range(self.ncam)]
                         for i in range(self.n)])
        self.images = torch.from_numpy(imgs).to(device)                        # [n, ncam, H, W, 3] uint8
        # 每帧雷达点（W0，降采样），用于深度监督
        rng = np.random.default_rng(0)
        self.lidar = []
        for i in range(self.n):
            p = self.clip.points(i)
            p = p[p[:, 3] > 1.0]
            if len(p) > lidar_per_frame:
                p = p[rng.choice(len(p), lidar_per_frame, replace=False)]
            M = ego_to_w0(self.poses[i])
            w = p[:, :3] @ M[:3, :3].T + M[:3, 3]
            self.lidar.append(torch.from_numpy(w).float().to(device))

    # ------------------------------------------------------------------ 轨迹
    def track_pose(self, ti, frame):
        """运动轨迹 ti 在某帧的 (x, y, yaw)；不在该帧存活返回 None。"""
        t = self.tracks[ti]
        if not (t["frames"][0] <= frame <= t["frames"][-1]):
            return None
        k = frame - t["frames"][0]
        return t["x"][k], t["y"][k], t["yaw"][k]

    # ------------------------------------------------------------------ 初始化点云
    def init_points(self, voxel=0.1, max_static=1_200_000):
        """静态：全部帧雷达点（W0）剔除运动框内的点，体素降采样；
        动态：每条运动轨迹的框内点变到框坐标系累计。颜色从同帧前视相机取（取不到给灰）。"""
        stat, stat_rgb = [], []
        dyn = [[] for _ in self.tracks]
        # 漏跟踪的运动车会把一路的点都留在静态点云里，重建成路面上的"鬼影拖尾"。
        # 用自动标注阶段的占据持续性剔掉：0.3-3 m 高、落在"很少被占据"格子里的点是过客，不进静态场景。
        pers = Persistence(self.clip, self.poses, rng=50.0)
        dropped = 0
        for i in range(self.n):
            p = self.clip.points(i)
            p = p[(p[:, 3] > 1.0) & (p[:, 3] < 55)]
            M = ego_to_w0(self.poses[i])
            w = p[:, :3] @ M[:3, :3].T + M[:3, 3]
            boxes = [b for b in boxes_at(self.tracks, i)]
            inbox = points_in_boxes(w[:, :2], w[:, 2], boxes, margin=0.4) if boxes else np.zeros(len(w), bool)
            k = pers._idx(w[:, :2])
            transient = (w[:, 2] > 0.3) & (w[:, 2] < 3.0) & (pers.ratio[k[:, 0], k[:, 1]] < 0.3)
            keep = ~inbox & ~transient
            dropped += int((~inbox & transient).sum())
            stat.append(w[keep])
            stat_rgb.append(self._sample_colors(i, w[keep]))
            for ti in range(len(self.tracks)):
                tp = self.track_pose(ti, i)
                if tp is None:
                    continue
                t = self.tracks[ti]
                c, s = np.cos(tp[2]), np.sin(tp[2])
                dx, dy = w[:, 0] - tp[0], w[:, 1] - tp[1]
                u, v = dx * c + dy * s, -dx * s + dy * c
                m = (np.abs(u) < t["l"] / 2 + 0.2) & (np.abs(v) < t["w"] / 2 + 0.2) & (w[:, 2] < t["h"] + 0.3)
                if m.any():
                    loc = np.stack([u[m], v[m], w[m, 2]], -1)
                    dyn[ti].append(np.concatenate([loc, self._sample_colors(i, w[m])], -1))
        S = np.concatenate(stat)
        C = np.concatenate(stat_rgb)
        S, C = _voxel(S, C, voxel)
        self.transient_dropped = dropped
        self.support_static = S.copy()          # 置信度的"雷达支撑"用：去掉过客后的累计静态点
        if len(S) > max_static:
            sel = np.random.default_rng(0).choice(len(S), max_static, replace=False)
            S, C = S[sel], C[sel]
        D = []
        self.support_dyn = []
        for ti, chunks in enumerate(dyn):
            t = self.tracks[ti]
            if chunks:
                a = np.concatenate(chunks)
                P, Cc = _voxel(a[:, :3], a[:, 3:], 0.05)
            else:
                P = np.zeros((0, 3)); Cc = np.zeros((0, 3))
            self.support_dyn.append(P.copy())       # 只放真实雷达点；下面兜底撒的随机点不算支撑
            if len(P) < 200:
                # 点太少（远处/被挡）：在框体内随机撒点兜底，让光度损失自己去塑形
                r = np.random.default_rng(ti).uniform(-0.5, 0.5, (400, 3)) * [t["l"], t["w"], 0] + [0, 0, 0]
                r[:, 2] = np.random.default_rng(ti + 1).uniform(0.1, t["h"], 400)
                P = np.concatenate([P, r]); Cc = np.concatenate([Cc, np.full((400, 3), 0.5)])
            D.append((P, Cc))
        return (S, C), D

    def _sample_colors(self, i, w):
        """W0 点 -> 第 i 帧 6 路相机取色（先命中的相机生效），取不到 0.5。"""
        col = np.full((len(w), 3), 0.5, np.float32)
        done = np.zeros(len(w), bool)
        K = self.K.cpu().numpy()
        for k in range(self.ncam):
            V = self.viewmats[i, k].cpu().numpy()
            pc = w @ V[:3, :3].T + V[:3, 3]
            z = pc[:, 2]
            ok = (z > 0.5) & ~done
            uv = pc[:, :2] / np.maximum(z[:, None], 1e-6) @ K[:2, :2].T + K[:2, 2]
            ok &= (uv[:, 0] >= 0) & (uv[:, 0] < self.W - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < self.H - 1)
            if ok.any():
                img = self.images[i, k].cpu().numpy()
                col[ok] = img[uv[ok, 1].astype(int), uv[ok, 0].astype(int)] / 255.0
                done |= ok
        return col


def _voxel(P, C, size):
    key = np.floor(P / size).astype(np.int64)
    _, idx = np.unique(key, axis=0, return_index=True)
    return P[idx].astype(np.float32), C[idx].astype(np.float32)
