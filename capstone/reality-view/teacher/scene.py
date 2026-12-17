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
# A/B 开关：默认旧判据；设 RS_CLASS_AWARE=1 让行人/摩托也进刚体路径。
# 放环境变量是为了让 ClipScene 的构造签名不变（fit.py / render.py / student 都直接 new 它）。
CLASS_AWARE = os.environ.get("RS_CLASS_AWARE", "0") == "1"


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
    def __init__(self, clip_dir, device="cuda", lidar_per_frame=20000, class_aware=None):
        self.dir = clip_dir
        self.clip = Clip(clip_dir)
        with open(os.path.join(clip_dir, "autolabel.json"), encoding="utf-8") as f:
            self.al = json.load(f)
        self.poses = np.array(self.al["poses"])
        ca = CLASS_AWARE if class_aware is None else class_aware
        self.class_aware = bool(ca)
        self.tracks = moving_tracks(self.al, promote_short=True, class_aware=ca)
        print(f"  运动轨迹 {len(self.tracks)} 条（含短命轨迹{'，类别门限' if ca else ''}）", flush=True)
        self.n = self.clip.n
        # 静态点云只收到"量程 - 5 m"：末段 5 m 的回波是掠射角/边缘，位置噪声大。
        # 以前写死 55（对应 60 m 量程的旧雷达），量程一改就会静默截断远处的真实观测。
        self.max_range = float(self.clip.lidar["range"]) - 5.0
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
        self.strict_holdout = False
        self.fused_static_rgb = False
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
        stat, stat_rgb, stat_weights = [], [], []
        dyn = [[] for _ in self.tracks]
        # 漏跟踪的运动车会把一路的点都留在静态点云里，重建成路面上的"鬼影拖尾"。
        # 用自动标注阶段的占据持续性剔掉：0.3-3 m 高、落在"很少被占据"格子里的点是过客，不进静态场景。
        pers = Persistence(self.clip, self.poses, rng=50.0)
        dropped = 0
        for i in range(self.n):
            p = self.clip.points(i)
            p = p[(p[:, 3] > 1.0) & (p[:, 3] < self.max_range)]
            M = ego_to_w0(self.poses[i])
            w = p[:, :3] @ M[:3, :3].T + M[:3, 3]
            boxes = [b for b in boxes_at(self.tracks, i)]
            inbox = points_in_boxes(w[:, :2], w[:, 2], boxes, margin=0.4) if boxes else np.zeros(len(w), bool)
            k = pers._idx(w[:, :2])
            transient = (w[:, 2] > 0.3) & (w[:, 2] < 3.0) & (pers.ratio[k[:, 0], k[:, 1]] < 0.3)
            keep = ~inbox & ~transient
            dropped += int((~inbox & transient).sum())
            stat.append(w[keep])
            if self.fused_static_rgb:
                rgb, observed = self._sample_colors(i, w[keep], return_hit=True)
                stat_rgb.append(rgb)
                # Prefer close, better resolved returns. Unobserved samples carry no color weight.
                stat_weights.append(observed / np.maximum(p[keep, 3], 4.0) ** 2)
            else:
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
        if self.fused_static_rgb:
            S, C, colored = _voxel_rgb(S, C, np.concatenate(stat_weights), voxel)
            self.colored_static = int(colored.sum())
            self.static_before_cap = len(S)
            print(f"  静态 LiDAR 体素多帧取色 {self.colored_static}/{self.static_before_cap}", flush=True)
        else:
            S, C = _voxel(S, C, voxel)
        self.transient_dropped = dropped
        # 地面先验：用累计静态雷达点拟合地面高度图（真车同样做地面分割）。贴近地面的点标为地面，
        # 由它们初始化的高斯在 fit.py 里被约束成"贴在雷达地面上、法向朝上"的扁片。
        self.ground_map, self.ground_lo, self.ground_cell = ground_height_map(S)
        G = (S[:, 2] - self.ground_at(S[:, :2])) < 0.12
        self.support_static = S.copy()          # 置信度的"雷达支撑"用：去掉过客后的累计静态点
        if len(S) > max_static:
            sel = np.random.default_rng(0).choice(len(S), max_static, replace=False)
            S, C, G = S[sel], C[sel], G[sel]        # 地面标记必须跟着下采样（tr-7006-town 曾因此长度不符崩溃）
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
        return (S, C, G), D

    def ground_at(self, xy):
        k = np.floor((xy - self.ground_lo) / self.ground_cell).astype(int)
        k = np.clip(k, 0, np.array(self.ground_map.shape) - 1)
        return self.ground_map[k[:, 0], k[:, 1]]

    def far_points(self, spacing=0.6, lidar_range=55.0):
        """远景层：激光雷达量程外的远处房子、树、山。雷达没有回波，原来只能靠一个小天空网络去拟合，
        小镇（开阔、远景多）和高速片段因此在地平线一带糊成一片（diag_fail.py 的诊断）。

        两部分，都以轨迹中心为圆心：
          墙：轨迹外 65 / 90 / 130 / 200 m 四层竖直圆柱面（见下方注释）；
          地：雷达量程外到 R 之间的环形地面（标为地面，受地面先验约束），点距随距离线性变大。
        颜色从轨迹首/中/尾三帧的相机取（不在任何相机视野里的点给灰色，之后靠光度损失塑形）。"""
        c = self.poses[:, :2].mean(0)
        r_traj = np.linalg.norm(self.poses[:, :2] - c, axis=1).max()
        R = r_traj + 200.0
        rng = np.random.default_rng(0)
        # 多层墙：轨迹外 65 / 90 / 130 / 200 m 各一层，角分辨率相同（0.25°）。单层墙（v2，约 140 m）上，
        # 60-200 m 处的房子因为深度放错，车一动就两边对不齐，被抹成横条；多层让优化自己选对的那层，
        # 其余层变透明后被剪掉。墙高取仰角 15° 与 40 m 的较小者（近层房子仰角可以超过 10°）。
        walls = []
        da = np.radians(0.25)
        for off in (65.0, 90.0, 130.0, 200.0):
            Rw = r_traj + off
            Hh = min(Rw * np.tan(np.radians(15)), 40.0)
            n = int((2 * np.pi / da) * (Hh / (Rw * da)))
            th = rng.uniform(0, 2 * np.pi, n)
            z = rng.uniform(0, Hh, n)
            walls.append(np.stack([c[0] + Rw * np.cos(th), c[1] + Rw * np.sin(th), z], -1))
        wall = np.concatenate(walls)
        r0 = r_traj + lidar_range
        n_ground = int(np.pi * (R ** 2 - r0 ** 2) / (spacing * 3) ** 2)
        rr = np.sqrt(rng.uniform(r0 ** 2, R ** 2, n_ground))
        th = rng.uniform(0, 2 * np.pi, n_ground)
        gz = float(np.median(self.ground_map))
        ground = np.stack([c[0] + rr * np.cos(th), c[1] + rr * np.sin(th), np.full(n_ground, gz)], -1)
        P = np.concatenate([wall, ground]).astype(np.float32)
        col = np.full((len(P), 3), 0.5, np.float32)
        done = np.zeros(len(P), bool)
        for f in (self.n // 2, 0, self.n - 1):
            cf, hit = self._sample_colors(f, P, return_hit=True)
            new = hit & ~done
            col[new] = cf[new]
            done |= hit
        G = np.concatenate([np.zeros(len(wall), bool), np.ones(len(ground), bool)])
        return P, col, G

    def transient_points(self, rng=50.0, z_lo=0.3, z_hi=3.0, ratio=0.3):
        """每帧的"过客"点（W0）：占据持续性低、又落在 0.3-3 m 高度的点。

        用途有两个：初始化时剔除（init_points 已经在做），以及**从光度损失里挖掉**。
        后者是必须的：这类物体只在少数帧出现（实测：150 帧里只出现 2 帧的一辆车），
        它的点被正确剔除了，但它的像素仍然被光度损失监督 —— 优化器为了让那两帧的像素变亮，
        会在半空长出一团高斯，从新视角看就是一块离 GT 表面 7-11 m 的白色浮块。
        """
        pers = Persistence(self.clip, self.poses, rng=rng)
        tracked = self.tracks
        out = []
        for i in range(self.n):
            p = self.clip.points(i)
            p = p[(p[:, 3] > 1.0) & (p[:, 3] < self.max_range)]
            M = ego_to_w0(self.poses[i])
            w = p[:, :3] @ M[:3, :3].T + M[:3, 3]
            k = pers._idx(w[:, :2])
            m = (w[:, 2] > z_lo) & (w[:, 2] < z_hi) & (pers.ratio[k[:, 0], k[:, 1]] < ratio)
            # 只挖"没被跟踪到"的过客。被跟踪的运动物体持续性天然很低（车开过去就没了），
            # 但它们有刚体、有逐帧位姿，是**要**重建的 —— 上一版没剔掉它们，留出 PSNR 直接掉 3.9 dB，
            # 正是这个错误的读数。
            b = boxes_at(tracked, i)
            if b:
                m &= ~points_in_boxes(w[:, :2], w[:, 2], b, margin=0.5)
            out.append(w[m].astype(np.float32))
        n = sum(len(a) for a in out)
        print(f"  过客点 {n} 个（{n / max(1, self.n):.0f}/帧）→ 从光度损失里挖掉", flush=True)
        return out

    def _sample_colors(self, i, w, return_hit=False):
        """W0 点 -> 第 i 帧 6 路相机取色（先命中的相机生效），取不到 0.5。"""
        col = np.full((len(w), 3), 0.5, np.float32)
        done = np.zeros(len(w), bool)
        K = self.K.cpu().numpy()
        for k in range(self.ncam):
            if k in getattr(self, "exclude_cams", ()):
                continue
            if self.strict_holdout and (i + k) % HOLDOUT == 0:
                continue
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
        return (col, done) if return_hit else col


def ground_height_map(S, cell=0.25):
    """每格取最低点高度作地面；比 7x7 邻域中位数高出 0.3 m 以上的格（墙根、车底没有地面回波）判为无效；
    空格和无效格用最近有效格补齐。返回 (高度图, 左下角 xy, 格宽)。"""
    from scipy import ndimage
    lo = S[:, :2].min(0) - 1.0
    ij = np.floor((S[:, :2] - lo) / cell).astype(int)
    shape = tuple(ij.max(0) + 2)
    h = np.full(shape, np.inf, np.float32)
    np.minimum.at(h, (ij[:, 0], ij[:, 1]), S[:, 2].astype(np.float32))
    valid = np.isfinite(h)

    def fill(v):
        idx = ndimage.distance_transform_edt(~v, return_distances=False, return_indices=True)
        return h[idx[0], idx[1]]

    hf = fill(valid)
    valid &= (hf - ndimage.median_filter(hf, size=7)) < 0.3
    return fill(valid).astype(np.float32), lo.astype(np.float32), cell


def _voxel(P, C, size):
    key = np.floor(P / size).astype(np.int64)
    _, idx = np.unique(key, axis=0, return_index=True)
    return P[idx].astype(np.float32), C[idx].astype(np.float32)


def _voxel_rgb(points, colors, weights, size):
    key = np.floor(points / size).astype(np.int64)
    _, first, voxel = np.unique(key, axis=0, return_index=True, return_inverse=True)
    total = np.bincount(voxel, weights=weights)
    valid = total > 0
    rgb = np.full((len(first), 3), .5, dtype=np.float32)
    for channel in range(3):
        weighted = np.bincount(voxel, weights=weights * colors[:, channel])
        rgb[valid, channel] = weighted[valid] / total[valid]
    return points[first].astype(np.float32), rgb, valid
