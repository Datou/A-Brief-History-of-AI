"""占据持续性：区分"真在动的物体"和"随视角变形、看起来在滑的静态杂波"。

思路（真车自动标注的常规手段）：用估计位姿把每帧非地面点累计到世界系 0.4 m 网格，
统计每格"在传感器量程内的帧里，有几成帧被占据"。真在动的车只在某格停留一两秒，持续性低；
树丛、路牌、楼角这类静态物体在整段片段里一直占着那几格，持续性高。
"""
import numpy as np

from clip import apply_se2

CELL = 0.4
RANGE = 28.0          # 只统计这个距离以内（BEV 网格 ±32 m，留余量）


class Persistence:
    def __init__(self, clip, poses, z_lo=0.4, z_hi=2.5, rng=RANGE):
        # rng：统计半径。自动标注用 28 m（检测网格 ±32 m）；教师用 50 m —— 静态点云收到 55 m，
        # 28 m 外的格子"被看到次数"恒为 0，比值失去意义，远处驶过的车就逃过了过客过滤。
        allxy, occ_frames = [], []
        for i in range(clip.n):
            p = clip.points(i)
            m = (p[:, 2] > z_lo) & (p[:, 2] < z_hi) & (np.hypot(p[:, 0], p[:, 1]) < rng)
            occ_frames.append(apply_se2(poses[i], p[m, :2]))
        allxy = np.concatenate(occ_frames + [poses[:, :2]])
        self.lo = allxy.min(0) - rng - 1
        hi = allxy.max(0) + rng + 1
        self.shape = tuple(np.ceil((hi - self.lo) / CELL).astype(int))
        self.occ = np.zeros(self.shape, np.int32)
        self.seen = np.zeros(self.shape, np.int32)
        gx, gy = np.meshgrid(np.arange(self.shape[0]), np.arange(self.shape[1]), indexing="ij")
        centers = np.stack([gx, gy], -1) * CELL + self.lo + CELL / 2
        for i, xy in enumerate(occ_frames):
            k = self._idx(xy)
            hit = np.zeros(self.shape, bool)
            hit[k[:, 0], k[:, 1]] = True
            self.occ += hit
            self.seen += np.hypot(centers[..., 0] - poses[i, 0], centers[..., 1] - poses[i, 1]) < rng
        self.ratio = self.occ / np.maximum(1, self.seen)

    def _idx(self, xy):
        k = np.floor((xy - self.lo) / CELL).astype(int)
        return np.clip(k, 0, np.array(self.shape) - 1)

    def box_score(self, x, y, yaw, l, w):
        """框内各格持续性的中位数（只算被占据过的格，空格不说明问题）。"""
        c, s = np.cos(yaw), np.sin(yaw)
        u, v = np.meshgrid(np.linspace(-l / 2, l / 2, max(2, int(l / CELL))), np.linspace(-w / 2, w / 2, max(2, int(w / CELL))))
        xy = np.stack([x + u * c - v * s, y + u * s + v * c], -1).reshape(-1, 2)
        k = self._idx(xy)
        r = self.ratio[k[:, 0], k[:, 1]]
        occ = self.occ[k[:, 0], k[:, 1]] > 0
        return float(np.median(r[occ])) if occ.any() else 0.0

    def track_score(self, t):
        sc = [self.box_score(t["x"][k], t["y"][k], t["yaw"][k], t["l"], t["w"]) for k in range(len(t["frames"]))]
        return float(np.median(sc))
