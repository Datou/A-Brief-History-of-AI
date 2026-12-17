"""逐帧物体检测：纯雷达 BEV 语义模型（bev-poc/model/bev-v5.pt）+ 连通域 + 雷达点拟合朝向框。

输出每帧检测列表，自车系：{cls, x, y, yaw, l, w, h, npts, area}。
yaw = 物体长轴方向（mod π，正反向留给跟踪按运动方向消歧），x/y 是可见点外接矩形的中心
（雷达只看到朝向自己的面，长宽偏小；轨迹级再用尺寸中位数 + 贴近传感器一侧重新定中心）。
"""
import os

import numpy as np
import torch
import open3d as o3d

from clip import HERE
from bev_common import G, HALF, N, make_bevnet, passage_torch, pillarize

CKPT = os.path.join(HERE, "..", "..", "bev-poc", "model", "bev-v5.pt")
CLASSES = {"vehicle": 2, "motorcycle": 3, "pedestrian": 4}
MIN_PTS = {"vehicle": 12, "motorcycle": 6, "pedestrian": 5}
GROUND_Z = 0.25
HEIGHT_RANGE = {"vehicle": (0.7, 3.8), "motorcycle": (0.6, 2.0), "pedestrian": (0.9, 2.1)}   # 可见点 95 分位高度
MAX_LEN = {"vehicle": 13.0, "motorcycle": 3.0, "pedestrian": 1.5}
DETECTION_REVISION = "geometry-first-track-v6-full-height"
LABEL_REVISION = "geometry-first-track-v7"


def shape_class(points, semantic, box):
    """Use measured silhouette evidence; ambiguous views keep the semantic class.

    Riders share a tall torso with pedestrians. A long, low chassis is stronger
    evidence than that torso. Conversely a pedestrian's extended arms must not
    be mistaken for a chassis: measure the low and upper silhouettes separately.
    """
    u = points[:, 0] * np.cos(box['yaw']) + points[:, 1] * np.sin(box['yaw'])
    low = u[points[:, 2] < .65]
    upper = u[points[:, 2] > 1.1]
    low_span = float(np.ptp(low)) if len(low) >= 8 else 0.
    upper_span = float(np.ptp(upper)) if len(upper) >= 8 else 0.
    height = float(np.percentile(points[:, 2], 95))
    if (semantic in ('pedestrian', 'motorcycle', 'vehicle') and len(low) >= 8 and len(upper) >= 8
            and 1.1 <= height <= 2.0 and 1.05 <= box['l'] <= 2.8 and box['w'] <= .85
            and low_span >= .95 and upper_span < .95 and low_span > upper_span + .15):
        return 'motorcycle', 'low-chassis'
    if (semantic == 'motorcycle' and 1.2 <= height <= 2.0 and box['l'] <= 1.5 and box['w'] <= .85
            and len(low) >= 8 and len(upper) >= 8 and low_span < .55 and upper_span > low_span + .25):
        return 'pedestrian', 'upright-body'
    if semantic == 'motorcycle' and box['w'] > 1.0 and box['l'] > 1.6:
        return 'vehicle', 'wide-body'
    if semantic == 'motorcycle' and low_span > 1.0 and upper_span > 1.0 and 1.0 < height < 3.8:
        return 'vehicle', 'wide-upper-body'
    return semantic, 'semantic'


class Detector:
    def __init__(self, device="cuda", ckpt=CKPT):
        self.ckpt = os.path.abspath(ckpt)
        ck = torch.load(ckpt, map_location=device, weights_only=False)
        self.model = make_bevnet(ck["state"]).to(device).eval()
        self.model.load_state_dict(ck["state"])
        self.dev = device

    @torch.inference_mode()
    def semantics(self, clip, i, pts):
        c, f, m = pillarize(pts)
        # passage_torch 内部转 int32；与 bev-serve.py / eval-bev.py 同一口径（通过图 / 8）
        rng_t = torch.from_numpy(clip.range_image(i).astype(np.int32)).to(self.dev)
        pas = passage_torch(rng_t, clip.lidar).float() / 8.0
        sem, _ = self.model([c.to(self.dev)], [f.to(self.dev)], [m.to(self.dev)], pas[None, None])
        return sem[0].argmax(0).cpu().numpy()

    def detect(self, clip, i):
        pts = clip.points(i)
        sem = self.semantics(clip, i, pts)
        return self.instances(pts, sem, clip.lidar["mountAhead"]), sem

    def instances(self, pts, sem, sensor_y=0.4, geometry_clusters=True):
        """Separate semantic inference from deterministic instance geometry."""
        col = np.floor((pts[:, 0] + HALF) / G).astype(np.int64)
        row = np.floor((HALF - pts[:, 1]) / G).astype(np.int64)
        inside = (col >= 0) & (col < N) & (row >= 0) & (row < N) & (pts[:, 2] > GROUND_Z)
        # 默认先聚类全部非地面回波：旧模型会把轮胎/底盘判成道路，
        # 提前按语义删点会只剩车手，后续无法恢复主体的几何轮廓。
        # 实例分割靠雷达点聚类，语义只负责"这堆点是什么"：
        # 排队的几辆车在 BEV 语义里是一整条连通的"车"，按格连通域分不开；点云里车与车之间有空隙。
        cls_of = np.zeros(len(pts), np.int64)
        cls_of[inside] = sem[row[inside], col[inside]]
        foreground = np.isin(cls_of, list(CLASSES.values()))
        # Keep the full measured height through clustering. Cutting at 4.2 m
        # first made a wall/tree fragment pass the subsequent actor-height gate.
        obj = inside
        if not geometry_clusters:
            obj &= foreground
        P, C = pts[obj], cls_of[obj]
        dets = []
        if len(P) < 4:
            return dets
        xyz = P[:, :3].copy()
        xyz[:, 2] *= 0.5                       # 竖直方向压扁：同一辆车上下分层的点别被拆开
        if geometry_clusters:
            # Compress dense repeated returns for DBSCAN, then lift membership
            # back to EVERY original point for class/shape/box measurements.
            # Up to four copies preserve the min_points=4 density threshold;
            # using one unweighted voxel would discard thin/far objects.
            _, inv, counts = np.unique(np.floor(xyz / .08).astype(np.int32), axis=0, return_inverse=True, return_counts=True)
            centers = np.stack([np.bincount(inv, weights=xyz[:, k]) / counts for k in range(3)], 1)
            copies = np.minimum(counts, 4)
            compact = np.repeat(centers, copies, axis=0)
            pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(compact))
            compact_lab = np.asarray(pc.cluster_dbscan(eps=0.55, min_points=4))
            lab = compact_lab[np.cumsum(copies) - copies][inv]
        else:
            pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz.astype(np.float64)))
            lab = np.asarray(pc.cluster_dbscan(eps=0.55, min_points=4))
        inv = {v: k for k, v in CLASSES.items()}
        for j in range(lab.max() + 1):
            m = lab == j
            votes = C[m]
            votes = votes[np.isin(votes, list(CLASSES.values()))]
            if len(votes) < 5 or len(votes) < m.sum() * .1:
                continue
            k = int(np.bincount(votes).argmax())
            name = inv[k]
            p = P[m]
            if len(p) < MIN_PTS[name]:
                continue
            # Fit without vehicle front-face rotation until class is settled.
            shape = fit_box(p[:, :3], 'pedestrian', sensor_y)
            semantic = name
            name, evidence = shape_class(p[:, :3], name, shape)
            box = fit_box(p[:, :3], name, sensor_y)
            # 几何把关：语义模型会在楼角/墙根报"车"，这些点里混着高处的墙面。
            # 用可见点的高度剖面和尺寸否决（公交也不过 3.5 m 高、12 m 长）。
            lo, hi = HEIGHT_RANGE[name]
            h95 = float(np.percentile(p[:, 2], 95))
            if not (lo <= h95 <= hi) or box["l"] > MAX_LEN[name]:
                continue
            box["h"] = h95
            dets.append({"cls": name, **box, "npts": int(len(p)), "semantic_cls": semantic, "class_evidence": evidence})
        return dets


def fit_box(p, cls="vehicle", sensor_y=0.4):
    """最小面积外接矩形（暴力扫 90 个角度足够）。yaw = 长边方向。

    只看到一个面时（另一方向厚度 < 0.8 m），长边未必是车身方向：一个 1.4-2.4 m 的面是车头/车尾，
    车身方向应与它垂直；更长的面是侧面。这是单帧能做的全部，剩下的歧义交给轨迹的运动方向。"""
    xy = p[:, :2]
    best = None
    for a in np.radians(np.arange(0, 90, 1.0)):
        c, s = np.cos(a), np.sin(a)
        u = xy @ np.array([c, s])
        v = xy @ np.array([-s, c])
        area = (u.max() - u.min()) * (v.max() - v.min())
        if best is None or area < best[0]:
            best = (area, a, u.min(), u.max(), v.min(), v.max())
    _, a, u0, u1, v0, v1 = best
    lu, lv = u1 - u0, v1 - v0
    cu, cv = (u0 + u1) / 2, (v0 + v1) / 2
    c, s = np.cos(a), np.sin(a)
    cx, cy = cu * c - cv * s, cu * s + cv * c
    if lu >= lv:
        yaw, l, w = a, lu, lv
    else:
        yaw, l, w = a + np.pi / 2, lv, lu
    if cls == "vehicle" and l <= 2.4:
        # 可见部分最长才 2.4 m：可能只是车宽（车头/车尾加一点侧面）。这时选"更接近视线方向"
        # 的那条轴当车身方向 —— 前后车道上的车绝大多数是被纵向看到的。车长留给轨迹级先验补。
        view = np.arctan2(cy - sensor_y, cx)
        if abs(np.cos(view - yaw)) < abs(np.sin(view - yaw)):
            yaw, l, w = yaw + np.pi / 2, w, l
    return {"x": float(cx), "y": float(cy), "yaw": float(yaw), "l": float(max(l, 0.3)), "w": float(max(w, 0.3)),
            "h": float(p[:, 2].max())}
