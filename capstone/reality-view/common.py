"""Reality View 共享工具：分片读取、相机几何、Plücker 射线。

数据由 _audit/jev/src/capture-reality.js 抓取、bev-poc/recv-fusion.mjs 写盘。约定（与 index.json 的
`reality` 段一致）：
  自车系 E = (right, ahead, up)，原点 = 自车地面点；雷达点云由 bev_common.decode_range 给出，同一坐标系。
  c2e = 3x4 [R|t]，R 的列 = OpenCV 相机轴（x 右、y 下、z 前）在 E 中的方向，t = 光心位置。
  内参 fx = fy = (h/2)/tan(fovY/2)，cx = w/2，cy = h/2（像素中心在 +0.5）。
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BEV_POC = os.path.join(HERE, "..", "bev-poc")
if BEV_POC not in sys.path:
    sys.path.insert(0, BEV_POC)

DATA_ROOT = os.environ.get("REALITY_DATA", "E:/reality-data/reality-v1")
LATENT_ROOT = os.environ.get("REALITY_LATENTS", "E:/reality-data/latents-v1")


def list_reality_shards(root=DATA_ROOT, prefixes=None):
    """root 下所有写完的 Reality 分片（有 index.json 且带 reality 段），按名字排序。"""
    out = []
    for name in sorted(os.listdir(root)):
        d = os.path.join(root, name)
        p = os.path.join(d, "index.json")
        if not os.path.isfile(p):
            continue
        if prefixes and not any(name.startswith(x) for x in prefixes):
            continue
        out.append(d)
    return out


def load_index(d):
    with open(os.path.join(d, "index.json"), encoding="utf-8") as f:
        return json.load(f)


def intrinsics(w, h, fov_y_deg):
    f = (h / 2) / math.tan(math.radians(fov_y_deg) / 2)
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], np.float32)


def c2e_matrix(c2e):
    """index.json 的 3x4 -> 4x4 float32。"""
    m = np.eye(4, dtype=np.float32)
    m[:3, :] = np.asarray(c2e, np.float32)
    return m


def project(pts_e, c2e, K):
    """自车系点 [N,3] -> 像素 (u, v) 与深度 z。z<=0 的点调用方自己过滤。"""
    M = c2e_matrix(c2e)
    R, t = M[:3, :3], M[:3, 3]
    pc = (pts_e - t) @ R          # e2c: R^T (p - t)，行向量写法
    z = pc[:, 2]
    uv = pc[:, :2] / np.maximum(z[:, None], 1e-6) @ K[:2, :2].T + K[:2, 2]
    return uv, z


def ray_grid(w, h, fov_y_deg, c2e, gh, gw):
    """在 gh x gw 网格（覆盖整张图，取每格中心）上算射线：返回 origin [3]、dirs [gh,gw,3]（自车系、单位向量）。"""
    K = intrinsics(w, h, fov_y_deg)
    us = (np.arange(gw) + 0.5) * (w / gw)
    vs = (np.arange(gh) + 0.5) * (h / gh)
    uu, vv = np.meshgrid(us, vs)
    d_cam = np.stack([(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], np.ones_like(uu)], -1)
    M = c2e_matrix(c2e)
    d = d_cam @ M[:3, :3].T
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    return M[:3, 3].copy(), d.astype(np.float32)


def plucker(origin, dirs, scale=0.05):
    """Plücker 坐标 (d, o x d)，6 维。o x d 的量级随距离增长，乘 scale 压到与 d 同量级（轨道相机距离 6-25 m）。"""
    m = np.cross(np.broadcast_to(origin, dirs.shape), dirs) * scale
    return np.concatenate([dirs, m], -1).astype(np.float32)
