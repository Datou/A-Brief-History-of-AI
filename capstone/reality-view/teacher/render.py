"""GS 教师 -> 学生训练用的伪真值：每隔 frame_step 帧渲染 n_views 个随机轨道视角 + 置信度图。

轨道视角分布（与查看器的拖动范围一致，自车系）：方位 U(0,360)、俯仰 U(10,75)°、距离 U(6,25) m、
注视点 = 自车前方 U(0,10) m、离地 0.7 m、垂直视场 U(45,65)°、384x224。

置信度 = 像素处"被训练视角实际观测次数"的混合平均，映射 min(1, count / 6)，乘以 alpha；
天空像素：仰角 < 20°（日志相机看得到的范围）给 0.6，更高给 0.2（从没被拍到，纯 MLP 外推）。
自车不渲染（相机拍不到它，教师里没有它）；学生也不学自车，查看器用自车 3D 模型叠加。

产出 <片段>/teacher/orbit/<帧>_<k>.jpg、<帧>_<k>_conf.png、orbit.json（c2e、内参、视角参数）。
用法: python render.py <片段目录> [--frame-step 2 --views 6]
"""
import argparse
import json
import math
import os

import numpy as np
import torch
from PIL import Image

from fit import GaussianScene, Sky, ray_dirs
from gsplat import rasterization
from scene import ClipScene, ego_to_w0, intrinsics

TW, TH = 384, 224


def orbit_c2e(rng):
    az, el = rng.uniform(0, 360), rng.uniform(10, 75)
    dist, la, fov = rng.uniform(6, 25), rng.uniform(0, 10), rng.uniform(45, 65)
    L = np.array([0.0, la, 0.7])
    ce = math.cos(math.radians(el))
    P = L + dist * np.array([ce * math.sin(math.radians(az)), -ce * math.cos(math.radians(az)), math.sin(math.radians(el))])
    z = (L - P) / np.linalg.norm(L - P)                  # OpenCV 前向
    x = np.cross(z, [0, 0, 1.0]); x /= np.linalg.norm(x)  # 右
    y = np.cross(z, x)                                    # 下
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = x, y, z, P
    return M, {"az": round(az, 2), "el": round(el, 2), "dist": round(dist, 2), "lookAhead": round(la, 2), "fovY": round(fov, 2)}


def load_teacher(clip_dir, device="cuda"):
    sc = ClipScene(clip_dir, device=device)
    gs = GaussianScene.__new__(GaussianScene)
    gs.scene, gs.dev = sc, device
    ck = {k: v.float() for k, v in torch.load(os.path.join(clip_dir, "teacher", "gaussians.pt"), map_location=device).items()}
    gs.params = torch.nn.ParameterDict({k: torch.nn.Parameter(v, requires_grad=False) for k, v in ck.items()
                                        if k not in ("obs_count", "support", "obs_el")})
    gs.obs_count = ck["obs_count"]
    gs.support = ck.get("support", torch.ones_like(ck["obs_count"]))
    gs.obs_el = ck.get("obs_el", torch.full_like(ck["obs_count"], math.pi / 2))
    gs.sky = Sky().to(device)
    gs.sky.load_state_dict(torch.load(os.path.join(clip_dir, "teacher", "sky.pt"), map_location=device))
    return gs, sc


@torch.no_grad()
def render_view(gs, frame, c2w, fov):
    K = torch.from_numpy(intrinsics(TW, TH, fov)).to(gs.dev)
    c2w_t = torch.from_numpy(c2w).float().to(gs.dev)
    V = torch.linalg.inv(c2w_t)
    # 置信度 = 被训练视角实际看到（遮挡已计入）× 几何有雷达佐证。只看前者时，屋顶上被拉长的高斯、
    # 空中的浮游物都算"被看到过"，第一版置信度图几乎全白（均值 0.87），等于没有筛选。
    # 第三个因子：视角覆盖。这个视角看该高斯的俯角比任何日志相机看它时都陡出 15° 以上，就按 30° 线性降到 0.15。
    means_w = gs.world(frame)[0]
    dv = c2w_t[:3, 3] - means_w
    el_view = torch.asin((dv[:, 2] / dv.norm(dim=-1).clamp_min(1e-6)).clamp(-1, 1))
    ang = (1 - (el_view - gs.obs_el - math.radians(15)) / math.radians(30)).clamp(0.15, 1.0)
    conf_feat = ((gs.obs_count / 6.0).clamp(max=1.0) * gs.support * ang)[:, None]
    img, depth, a, _ = gs.render(frame, V, K, TW, TH, c2w=c2w_t, extra=conf_feat)
    rgb, conf = img[..., :3].clamp(0, 1), img[..., 3]
    d = ray_dirs(c2w_t, K, TW, TH)
    elev = torch.asin(d[..., 2].clamp(-1, 1))
    sky_conf = torch.where(elev < math.radians(20), torch.tensor(0.6, device=gs.dev), torch.tensor(0.2, device=gs.dev))
    conf = (conf / a.clamp_min(1e-3)).clamp(0, 1) * a + (1 - a) * sky_conf
    # 画面中心就是注视点（相机 lookAt 注视点）：中心一小块的期望深度，供调用方判断注视点是否被挡
    cy, cx = TH // 2, TW // 2
    blk = (slice(cy - 4, cy + 4), slice(cx - 4, cx + 4))
    center_depth = float((depth[blk] / a[blk].clamp_min(1e-3)).median())
    return rgb, conf, center_depth


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("--frame-step", type=int, default=2)
    ap.add_argument("--views", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    gs, sc = load_teacher(a.clip)
    out = os.path.join(a.clip, "teacher", "orbit")
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    meta = []
    for i in range(0, sc.n, a.frame_step):
        E = ego_to_w0(sc.poses[i])
        for k in range(a.views):
            # 注视点被挡（相机钻进楼里/楼后）就重抽：中心深度明显短于相机到注视点的距离。
            # 查看器拖动时用同一规则（真车的 Reality View 也得做相机避障）。
            for tries in range(10):
                c2e, spec = orbit_c2e(rng)
                rgb, conf, cd = render_view(gs, i, E @ c2e, spec["fovY"])
                if cd > 0.8 * spec["dist"]:
                    break
                spec["occluded_retries"] = tries + 1
            stem = f"{i:05d}_{k}"
            Image.fromarray((rgb.cpu().numpy() * 255).astype(np.uint8)).save(os.path.join(out, stem + ".jpg"), quality=92)
            Image.fromarray((conf.cpu().numpy() * 255).astype(np.uint8)).save(os.path.join(out, stem + "_conf.png"))
            meta.append({"frame": i, "k": k, **spec, "w": TW, "h": TH, "c2e": np.round(c2e[:3], 6).tolist(),
                         "img": f"teacher/orbit/{stem}.jpg", "conf": f"teacher/orbit/{stem}_conf.png",
                         "mean_conf": round(float(conf.mean()), 3)})
    with open(os.path.join(a.clip, "teacher", "orbit.json"), "w", encoding="utf-8") as f:
        json.dump({"note": "GS 教师渲染的轨道视角伪真值（不含自车）", "views": meta}, f)
    print(f"{a.clip}: {len(meta)} 个轨道视角，平均置信度 {np.mean([m['mean_conf'] for m in meta]):.3f}")


if __name__ == "__main__":
    main()
