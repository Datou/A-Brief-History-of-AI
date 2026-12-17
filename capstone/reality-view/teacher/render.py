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

from fit import GaussianScene, Sky, render_with_conf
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


def load_teacher(clip_dir, device="cuda", name="teacher", class_aware=None):
    # class_aware 必须与训练该 ckpt 时一致：gs.world() 的 owner 索引走 scene.track_pose()，
    # 轨迹列表错位会让运动物体整体跑偏（30 条 vs 43 条轨迹的 ckpt 不能混用同一个 sc）。
    metadata_path = os.path.join(clip_dir, name, "metrics.json")
    metadata = {}
    if os.path.isfile(metadata_path):
        with open(metadata_path, encoding="utf-8") as file:
            metadata = json.load(file)
    stored_policy = metadata.get("class_aware")
    if stored_policy is not None:
        if class_aware is not None and bool(class_aware) != stored_policy:
            raise ValueError("Requested track policy differs from the saved teacher")
        class_aware = stored_policy
    sc = ClipScene(clip_dir, device=device, class_aware=class_aware)
    if "n_moving_tracks" in metadata and metadata["n_moving_tracks"] != len(sc.tracks):
        raise ValueError("Teacher track count differs from the log. Use its original class policy")
    if "track_ids" in metadata and metadata["track_ids"] != [t["id"] for t in sc.tracks]:
        raise ValueError("Teacher track order differs from the log")
    gs = GaussianScene.__new__(GaussianScene)
    gs.scene, gs.dev = sc, device
    ck = {k: v.float() for k, v in torch.load(os.path.join(clip_dir, name, "gaussians.pt"), map_location=device).items()}
    owner = ck["owner"]
    if not torch.equal(owner, owner.round()) or bool((owner < -1).any()) or bool((owner >= len(sc.tracks)).any()):
        raise ValueError("Teacher contains an invalid dynamic track index")
    if "pose_delta" in ck and ck["pose_delta"].shape != (len(sc.tracks), sc.n, 3):
        raise ValueError("Teacher pose tensor differs from the log")
    gs.params = torch.nn.ParameterDict({k: torch.nn.Parameter(v, requires_grad=False) for k, v in ck.items()
                                        if k not in ("obs_count", "support", "obs_el", "ground_map", "ground_meta", "lidar_pts", "pose_delta")})
    # 逐帧位姿残差（拟合时学到的）：不带回来的话，渲染出来的运动物体跟拟合时看到的不是同一个东西
    gs.pose_delta = ck["pose_delta"].to(device) if "pose_delta" in ck else None
    gs.mirror = False                           # 见 fit.py：镜像补全没有带来可测的提升，默认关闭
    if "lidar_pts" in ck:
        gs.lidar_pts = ck["lidar_pts"]
    else:                                       # 旧存档：现场重算累计静态雷达点（约 1 分钟）
        from fit import voxel_points
        sc.init_points()
        gs.lidar_pts = voxel_points(sc.support_static, 0.2).to(device)
    if "ground_map" in ck:
        meta = ck["ground_meta"].tolist()
        gs.set_ground_map(ck["ground_map"], meta[:2], meta[2], device)
    else:
        gs.gmap = None
    gs.obs_count = ck["obs_count"]
    gs.support = ck.get("support", torch.ones_like(ck["obs_count"]))
    gs.obs_el = ck.get("obs_el", torch.full_like(ck["obs_count"], math.pi / 2))
    gs.sky = Sky().to(device)
    gs.sky.load_state_dict(torch.load(os.path.join(clip_dir, name, "sky.pt"), map_location=device))
    return gs, sc


def speckle_bad_mask(gs, sup_thr=0.1, opa_thr=0.85, spread_thr=0.15):
    """只读：找出「无 lidar 佐证 + 高不透明 + 颜色分散」的静态高斯。

    同时用作墙面彩斑的清洗判据与训练实验的独立性指标（P0 H1）：
    若 transient 监督泄漏确实是彩色贴片的来源，贯通 mask 后这个数量应当下降。
    owner>=0 的动态刚体一律不碰（旧 prune_unsupported 误剪刚体掉 2dB，已废弃）。
    """
    p = gs.params
    owner = p["owner"] < 0
    sup = gs.support < sup_thr
    opa = torch.sigmoid(p["opacities"]) > opa_thr
    col = torch.sigmoid(p["colors"])
    spread = (col.max(-1).values - col.min(-1).values) > spread_thr
    return (owner & sup & opa & spread).detach()


def clean_speckle(gs, sup_thr=0.1, opa_thr=0.85, spread_thr=0.15):
    """压掉「无 lidar 佐证 + 高不透明 + 颜色分散」的静态高斯（墙面彩斑）。

    diag_speckle_fix.py 的因果验证：te-9511-city 命中 481/1482075 = 0.032%，
    穿墙视角彩斑 1.29% -> 0.04%，合法视角 0.53% -> 0.02%。视觉上彩斑明显变淡
    但仍有淡紫/橙残影，属于「指标比感知乐观」，所以默认关闭、显式开才生效。
    只压 opacity、不删几何；规则只用到 lidar 派生量 support，不引入外部模型或任意视角 GT。
    """
    m = speckle_bad_mask(gs, sup_thr, opa_thr, spread_thr)
    gs.params["opacities"].data[m] = -8.0          # sigmoid(-8) ~ 0.0003
    return int(m.sum())


@torch.no_grad()
def render_view(gs, frame, c2w, fov):
    """轨道视角：RGB、置信度（与外推基准同一口径，见 fit.render_with_conf）、画面中心（注视点）的期望深度。"""
    K = torch.from_numpy(intrinsics(TW, TH, fov)).to(gs.dev)
    c2w_t = torch.from_numpy(c2w).float().to(gs.dev)
    rgb, conf, depth, _ = render_with_conf(gs, frame, c2w_t, K, TW, TH, gs.obs_count, gs.support, gs.obs_el)
    cy, cx = TH // 2, TW // 2
    blk = (slice(cy - 4, cy + 4), slice(cx - 4, cx + 4))
    center_depth = float(depth[blk].median())
    return rgb, conf, center_depth


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("--frame-step", type=int, default=2)
    ap.add_argument("--views", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--clean-speckle", action="store_true",
                    help="压掉无 lidar 支撑的高不透明彩色静态高斯（墙面彩斑），默认关闭")
    a = ap.parse_args()
    gs, sc = load_teacher(a.clip)
    n_clean = clean_speckle(gs) if a.clean_speckle else 0
    if a.clean_speckle:
        print(f"彩斑清洗：压掉 {n_clean}/{len(gs.params['means'])} 个高斯", flush=True)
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
            # 置信度存 96x56（学生只用 48x28）：全分辨率 PNG 每片段约 16 MB，E 盘放不下全部片段
            Image.fromarray((conf.cpu().numpy() * 255).astype(np.uint8)).resize((TW // 4, TH // 4), Image.BOX).save(
                os.path.join(out, stem + "_conf.png"))
            meta.append({"frame": i, "k": k, **spec, "w": TW, "h": TH, "c2e": np.round(c2e[:3], 6).tolist(),
                         "img": f"teacher/orbit/{stem}.jpg", "conf": f"teacher/orbit/{stem}_conf.png",
                         "mean_conf": round(float(conf.mean()), 3)})
    with open(os.path.join(a.clip, "teacher", "orbit.json"), "w", encoding="utf-8") as f:
        json.dump({"note": "GS 教师渲染的轨道视角伪真值（不含自车）",
                   "clean_speckle": bool(a.clean_speckle), "n_gaussians_suppressed": n_clean,
                   "views": meta}, f)
    print(f"{a.clip}: {len(meta)} 个轨道视角，平均置信度 {np.mean([m['mean_conf'] for m in meta]):.3f}")


if __name__ == "__main__":
    main()
