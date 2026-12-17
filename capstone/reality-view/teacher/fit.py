"""GS 教师：每个片段一次 gsplat 重建。

高斯分两类，放在同一组参数里（这样 gsplat 的 DefaultStrategy 增密/剪枝可以原样用）：
  owner = -1  静态背景，均值在 W0
  owner = k   第 k 条运动轨迹的刚体，均值在框坐标系（x 沿车头、原点在框底中心），每帧按标注轨迹变换
天空：雷达没有天空回波，用 方向 -> 颜色 的小 MLP 当背景（与 1 - alpha 合成）。
损失：L1 + 0.2 * D-SSIM（6 路日志相机），雷达期望深度 L1，少量不透明度正则。
留出：(帧 + 相机) % 8 == 0 的视角不参与训练，只做教师自评。

产出 <片段>/teacher/：gaussians.pt（含每个高斯的"被训练视角实际观测次数"），sky.pt，metrics.json。
用法: python fit.py <片段目录> [--iters 6000]
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from gsplat import rasterization
from gsplat.strategy import DefaultStrategy
from gsplat.strategy.ops import reset_opa, remove

from scene import ClipScene


# ---------------------------------------------------------------------- 小工具
def quat_mul(a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz,
                        aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx,
                        aw * bz + ax * by - ay * bx + az * bw], -1)


def ssim_map(x, y, win=11):
    """x, y: [B,3,H,W] in [0,1] -> 逐像素 SSIM 图 [B,H,W]。"""
    g = torch.exp(-((torch.arange(win, device=x.device) - win // 2) ** 2) / (2 * 1.5 ** 2))
    g = (g / g.sum())
    w = (g[:, None] @ g[None, :])[None, None].repeat(3, 1, 1, 1)
    mu_x = F.conv2d(x, w, padding=win // 2, groups=3)
    mu_y = F.conv2d(y, w, padding=win // 2, groups=3)
    sxx = F.conv2d(x * x, w, padding=win // 2, groups=3) - mu_x ** 2
    syy = F.conv2d(y * y, w, padding=win // 2, groups=3) - mu_y ** 2
    sxy = F.conv2d(x * y, w, padding=win // 2, groups=3) - mu_x * mu_y
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    s = ((2 * mu_x * mu_y + C1) * (2 * sxy + C2)) / ((mu_x ** 2 + mu_y ** 2 + C1) * (sxx + syy + C2))
    return s.mean(1)


def ssim(x, y, win=11):
    """x, y: [B,3,H,W] in [0,1]。高斯窗 SSIM（标准 3DGS 写法）。"""
    return ssim_map(x, y, win).mean()


def psnr(a, b):
    return float(-10 * torch.log10(F.mse_loss(a, b).clamp_min(1e-10)))


class Sky(nn.Module):
    def __init__(self, nf=4, hidden=64):
        super().__init__()
        self.nf = nf
        self.net = nn.Sequential(nn.Linear(3 + 6 * nf, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 3))

    def forward(self, d):
        f = [d]
        for k in range(self.nf):
            f += [torch.sin((2 ** k) * math.pi * d), torch.cos((2 ** k) * math.pi * d)]
        return torch.sigmoid(self.net(torch.cat(f, -1)))


def ray_dirs(c2w, K, W, H):
    """[H,W,3] 世界系单位射线方向。"""
    v, u = torch.meshgrid(torch.arange(H, device=K.device) + 0.5, torch.arange(W, device=K.device) + 0.5, indexing="ij")
    d = torch.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], torch.ones_like(u)], -1)
    d = d @ c2w[:3, :3].T
    return d / d.norm(dim=-1, keepdim=True)


def camera_lidar_depth(points, viewmat, K, W, H):
    """One front LiDAR return per camera pixel, in camera z units."""
    pc = points @ viewmat[:3, :3].T + viewmat[:3, 3]
    z = pc[:, 2]
    uv = pc[:, :2] / z.clamp_min(0.5)[:, None] @ K[:2, :2].T + K[:2, 2]
    valid = (z > 0.5) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
    u, v = uv[valid].long().unbind(-1)
    depth = z.new_full((H * W,), torch.inf)
    depth.scatter_reduce_(0, v * W + u, z[valid], reduce="amin")
    return depth.view(H, W)


def lidar_surface_loss(moments, alpha, reference):
    """Penalize all rendered depth layers at measured pixels via their first two log-depth moments."""
    valid = reference.isfinite()
    coverage = alpha[valid]
    target = (reference[valid] / 10).log()
    first, second = (moments[valid] / coverage.clamp_min(1e-6)[:, None]).unbind(-1)
    variance = (second - 2 * target * first + target.square()).clamp_min(0)
    error = (variance + 0.01 ** 2).sqrt() - 0.01
    # Empty rays get coverage gradients. Do not interpret their moments as measured depths.
    penalty = coverage.detach() * error + 0.05 * (1 - coverage)
    return penalty.sum() / valid.sum().clamp_min(1)


def trans_mask(pts_w, viewmat, K, W, H, cell=8, dilate=3):
    """把某帧的"过客"点投到该相机，返回 [H,W] 的 0/1 掩码（1 = 从损失里挖掉）。
    在低分辨率格子上标点再膨胀；修复版用更细的格子 + 更大膨胀，避免过客物体像素漏网。"""
    if pts_w is None or len(pts_w) == 0:
        return None
    pc = pts_w @ viewmat[:3, :3].T + viewmat[:3, 3]
    z = pc[:, 2]
    ok = z > 0.5
    if not bool(ok.any()):
        return None
    uv = pc[ok, :2] / z[ok, None] @ K[:2, :2].T + K[:2, 2]
    gw, gh = max(1, W // cell), max(1, H // cell)
    u = (uv[:, 0] / cell).long(); v = (uv[:, 1] / cell).long()
    inside = (u >= 0) & (u < gw) & (v >= 0) & (v < gh)
    if not bool(inside.any()):
        return None
    m = torch.zeros((1, 1, gh, gw), device=pts_w.device)
    m[0, 0, v[inside], u[inside]] = 1.0
    m = F.max_pool2d(m, dilate, 1, dilate // 2)
    return F.interpolate(m, size=(H, W), mode="nearest")[0, 0]


def prune_unsupported(gs, sc, params, opts, state, sup_thr=0.02, z_thr=0.5, scale_thr=0.35):
    """按激光雷达几何支撑剔除半空浮块 —— 判据只来自 lidar 累计静态点云与地面高度图。

    静态高斯 & 到最近累计雷达点 ≈ 0 支撑 & 离地面 > 0.5 m & 最长轴 > 0.35 m：
    这些只可能是优化器为了拟合"只在 2/150 帧出现的过客"凭空补出来的浮块，
    真几何要么贴着雷达点，要么被地面先验压在高度图上。
    用 gsplat 的 remove() 同步参数 / 优化器 / 增密统计，删完 densify 还能补洞。
    """
    from scipy.spatial import cKDTree
    owner = params["owner"].long().detach().cpu().numpy()
    st = owner < 0
    if not bool(st.any()):
        return 0
    with torch.no_grad():
        means_w = gs.world(0, mirror=False)[0].detach().cpu().numpy()
    if not hasattr(gs, "_static_tree"):
        gs._static_tree = cKDTree(sc.support_static) if len(sc.support_static) else None
    d = np.full(len(owner), 10.0, np.float32)
    if gs._static_tree is not None:
        d[st] = gs._static_tree.query(means_w[st], workers=-1)[0]
    sup = np.exp(-(d / 0.3) ** 2)
    z_rel = means_w[:, 2] - sc.ground_at(means_w[:, :2])
    s3 = torch.exp(params["scales"]).max(-1).values.detach().cpu().numpy()
    bad = torch.from_numpy(st & (sup < sup_thr) & (z_rel > z_thr) & (s3 > scale_thr)).to(gs.dev)
    n = int(bad.sum())
    if n:
        remove(params=params, optimizers=opts, state=state, mask=bad)
    return n


# ---------------------------------------------------------------------- 模型
class GaussianScene:
    def __init__(self, scene: ClipScene, device="cuda", max_static=1_200_000, far=True):
        self.scene = scene
        (S, SC, SG), dyn = scene.init_points(max_static=max_static)
        # 远景层只给"量程够不到 65 m"的旧数据补洞。量程 ≥ 100 m 时远处的楼真的被打到了
        # （仰角 ±22.5° 在 120 m 处能测到 51 m 高），再叠一层伪造的圆柱墙只会遮住真实几何。
        self.far_skipped = bool(far) and scene.max_range >= 100.0
        if far and not self.far_skipped:
            FP, FC, FG = scene.far_points()
            S, SC, SG = np.concatenate([S, FP]), np.concatenate([SC, FC]), np.concatenate([SG, FG])
            self.n_far = len(FP)
        P = [S] + [d[0] for d in dyn]
        C = [SC] + [d[1] for d in dyn]
        owner = [np.full(len(S), -1.0)] + [np.full(len(d[0]), float(k)) for k, d in enumerate(dyn)]
        ground = [SG.astype(np.float64)] + [np.zeros(len(d[0])) for d in dyn]
        P, C, owner, ground = np.concatenate(P), np.concatenate(C), np.concatenate(owner), np.concatenate(ground)
        self.set_ground_map(scene.ground_map, scene.ground_lo, scene.ground_cell, device)
        means = torch.from_numpy(P).float().to(device)
        # 初始尺度：3 近邻平均距离（分块算，避免 N^2 显存）
        dist = knn_mean_dist(means, k=3).clamp(0.02, 1.0)
        n = len(P)
        self.params = torch.nn.ParameterDict({
            "means": nn.Parameter(means),
            "scales": nn.Parameter(torch.log(dist)[:, None].repeat(1, 3)),
            "quats": nn.Parameter(torch.tensor([1.0, 0, 0, 0], device=device).repeat(n, 1)),
            "opacities": nn.Parameter(torch.logit(torch.full((n,), 0.5, device=device))),
            "colors": nn.Parameter(torch.logit(torch.from_numpy(C).float().to(device).clamp(0.02, 0.98))),
            # owner 不训练（lr=0），放进参数表只是为了跟着增密/剪枝一起复制和删除
            "owner": nn.Parameter(torch.from_numpy(owner).float().to(device), requires_grad=False),
            # 地面标记（同 owner：不训练，跟着增密/剪枝走）
            "ground": nn.Parameter(torch.from_numpy(ground).float().to(device), requires_grad=False),
        })
        self.sky = Sky().to(device)
        self.dev = device
        self.pose_delta = None      # 逐帧位姿残差；enable_pose_tuning() 之后才是 Parameter
        self.mirror = False

    def set_ground_map(self, gmap, lo, cell, device):
        self.gmap = torch.as_tensor(gmap, dtype=torch.float32, device=device)
        self.glo = torch.as_tensor(lo, dtype=torch.float32, device=device)
        self.gcell = float(cell)

    def enable_pose_tuning(self):
        """把每个运动物体的逐帧位姿变成可训练参数（初值 = 跟踪器框，残差为 0）。"""
        nt, n = len(self.scene.tracks), self.scene.n
        self.pose_delta = torch.nn.Parameter(torch.zeros(nt, n, 3, device=self.dev))
        return self.pose_delta

    def world(self, frame, mirror=None):
        """按帧把运动刚体变到 W0；不在该帧存活的轨迹不透明度置 0。

        mirror（默认取 self.mirror，训练时为 False）：车辆/摩托刚体的高斯沿车身纵轴（局部 y -> -y）镜像一份。
        只拍到一侧的车，另一侧不再是被剪空的"空壳"。镜像不进训练（gsplat 增密要求渲染数 = 参数数），
        只在渲染伪真值时加；镜像副本的置信度减半（见 gaussian_confidence）。
        self.last_src 记下每个输出高斯对应的源参数下标，供逐高斯特征对齐。"""
        p = self.params
        owner = p["owner"].long()
        means, quats = p["means"], F.normalize(p["quats"], dim=-1)
        opac = torch.sigmoid(p["opacities"])
        scales0, cols = torch.exp(p["scales"]), torch.sigmoid(p["colors"])
        gflag = p["ground"] > 0.5 if "ground" in p else torch.zeros_like(owner, dtype=torch.bool)
        n = len(owner)
        src = torch.arange(n, device=self.dev)
        if mirror is None:
            mirror = getattr(self, "mirror", False)
        nt = len(self.scene.tracks)
        if mirror and nt:
            veh = torch.tensor([t["cls"] in ("vehicle", "motorcycle") for t in self.scene.tracks], device=self.dev)
            mi = ((owner >= 0) & veh[owner.clamp_min(0)]).nonzero()[:, 0]
            if len(mi):
                # 关于局部 xz 平面的反射：均值 y 取反；旋转 R -> M R M，四元数 (w,x,y,z) -> (w,-x,y,-z)；尺度不变
                means = torch.cat([means, means[mi] * torch.tensor([1.0, -1.0, 1.0], device=self.dev)])
                quats = torch.cat([quats, quats[mi] * torch.tensor([1.0, -1.0, 1.0, -1.0], device=self.dev)])
                opac, scales0, cols = torch.cat([opac, opac[mi]]), torch.cat([scales0, scales0[mi]]), torch.cat([cols, cols[mi]])
                owner, gflag, src = torch.cat([owner, owner[mi]]), torch.cat([gflag, gflag[mi]]), torch.cat([src, mi])
        self.last_src, self.last_mirrored = src, torch.arange(len(src), device=self.dev) >= n
        dyn = owner >= 0
        if dyn.any():
            nt = len(self.scene.tracks)
            # 注意不能写成 T = zeros(...); T[:, :3] = T[:, :3] + delta —— 往 requires_grad=False
            # 的叶子张量里原地写入**不会记录梯度**，位姿参数会永远拿不到 grad（实测 grad is None）。
            base = torch.zeros(nt, 3, device=self.dev)          # x, y, yaw
            alive = torch.zeros(nt, device=self.dev)
            for k in range(nt):
                tp = self.scene.track_pose(k, frame)
                if tp is not None:
                    base[k] = torch.tensor([tp[0], tp[1], tp[2]], device=self.dev)
                    alive[k] = 1.0
            # 逐帧位姿残差（可训练）。跟踪器给的框有厘米级噪声，在 15 m 处就是 2-3 px 的抖动；
            # 冻结位姿时这份误差直接变成渲染抹痕，而且形状没法反过来纠正位姿。
            pose_on = getattr(self, "pose_delta", None) is not None
            if pose_on:
                base = base + self.pose_delta[:, frame, :]
            if pose_on:
                # 只在"该轨迹自己的高斯"上做变换：如果像静态路径那样对全部 100 万高斯 gather，
                # 反向会把 100 万条梯度 scatter 回 12x3 个槽位，原子竞争让单步慢 4.7 倍
                # （实测 132 ms -> 616 ms）。按轨迹分组只动 ~6 万颗，量级就回去了。
                mw = means.clone()
                qw = quats.clone()
                opw = opac.clone()
                for kk in range(nt):
                    m = owner == kk
                    if not bool(m.any()):
                        continue
                    c, s = torch.cos(base[kk, 2]), torch.sin(base[kk, 2])
                    x, y, z = means[m].unbind(-1)
                    mw[m] = torch.stack([c * x - s * y + base[kk, 0], s * x + c * y + base[kk, 1], z], -1)
                    zr = torch.zeros_like(x)
                    qz = torch.stack([torch.cos(base[kk, 2] / 2) + zr, zr, zr, torch.sin(base[kk, 2] / 2) + zr], -1)
                    qw[m] = quat_mul(qz, quats[m])
                    opw[m] = opw[m] * alive[kk]
                means, quats, opac = mw, qw, opw
            else:
                o = owner.clamp_min(0)
                tx, ty, yaw, alive = base[o, 0], base[o, 1], base[o, 2], alive[o]
                c, s = torch.cos(yaw), torch.sin(yaw)
                x, y, z = means.unbind(-1)
                mw = torch.stack([c * x - s * y + tx, s * x + c * y + ty, z], -1)
                qz = torch.stack([torch.cos(yaw / 2), torch.zeros_like(yaw), torch.zeros_like(yaw), torch.sin(yaw / 2)], -1)
                qw = quat_mul(qz, quats)
                means = torch.where(dyn[:, None], mw, means)
                quats = torch.where(dyn[:, None], qw, quats)
                opac = torch.where(dyn, opac * alive, opac)
        scales = scales0
        # 地面先验（硬约束）：地面高斯的高度取雷达地面高度图，只允许绕竖轴旋转，竖直方向厚 3 mm。
        # 日志相机在 1.5 m 高处以掠射角看路面，不加约束时沿视线的深度几乎不可辨：车道线被"复制"到
        # 离地 4-17 cm 的错误位置，俯视时就是路面上的白色团块和刷痕（diag_ghost.py 的诊断结论）。
        g = gflag
        if g.any() and getattr(self, "gmap", None) is not None:
            ij = ((means[:, :2] - self.glo) / self.gcell).long()
            ij = torch.minimum(ij.clamp_min(0), torch.tensor(self.gmap.shape, device=self.dev) - 1)
            h = self.gmap[ij[:, 0], ij[:, 1]]
            # 共面抖动：地面高斯都被压到同一高度，两颗重叠的在深度排序里会随机分先后，
            # 从掠射角看就是"撕开的地毯"。给每颗一个固定的 ±1.5 mm 偏移（远小于 3 mm 厚度），
            # 让排序在任意视角下稳定，几何不变。
            n_ = len(h)
            jt = ((torch.arange(n_, device=self.dev) * 2654435761) % 997).float() / 997.0 * 0.003 - 0.0015
            mg = torch.stack([means[:, 0], means[:, 1], h + 0.005 + jt], -1)
            qg = F.normalize(torch.stack([quats[:, 0], torch.zeros_like(h), torch.zeros_like(h), quats[:, 3]], -1), dim=-1)
            sg = torch.stack([scales[:, 0], scales[:, 1], torch.full_like(h, 0.003)], -1)
            means = torch.where(g[:, None], mg, means)
            quats = torch.where(g[:, None], qg, quats)
            scales = torch.where(g[:, None], sg, scales)
        return means, quats, scales, opac, cols

    def render(self, frame, viewmat, K, W, H, c2w=None, extra=None, depth_moments=False,
               rasterize_mode="classic"):
        means, quats, scales, opac, cols = self.world(frame)
        feats = cols if extra is None else torch.cat([cols, extra], -1)
        if depth_moments:
            z = means @ viewmat[2, :3] + viewmat[2, 3]
            log_z = (z.clamp_min(0.2) / 10).log()
            feats = torch.cat([feats, log_z[:, None], log_z.square()[:, None]], dim=-1)
        out, alpha, info = rasterization(means, quats, scales, opac, feats, viewmat[None], K[None], W, H,
                                         render_mode="RGB+ED", packed=False, near_plane=0.2,
                                         far_plane=300.0, rasterize_mode=rasterize_mode)
        img = out[0, ..., :feats.shape[-1]]
        depth = out[0, ..., -1]
        a = alpha[0, ..., 0]
        if c2w is not None:
            sky = self.sky(ray_dirs(c2w, K, W, H))
            rgb = img[..., :3] + (1 - a[..., None]) * sky
            img = torch.cat([rgb, img[..., 3:]], -1)
        return img, depth, a, info


def voxel_points(P, size):
    k = np.floor(P / size).astype(np.int64)
    _, idx = np.unique(k, axis=0, return_index=True)
    return torch.from_numpy(P[idx].astype(np.float32))


def knn_mean_dist(x, k=3):
    """精确 k 近邻平均距离（CPU KD 树，百万点约几秒）。
    原来用 GPU cdist 分块对 20 万点子集：每块 8192x200000 = 6.5 GB，既慢又可能爆显存，子集还让尺度偏大。"""
    from scipy.spatial import cKDTree
    p = x.detach().cpu().numpy()
    d, _ = cKDTree(p).query(p, k=k + 1, workers=-1)
    return torch.from_numpy(d[:, 1:].mean(1)).float().to(x.device)


# ---------------------------------------------------------------------- 训练
def fit(clip_dir, iters=6000, seed=0, verbose=True, holdout_cam=None, out_name="teacher", ground_prior=True,
        far=True, scale_capacity=True, max_scale=None, use_transient_mask=True, tune_pose=True, floater_fix=False,
        mask_depth=False, mask_grad=False, mask_depth_mv=False, mask_depth_soft=0.0,
        expected_depth_loss=False, lidar_surface=False, strict_holdout=False, fused_static_rgb=False,
        class_aware=True):
    """holdout_cam：整路留出这个相机（不参与重建），训练后渲染它的每第 3 帧和真实图像比 —— 外推基准。
    结果写到 <片段>/<out_name>/，正式教师用默认的 teacher/。"""
    torch.manual_seed(seed)
    t0 = time.time()
    sc = ClipScene(clip_dir, class_aware=class_aware)
    sc.strict_holdout = strict_holdout
    sc.fused_static_rgb = fused_static_rgb
    if fused_static_rgb:
        lidar = sc.clip.lidar
        lidar_origin = [0, lidar.get("mountAhead", 0), lidar["mountHeight"]]
        if any(not np.allclose(camera[:3, 3], lidar_origin, atol=0.001) for camera in sc.c2e):
            raise ValueError("Fused static color requires co-located cameras and LiDAR")
    if holdout_cam is not None:
        sc.train_views = [v for v in sc.train_views if v[1] != holdout_cam]
        sc.test_views = [v for v in sc.test_views if v[1] != holdout_cam]
        sc.cam_views = [(i, holdout_cam) for i in range(0, sc.n, 3)]
        sc.exclude_cams = {holdout_cam}         # 初始化点云取色也不许用它，否则基准有信息泄漏
    if verbose:
        print(f"  载入片段 {time.time() - t0:.1f}s（训练视角 {len(sc.train_views)}，留出 {len(sc.test_views)}，运动轨迹 {len(sc.tracks)}）", flush=True)
    # 容量按行驶距离缩放：高速片段 15 s 开出约 330 m，城市只有 50-100 m，同样的高斯上限和迭代次数
    # 摊到每平方米薄了好几倍，训练视角自己都拟合不好（训练 PSNR ≈ 留出 PSNR ≈ 23 dB）。
    path = float(np.linalg.norm(np.diff(sc.poses[:, :2], axis=0), axis=1).sum())
    cap = float(np.clip(path / 80.0, 1.0, 3.5)) if scale_capacity else 1.0
    iters = int(iters * cap)
    gs = GaussianScene(sc, max_static=int(1_200_000 * min(cap, 2.5)), far=far)
    trans = None
    if use_transient_mask:
        trans = [torch.from_numpy(a).to(gs.dev) for a in sc.transient_points()]
    pose_opt = None
    if tune_pose and len(sc.tracks):
        pd = gs.enable_pose_tuning()
        pose_opt = torch.optim.Adam([pd], lr=1e-3)
    if verbose:
        print(f"  行驶 {path:.0f} m，容量 x{cap:.2f}：迭代 {iters}，远景高斯 {getattr(gs, 'n_far', 0)}", flush=True)
    if not ground_prior:                       # 对照组：不用地面先验（所有高斯都不标地面）
        gs.params["ground"].data.zero_()
    if verbose:
        print(f"  初始化 {len(gs.params['means'])} 个高斯 {time.time() - t0:.1f}s", flush=True)
    p = gs.params
    lrs = {"means": 1.6e-4 * 30, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2, "colors": 2.5e-3 * 4}
    # owner 不训练、不配优化器：gsplat 的增密/剪枝对"无优化器且 requires_grad=False"的条目照样复制删除
    opts = {k: torch.optim.Adam([{"params": p[k], "lr": lrs[k], "name": k}], eps=1e-15) for k in lrs}
    sky_opt = torch.optim.Adam(gs.sky.parameters(), lr=2e-3)
    mean_sched = torch.optim.lr_scheduler.ExponentialLR(opts["means"], gamma=0.01 ** (1 / iters))
    # gsplat 这版的 `step % reset_every == 0 & step > 0` 受 Python 运算符优先级影响恒为 False，
    # opacity reset 从未执行；且 _prune_gs 的尺度分支被 `step > reset_every(100000)` 锁死。
    # 修复版手动调用 reset_opa，并在增密后按 lidar 支撑清理浮块。
    # 保持 0.01：提高到 0.03 会误剪动态刚体（只在少数帧可见，opacity 恢复不过来）。
    prune_opa = 0.01
    if floater_fix and max_scale is None:
        max_scale = 0.6
    strategy = DefaultStrategy(refine_start_iter=500, refine_stop_iter=int(iters * 0.7), refine_every=100,
                               reset_every=100_000, grow_grad2d=2e-4, prune_opa=prune_opa, verbose=False)
    strategy.check_sanity(p, opts)
    state = strategy.initialize_state(scene_scale=30.0)
    W, H, K = sc.W, sc.H, sc.K
    rng = np.random.default_rng(seed)
    log = []
    n0 = len(p["means"])
    n_grad_masked, n_grad_steps = 0, 0
    for step in range(iters):
        i, k = sc.train_views[rng.integers(len(sc.train_views))]
        view = sc.viewmats[i, k]
        img, depth, alpha, info = gs.render(i, view, K, W, H, c2w=sc.c2w[i, k], depth_moments=lidar_surface)
        if lidar_surface:
            img, moments = img[..., :3], img[..., 3:]
        gt = sc.images[i, k].float() / 255.0
        strategy.step_pre_backward(p, opts, state, step, info)
        # 试过鲁棒光度损失（RobustNeRF 式截尾）去除路面"白色鬼影"，两种阈值都没去掉鬼影、反而掉分：
        #   3x 中位数 + 3x3 膨胀：留出 PSNR 30.1 -> 22.6（仿真噪声极低，车道线/边缘也被截掉）
        #   绝对阈值 0.25：30.1 -> 27.8，鬼影仍在。所以保持普通 L1 + D-SSIM，鬼影作为已知局限记录。
        # 现在改成"按几何挖空"：过客物体（占据持续性低）的像素不进损失，它们没有几何支撑，
        # 是被优化器在半空补出来的浮块。
        mv = trans_mask(trans[i], sc.viewmats[i, k], K, W, H,
                        cell=4 if floater_fix else 8, dilate=5 if floater_fix else 3) if trans is not None else None
        if mv is None:
            l1 = (img - gt).abs().mean()
            ls = 1 - ssim(img.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None])
        else:
            wgt = (1.0 - mv).clamp(0, 1)
            sw = wgt.sum().clamp_min(1.0)
            l1 = ((img - gt).abs().mean(-1) * wgt).sum() / sw
            sm = ssim_map(img.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None])[0]
            ls = ((1.0 - sm) * wgt).sum() / sw
        if lidar_surface:
            reference = camera_lidar_depth(sc.lidar[i], view, K, W, H)
            ld = lidar_surface_loss(moments, alpha, reference)
        else:
            # gsplat RGB+ED 已用 alpha 归一化。保留旧损失作为 A/B 对照。
            lp = sc.lidar[i]
            V = sc.viewmats[i, k]
            pc = lp @ V[:3, :3].T + V[:3, 3]
            z = pc[:, 2]
            uv = pc[:, :2] / z.clamp_min(1e-3)[:, None] @ K[:2, :2].T + K[:2, 2]
            ok = (z > 0.5) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
            ld = torch.zeros((), device=gt.device)
            if ok.any():
                ui, vi = uv[ok, 0].long(), uv[ok, 1].long()
                ed = depth[vi, ui]
                if not expected_depth_loss:
                    ed = ed / alpha[vi, ui].clamp_min(1e-3)
                rel = (ed - z[ok]).abs() / z[ok]
                if floater_fix or mask_depth:
                    # 只在"渲染确实有实体覆盖"且"没被 transient mask 挖掉"的雷达点上算深度。
                    # alpha≈0 处 depth/alpha 会放大成假深度，梯度把高斯往半空推；挖空区同理不该有监督。
                    # 这条也是 densification 梯度泄漏的主通道：ld 通过 depth 反传到 info["means2d"]，
                    # state["grad2d"] 因此把过客像素当成「需要增密」的高梯度区域（P0 H1）。
                    good = alpha[vi, ui] > 0.5
                    if mv is not None:
                        good &= mv[vi, ui] < 0.5
                    ld = rel[good].mean() if bool(good.any()) else torch.zeros_like(rel.mean())
                elif mask_depth_mv or mask_depth_soft > 0:
                    # 第二轮解耦 arm：完全不动 alpha（与 base 一致），只调 transient 点的权重。
                    # 第一轮的 --mask-depth 同时改了 alpha>0.5 过滤，PSNR 损失无法归因，见 P0 §7。
                    w = torch.ones_like(rel)
                    if mv is not None:
                        hit = mv[vi, ui] > 0.5
                        val = 0.0 if mask_depth_mv else float(mask_depth_soft)
                        w = torch.where(hit, torch.full_like(w, val), w)
                    ld = (rel * w).sum() / w.sum().clamp_min(1.0)
                else:
                    ld = rel.mean()
        reg = torch.sigmoid(p["opacities"]).mean()
        # 各向异性约束：针状高斯从新视角看就是一道拖影
        sc_ = torch.exp(p["scales"][p["ground"] <= 0.5])      # 地面高斯本来就是扁片，不受这条约束
        aniso = F.relu(sc_.max(-1).values / sc_.min(-1).values.clamp_min(1e-6) - (4 if floater_fix else 10)).mean()
        loss = 0.8 * l1 + 0.2 * ls + 0.1 * ld + 0.01 * reg + (0.1 if floater_fix else 0.01) * aniso
        if pose_opt is not None:
            d = gs.pose_delta
            # 平滑先验（相邻帧位姿差分）+ 跟踪器先验（残差本身要小）。没有这两项，位姿会漂到
            # 谁也不认的位置：光度损失对单面物体是欠定的。
            loss = loss + 5.0 * ((d[:, 1:] - d[:, :-1]) ** 2).mean() + 0.5 * (d ** 2).mean()
        loss.backward()
        if mask_grad and mv is not None:
            # 把投影落在 transient 挖空区的可见高斯，从 densification 统计里剔除。
            # 只改 info["means2d"].grad（gsplat 用它累积 state["grad2d"] -> clone/split），
            # 参数更新照常走各自 optimizer 的 .grad，不受影响。
            # means2d 实测为像素坐标（可见高斯 x∈[-55,548]、y∈[-39,329]，W/H=480/288）。
            m2d = info["means2d"]
            g = m2d.grad
            if g is not None:
                u, v = m2d[0, :, 0].long(), m2d[0, :, 1].long()
                inside = (u >= 0) & (u < W) & (v >= 0) & (v < H)
                hit = torch.zeros(len(u), dtype=torch.bool, device=g.device)
                hit[inside] = mv[v[inside], u[inside]] > 0.5
                hit &= (info["radii"][0] > 0).all(-1)   # 与 step_post_backward 的可见判据一致
                g[0, hit] = 0.0
                n_grad_masked += int(hit.sum())
                n_grad_steps += 1
                if verbose and step % 500 == 0:
                    print(f"    mask_grad: 本步清零 {int(hit.sum())}/{len(hit)} 个高斯的 2D 梯度", flush=True)
        for o in opts.values():
            o.step(); o.zero_grad(set_to_none=True)
        if pose_opt is not None:
            pose_opt.step(); pose_opt.zero_grad(set_to_none=True)
        sky_opt.step(); sky_opt.zero_grad(set_to_none=True)
        mean_sched.step()
        strategy.step_post_backward(p, opts, state, step, info, packed=False)
        if floater_fix:
            reset_period = max(500, iters // 4)
            if 0 < step < int(iters * 0.7) and step % reset_period == 0:
                # 只对静态高斯压低不透明度（gsplat 自己的 opacity reset 因优先级 bug 从未执行）。
                # 不能全局 reset：动态刚体只在少数帧可见，恢复不过来就会被下一次 refine 剪掉，
                # 实测动态高斯 12.19% -> 3.38%，画面「变干净」其实是车/人被删掉了。
                with torch.no_grad():
                    st = p["owner"] < 0
                    v = prune_opa * 2.0
                    cap = math.log(v / (1.0 - v))
                    p["opacities"].data[st] = torch.minimum(
                        p["opacities"].data[st], torch.full_like(p["opacities"].data[st], cap))
            if step >= 500 and step < int(iters * 0.7) and step % 500 == 0:
                n_bad = prune_unsupported(gs, sc, p, opts, state)
                if verbose and n_bad and step % 1000 == 0:
                    print(f"    lidar 支撑清理：删 {n_bad} 个半空浮块（N={len(p['means'])}）", flush=True)
        if max_scale and step % 50 == 0:
            # 世界空间尺度硬上限。为什么需要：DefaultStrategy 会把"远处一整面墙"长成一个
            # 16 m×(5.8 m)×(1.7 m) 的扁片（实测本片段最大 16.5 m，旧 60 m 数据里甚至 52 m），
            # 也会把地面长成 13.9 m×2 m×0.07 m 的长条。从日志相机看是省钱，从轨道视角看
            # 就是"撕裂的地毯"和大白板 —— 因为新视角下它的形状暴露了。压住之后靠增密补洞。
            # 地面高斯允许 2 倍上限（它本来就是扁片，被地面高度图锁死，不会变形）。
            with torch.no_grad():
                cap = math.log(max_scale)
                lim = torch.where((p["ground"] > 0.5)[:, None],
                                  torch.full_like(p["scales"].data, cap + math.log(2.0)),
                                  torch.full_like(p["scales"].data, cap))
                p["scales"].data = torch.minimum(p["scales"].data, lim)
        if verbose and (step % 1000 == 0 or step == iters - 1):
            msg = f"  step {step}: l1 {l1.item():.4f} depth {ld.item():.3f} N={len(p['means'])} {time.time() - t0:.0f}s"
            print(msg)
            log.append(msg)
    # ---- 训练结束：渲染伪真值/评测用的配置 ----
    # 车辆镜像补全默认关闭：5 个开发片段上外推 19.63 -> 19.60 dB、已重建区 20.55 -> 20.49 dB，俯视图也看不出差别
    # （镜像只补左右两侧，补不了只被拍到车头/车尾的那几面）。按"只保留确有提升的改动"撤掉，代码留着可开。
    gs.mirror = False
    gs.lidar_pts = voxel_points(sc.support_static, 0.2).to(gs.dev)
    # ---- 教师自评：留出视角 ----
    with torch.no_grad():
        ps = []
        for i, k in sc.test_views:
            img, _, _, _ = gs.render(i, sc.viewmats[i, k], K, W, H, c2w=sc.c2w[i, k])
            ps.append(psnr(img.clamp(0, 1), sc.images[i, k].float() / 255.0))
        ps_tr = []
        for i, k in sc.train_views[::17]:
            img, _, _, _ = gs.render(i, sc.viewmats[i, k], K, W, H, c2w=sc.c2w[i, k])
            ps_tr.append(psnr(img.clamp(0, 1), sc.images[i, k].float() / 255.0))
    counts, obs_el = observation_counts(gs, sc)
    support = lidar_support(gs, sc)
    out_dir = os.path.join(clip_dir, out_name)
    os.makedirs(out_dir, exist_ok=True)
    # fp16 存盘：每个片段约 84 万个高斯，float32 约 60 MB，240 个片段就是 14 GB（E 盘只剩 28 GB）
    # 但中心坐标保持 float32：fp16 只有 11 位尾数，离原点 128-256 m 处步长 12.5 cm，几何会被量化坏
    torch.save({k: (v.detach().cpu().float() if k == "means" else v.detach().cpu().half()) for k, v in p.items()} | ({"pose_delta": gs.pose_delta.detach().cpu().float()} if gs.pose_delta is not None else {}) |
               {"obs_count": counts.cpu(), "support": support.cpu(), "obs_el": obs_el.cpu(),
                "ground_map": gs.gmap.cpu(), "ground_meta": torch.tensor([*gs.glo.tolist(), gs.gcell]),
                "lidar_pts": gs.lidar_pts.cpu()},
               os.path.join(out_dir, "gaussians.pt"))
    torch.save(gs.sky.state_dict(), os.path.join(out_dir, "sky.pt"))
    m = {"psnr_heldout": round(float(np.mean(ps)), 2), "psnr_train": round(float(np.mean(ps_tr)), 2),
         "transient_points_dropped": int(sc.transient_dropped),
         "support_mean": round(float(support.mean()), 3), "support_lt_0.1": round(float((support < 0.1).float().mean()), 3),
         "n_gaussians": len(p["means"]), "n_init": n0, "n_moving_tracks": len(sc.tracks),
         "class_aware": sc.class_aware, "track_ids": [t["id"] for t in sc.tracks],
         "ground_frac": round(float((p["ground"] > 0.5).float().mean()), 3),
         "path_m": round(path, 1), "capacity": round(cap, 2), "n_far_init": int(getattr(gs, "n_far", 0)),
         "seconds": round(time.time() - t0, 1), "iters": iters, "floater_fix": floater_fix,
         "mask_depth": mask_depth, "mask_grad": mask_grad,
         "mask_depth_mv": mask_depth_mv, "mask_depth_soft": mask_depth_soft,
         "expected_depth_loss": expected_depth_loss, "lidar_surface": lidar_surface,
         "strict_holdout": strict_holdout, "fused_static_rgb": fused_static_rgb,
         "n_grad_masked": n_grad_masked, "n_grad_steps": n_grad_steps,
         "max_scale": max_scale, "log": log}
    if fused_static_rgb:
        m["static_lidar_rgb_coverage"] = [sc.colored_static, sc.static_before_cap]
    if holdout_cam is not None:
        m["cam_holdout"] = cam_holdout_bench(gs, sc, counts, support, obs_el, out_dir)
        if verbose:
            b = m["cam_holdout"]
            print(f"  留出相机 c{holdout_cam}: PSNR {b['psnr']}  SSIM {b['ssim']}  置信度-误差 Spearman {b['spearman_conf_err']}  "
                  + "  ".join(f"conf{x['range']}: {x['frac']:.0%} 像素 {x['psnr']} dB" for x in b["bins"]))
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(m, f, indent=1)
    if verbose:
        print(f"{clip_dir}: heldout PSNR {m['psnr_heldout']}  train {m['psnr_train']}  N={m['n_gaussians']}  {m['seconds']} s")
    return gs, sc, m


def gaussian_confidence(gs, frame, cam_pos, counts, support, obs_el):
    """逐高斯置信度 [N,1] = 被训练视角实际看到 × 雷达佐证 × 视角覆盖（render.py 与外推基准共用这一个口径）。"""
    means_w = gs.world(frame)[0]
    src, mir = gs.last_src, gs.last_mirrored
    dv = cam_pos - means_w
    el_view = torch.asin((dv[:, 2] / dv.norm(dim=-1).clamp_min(1e-6)).clamp(-1, 1))
    ang = (1 - (el_view - obs_el[src] - math.radians(15)) / math.radians(30)).clamp(0.15, 1.0)
    c = (counts[src] / 6.0).clamp(max=1.0) * support[src] * ang
    return torch.where(mir, 0.5 * c, c)[:, None]          # 镜像出来的那一侧没被真正看到过


def box_template(t, step=0.15):
    """运动轨迹框的表面采样点（局部系：x 沿车头、y 横向、z 向上；不含底面）。框收缩 10%，
    避免自动标注框偏大时把框边缘外的真实路面误判成"漏画"。"""
    L, Wd, H = t["l"] * 0.9 / 2, t["w"] * 0.9 / 2, t["h"] * 0.95
    xs = np.arange(-L, L + 1e-6, step)
    ys = np.arange(-Wd, Wd + 1e-6, step)
    zs = np.arange(0.1, H + 1e-6, step)
    pts = [np.stack(np.meshgrid(xs, ys, [H], indexing="ij"), -1).reshape(-1, 3)]
    for x in (-L, L):
        pts.append(np.stack(np.meshgrid([x], ys, zs, indexing="ij"), -1).reshape(-1, 3))
    for y in (-Wd, Wd):
        pts.append(np.stack(np.meshgrid(xs, [y], zs, indexing="ij"), -1).reshape(-1, 3))
    return np.concatenate(pts).astype(np.float32)


@torch.no_grad()
def geometry_depth(gs, frame, V, K, W, H):
    """激光雷达能证实的几何在该视角下的深度：累计静态雷达点（去过客）+ 本帧运动轨迹框表面，
    都画成小的不透明球。返回 (深度, alpha)。"""
    parts = []
    if getattr(gs, "lidar_pts", None) is not None:
        parts.append(gs.lidar_pts)
    if not hasattr(gs, "_box_tpl"):
        gs._box_tpl = [torch.from_numpy(box_template(t)).to(gs.dev) for t in gs.scene.tracks]
    for k, tpl in enumerate(gs._box_tpl):
        tp = gs.scene.track_pose(k, frame)
        if tp is None:
            continue
        c, s = math.cos(tp[2]), math.sin(tp[2])
        parts.append(torch.stack([c * tpl[:, 0] - s * tpl[:, 1] + tp[0], s * tpl[:, 0] + c * tpl[:, 1] + tp[1], tpl[:, 2]], -1))
    if not parts:
        return None, None
    P = torch.cat(parts)
    n = len(P)
    q = torch.zeros(n, 4, device=gs.dev)
    q[:, 0] = 1
    out, alpha, _ = rasterization(P, q, torch.full((n, 3), 0.12, device=gs.dev), torch.full((n,), 0.95, device=gs.dev),
                                  torch.zeros(n, 1, device=gs.dev), V[None], K[None], W, H,
                                  render_mode="RGB+ED", packed=False, near_plane=0.2, far_plane=300.0)
    a = alpha[0, ..., 0]
    # RGB+ED returns the already-normalized expected camera depth.
    return out[0, ..., -1], a


@torch.no_grad()
def render_with_conf(gs, frame, c2w, K, W, H, counts, support, obs_el):
    """渲染 RGB + 逐像素置信度。没有高斯覆盖的像素（1 - alpha）：仰角 > 8° 是真天空，给 0.6；
    贴近地平线的是没重建出来的远景空洞（超出雷达量程），给 0.1。
    原规则"仰角 < 20° 给 0.6"把这类空洞当成可信区域，后视留出基准里它们是误差最大的一块。"""
    V = torch.linalg.inv(c2w)
    feat = gaussian_confidence(gs, frame, c2w[:3, 3], counts, support, obs_el)
    img, depth, a, _ = gs.render(frame, V, K, W, H, c2w=c2w, extra=feat)
    rgb, conf = img[..., :3].clamp(0, 1), img[..., 3]
    d = ray_dirs(c2w, K, W, H)
    elev = torch.asin(d[..., 2].clamp(-1, 1))
    sky = torch.where(elev > math.radians(8), torch.tensor(0.6, device=c2w.device), torch.tensor(0.1, device=c2w.device))
    conf = (conf / a.clamp_min(1e-3)).clamp(0, 1) * a + (1 - a) * sky
    if getattr(gs, "geo_check", True):
        # 激光雷达交叉检查：雷达证实这里有表面，教师却没画（透明）或画在它后面 —— 漏画（被剪掉的车、
        # 只拍到一面的车的另一面……）。教师自己的置信度对"漏画"天然无感，必须由独立的几何来源来判。
        Dl, al = geometry_depth(gs, frame, V, K, W, H)
        if Dl is not None:
            Dt = torch.where(a > 0.5, depth, torch.full_like(depth, 1e6))
            missing = (al > 0.5) & (Dt > Dl * 1.08 + 0.4)
            conf = torch.where(missing, conf.clamp(max=0.05), conf)
            gs.last_missing_frac = float(missing.float().mean())
            if getattr(gs, "conf_fix", False):
                # 反向：雷达证实的表面在教师画面之后 = 教师在它前面多画了一层（半空浮块）。
                # 旧的 geo_check 只查"漏画"，对"多画"完全无感，白斑因此拿满置信度进训练集。
                ahead = (al > 0.5) & (Dt < Dl * 0.9 - 0.4)
                conf = torch.where(ahead, conf.clamp(max=0.05), conf)
                gs.last_ahead_frac = float(ahead.float().mean())
    return rgb, conf, depth, a


@torch.no_grad()
def cam_holdout_bench(gs, sc, counts, support, obs_el, out_dir, bins=(0.0, 0.3, 0.6, 1.01)):
    """外推基准：整路留出的相机，每第 3 帧渲染，和真实日志图比。
    同时检验置信度：按置信度分段统计 PSNR，并算逐像素置信度与误差的 Spearman 相关（越负越好）。"""
    from scipy.stats import spearmanr
    from PIL import Image
    ps, ss, errs, confs = [], [], [], []
    rec_se, rec_n, tot_n = 0.0, 0, 0
    per_bin = [[0.0, 0] for _ in bins[:-1]]
    vis = []
    for n, (i, k) in enumerate(sc.cam_views):
        rgb, conf, _, a = render_with_conf(gs, i, sc.c2w[i, k], sc.K, sc.W, sc.H, counts, support, obs_el)
        gt = sc.images[i, k].float() / 255.0
        ps.append(psnr(rgb, gt))
        ss.append(float(ssim(rgb.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None])))
        se = ((rgb - gt) ** 2).mean(-1)
        rm = a > 0.5                                   # 已重建区域：画得准不准，和"有没有重建出来"分开看
        rec_se += float(se[rm].sum()); rec_n += int(rm.sum()); tot_n += rm.numel()
        for b in range(len(bins) - 1):
            m = (conf >= bins[b]) & (conf < bins[b + 1])
            per_bin[b][0] += float(se[m].sum()); per_bin[b][1] += int(m.sum())
        sel = torch.randint(0, se.numel(), (4000,), device=se.device)
        errs.append(se.flatten()[sel].cpu().numpy()); confs.append(conf.flatten()[sel].cpu().numpy())
        if n % 10 == 0 and len(vis) < 5:
            e = (se.sqrt() * 3).clamp(0, 1)[..., None].repeat(1, 1, 3)
            c = conf[..., None].repeat(1, 1, 3)
            vis.append(torch.cat([gt, rgb, e, c], 1))
    if vis:
        img = Image.fromarray((torch.cat(vis, 0).cpu().numpy() * 255).astype(np.uint8))
        label_columns(img, ["真实图像（留出的后视相机）", "教师渲染（同一位姿）", "误差（越亮越错）", "置信度（越白越可信）"]
                      ).save(os.path.join(out_dir, "cam_holdout.jpg"), quality=88)
    tot = sum(b[1] for b in per_bin)
    rho = spearmanr(np.concatenate(confs), np.concatenate(errs)).correlation
    return {"psnr": round(float(np.mean(ps)), 2), "ssim": round(float(np.mean(ss)), 3), "views": len(ps),
            "psnr_reconstructed": round(float(-10 * np.log10(max(rec_se / max(1, rec_n), 1e-10))), 2),
            "frac_reconstructed": round(rec_n / max(1, tot_n), 3),
            "spearman_conf_err": round(float(rho), 3),
            "bins": [{"range": f"[{bins[b]:.1f},{min(bins[b + 1], 1):.1f})", "frac": per_bin[b][1] / max(1, tot),
                      "psnr": round(float(-10 * np.log10(max(per_bin[b][0] / max(1, per_bin[b][1]), 1e-10))), 2) if per_bin[b][1] else None}
                     for b in range(len(bins) - 1)]}


def label_columns(img, titles, bar=36):
    """在图片顶部加一行列标题（等宽分列）。"""
    from PIL import Image, ImageDraw, ImageFont
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 22)
    except OSError:
        font = ImageFont.load_default()
    out = Image.new("RGB", (img.width, img.height + bar), (25, 25, 25))
    out.paste(img, (0, bar))
    dr = ImageDraw.Draw(out)
    w = img.width / len(titles)
    for k, t in enumerate(titles):
        dr.text((k * w + 10, 6), t, fill=(255, 255, 255), font=font)
    return out


def lidar_support(gs, sc, sigma=0.3):
    """每个高斯的几何是否有雷达佐证：到最近累计雷达点（静态去过客；运动物体用框坐标系里的点）的距离 d，
    support = exp(-(d/sigma)^2)。浮空的高斯、从没被扫到的屋顶上被拉长的高斯 -> 接近 0。"""
    from scipy.spatial import cKDTree
    p = gs.params
    owner = p["owner"].long().cpu().numpy()
    means = p["means"].detach().cpu().numpy()
    # 静态高斯用 world() 之后的位置：地面高斯的真实高度由地面先验覆盖，参数里的 z 不作数
    with torch.no_grad():
        means_w = gs.world(0, mirror=False)[0].detach().cpu().numpy()
    means[owner < 0] = means_w[owner < 0]
    d = np.full(len(means), 10.0, np.float32)
    st = owner < 0
    if st.any() and len(sc.support_static):
        d[st] = cKDTree(sc.support_static).query(means[st], workers=-1)[0]
    for k, pts in enumerate(sc.support_dyn):
        m = owner == k
        if m.any() and len(pts):
            d[m] = cKDTree(pts).query(means[m], workers=-1)[0]
    return torch.from_numpy(np.exp(-(d / sigma) ** 2)).float().to(gs.dev)


def observation_counts(gs, sc, thresh=0.5):
    """每个高斯被多少个训练视角"实际看见"：渲染一个可求导的逐高斯标量特征（全 0），
    对输出求和反传，梯度 = 该高斯在这一视角所有像素上的混合权重之和（遮挡已计入）。
    权重和 > thresh（约半个像素）算这个视角看见了它。"""
    n = len(gs.params["means"])
    counts = torch.zeros(n, device=gs.dev)
    # 同时记下每个高斯被看到时最陡的俯视角（弧度，向下为正）。日志相机装在 1.5 m 高处，
    # 路面只被以很平的角度看过；轨道视角从高处往下看时，这部分是外推，置信度要随角度差下降。
    obs_el = torch.full((n,), -1.0, device=gs.dev)
    for i, k in sc.train_views:
        x = torch.zeros(n, 1, device=gs.dev, requires_grad=True)
        with torch.no_grad():
            means, quats, scales, opac, _ = gs.world(i, mirror=False)
        out, _, _ = rasterization(means, quats, scales, opac, x, sc.viewmats[i, k][None], sc.K[None], sc.W, sc.H, packed=False)
        out.sum().backward()
        seen = x.grad[:, 0] > thresh
        counts += seen.float()
        with torch.no_grad():
            cam = sc.c2w[i, k][:3, 3]
            d = cam - means
            el = torch.asin((d[:, 2] / d.norm(dim=-1).clamp_min(1e-6)).clamp(-1, 1))
            obs_el = torch.where(seen, torch.maximum(obs_el, el), obs_el)
    return counts, obs_el


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("--iters", type=int, default=6000)
    ap.add_argument("--holdout-cam", type=int, default=None, help="外推基准：整路留出这个相机（3 = 后视）")
    ap.add_argument("--out-name", default="teacher")
    ap.add_argument("--no-ground", action="store_true", help="对照组：关闭地面先验")
    ap.add_argument("--no-far", action="store_true", help="对照组：关闭远景层")
    ap.add_argument("--no-scale", action="store_true", help="对照组：容量不随行驶距离缩放")
    ap.add_argument("--max-scale", type=float, default=None, help="世界空间高斯尺度上限（米），如 0.4")
    ap.add_argument("--no-transient-mask", action="store_true", help="对照组：不把过客物体从光度损失里挖掉")
    ap.add_argument("--no-pose-tuning", action="store_true", help="对照组：冻结运动物体的逐帧位姿")
    ap.add_argument("--floater-fix", action="store_true",
                     help="实验开关：opacity reset + lidar 支撑清理（A/B 实测未能消除白斑，默认关闭）")
    ap.add_argument("--mask-depth", action="store_true",
                     help="实验开关：transient mask 也作用于 lidar depth 损失（默认只作用于 l1/D-SSIM）")
    ap.add_argument("--mask-grad", action="store_true",
                     help="实验开关：把 transient 挖空区的可见高斯从 densification 2D 梯度统计里剔除")
    ap.add_argument("--mask-depth-mv", action="store_true",
                     help="第二轮解耦：ld 只剔除 transient 雷达点，不动 alpha 过滤")
    ap.add_argument("--mask-depth-soft", type=float, default=0.0,
                     help="第二轮解耦：ld 对 transient 雷达点降权（如 0.3），不动 alpha 过滤")
    depth_group = ap.add_mutually_exclusive_group()
    depth_group.add_argument("--expected-depth-loss", action="store_true",
                             help="雷达深度损失直接使用 gsplat 期望深度，跳过第二次 alpha 归一化")
    depth_group.add_argument("--lidar-surface", action="store_true",
                             help="用相机像素的最近雷达回波约束高斯深度分布")
    ap.add_argument("--strict-holdout", action="store_true", help="初始化取色也跳过留出图像")
    ap.add_argument("--legacy", action="store_true", help="兼容旧脚本：等同于不传 --floater-fix")
    ap.add_argument("--fused-static-rgb", action="store_true",
                    help="按距离融合静态 LiDAR 体素的多帧相机颜色，排除未观测颜色")
    ap.add_argument("--class-aware", action=argparse.BooleanOptionalAction, default=True,
                    help="按类别保留摩托车与行人短轨迹，并保存轨迹顺序")
    a = ap.parse_args()
    if a.lidar_surface and (a.mask_depth or a.mask_depth_mv or a.mask_depth_soft or a.floater_fix):
        ap.error("--lidar-surface cannot be combined with legacy depth masks or --floater-fix")
    fit(a.clip, a.iters, holdout_cam=a.holdout_cam, out_name=a.out_name, ground_prior=not a.no_ground,
        far=not a.no_far, scale_capacity=not a.no_scale, max_scale=a.max_scale,
        use_transient_mask=not a.no_transient_mask, tune_pose=not a.no_pose_tuning,
        floater_fix=a.floater_fix, mask_depth=a.mask_depth, mask_grad=a.mask_grad,
        mask_depth_mv=a.mask_depth_mv, mask_depth_soft=a.mask_depth_soft,
        expected_depth_loss=a.expected_depth_loss, lidar_surface=a.lidar_surface, strict_holdout=a.strict_holdout,
        fused_static_rgb=a.fused_static_rgb, class_aware=a.class_aware)


if __name__ == "__main__":
    main()
