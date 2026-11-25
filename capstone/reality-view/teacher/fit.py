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

from scene import ClipScene


# ---------------------------------------------------------------------- 小工具
def quat_mul(a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz,
                        aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx,
                        aw * bz + ax * by - ay * bx + az * bw], -1)


def ssim(x, y, win=11):
    """x, y: [B,3,H,W] in [0,1]。高斯窗 SSIM（标准 3DGS 写法）。"""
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
    return s.mean()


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


# ---------------------------------------------------------------------- 模型
class GaussianScene:
    def __init__(self, scene: ClipScene, device="cuda"):
        self.scene = scene
        (S, SC), dyn = scene.init_points()
        P = [S] + [d[0] for d in dyn]
        C = [SC] + [d[1] for d in dyn]
        owner = [np.full(len(S), -1.0)] + [np.full(len(d[0]), float(k)) for k, d in enumerate(dyn)]
        P, C, owner = np.concatenate(P), np.concatenate(C), np.concatenate(owner)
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
        })
        self.sky = Sky().to(device)
        self.dev = device

    def world(self, frame):
        """按帧把运动刚体变到 W0；不在该帧存活的轨迹不透明度置 0。"""
        p = self.params
        owner = p["owner"].long()
        means, quats = p["means"], F.normalize(p["quats"], dim=-1)
        opac = torch.sigmoid(p["opacities"])
        dyn = owner >= 0
        if dyn.any():
            nt = len(self.scene.tracks)
            T = torch.zeros(nt, 4, device=self.dev)     # x, y, yaw, alive
            for k in range(nt):
                tp = self.scene.track_pose(k, frame)
                if tp is not None:
                    T[k] = torch.tensor([tp[0], tp[1], tp[2], 1.0])
            o = owner.clamp_min(0)
            tx, ty, yaw, alive = T[o, 0], T[o, 1], T[o, 2], T[o, 3]
            c, s = torch.cos(yaw), torch.sin(yaw)
            x, y, z = means.unbind(-1)
            mw = torch.stack([c * x - s * y + tx, s * x + c * y + ty, z], -1)
            qz = torch.stack([torch.cos(yaw / 2), torch.zeros_like(yaw), torch.zeros_like(yaw), torch.sin(yaw / 2)], -1)
            qw = quat_mul(qz, quats)
            means = torch.where(dyn[:, None], mw, means)
            quats = torch.where(dyn[:, None], qw, quats)
            opac = torch.where(dyn, opac * alive, opac)
        return means, quats, torch.exp(p["scales"]), opac, torch.sigmoid(p["colors"])

    def render(self, frame, viewmat, K, W, H, c2w=None, extra=None):
        means, quats, scales, opac, cols = self.world(frame)
        feats = cols if extra is None else torch.cat([cols, extra], -1)
        out, alpha, info = rasterization(means, quats, scales, opac, feats, viewmat[None], K[None], W, H,
                                         render_mode="RGB+ED", packed=False, near_plane=0.2, far_plane=300.0)
        img = out[0, ..., :feats.shape[-1]]
        depth = out[0, ..., -1]
        a = alpha[0, ..., 0]
        if c2w is not None:
            sky = self.sky(ray_dirs(c2w, K, W, H))
            rgb = img[..., :3] + (1 - a[..., None]) * sky
            img = torch.cat([rgb, img[..., 3:]], -1)
        return img, depth, a, info


def knn_mean_dist(x, k=3):
    """精确 k 近邻平均距离（CPU KD 树，百万点约几秒）。
    原来用 GPU cdist 分块对 20 万点子集：每块 8192x200000 = 6.5 GB，既慢又可能爆显存，子集还让尺度偏大。"""
    from scipy.spatial import cKDTree
    p = x.detach().cpu().numpy()
    d, _ = cKDTree(p).query(p, k=k + 1, workers=-1)
    return torch.from_numpy(d[:, 1:].mean(1)).float().to(x.device)


# ---------------------------------------------------------------------- 训练
def fit(clip_dir, iters=6000, seed=0, verbose=True):
    torch.manual_seed(seed)
    t0 = time.time()
    sc = ClipScene(clip_dir)
    if verbose:
        print(f"  载入片段 {time.time() - t0:.1f}s（训练视角 {len(sc.train_views)}，留出 {len(sc.test_views)}，运动轨迹 {len(sc.tracks)}）", flush=True)
    gs = GaussianScene(sc)
    if verbose:
        print(f"  初始化 {len(gs.params['means'])} 个高斯 {time.time() - t0:.1f}s", flush=True)
    p = gs.params
    lrs = {"means": 1.6e-4 * 30, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2, "colors": 2.5e-3 * 4}
    # owner 不训练、不配优化器：gsplat 的增密/剪枝对"无优化器且 requires_grad=False"的条目照样复制删除
    opts = {k: torch.optim.Adam([{"params": p[k], "lr": lrs[k], "name": k}], eps=1e-15) for k in lrs}
    sky_opt = torch.optim.Adam(gs.sky.parameters(), lr=2e-3)
    mean_sched = torch.optim.lr_scheduler.ExponentialLR(opts["means"], gamma=0.01 ** (1 / iters))
    strategy = DefaultStrategy(refine_start_iter=500, refine_stop_iter=int(iters * 0.7), refine_every=100,
                               reset_every=100_000, grow_grad2d=2e-4, prune_opa=0.01, verbose=False)
    strategy.check_sanity(p, opts)
    state = strategy.initialize_state(scene_scale=30.0)
    W, H, K = sc.W, sc.H, sc.K
    rng = np.random.default_rng(seed)
    log = []
    n0 = len(p["means"])
    for step in range(iters):
        i, k = sc.train_views[rng.integers(len(sc.train_views))]
        img, depth, alpha, info = gs.render(i, sc.viewmats[i, k], K, W, H, c2w=sc.c2w[i, k])
        gt = sc.images[i, k].float() / 255.0
        strategy.step_pre_backward(p, opts, state, step, info)
        # 试过鲁棒光度损失（RobustNeRF 式截尾）去除路面"白色鬼影"，两种阈值都没去掉鬼影、反而掉分：
        #   3x 中位数 + 3x3 膨胀：留出 PSNR 30.1 -> 22.6（仿真噪声极低，车道线/边缘也被截掉）
        #   绝对阈值 0.25：30.1 -> 27.8，鬼影仍在。所以保持普通 L1 + D-SSIM，鬼影作为已知局限记录。
        l1 = (img - gt).abs().mean()
        ls = 1 - ssim(img.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None])
        # 雷达深度：本帧点投到本相机，与期望深度（除以 alpha）比
        lp = sc.lidar[i]
        V = sc.viewmats[i, k]
        pc = lp @ V[:3, :3].T + V[:3, 3]
        z = pc[:, 2]
        uv = pc[:, :2] / z.clamp_min(1e-3)[:, None] @ K[:2, :2].T + K[:2, 2]
        ok = (z > 0.5) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
        ld = torch.zeros((), device=gt.device)
        if ok.any():
            ui, vi = uv[ok, 0].long(), uv[ok, 1].long()
            ed = depth[vi, ui] / alpha[vi, ui].clamp_min(1e-3)
            ld = ((ed - z[ok]).abs() / z[ok]).mean()
        reg = torch.sigmoid(p["opacities"]).mean()
        # 各向异性约束：最长轴超过最短轴 10 倍的"针状"高斯从新视角看就是一道拖影
        sc_ = torch.exp(p["scales"])
        aniso = F.relu(sc_.max(-1).values / sc_.min(-1).values.clamp_min(1e-6) - 10).mean()
        loss = 0.8 * l1 + 0.2 * ls + 0.1 * ld + 0.01 * reg + 0.01 * aniso
        loss.backward()
        for o in opts.values():
            o.step(); o.zero_grad(set_to_none=True)
        sky_opt.step(); sky_opt.zero_grad(set_to_none=True)
        mean_sched.step()
        strategy.step_post_backward(p, opts, state, step, info, packed=False)
        if verbose and (step % 1000 == 0 or step == iters - 1):
            msg = f"  step {step}: l1 {l1.item():.4f} depth {ld.item():.3f} N={len(p['means'])} {time.time() - t0:.0f}s"
            print(msg)
            log.append(msg)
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
    out_dir = os.path.join(clip_dir, "teacher")
    os.makedirs(out_dir, exist_ok=True)
    # fp16 存盘：每个片段约 84 万个高斯，float32 约 60 MB，240 个片段就是 14 GB（E 盘只剩 28 GB）
    # 但中心坐标保持 float32：fp16 只有 11 位尾数，离原点 128-256 m 处步长 12.5 cm，几何会被量化坏
    torch.save({k: (v.detach().cpu().float() if k == "means" else v.detach().cpu().half()) for k, v in p.items()} |
               {"obs_count": counts.cpu(), "support": support.cpu(), "obs_el": obs_el.cpu()},
               os.path.join(out_dir, "gaussians.pt"))
    torch.save(gs.sky.state_dict(), os.path.join(out_dir, "sky.pt"))
    m = {"psnr_heldout": round(float(np.mean(ps)), 2), "psnr_train": round(float(np.mean(ps_tr)), 2),
         "transient_points_dropped": int(sc.transient_dropped),
         "support_mean": round(float(support.mean()), 3), "support_lt_0.1": round(float((support < 0.1).float().mean()), 3),
         "n_gaussians": len(p["means"]), "n_init": n0, "n_moving_tracks": len(sc.tracks),
         "seconds": round(time.time() - t0, 1), "iters": iters, "log": log}
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(m, f, indent=1)
    if verbose:
        print(f"{clip_dir}: heldout PSNR {m['psnr_heldout']}  train {m['psnr_train']}  N={m['n_gaussians']}  {m['seconds']} s")
    return gs, sc, m


def lidar_support(gs, sc, sigma=0.3):
    """每个高斯的几何是否有雷达佐证：到最近累计雷达点（静态去过客；运动物体用框坐标系里的点）的距离 d，
    support = exp(-(d/sigma)^2)。浮空的高斯、从没被扫到的屋顶上被拉长的高斯 -> 接近 0。"""
    from scipy.spatial import cKDTree
    p = gs.params
    owner = p["owner"].long().cpu().numpy()
    means = p["means"].detach().cpu().numpy()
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
            means, quats, scales, opac, _ = gs.world(i)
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
    a = ap.parse_args()
    fit(a.clip, a.iters)


if __name__ == "__main__":
    main()
