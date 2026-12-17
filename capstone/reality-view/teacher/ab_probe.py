"""白斑贡献高斯反查 + 只依赖相机/lidar 派生量的后处理清理 A/B。

诊断：在固定轨道视角圈出高亮低饱和鬼影像素，用可求导的逐高斯标量特征反传，
      梯度 = 每个高斯在这些像素上的混合权重，取累计贡献 80% 的贡献者报告属性。
清理：判据只用「被训练相机观测次数 / 累计静态激光雷达支撑 / 高斯尺度 / 颜色」，
      不读任何仿真任意视角 GT，也不引外部模型。轨道视角只用于诊断与出图。

用法: python ab_probe.py <片段> --name _smoke_legacy --frame 44
"""
import argparse
import json
import math
import os

import numpy as np
import torch
from PIL import Image, ImageDraw
from gsplat import rasterization

from fit import render_with_conf
from render import load_teacher
from scene import ego_to_w0, intrinsics
from ab_render import W, H, VIEWS, fixed_c2e, ghost_score, conf_vis, LABEL_H, HEAD_H

DEV = "cuda"


def view_mats(sc, frame, az, el):
    c2e, fov = fixed_c2e(az, el)
    c2w = torch.from_numpy(ego_to_w0(sc.poses[frame]) @ c2e).float().to(DEV)
    K = torch.from_numpy(intrinsics(W, H, fov)).to(DEV)
    return c2w, K, torch.linalg.inv(c2w)


def ghost_mask(rgb):
    a = np.asarray(rgb, np.float32)
    lum, sat = a.mean(-1), a.max(-1) - a.min(-1)
    m = (lum > 0.6) & (sat < 0.16)
    m[: a.shape[0] // 3] = False
    return torch.from_numpy(m.astype(np.float32)).to(DEV)


def contributions(gs, frame, V, K, mask):
    """逐高斯对鬼影像素的混合权重之和（与 diag_ghost.py 同一梯度技巧）。"""
    means, quats, scales, opac, _ = gs.world(frame)
    x = torch.zeros(len(means), 1, device=DEV, requires_grad=True)
    out, _, _ = rasterization(means, quats, scales, opac, x, V[None], K[None], W, H,
                              packed=False, near_plane=0.2, far_plane=300.0)
    (out[0, ..., 0] * mask).sum().backward()
    w = x.grad[:, 0].detach()
    return w, means.detach()


def describe(gs, sc, w, tag):
    top = torch.argsort(w, descending=True)
    cum = torch.cumsum(w[top], 0) / w.sum().clamp_min(1e-9)
    sel = top[: int((cum < 0.8).sum()) + 1].detach().cpu().numpy()
    p = gs.params
    owner = p["owner"].long().detach().cpu().numpy()[sel]
    ground = (p["ground"].detach().cpu().numpy() > 0.5)[sel]
    means_w = gs.world(0, mirror=False)[0].detach().cpu().numpy()[sel]
    s3 = torch.exp(p["scales"]).detach().cpu().numpy()[sel]
    opa = torch.sigmoid(p["opacities"]).detach().cpu().numpy()[sel]
    col = torch.sigmoid(p["colors"]).detach().cpu().numpy()[sel]
    sup = gs.support.detach().cpu().numpy()[sel]
    cnt = gs.obs_count.detach().cpu().numpy()[sel]
    # load_teacher 不走 init_points，地面高度图在 gs 上（从 ckpt 恢复），不在 sc 上
    lo = gs.glo.detach().cpu().numpy()
    cell = float(gs.gcell)
    gmap = gs.gmap.detach().cpu().numpy()
    ij = np.clip(np.floor((means_w[:, :2] - lo) / cell).astype(int), 0, np.array(gmap.shape) - 1)
    z = means_w[:, 2] - gmap[ij[:, 0], ij[:, 1]]
    q = lambda a: np.percentile(a, [10, 50, 90]).round(3).tolist()
    rep = {"tag": tag, "n_top": len(sel), "static_frac": round(float((owner < 0).mean()), 3),
           "ground_frac": round(float(ground.mean()), 3),
           "z_above_ground": q(z), "scale_max": q(s3.max(1)), "scale_min": q(s3.min(1)),
           "opacity": q(opa), "color_mean": col.mean(0).round(3).tolist(),
           "lidar_support": q(sup), "obs_count": q(cnt),
           "no_support_frac": round(float((sup < 0.1).mean()), 3),
           "low_obs_frac": round(float((cnt < 2).mean()), 3)}
    print(json.dumps(rep, ensure_ascii=False), flush=True)
    return rep, sel


def render_all(gs, sc, frame, conf_fix=False):
    gs.geo_check = True
    gs.conf_fix = conf_fix
    outs = []
    with torch.no_grad():
        for az, el in VIEWS:
            c2w, K, _ = view_mats(sc, frame, az, el)
            rgb, conf, _, _ = render_with_conf(gs, frame, c2w, K, W, H,
                                              gs.obs_count, gs.support, gs.obs_el)
            outs.append((rgb.clamp(0, 1).cpu().numpy(), conf.cpu().numpy()))
    return outs


def prune(gs, bad):
    sel = torch.where(~bad)[0].to(DEV)
    import torch.nn as nn
    for k, v in list(gs.params.items()):
        gs.params[k] = nn.Parameter(v.detach()[sel].clone(), requires_grad=v.requires_grad)
    for k in ("obs_count", "support", "obs_el"):
        setattr(gs, k, getattr(gs, k)[sel])
    return len(sel)


def save_grid(A, B, labels, head_a, head_b, path):
    n = len(A)
    cv = Image.new("RGB", (W * 2, HEAD_H + n * (H + LABEL_H)), (18, 18, 18))
    d = ImageDraw.Draw(cv)
    d.text((10, 10), head_a, fill=(255, 255, 255))
    d.text((W + 10, 10), head_b, fill=(255, 255, 255))
    for r in range(n):
        y = HEAD_H + r * (H + LABEL_H)
        d.text((10, y + 5), labels[r], fill=(210, 210, 210))
        for c, arr in enumerate((A[r][0], B[r][0])):
            cv.paste(Image.fromarray(np.uint8(arr.clip(0, 1) * 255)), (c * W, y + LABEL_H))
    cv.save(path, quality=92)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("--name", default="_smoke_legacy")
    ap.add_argument("--frame", type=int, default=44)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "out", "check", "floater_probe_ab.jpg")
    gs, sc = load_teacher(a.clip, name=a.name)
    A = render_all(gs, sc, a.frame)

    # 在 4 个视角上累计每个高斯对鬼影像素的贡献（诊断）
    w = torch.zeros(len(gs.params["means"]), device=DEV)
    for az, el in VIEWS:
        c2w, K, V = view_mats(sc, a.frame, az, el)
        wi, _ = contributions(gs, a.frame, V, K, ghost_mask(A[VIEWS.index((az, el))][0]))
        w += wi
    rep, sel = describe(gs, sc, w, "ghost_contributors")

    # 清理判据：只来自「训练相机观测次数 + lidar 支撑 + 尺度」这些传感器派生量
    p = gs.params
    sup = gs.support
    cnt = gs.obs_count
    s3 = torch.exp(p["scales"]).max(-1).values
    bad = (w > float(w[w > 0].quantile(0.98)) if bool((w > 0).any()) else torch.zeros_like(w, dtype=torch.bool))
    bad &= (sup < 0.15) & (cnt < 2) & (s3 > 0.4)
    n_bad = int(bad.sum())
    print(f"待清理 {n_bad} / {len(bad)} 高斯", flush=True)
    if n_bad:
        prune(gs, bad)
    B = render_all(gs, sc, a.frame, conf_fix=False)

    sa = [ghost_score(x[0])[0] for x in A]
    sb = [ghost_score(x[0])[0] for x in B]
    labels = [f"az={v[0]} el={v[1]}  before {sa[i]*100:.2f}%  after {sb[i]*100:.2f}%"
              for i, v in enumerate(VIEWS)]
    save_grid(A, B, labels, f"BEFORE ({a.name})", "AFTER (camera+lidar derived prune)", out)
    result = {"clip": os.path.basename(a.clip), "frame": a.frame, "contributors": rep,
              "n_pruned": n_bad, "ghost_before": [round(x, 5) for x in sa],
              "ghost_after": [round(x, 5) for x in sb],
              "mean_before": round(float(np.mean(sa)), 5), "mean_after": round(float(np.mean(sb)), 5),
              "image": out}
    with open(out.replace(".jpg", ".json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    print(json.dumps(result, ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    main()
