"""墙面彩斑诊断：区分「相机贴脸/穿墙」与「重建缺陷」。

三件事：
 1. 对每个视角算中心深度 / 相机到注视点距离；< 0.8 说明相机钻进了几何（render.py 的抽视角规则）。
 2. 圈高饱和彩斑像素，梯度反传找贡献高斯，报告 owner / support / 高度 / 尺度 / 观测次数。
 3. 重抽一组「合法」视角（中心深度 > 0.8*dist）渲染，看彩斑是否随之消失。

只读日志相机 + lidar 派生数据，不用仿真任意视角 GT。
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import torch
from PIL import Image, ImageDraw
from gsplat import rasterization

from fit import render_with_conf
from render import load_teacher
from scene import ego_to_w0, intrinsics
from ab_cars import W, H, c2e_of

DEV = "cuda"


def render_view(gs, frame, c2w, K):
    with torch.no_grad():
        rgb, _, depth, _ = render_with_conf(gs, frame, c2w, K, W, H,
                                            gs.obs_count, gs.support, gs.obs_el)
    d = depth[H // 2 - 4:H // 2 + 4, W // 2 - 4:W // 2 + 4]
    return rgb.clamp(0, 1).cpu(), float(d.median())


def speckle_mask(rgb):
    """高饱和彩色斑：色相分散、亮度中等，排除天空（画面上 1/4）。"""
    x = np.asarray(rgb, np.float32)
    sat = x.max(-1) - x.min(-1)
    lum = x.mean(-1)
    m = (sat > 0.20) & (lum > 0.18) & (lum < 0.90)
    m[: H // 4] = False
    return m, torch.from_numpy(m.astype(np.float32)).to(DEV)


def contributors(gs, frame, V, K, mask):
    means, quats, scales, opac, _ = gs.world(frame)
    x = torch.zeros(len(means), 1, device=DEV, requires_grad=True)
    out, _, _ = rasterization(means, quats, scales, opac, x, V[None], K[None], W, H,
                              packed=False, near_plane=0.2, far_plane=300.0)
    (out[0, ..., 0] * mask).sum().backward()
    return x.grad[:, 0].detach()


def describe(gs, w, n_top=0.8):
    order = torch.argsort(w, descending=True)
    cum = torch.cumsum(w[order], 0) / w.sum().clamp_min(1e-9)
    sel = order[: int((cum < n_top).sum()) + 1].detach().cpu().numpy()
    p = gs.params
    owner = p["owner"].long().detach().cpu().numpy()[sel]
    ground = (p["ground"].detach().cpu().numpy() > 0.5)[sel]
    mw = gs.world(0, mirror=False)[0].detach().cpu().numpy()[sel]
    s3 = torch.exp(p["scales"]).detach().cpu().numpy()[sel]
    opa = torch.sigmoid(p["opacities"]).detach().cpu().numpy()[sel]
    col = torch.sigmoid(p["colors"]).detach().cpu().numpy()[sel]
    sup = gs.support.detach().cpu().numpy()[sel]
    cnt = gs.obs_count.detach().cpu().numpy()[sel]
    lo = gs.glo.detach().cpu().numpy(); cell = float(gs.gcell)
    gmap = gs.gmap.detach().cpu().numpy()
    ij = np.clip(np.floor((mw[:, :2] - lo) / cell).astype(int), 0, np.array(gmap.shape) - 1)
    z = mw[:, 2] - gmap[ij[:, 0], ij[:, 1]]
    q = lambda a: np.percentile(a, [10, 50, 90]).round(3).tolist()
    return {"n_top": len(sel), "dynamic_frac": round(float((owner >= 0).mean()), 3),
            "ground_frac": round(float(ground.mean()), 3),
            "z_above_ground": q(z), "scale_max": q(s3.max(1)), "opacity": q(opa),
            "color_spread": q(col.max(1) - col.min(1)), "color_mean": col.mean(0).round(3).tolist(),
            "lidar_support": q(sup), "obs_count": q(cnt),
            "no_support_frac": round(float((sup < 0.1).mean()), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("--name", default="_smoke_legacy")
    ap.add_argument("--aware", type=int, default=0)
    ap.add_argument("--frame", type=int, default=104)
    ap.add_argument("--views", default="0,10,10,0,18,60;0,12,14,6.6,25,55;0,17,16,6.6,25,55;25,12,14,6,22,55")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "out", "check", "speckle_diag.jpg")
    gs, sc = load_teacher(a.clip, name=a.name, class_aware=bool(a.aware))
    gs.geo_check, gs.conf_fix = True, False
    views = [tuple(float(x) for x in s.split(",")) for s in a.views.split(";")]
    rows = []
    for v in views:
        az, el, dist, lx, ly, fov = v
        c2e, _ = c2e_of(az, el, dist, lx, ly, fov)
        c2w = torch.from_numpy(ego_to_w0(sc.poses[a.frame]) @ c2e).float().to(DEV)
        K = torch.from_numpy(intrinsics(W, H, fov)).to(DEV)
        rgb, cd = render_view(gs, a.frame, c2w, K)
        m, mt = speckle_mask(rgb)
        rows.append({"view": v, "center_depth": round(cd, 2), "dist": dist,
                     "ratio": round(cd / dist, 3), "speckle_frac": round(float(m.mean()), 4)})
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    # 对彩斑最多的视角反查贡献高斯
    wi = int(np.argmax([r["speckle_frac"] for r in rows]))
    az, el, dist, lx, ly, fov = views[wi]
    c2e, _ = c2e_of(az, el, dist, lx, ly, fov)
    c2w = torch.from_numpy(ego_to_w0(sc.poses[a.frame]) @ c2e).float().to(DEV)
    K = torch.from_numpy(intrinsics(W, H, fov)).to(DEV)
    V = torch.linalg.inv(c2w)
    rgb, _ = render_view(gs, a.frame, c2w, K)
    _, mt = speckle_mask(rgb)
    w = contributors(gs, a.frame, V, K, mt)
    rep = describe(gs, w)
    print("CONTRIBUTORS " + json.dumps(rep, ensure_ascii=False), flush=True)
    # 出一张图：上排原始视角，下排同样视角叠彩斑 mask
    cv = Image.new("RGB", (W * len(views), H * 2), (18, 18, 18))
    for i, v in enumerate(views):
        az, el, dist, lx, ly, fov = v
        c2e, _ = c2e_of(az, el, dist, lx, ly, fov)
        c2w = torch.from_numpy(ego_to_w0(sc.poses[a.frame]) @ c2e).float().to(DEV)
        K = torch.from_numpy(intrinsics(W, H, fov)).to(DEV)
        r, _ = render_view(gs, a.frame, c2w, K)
        m, _ = speckle_mask(r)
        cv.paste(Image.fromarray(np.uint8(np.asarray(r, np.float32).clip(0, 1) * 255)), (i * W, 0))
        cv.paste(Image.fromarray(np.uint8(m * 255)).convert("RGB"), (i * W, H))
    d = ImageDraw.Draw(cv)
    for i, r in enumerate(rows):
        d.text((i * W + 6, 6), f"ratio {r['ratio']} speckle {r['speckle_frac']*100:.1f}%", fill=(255, 255, 0))
    cv.save(out, quality=92)
    with open(out.replace(".jpg", ".json"), "w", encoding="utf-8") as f:
        json.dump({"views": rows, "contributors": rep, "image": out}, f, ensure_ascii=False, indent=1)
    print("saved", out, flush=True)


if __name__ == "__main__":
    main()
