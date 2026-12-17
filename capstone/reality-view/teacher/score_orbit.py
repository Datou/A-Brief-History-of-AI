"""给正式扩散训练集（teacher/orbit.json）的每个视角打「屏幕空间放大率」质检分。

只在 diag_criteria.py 的预注册验证里通过方向性检验的 M 被接进来；N_eff / dtheta 未通过，
不进筛选。A_train_max 是片段级常量（静态高斯帧无关），算一次即可；每个 orbit 视角只做一次
96x56 的单通道渲染，把逐高斯 log10(M) 按 alpha 混合权重投到像素，得到：
  mean_logM     画面平均放大倍数（log10）
  frac_M_gt_3   放大 >3x 的已覆盖像素占比  <- 主质检量
  frac_cov      alpha>0.5 的像素占比

产出 out/check/orbit_scored.json + 对照预览图（默认不改原 orbit.json）。
用法: python score_orbit.py <片段> --name _mg_base
"""
import argparse
import json
import math
import os
import random

import numpy as np
import torch
from PIL import Image, ImageDraw
from gsplat import rasterization

from render import load_teacher
from scene import ego_to_w0, intrinsics
from diag_criteria import DEV, NEAR, FAR, quat_to_R, projected_area, train_footprint

SW, SH = 96, 56
PW, PH = 320, 187


def c2e_full(m):
    M = np.eye(4)
    M[:3] = np.asarray(m, np.float64).reshape(3, 4)
    return M


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("--name", default="_mg_base")
    ap.add_argument("--aware", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = a.out or os.path.join(base, "out", "check", "orbit_m_scored.jpg")
    os.makedirs(os.path.dirname(out), exist_ok=True)

    gs, sc = load_teacher(a.clip, name=a.name, class_aware=bool(a.aware))
    means0, quats0, scales0, _, _ = gs.world(0)
    R0 = quat_to_R(quats0)
    static = gs.params["owner"] < 0
    print("computing A_train_max ...", flush=True)
    A_max, _, n_train = train_footprint(gs, sc, means0, R0, scales0)
    print(f"  {n_train} 训练相机，{int(static.sum())} 颗静态高斯", flush=True)

    with open(os.path.join(a.clip, "teacher", "orbit.json"), encoding="utf-8") as f:
        views = json.load(f)["views"]
    if a.limit:
        views = random.Random(a.seed).sample(views, min(a.limit, len(views)))
    scores = []
    for vi, v in enumerate(views):
        fr = int(v["frame"])
        c2w = torch.from_numpy(ego_to_w0(sc.poses[fr]) @ c2e_full(v["c2e"])).float().to(DEV)
        K = torch.from_numpy(intrinsics(SW, SH, v["fovY"])).to(DEV)
        V = torch.linalg.inv(c2w)
        cam_n = c2w[:3, 3][None]
        A_n = projected_area(means0, R0, scales0, cam_n)[0][:, 0]
        A_ok = torch.where(static, A_max, A_n)
        logM = (A_n / A_ok.clamp_min(1e-12)).clamp(1e-3, 1e4).log10().clamp(-1, 3)
        with torch.no_grad():
            mf, qf, sf, of, _ = gs.world(fr)
        o, al, _ = rasterization(mf, qf, sf, of, logM[:, None], V[None], K[None], SW, SH,
                                 render_mode="RGB", packed=False, near_plane=NEAR, far_plane=FAR)
        alpha = al[0, ..., 0]
        cov = alpha > 0.5
        m_px = torch.where(cov, o[0, ..., 0] / alpha.clamp_min(1e-3), torch.zeros_like(alpha))
        f3 = float((m_px[cov] > math.log10(3)).float().mean()) if cov.any() else 0.0
        scores.append({"img": v["img"], "frame": fr, "el": v["el"], "dist": v["dist"],
                       "mean_conf": v["mean_conf"],
                       "mean_logM": round(float(m_px[cov].mean()) if cov.any() else 0.0, 4),
                       "frac_M_gt_3": round(f3, 4),
                       "frac_cov": round(float(cov.float().mean()), 4)})
        if vi % 50 == 0:
            print(f"  {vi}/{len(views)}", flush=True)

    rep = {"clip": os.path.basename(a.clip), "name": a.name, "n_views": len(scores),
           "n_train_cameras": n_train, "scores": scores}
    with open(os.path.join(os.path.dirname(out), "orbit_m_scored.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)

    # 视觉盲评：在「旧门 el<=35 && conf>=0.5 已保留」的样本内部，按 frac_M_gt_3 取两端。
    # 若上/下两排画质无差别，说明 M 没有提供 el+conf 之外的信息 -> 判据落地判负。
    keep = [s for s in scores if s["el"] <= 35 and s["mean_conf"] >= 0.5]
    keep.sort(key=lambda s: s["frac_M_gt_3"])
    n = 6
    lo = keep[:n]
    hi = keep[-n:] if len(keep) > n else keep
    order = [0, 1] if random.Random(a.seed).random() < 0.5 else [1, 0]
    rep["blind_groups"] = {"GROUP A": "low_M" if order[0] == 0 else "high_M",
                           "GROUP B": "high_M" if order[0] == 0 else "low_M"}
    rep["n_old_gate_keep"] = len(keep)
    rep["frac_M_gt_3_in_old_keep"] = {
        "min": round(min((s["frac_M_gt_3"] for s in keep), default=0), 4),
        "median": round(float(np.median([s["frac_M_gt_3"] for s in keep])) if keep else 0, 4),
        "max": round(max((s["frac_M_gt_3"] for s in keep), default=0), 4)}
    with open(os.path.join(os.path.dirname(out), "orbit_m_scored.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)

    cv = Image.new("RGB", (PW * n, (PH + 24) * 2), (18, 18, 18))
    dr = ImageDraw.Draw(cv)
    for row, g in enumerate(order):
        pool = lo if g == 0 else hi
        for c, s in enumerate(pool):
            im = Image.open(os.path.join(a.clip, s["img"])).convert("RGB").resize((PW, PH))
            x, y = c * PW, row * (PH + 24)
            dr.text((x + 5, y + 4), f"GROUP {'A' if row == 0 else 'B'}  {c+1}", fill=(220, 220, 220))
            cv.paste(im, (x, y + 24))
    cv.save(out, quality=92)
    print(f"old-gate keep {len(keep)}/{len(scores)}; saved {out}", flush=True)


if __name__ == "__main__":
    main()
