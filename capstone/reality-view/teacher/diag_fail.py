"""不合格教师诊断：把训练视角与留出视角上的误差按画面区域拆开，看是哪部分拖低了 PSNR。

区域：sky（教师 alpha < 0.5）、moving（运动轨迹框投影内）、near / mid / far（教师期望深度 <15 / 15-40 / >40 m）。
对每个区域报：像素占比、误差占比（占总平方误差的比例）、区域 PSNR。
另存一张带列标题的误差图：真实 | 教师 | 误差 | 区域着色。

用法: python diag_fail.py <片段> [<片段> ...]
"""
import os
import sys

import numpy as np
import torch
from PIL import Image

from fit import label_columns, psnr
from render import load_teacher
from track import boxes_at

CATS = ["sky", "moving", "near", "mid", "far"]
COLORS = torch.tensor([[0.5, 0.7, 1.0], [1.0, 0.2, 0.2], [0.2, 0.9, 0.2], [1.0, 0.9, 0.2], [0.7, 0.3, 1.0]])


def moving_mask(sc, frame, V, K, W, H):
    m = torch.zeros(H, W, dtype=torch.bool, device=V.device)
    for t, x, y, yaw in boxes_at(sc.tracks, frame):
        c, s = np.cos(yaw), np.sin(yaw)
        L, Wd, Hh = t["l"] / 2 + 0.2, t["w"] / 2 + 0.2, t["h"] + 0.2
        P = torch.tensor([[x + a * L * c - b * Wd * s, y + a * L * s + b * Wd * c, z]
                          for a in (-1, 1) for b in (-1, 1) for z in (0.0, Hh)], dtype=torch.float32, device=V.device)
        pc = P @ V[:3, :3].T + V[:3, 3]
        pc = pc[pc[:, 2] > 0.3]
        if len(pc) == 0:
            continue
        uv = pc[:, :2] / pc[:, 2:3] @ K[:2, :2].T + K[:2, 2]
        x0, y0 = uv.min(0).values.clamp(min=0).long().tolist()
        x1, y1 = uv.max(0).values.long().tolist()
        if x1 < 0 or y1 < 0 or x0 >= W or y0 >= H:
            continue
        m[y0:min(y1 + 1, H), x0:min(x1 + 1, W)] = True
    return m


@torch.no_grad()
def diag(clip_dir, name="teacher"):
    gs, sc = load_teacher(clip_dir, name=name)
    gs.mirror, gs.geo_check = False, False
    res = {}
    vis = []
    for split, views in (("train", sc.train_views[::12]), ("heldout", sc.test_views)):
        se_cat = torch.zeros(len(CATS)); n_cat = torch.zeros(len(CATS)); ps = []
        for n, (i, k) in enumerate(views):
            img, depth, a, _ = gs.render(i, sc.viewmats[i, k], sc.K, sc.W, sc.H, c2w=sc.c2w[i, k])
            rgb = img[..., :3].clamp(0, 1)
            gt = sc.images[i, k].float() / 255.0
            ps.append(psnr(rgb, gt))
            se = ((rgb - gt) ** 2).mean(-1)
            cat = torch.full_like(se, 4, dtype=torch.long)
            cat[depth < 40] = 3
            cat[depth < 15] = 2
            cat[moving_mask(sc, i, sc.viewmats[i, k], sc.K, sc.W, sc.H)] = 1
            cat[a < 0.5] = 0
            for c in range(len(CATS)):
                m = cat == c
                se_cat[c] += float(se[m].sum()); n_cat[c] += int(m.sum())
            if split == "heldout" and n % 8 == 0 and len(vis) < 4:
                e = (se.sqrt() * 3).clamp(0, 1)[..., None].repeat(1, 1, 3)
                vis.append(torch.cat([gt, rgb, e, COLORS.to(cat.device)[cat]], 1))
        tot = float(se_cat.sum())
        res[split] = {"psnr": round(float(np.mean(ps)), 2),
                      "cats": {CATS[c]: (round(float(n_cat[c] / n_cat.sum()), 3), round(float(se_cat[c]) / max(tot, 1e-9), 3),
                                         round(float(-10 * np.log10(max(se_cat[c] / max(n_cat[c], 1), 1e-10))), 2))
                               for c in range(len(CATS))}}
    if vis:
        im = Image.fromarray((torch.cat(vis, 0).cpu().numpy() * 255).astype(np.uint8))
        label_columns(im, ["真实（留出视角）", "教师渲染", "误差（越亮越错）", "区域：蓝天 红运动 绿近 黄中 紫远"]).save(
            os.path.join(clip_dir, name, "diag_fail.jpg"), quality=88)
    return res


def main():
    args = sys.argv[1:]
    name = "teacher"
    if args and args[0].startswith("--name="):
        name = args.pop(0).split("=", 1)[1]
    for c in args:
        r = diag(c, name)
        print(os.path.basename(c))
        for split in ("train", "heldout"):
            cats = "  ".join(f"{k}: 像素{v[0]:.0%} 误差{v[1]:.0%} {v[2]}dB" for k, v in r[split]["cats"].items())
            print(f"  {split:8s} PSNR {r[split]['psnr']:5.2f} | {cats}", flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
