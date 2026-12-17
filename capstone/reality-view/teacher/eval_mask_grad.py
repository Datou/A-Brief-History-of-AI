"""P0 mask 贯通实验的盲评出图 + 指标收集。

盲评约定：图上只有 COL 1/2/3，不标 arm 名、不标任何指标数字；
「哪一列是哪个 ckpt」和所有裸数字只写在同名 JSON 里，看完图再揭盲。

用法:
  python eval_mask_grad.py <片段> --names _m_base,_m_depth,_m_both --frame 104 \
      --views "0,12,14,6.6,25,55;0,10,10,0,18,60" --out <jpg>
"""
import argparse
import json
import os

import numpy as np
import torch
from PIL import Image, ImageDraw

from fit import render_with_conf
from render import load_teacher, speckle_bad_mask
from scene import ego_to_w0, intrinsics
from track import boxes_at
from ab_cars import W, H, c2e_of, speckle_detail

LABEL_H, HEAD_H = 26, 34


def ghost_score(rgb):
    """ab_render.py 口径：下 2/3 里高亮低饱和像素占比。"""
    x = np.asarray(rgb, np.float32)
    lum = x.mean(-1)
    sat = x.max(-1) - x.min(-1)
    m = (lum > 0.75) & (sat < 0.12)
    m[: x.shape[0] // 3] = False
    return round(float(m.mean()), 4)


def render(gs, sc, frame, v):
    az, el, dist, lx, ly, fov = v
    c2e, _ = c2e_of(az, el, dist, lx, ly, fov)
    c2w = torch.from_numpy(ego_to_w0(sc.poses[frame]) @ c2e).float().cuda()
    K = torch.from_numpy(intrinsics(W, H, fov)).cuda()
    with torch.no_grad():
        rgb, _, depth, _ = render_with_conf(gs, frame, c2w, K, W, H,
                                            gs.obs_count, gs.support, gs.obs_el)
    arr = rgb.clamp(0, 1).cpu().numpy()
    blk = (slice(H // 2 - 4, H // 2 + 4), slice(W // 2 - 4, W // 2 + 4))
    cd = float(depth[blk].median())
    return arr, round(cd / dist, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("--names", required=True, help="逗号分隔的 ckpt 名，顺序即列顺序")
    ap.add_argument("--aware", type=int, default=0)
    ap.add_argument("--frame", type=int, default=104)
    ap.add_argument("--views", default="0,12,14,6.6,25,55;0,10,10,0,18,60")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "out", "check", "mask_grad_blind.jpg")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    names = a.names.split(",")
    views = [tuple(float(x) for x in s.split(",")) for s in a.views.split(";")]
    cols = len(names)
    cv = Image.new("RGB", (W * cols, HEAD_H + len(views) * (H + LABEL_H)), (18, 18, 18))
    d = ImageDraw.Draw(cv)
    report = {"clip": os.path.basename(a.clip), "frame": a.frame, "views": views,
              "blind_mapping": {f"COL {i+1}": n for i, n in enumerate(names)},
              "cols": [], "image": out}
    for c, name in enumerate(names):
        gs, sc = load_teacher(a.clip, name=name, class_aware=bool(a.aware))
        gs.geo_check, gs.conf_fix = True, False
        boxes = boxes_at(sc.tracks, a.frame)
        entry = {"name": name,
                 "n_bad_speckle_gaussians": int(speckle_bad_mask(gs).sum()),
                 "n_gaussians": len(gs.params["means"]),
                 "n_dynamic_gaussians": int((gs.params["owner"] >= 0).sum()),
                 "alive_boxes": len(boxes),
                 "alive_classes": {k: sum(1 for t, *_ in boxes if t.get("cls") == k)
                                   for k in ("vehicle", "motorcycle", "pedestrian")},
                 "views": []}
        mp = os.path.join(a.clip, name, "metrics.json")
        if os.path.isfile(mp):
            m = json.load(open(mp, encoding="utf-8"))
            entry["psnr_heldout"] = m.get("psnr_heldout")
            entry["psnr_train"] = m.get("psnr_train")
            entry["iters"] = m.get("iters")
            entry["mask_depth"] = m.get("mask_depth")
            entry["mask_grad"] = m.get("mask_grad")
        d.text((c * W + 10, 10), f"COL {c+1}", fill=(255, 255, 255))
        for r, v in enumerate(views):
            arr, ratio = render(gs, sc, a.frame, v)
            sd = speckle_detail(arr)
            entry["views"].append({"view": list(v), "depth_over_dist": ratio,
                                   "speckle_raw": sd["raw"], "speckle_on_gray": sd["on_gray"],
                                   "ghost": ghost_score(arr)})
            y = HEAD_H + r * (H + LABEL_H)
            d.text((10, y + 5), (f"view {r+1}: az={v[0]:g} el={v[1]:g} d={v[2]:g} "
                                 f"look=({v[3]:g},{v[4]:g})"), fill=(210, 210, 210))
            cv.paste(Image.fromarray(np.uint8(arr.clip(0, 1) * 255)), (c * W, y + LABEL_H))
        report["cols"].append(entry)
        print(f"COL {c+1} done", flush=True)
    cv.save(out, quality=92)
    with open(out.replace(".jpg", ".json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print("saved", out, "(mapping + numbers only in JSON)", flush=True)


if __name__ == "__main__":
    main()
