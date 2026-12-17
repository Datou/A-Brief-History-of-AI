"""固定视角 A/B：同一片段、同一组轨道视角，渲染两个教师 ckpt 并拼对比图。

约束：构建/渲染只读取日志相机图像、lidar 距离图像、以及由二者派生的自动标注与置信度；
不读仿真任意视角 GT，不引入外部预训练模型。固定视角是为了让 before/after 逐像素可比。

用法:
  python ab_render.py E:/reality-data/clips-v1/<片段> --a teacher_legacy --b teacher_fix
      [--frame 44] [--out D:/.../out/check/floater_ab.jpg]
"""
import argparse
import json
import math
import os

import numpy as np
import torch
from PIL import Image, ImageDraw

from fit import render_with_conf
from render import load_teacher
from scene import ego_to_w0, intrinsics

W, H = 640, 320
VIEWS = [(0, 25), (180, 25), (0, 50), (180, 50)]
LABEL_H, HEAD_H = 26, 34


def fixed_c2e(az, el, dist=16.0, la=10.0, fov=60.0):
    """与 orbit_c2e 同样的相机模型，但参数固定，保证 A/B 逐像素对齐。"""
    L = np.array([0.0, la, 0.7])
    ce = math.cos(math.radians(el))
    P = L + dist * np.array([ce * math.sin(math.radians(az)),
                             -ce * math.cos(math.radians(az)), math.sin(math.radians(el))])
    z = (L - P) / np.linalg.norm(L - P)
    x = np.cross(z, [0, 0, 1.0]); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = x, y, z, P
    return M, fov


def ghost_score(rgb):
    """白色鬼影像素占比：高亮度 + 低饱和 + 画面下 2/3（与 diag_ghost.py 同口径）。"""
    a = np.asarray(rgb, np.float32)
    lum, sat = a.mean(-1), a.max(-1) - a.min(-1)
    m = (lum > 0.75) & (sat < 0.12)
    m[: a.shape[0] // 3] = False
    return float(m.mean()), m


def conf_vis(conf):
    """低置信偏红、高置信偏绿，便于一眼看出白斑区域有没有被降权。"""
    c = np.asarray(conf, np.float32).clip(0, 1)
    out = np.zeros((*c.shape, 3), np.float32)
    out[..., 0] = 1.0 - c
    out[..., 1] = c * 0.85
    out[..., 2] = 0.15
    return np.uint8(out * 255)


def render_one(clip, name, frame, conf_fix):
    gs, sc = load_teacher(clip, name=name)
    gs.geo_check = True
    gs.conf_fix = conf_fix
    p = os.path.join(clip, name, "metrics.json")
    m = json.load(open(p, encoding="utf-8")) if os.path.isfile(p) else {}
    outs = []
    with torch.no_grad():
        for az, el in VIEWS:
            c2e, fov = fixed_c2e(az, el)
            c2w = torch.from_numpy(ego_to_w0(sc.poses[frame]) @ c2e).float().cuda()
            K = torch.from_numpy(intrinsics(W, H, fov)).cuda()
            rgb, conf, _, _ = render_with_conf(gs, frame, c2w, K, W, H,
                                               gs.obs_count, gs.support, gs.obs_el)
            outs.append((rgb.clamp(0, 1).cpu().numpy(), conf.cpu().numpy()))
    return outs, m


def grid(rows, labels, head_a, head_b, path, conf_mode=False):
    n = len(rows)
    canvas = Image.new("RGB", (W * 2, HEAD_H + n * (H + LABEL_H)), (18, 18, 18))
    d = ImageDraw.Draw(canvas)
    d.text((10, 10), head_a, fill=(255, 255, 255))
    d.text((W + 10, 10), head_b, fill=(255, 255, 255))
    for r, (a_img, b_img) in enumerate(rows):
        y = HEAD_H + r * (H + LABEL_H)
        az, el = VIEWS[r]
        d.text((10, y + 5), f"az={az}  el={el}  d=16  {labels[r]}", fill=(210, 210, 210))
        for c, arr in enumerate((a_img, b_img)):
            im = Image.fromarray(conf_vis(arr) if conf_mode else np.uint8(np.asarray(arr).clip(0, 1) * 255))
            canvas.paste(im, (c * W, y + LABEL_H))
    canvas.save(path, quality=92)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("--a", default="teacher_legacy")
    ap.add_argument("--b", default="teacher_fix")
    ap.add_argument("--frame", type=int, default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "out", "check", "floater_ab.jpg")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    # 帧号由片段自身的帧数决定，两边共用
    idx = json.load(open(os.path.join(a.clip, "index.json"), encoding="utf-8"))["frames"]
    frame = a.frame if a.frame is not None else min(len(idx) - 1, 44)

    A, ma = render_one(a.clip, a.a, frame, conf_fix=False)
    # b 侧的置信度修正按 metrics 标记打开；baseline 永远关闭
    mp = os.path.join(a.clip, a.b, "metrics.json")
    fix_on = bool(json.load(open(mp, encoding="utf-8")).get("floater_fix")) if os.path.isfile(mp) else False
    B, mb = render_one(a.clip, a.b, frame, conf_fix=fix_on)

    scores_a = [ghost_score(x[0])[0] for x in A]
    scores_b = [ghost_score(x[0])[0] for x in B]
    labels = [f"before {scores_a[i]*100:.2f}%  /  after {scores_b[i]*100:.2f}%  ghost px" for i in range(len(VIEWS))]
    grid([(A[i][0], B[i][0]) for i in range(len(VIEWS))], labels,
         f"BEFORE  ({a.a}, legacy)", f"AFTER  ({a.b}, lidar-only floater fix)", out)
    grid([(A[i][1], B[i][1]) for i in range(len(VIEWS))], labels,
         f"BEFORE confidence  ({a.a})", f"AFTER confidence  ({a.b})",
         out.replace(".jpg", "_conf.jpg"), conf_mode=True)

    rep = {"clip": os.path.basename(a.clip), "frame": frame,
           "views": [{"az": v[0], "el": v[1]} for v in VIEWS],
           "ghost_before": [round(x, 5) for x in scores_a],
           "ghost_after": [round(x, 5) for x in scores_b],
           "mean_before": round(float(np.mean(scores_a)), 5),
           "mean_after": round(float(np.mean(scores_b)), 5),
           "psnr_heldout_before": ma.get("psnr_heldout"), "psnr_heldout_after": mb.get("psnr_heldout"),
           "n_gaussians_before": ma.get("n_gaussians"), "n_gaussians_after": mb.get("n_gaussians"),
           "images": [out, out.replace(".jpg", "_conf.jpg")]}
    with open(out.replace(".jpg", ".json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps(rep, indent=1))
    print(f"已写出 {out}")


if __name__ == "__main__":
    main()
