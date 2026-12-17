"""P0-A 参考图：把盲评用的 6 个高俯角视角，用 GS 教师渲染出来当「伪影锚点」。

只作对照，**不参与盲评打分、不当 GT**（§13.5 已指出拿 GS 当 GT 是自相矛盾）。
视角参数与 student/ab_orbit_blind.py 完全一致。

用法: python render_p0a_ref.py <片段> --name _mg_base --out <jpg>
"""
import argparse
import math
import os

import numpy as np
import torch
from PIL import Image, ImageDraw

from render import load_teacher, render_view
from scene import ego_to_w0

FRAMES = [40, 104]
ELS = [15, 35, 60]
AZ, DIST, FOV, LA = 0.0, 14.0, 55.0, 6.0
PW, PH = 384, 224


def orbit_c2e(el):
    L = np.array([0.0, LA, 0.7])
    ce = math.cos(math.radians(el))
    P = L + DIST * np.array([ce * math.sin(math.radians(AZ)), -ce * math.cos(math.radians(AZ)), math.sin(math.radians(el))])
    z = (L - P) / np.linalg.norm(L - P)
    x = np.cross(z, [0, 0, 1.0]); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = x, y, z, P
    return M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("--name", default="_mg_base")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "out", "check", "p0a", "p0a_teacher_ref.jpg")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    gs, sc = load_teacher(a.clip, name=a.name)
    gs.geo_check, gs.conf_fix = True, False
    c2e = {el: orbit_c2e(el) for el in ELS}
    HEAD = 30
    cv = Image.new("RGB", (PW * len(FRAMES), HEAD + (PH + 26) * len(ELS)), (18, 18, 18))
    d = ImageDraw.Draw(cv)
    d.text((8, 8), "GS teacher reference - not judged, not GT", fill=(220, 220, 220))
    for r, el in enumerate(ELS):
        y = HEAD + r * (PH + 26)
        for c, fr in enumerate(FRAMES):
            c2w = ego_to_w0(sc.poses[fr]) @ c2e[el]      # render_view 内部自己转 tensor
            rgb, conf, cd = render_view(gs, fr, c2w, FOV)
            im = Image.fromarray((rgb.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8))
            d.text((c * PW + 8, y + 5), f"f{fr} el={el} conf={float(conf.mean()):.2f}", fill=(150, 150, 150))
            cv.paste(im, (c * PW, y + 26))
    cv.save(out, quality=92)
    print("saved", out, flush=True)


if __name__ == "__main__":
    main()
