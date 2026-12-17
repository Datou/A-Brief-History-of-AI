"""有车视角的修改前后对比：参数化 chase（低俯角）视角，逐像素对齐两个 ckpt。

两个 ckpt 的轨迹列表不同（旧 30 条 / 新 43 条），必须各自用匹配的 class_aware 加载，
否则 gs.world() 的 owner -> track_pose 索引会整体错位。

用法:
  python ab_cars.py <片段> --a _smoke_legacy --b _cars_fix --a-aware 0 --b-aware 1
      --frame 88 --out <jpg>
  只给 --a 时输出单列 contact sheet（用来挑能拍到车的视角）。
"""
import argparse
import json
import math
import os

import numpy as np
import torch
from PIL import Image, ImageDraw

from fit import render_with_conf
from render import clean_speckle, load_teacher
from scene import ego_to_w0, intrinsics
from track import boxes_at

W, H = 640, 320
LABEL_H, HEAD_H = 26, 34
# (az, el, dist, look_x, look_y, fov)：注视点可横向偏移，才能对准右前方的行人/车流
DEFAULT_VIEWS = [(0, 12, 12, 0, 12, 60), (0, 17, 14, 0, 12, 60),
                 (0, 14, 10, 7, 5, 60), (0, 12, 14, 6.6, 25, 55),
                 (20, 12, 12, 6, 18, 60)]


def c2e_of(az, el, dist, lx, ly, fov):
    L = np.array([lx, ly, 0.7])
    ce = math.cos(math.radians(el))
    P = L + dist * np.array([ce * math.sin(math.radians(az)),
                             -ce * math.cos(math.radians(az)), math.sin(math.radians(el))])
    z = (L - P) / np.linalg.norm(L - P)
    x = np.cross(z, [0, 0, 1.0]); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = x, y, z, P
    return M, fov


def center_depth(gs, frame, c2w, K):
    """轻量中心深度（不走 render_with_conf 的几何交叉检查），用于视角合法性筛选。"""
    with torch.no_grad():
        _, depth, _, _ = gs.render(frame, torch.linalg.inv(c2w), K, W, H, c2w=c2w)
    blk = (slice(H // 2 - 4, H // 2 + 4), slice(W // 2 - 4, W // 2 + 4))
    return float(depth[blk].median())


def speckle_detail(rgb, win=21, isolated_thr=0.30):
    """两个口径都报出来，不藏口径差异。

    raw      : 高饱和中等亮度像素占比，排除天空。会把真实黄管道/绿草地/彩色车算进去，
               跨片段不可比。
    on_gray  : 其中「孤立」的部分 —— 邻域内高饱和像素占比 < isolated_thr。
               真实彩色物体是整片高饱和会被排除，灰墙/灰路面上零散的彩色斑保留。
               用「局部低饱和均值」当判据试过，会把连成一片的模糊彩斑也滤掉，已废弃。
    """
    from scipy.ndimage import uniform_filter
    x = np.asarray(rgb, np.float32)
    sat = x.max(-1) - x.min(-1)
    lum = x.mean(-1)
    hi = (sat > 0.20) & (lum > 0.18) & (lum < 0.90)
    hi[: H // 4] = False
    local_hi = uniform_filter(hi.astype(np.float32), size=win, mode="nearest")
    isolated = hi & (local_hi < isolated_thr)
    return {"raw": round(float(hi.mean()), 4), "on_gray": round(float(isolated.mean()), 4)}


def speckle_frac(rgb):
    return speckle_detail(rgb)["on_gray"]


def screen_ratio(v, gs, sc, frame):
    """render.py 的规则：中心深度 > 0.8*dist 才算注视点没被建筑挡住。

    只测量、不修改视角。曾经试过「不合格就拉远相机+抬高俯角」，实测把相机推到
    60~67m / 40~46° 俯角，近处车人全成小点，彩斑占比还没降 —— 已废弃。
    """
    az, el, dist, lx, ly, fov = v
    c2e, _ = c2e_of(az, el, dist, lx, ly, fov)
    c2w = torch.from_numpy(ego_to_w0(sc.poses[frame]) @ c2e).float().cuda()
    K = torch.from_numpy(intrinsics(W, H, fov)).cuda()
    return round(center_depth(gs, frame, c2w, K) / dist, 3)


def render_all(clip, name, aware, frame, views, do_screen=False, do_clean=False):
    gs, sc = load_teacher(clip, name=name, class_aware=aware)
    gs.geo_check, gs.conf_fix = True, False
    n_clean = clean_speckle(gs) if do_clean else 0
    outs, used, rows, rejected = [], [], [], []
    with torch.no_grad():
        for v in views:
            ratio = None
            if do_screen:
                ratio = screen_ratio(v, gs, sc, frame)
                if ratio < 0.8:
                    rejected.append({"view": [float(x) for x in v], "ratio": ratio})
                    print(f"  剔除穿墙视角 {v} (depth/dist={ratio})", flush=True)
                    continue
            used.append(v)
            az, el, dist, lx, ly, fov = v
            c2e, _ = c2e_of(az, el, dist, lx, ly, fov)
            c2w = torch.from_numpy(ego_to_w0(sc.poses[frame]) @ c2e).float().cuda()
            K = torch.from_numpy(intrinsics(W, H, fov)).cuda()
            rgb, _, depth, _ = render_with_conf(gs, frame, c2w, K, W, H,
                                                 gs.obs_count, gs.support, gs.obs_el)
            arr = rgb.clamp(0, 1).cpu().numpy()
            outs.append(arr)
            blk = (slice(H // 2 - 4, H // 2 + 4), slice(W // 2 - 4, W // 2 + 4))
            cd = float(depth[blk].median())
            sd = speckle_detail(arr)
            rows.append({"view": [float(x) for x in v], "ratio": round(cd / dist, 3),
                         "screened_ratio": ratio, "speckle_frac": sd["on_gray"],
                         "speckle_raw": sd["raw"]})
    boxes = boxes_at(sc.tracks, frame)
    info = {"name": name, "class_aware": bool(aware), "n_tracks": len(sc.tracks),
            "n_dynamic_gaussians": int((gs.params["owner"] >= 0).sum()),
            "n_gaussians": len(gs.params["means"]),
            "alive_boxes": len(boxes),
            "alive_classes": {c: sum(1 for t, *_ in boxes if t.get("cls") == c)
                              for c in ("vehicle", "motorcycle", "pedestrian")},
            "views": rows, "rejected_views": rejected,
            "clean_speckle": bool(do_clean), "n_gaussians_suppressed": n_clean}
    ref = sc.images[frame, 0].detach().cpu().numpy()
    return outs, ref, info, used


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("--a", default="_smoke_legacy")
    ap.add_argument("--b", default=None)
    ap.add_argument("--a-aware", type=int, default=0)
    ap.add_argument("--b-aware", type=int, default=1)
    ap.add_argument("--frame", type=int, default=88)
    ap.add_argument("--views", default=None, help="az,el,dist,look_x,look_y,fov;...")
    ap.add_argument("--out", default=None)
    ap.add_argument("--screen", action="store_true",
                    help="按 render.py 规则剔除穿墙视角（中心深度 <= 0.8*dist），不改相机参数；"
                         "只在 BEFORE 上筛一次，AFTER 复用同一组视角保证逐像素对齐")
    ap.add_argument("--clean", action="store_true",
                    help="增加第 3 列：与第 2 列同一个 ckpt，只多做一步彩斑清洗。"
                         "列1->列2 = class-aware movers，列2->列3 = 彩斑清洗，变量互不混淆")
    a = ap.parse_args()
    out = a.out or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "out", "check", "cars_ab.jpg")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    views = [tuple(float(x) for x in s.split(",")) for s in a.views.split(";")] if a.views else DEFAULT_VIEWS
    A, ref, ia, used = render_all(a.clip, a.a, bool(a.a_aware), a.frame, views,
                                  do_screen=a.screen)
    # B/C 必须复用 A 筛剩下的视角，否则各列不是同一个相机，对比没有意义
    B, _, ib, _ = render_all(a.clip, a.b, bool(a.b_aware), a.frame, used) if a.b else (None, None, None, None)
    C, _, ic, _ = (render_all(a.clip, a.b, bool(a.b_aware), a.frame, used, do_clean=True)
                   if (a.clean and a.b) else (None, None, None, None))
    if not used:
        raise SystemExit("所有候选视角都被判为穿墙，请换一组 --views")

    cols = 3 if C is not None else (2 if B is not None else 1)
    ref_h = H + LABEL_H
    canvas = Image.new("RGB", (W * cols, HEAD_H + ref_h + len(used) * (H + LABEL_H)), (18, 18, 18))
    d = ImageDraw.Draw(canvas)
    heads = [f"frame {a.frame}  BEFORE {a.a}", f"AFTER-1 {a.b}  (class-aware movers)",
             "AFTER-2  + speckle clean (same ckpt)"]
    for c in range(cols):
        d.text((c * W + 10, 10), heads[c] if cols > 1 else "log camera 0 (sensor input, not GT)",
               fill=(255, 255, 255))
    y0 = HEAD_H
    d.text((10, y0 + 5), f"input camera - frame {a.frame}", fill=(210, 210, 210))
    im = Image.fromarray(np.asarray(ref, np.uint8)).resize((W, H))
    for c in range(cols):
        canvas.paste(im, (c * W, y0 + LABEL_H))
    base = HEAD_H + ref_h
    for r, v in enumerate(used):
        y = base + r * (H + LABEL_H)
        az, el, dist, lx, ly, fov = v
        ra = ia["views"][r]
        txt = (f"az={az:g} el={el:g} d={dist:g} look=({lx:g},{ly:g})  "
               f"depth/dist={ra['ratio']} speckle(on_gray) B={ra['speckle_frac']*100:.2f}%")
        if ib:
            txt += f" A1={ib['views'][r]['speckle_frac']*100:.2f}%"
        if ic:
            txt += f" A2={ic['views'][r]['speckle_frac']*100:.2f}%"
        d.text((10, y + 5), txt, fill=(210, 210, 210))
        for c, group in enumerate((A, B, C)):
            if group is not None:
                canvas.paste(Image.fromarray(np.uint8(group[r].clip(0, 1) * 255)),
                             (c * W, y + LABEL_H))
    canvas.save(out, quality=92)

    rep = {"clip": os.path.basename(a.clip), "frame": a.frame,
           "requested_views": views, "used_views": used, "screened": bool(a.screen),
           "clean_col": bool(a.clean), "before": ia, "after": ib, "after_clean": ic,
           "image": out}
    with open(out.replace(".jpg", ".json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    print(json.dumps(rep, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
