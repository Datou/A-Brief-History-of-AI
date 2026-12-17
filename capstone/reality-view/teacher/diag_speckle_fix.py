"""墙面彩斑的因果验证：压掉「无 lidar 支撑 + 高不透明 + 彩色分散」的静态高斯，看彩斑是否消失。

diag_speckle.py 已经反查出彩斑贡献者是 4 颗静态高斯：75% 无 lidar 支撑、
opacity 中位 0.96、颜色分散中位 0.212、离地 0.8~1.9m。假设是：
这些高斯是遮挡区/墙面被错误拟合出来的彩色贴片，近距离看被放大成彩斑。

这里用纯 lidar 派生量（support）定义一条通用规则，不使用任意视角 GT / 外部模型，
对同一 ckpt、同一非法视角做 A/B。若彩斑显著下降且画面其余部分没被掏空，
就确认根因是「无支撑高不透明彩色高斯」而不是视角本身。

注意与之前 prune_unsupported 的区别：那条规则删「无支撑 + 离地高 + 尺度大」，
误剪了动态刚体（PSNR 掉 2dB）。这里只压 opacity、只限静态 + 高不透明 + 彩色分散，
且 owner>=0 的刚体一律不碰。
"""
import argparse
import json
import os

import numpy as np
import torch
from PIL import Image, ImageDraw

from fit import render_with_conf
from render import load_teacher
from scene import ego_to_w0, intrinsics
from ab_cars import W, H, c2e_of, speckle_frac, speckle_detail

DEV = "cuda"
# diag_speckle.py 里彩斑最多、且 depth/dist=0.411 的穿墙视角
BAD_VIEW = (0.0, 12.0, 14.0, 6.6, 25.0, 55.0)
GOOD_VIEW = (0.0, 10.0, 10.0, 0.0, 18.0, 60.0)


def render(gs, sc, frame, v):
    az, el, dist, lx, ly, fov = v
    c2e, _ = c2e_of(az, el, dist, lx, ly, fov)
    c2w = torch.from_numpy(ego_to_w0(sc.poses[frame]) @ c2e).float().to(DEV)
    K = torch.from_numpy(intrinsics(W, H, fov)).to(DEV)
    with torch.no_grad():
        rgb, _, depth, _ = render_with_conf(gs, frame, c2w, K, W, H,
                                            gs.obs_count, gs.support, gs.obs_el)
    blk = (slice(H // 2 - 4, H // 2 + 4), slice(W // 2 - 4, W // 2 + 4))
    cd = float(depth[blk].median())
    return rgb.clamp(0, 1).cpu().numpy(), round(cd / dist, 3)


def bad_mask(gs, sup_thr=0.1, opa_thr=0.85, spread_thr=0.15):
    p = gs.params
    owner = p["owner"] < 0                                   # 静态，动态刚体一律不碰
    sup = gs.support < sup_thr                              # lidar 没佐证
    opa = torch.sigmoid(p["opacities"]) > opa_thr
    col = torch.sigmoid(p["colors"])
    spread = (col.max(-1).values - col.min(-1).values) > spread_thr
    return (owner & sup & opa & spread).detach()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("--name", default="_smoke_legacy")
    ap.add_argument("--aware", type=int, default=0)
    ap.add_argument("--frame", type=int, default=104)
    ap.add_argument("--views", default=None,
                    help="az,el,dist,look_x,look_y,fov;... 默认用 te-9511 的穿墙/合法对照视角")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "out", "check", "speckle_fix.jpg")
    pairs = ([tuple(float(x) for x in s.split(",")) for s in a.views.split(";")]
             if a.views else [BAD_VIEW, GOOD_VIEW])
    labels = [f"VIEW {i+1}" for i in range(len(pairs))] if a.views else ["WALL-CLIPPED view", "LEGAL view"]
    os.makedirs(os.path.dirname(out), exist_ok=True)
    gs, sc = load_teacher(a.clip, name=a.name, class_aware=bool(a.aware))
    gs.geo_check, gs.conf_fix = True, False
    m = bad_mask(gs)
    n = int(m.sum())
    n_all = len(gs.params["means"])
    print(f"命中 {n}/{n_all} = {n/n_all*100:.3f}% 个高斯", flush=True)

    rows = []
    for label, v in zip(labels, pairs):
        before, ratio = render(gs, sc, a.frame, v)
        d0 = speckle_detail(before)
        saved = gs.params["opacities"].data[m].clone()
        gs.params["opacities"].data[m] = -8.0                # sigmoid(-8) ~ 0.0003
        after, _ = render(gs, sc, a.frame, v)
        d1 = speckle_detail(after)
        gs.params["opacities"].data[m] = saved
        s0, s1 = d0["on_gray"], d1["on_gray"]
        rows.append({"view": label, "ratio": ratio, "speckle_before": s0,
                     "speckle_after": s1, "drop_pct": round((s0 - s1) / max(s0, 1e-9) * 100, 1),
                     "raw_before": d0["raw"], "raw_after": d1["raw"],
                     "raw_drop_pct": round((d0["raw"] - d1["raw"]) / max(d0["raw"], 1e-9) * 100, 1),
                     "before": before, "after": after})
        print(json.dumps({k: vv for k, vv in rows[-1].items() if k not in ("before", "after")},
                         ensure_ascii=False), flush=True)

    lw = W * 2
    lh = 26
    cv = Image.new("RGB", (lw, (H + lh) * len(rows)), (18, 18, 18))
    d = ImageDraw.Draw(cv)
    for i, r in enumerate(rows):
        y = i * (H + lh)
        d.text((8, y + 5), (f"{r['view']}  depth/dist={r['ratio']}  BEFORE "
                            f"raw {r['raw_before']*100:.2f}%  on_gray {r['speckle_before']*100:.2f}%"),
               fill=(255, 255, 0))
        d.text((W + 8, y + 5), (f"AFTER (suppress unsupported color gaussians)  "
                                f"raw {r['raw_after']*100:.2f}%  on_gray {r['speckle_after']*100:.2f}%"),
               fill=(120, 255, 120))
        cv.paste(Image.fromarray(np.uint8(r["before"].clip(0, 1) * 255)), (0, y + lh))
        cv.paste(Image.fromarray(np.uint8(r["after"].clip(0, 1) * 255)), (W, y + lh))
    cv.save(out, quality=92)
    rep = {"clip": os.path.basename(a.clip), "frame": a.frame, "name": a.name,
           "n_suppressed": n, "n_gaussians": n_all, "suppressed_frac": round(n / n_all, 5),
           "criteria": {"owner": "static only", "support": "<0.1", "opacity": ">0.85",
                        "color_spread": ">0.15"},
           "rows": [{k: vv for k, vv in r.items() if k not in ("before", "after")} for r in rows],
           "image": out}
    with open(out.replace(".jpg", ".json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    print("saved", out, flush=True)


if __name__ == "__main__":
    main()
