"""只重算外推基准（不重新拟合）：载入 <片段>/<name>/ 里整路留出某相机训练出的教师，
按当前置信度口径重新统计，写回该目录 metrics.json 的 cam_holdout 字段并打印汇总表。

用法: python bench.py <name> <片段1> [<片段2> ...] [--cam 3]
"""
import argparse
import json
import os

import numpy as np

from fit import cam_holdout_bench
from render import load_teacher


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("clips", nargs="+")
    ap.add_argument("--cam", type=int, default=3)
    ap.add_argument("--no-mirror", action="store_true")
    ap.add_argument("--no-check", action="store_true")
    ap.add_argument("--tag", default="", help="写进 metrics.json 的键名后缀，便于多组配置并存")
    a = ap.parse_args()
    rows = []
    for c in a.clips:
        gs, sc = load_teacher(c, name=a.name)
        gs.mirror, gs.geo_check = not a.no_mirror, not a.no_check
        sc.cam_views = [(i, a.cam) for i in range(0, sc.n, 3)]
        d = os.path.join(c, a.name)
        b = cam_holdout_bench(gs, sc, gs.obs_count, gs.support, gs.obs_el, d)
        p = os.path.join(d, "metrics.json")
        m = json.load(open(p, encoding="utf-8"))
        m["cam_holdout" + a.tag] = b
        json.dump(m, open(p, "w", encoding="utf-8"), indent=1)
        rows.append((os.path.basename(c), m["psnr_heldout"], b))
        print(f"{os.path.basename(c)}: 插值留出 {m['psnr_heldout']}  后视外推 {b['psnr']}  已重建区 {b['psnr_reconstructed']} "
              f"({b['frac_reconstructed']:.0%})  Spearman {b['spearman_conf_err']}  "
              + "  ".join(f"{x['range']} {x['frac']:.0%}:{x['psnr']}" for x in b["bins"]), flush=True)
    if len(rows) > 1:
        f = lambda k: round(float(np.mean([r[2][k] for r in rows])), 3)
        print(f"平均: 插值留出 {np.mean([r[1] for r in rows]):.2f}  后视外推 {f('psnr')}  已重建区 {f('psnr_reconstructed')}  "
              f"Spearman {f('spearman_conf_err')}")


if __name__ == "__main__":
    main()
