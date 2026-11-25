"""片段日志验收：选几帧，把该帧雷达点按 index.json 的标定投到 6 路相机上，拼成一张图。
只读日志本身（index.json / ranges.bin / images），不读 _audit_labels.json。

用法: python check_clip.py <片段目录> [帧号...] --out out/check
"""
import argparse
import os

import numpy as np
from PIL import Image, ImageDraw

from common import load_index  # 先导入：它把 bev-poc 加进 sys.path
from bev_common import direction_table, decode_range
from check_capture import overlay


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("frames", nargs="*", type=int)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "out", "check"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    idx = load_index(a.clip)
    lidar = idx["lidar"]
    tab = direction_table(lidar)
    ranges = np.memmap(os.path.join(a.clip, "ranges.bin"), dtype=np.uint16, mode="r").reshape(-1, lidar["channels"], lidar["azimuths"])
    frames = a.frames or [0, len(idx["frames"]) // 2, len(idx["frames"]) - 1]
    tiles = []
    for fi in frames:
        pts = decode_range(np.asarray(ranges[fi]), tab, lidar)
        row = []
        for k, cal in enumerate(idx["calib"]):
            im = Image.open(os.path.join(a.clip, idx["frames"][fi]["imgs"][k])).convert("RGB")
            ov, n = overlay(im, pts, cal)
            ImageDraw.Draw(ov).text((4, 4), f"f{fi} c{k} yaw{cal['yaw']} pts={n} v={idx['frames'][fi]['can']['speed']:.1f}", fill=(255, 255, 0))
            row.append(ov.resize((320, 192)))
        tiles.append(row)
    sheet = Image.new("RGB", (320 * 6, 192 * len(tiles)))
    for r, row in enumerate(tiles):
        for c, t in enumerate(row):
            sheet.paste(t, (c * 320, r * 192))
    p = os.path.join(a.out, f"clip_{os.path.basename(a.clip)}.jpg")
    sheet.save(p, quality=88)
    print(p)


if __name__ == "__main__":
    main()
