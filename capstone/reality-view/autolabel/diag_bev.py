"""诊断图（只在审计片段上用）：某帧自车系俯视 —— 雷达点（灰）、BEV 语义中的车辆格（浅蓝）、
真值框（绿，可见的实线、不可见的虚化）、轨迹框（红 = 运动、橙 = 静止）、单帧检测框（蓝）。

用法: python diag_bev.py <片段> <帧号...>
"""
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

from clip import Clip, inv_apply_se2
from detect import Detector
from track import boxes_at
from validate import gt_to_w0, visible_count

S = 10  # 像素/米
R = 40  # 半径 m


def to_px(x, y):
    return (R + x) * S, (R - y) * S


def draw_box(dr, x, y, yaw, l, w, col, width=2):
    c, s = np.cos(yaw), np.sin(yaw)
    pts = [to_px(x + a * l / 2 * c - b * w / 2 * s, y + a * l / 2 * s + b * w / 2 * c) for a, b in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
    dr.polygon(pts, outline=col, width=width)
    fx, fy = x + l / 2 * c, y + l / 2 * s
    dr.line([to_px(x, y), to_px(fx, fy)], fill=col, width=1)


def main():
    d = sys.argv[1]
    clip = Clip(d)
    al = json.load(open(os.path.join(d, "autolabel.json"), encoding="utf-8"))
    audit = json.load(open(os.path.join(d, "_audit_labels.json"), encoding="utf-8"))["frames"]
    ego, gt = gt_to_w0(audit)
    est = np.array(al["poses"])
    det = Detector()
    for i in map(int, sys.argv[2:]):
        img = Image.new("RGB", (2 * R * S, 2 * R * S), (15, 15, 20))
        dr = ImageDraw.Draw(img)
        pts = clip.points(i)
        _, sem = det.detect(clip, i)
        rr, cc = np.nonzero((sem == 2) | (sem == 3))
        for r, c in zip(rr, cc):
            x, y = (c + 0.5) * 0.25 - 32, 32 - (r + 0.5) * 0.25
            px, py = to_px(x, y)
            dr.rectangle([px - 1.2, py - 1.2, px + 1.2, py + 1.2], fill=(40, 80, 120))
        sel = pts[(pts[:, 2] > 0.25) & (np.abs(pts[:, 0]) < R) & (np.abs(pts[:, 1]) < R)]
        for x, y in sel[::3, :2]:
            dr.point(to_px(x, y), fill=(110, 110, 110))
        for o in gt[i]:
            xy = inv_apply_se2(ego[i], o["xy"][None])[0]
            vis = visible_count(clip, i, ego[i], o) >= 10
            draw_box(dr, xy[0], xy[1], o["yaw"] - ego[i][2], o["l"], o["w"], (0, 230, 0) if vis else (0, 90, 0), 2 if vis else 1)
        for t, x, y, yaw in boxes_at(al["tracks"], i):
            xy = inv_apply_se2(est[i], np.array([[x, y]]))[0]
            draw_box(dr, xy[0], xy[1], yaw - est[i][2], t["l"], t["w"], (255, 60, 60) if t["moving"] else (255, 170, 0))
        for o in al["detections"][i]:
            draw_box(dr, o["x"], o["y"], o["yaw"], o["l"], o["w"], (80, 140, 255), 1)
        dr.rectangle([*to_px(-0.95, 2.3), *to_px(0.95, -2.3)], outline=(255, 255, 255))
        dr.text((5, 5), f"frame {i}  green=GT(dim: <10 pts)  red/orange=track moving/static  blue=single-frame det", fill=(255, 255, 255))
        p = os.path.join(os.path.dirname(__file__), "..", "out", "check", f"bev_{os.path.basename(d)}_{i:03d}.png")
        img.save(p)
        print(p)


if __name__ == "__main__":
    main()
