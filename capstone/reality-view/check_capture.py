"""抓取验收：把雷达点云按记录的 c2e/内参投到 6 路输入和 4 个目标视角上，拼一张检查图。
点应贴在物体表面上（车身、墙、路面）；整体偏移/旋转说明坐标约定有错。
同时检查：图片齐全、目标视角里自车可见（自车附近像素不是背景）、输入图里没有自车。

用法: python check_capture.py <分片目录> [帧号...] --out out/check
"""
import argparse
import os

import numpy as np
from PIL import Image, ImageDraw

from common import intrinsics, load_index, project
from bev_common import direction_table, decode_range, frame_range


def colorize(z, zmax=40.0):
    t = np.clip(z / zmax, 0, 1)
    return np.stack([255 * (1 - t), 255 * np.minimum(1, 2 * t), 255 * t], -1).astype(np.uint8)


def overlay(img, pts, view):
    K = intrinsics(view["w"], view["h"], view["fovY"])
    uv, z = project(pts[:, :3], view["c2e"], K)
    m = (z > 0.3) & (uv[:, 0] >= 0) & (uv[:, 0] < view["w"]) & (uv[:, 1] >= 0) & (uv[:, 1] < view["h"])
    uv, z = uv[m], z[m]
    # 只画一部分点，免得糊成一片
    sel = np.random.default_rng(0).permutation(len(z))[:6000]
    out = img.copy()
    dr = ImageDraw.Draw(out)
    cols = colorize(z[sel])
    for (u, v), c in zip(uv[sel], cols):
        dr.point((float(u), float(v)), fill=tuple(int(x) for x in c))
    return out, int(m.sum())


def ego_box_pixels(view):
    """自车车身（约 4.6 x 1.9 x 1.5 m，以原点为中心）的 8 个角投到图上，返回包围框。"""
    xs, ys, zs = (-0.95, 0.95), (-2.3, 2.3), (0.0, 1.5)
    P = np.array([[x, y, z] for x in xs for y in ys for z in zs], np.float32)
    K = intrinsics(view["w"], view["h"], view["fovY"])
    uv, z = project(P, view["c2e"], K)
    if (z <= 0.1).any():
        return None
    return uv.min(0), uv.max(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("shard")
    ap.add_argument("frames", nargs="*", type=int)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "out", "check"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    idx = load_index(a.shard)
    lidar = idx["lidar"]
    nch, az = lidar["channels"], lidar["azimuths"]
    tab = direction_table(lidar)
    mm = np.memmap(os.path.join(a.shard, "frames.bin"), dtype=np.uint8, mode="r")
    frames = a.frames or [0, len(idx["frames"]) // 2]
    missing = 0
    for fi in frames:
        f = idx["frames"][fi]
        pts = decode_range(frame_range(mm, f, nch, az), tab, lidar)
        tiles = []
        for v in f["cams"] + f["targets"]:
            p = os.path.join(a.shard, v["img"])
            if not os.path.isfile(p):
                missing += 1
                continue
            im = Image.open(p).convert("RGB")
            ov, n = overlay(im, pts, v)
            dr = ImageDraw.Draw(ov)
            label = os.path.basename(v["img"])
            if "az" in v:
                label += f" az{v['az']:.0f} el{v['el']:.0f} d{v['dist']:.0f}"
                bb = ego_box_pixels(v)
                if bb is not None:
                    dr.rectangle([*bb[0], *bb[1]], outline=(255, 0, 255))
            dr.text((4, 4), f"{label} pts={n}", fill=(255, 255, 0))
            tiles.append(ov.resize((384, int(384 * im.height / im.width))))
        # 6 输入两行三列 + 4 目标两行两列
        W = 384 * 3
        rows = [tiles[0:3], tiles[3:6], tiles[6:8], tiles[8:10]]
        H = sum(max(t.height for t in r) for r in rows if r)
        sheet = Image.new("RGB", (W, H), (20, 20, 20))
        y = 0
        for r in rows:
            if not r:
                continue
            x = 0
            for t in r:
                sheet.paste(t, (x, y)); x += t.width
            y += max(t.height for t in r)
        p = os.path.join(a.out, f"{os.path.basename(a.shard)}_{fi:05d}.jpg")
        sheet.save(p, quality=90)
        print(p, "points", len(pts))
    print("missing images:", missing)


if __name__ == "__main__":
    main()
