"""按「相机可见性」而不是「3D 框计数」筛选复杂动态场景。

之前按跨帧 tracks 数出来的「9 车 2 摩托 2 行人」是虚高的：tracks 含不在当前帧的
轨迹，detections 里还混着大量 0.3x0.6x0.9m / npts<150 的碎片框（不是真车）。
这里只认：
  1) 当前帧 detections；
  2) 尺寸像真的物体（车辆 >=1.5m 宽/长且 >=1.2m 高；行人/摩托 1.0~2.2m 高）；
  3) 3D 框中心投影落在某路日志相机视锥内（p_cam_z>1，u/v 在图像内）；
  4) 距离 ego <15m。
再按「同一相机内三类齐全 + 近处数量」打分，保证对比图里真的看得见。

只读 index.json 的标定 + autolabel.json 的检测，不碰仿真 GT。
"""
import argparse
import glob
import json
import math
import os

import numpy as np

NEAR = 15.0
ALIAS = {"car": "vehicle", "truck": "vehicle", "bus": "vehicle",
         "person": "pedestrian", "motorbike": "motorcycle", "bicycle": "motorcycle",
         "rider": "motorcycle"}
CLASSES = ("vehicle", "motorcycle", "pedestrian")


def plausible(o):
    """排除 lidar 聚类碎片：这些框会被算成「一辆车」，但画面里根本不存在。"""
    c = ALIAS.get(o["cls"], o["cls"])
    l, w, h = o.get("l", 0), o.get("w", 0), o.get("h", 0)
    if c == "vehicle":
        return max(l, w) >= 1.5 and h >= 1.2
    if c in ("motorcycle", "pedestrian"):
        return 0.8 <= h <= 2.3 and max(l, w) <= 2.6
    return False


def cameras(index):
    out = []
    for c in index["calib"]:
        m = np.asarray(c["c2e"], np.float64).reshape(3, 4)
        R, t = m[:, :3], m[:, 3]
        h, w = c["h"], c["w"]
        fy = h / (2 * math.tan(math.radians(c["fovY"]) / 2))
        out.append({"id": c["id"], "yaw": c["yaw"], "Rt": R.T, "t": t,
                    "w": w, "h": h, "fx": fy, "fy": fy})
    return out


def project(cam, p):
    q = cam["Rt"] @ (np.asarray(p, np.float64) - cam["t"])
    if q[2] <= 1.0:
        return None
    u = cam["w"] / 2 + cam["fx"] * q[0] / q[2]
    v = cam["h"] / 2 + cam["fy"] * q[1] / q[2]
    if not (0 <= u <= cam["w"] and 0 <= v <= cam["h"]):
        return None
    return float(u), float(v)


def scan_clip(clip, stride=1):
    ip = os.path.join(clip, "index.json")
    ap = os.path.join(clip, "autolabel.json")
    if not (os.path.isfile(ip) and os.path.isfile(ap)):
        return []
    index = json.load(open(ip, encoding="utf-8"))
    al = json.load(open(ap, encoding="utf-8"))
    cams = cameras(index)
    dets = al["detections"]
    out = []
    for f in range(0, min(len(dets), len(index["frames"])), stride):
        per_cam = {c["id"]: [] for c in cams}
        for o in dets[f]:
            c = ALIAS.get(o["cls"], o["cls"])
            x, y = o.get("x", 0), o.get("y", 0)
            r = math.hypot(x, y)
            if c not in CLASSES or r >= NEAR or not plausible(o):
                continue
            for cam in cams:
                uv = project(cam, [x, y, o.get("h", 1.5) * 0.5])
                if uv is not None:
                    per_cam[cam["id"]].append((c, round(r, 1), uv))
                    break  # 一个物体只归第一路能看到的相机
        best = None
        for cid, objs in per_cam.items():
            kinds = {o[0] for o in objs}
            if not kinds:
                continue
            # 三类齐全优先，其次近处物体总数，其次最近距离
            score = (100 * len(kinds & set(CLASSES)) + 10 * len(objs)
                     - min(o[1] for o in objs))
            if best is None or score > best[0]:
                best = (score, cid, objs)
        if best is None:
            continue
        _, cid, objs = best
        kinds = {o[0] for o in objs}
        if len(kinds) < 2:
            continue
        out.append({"clip": os.path.basename(clip), "frame": f, "cam": cid,
                    "kinds": sorted(kinds), "n": len(objs),
                    "nearest": min(o[1] for o in objs),
                    "objs": [(o[0], o[1]) for o in objs],
                    "score": round(best[0], 1)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rows = []
    clips = sorted(glob.glob(os.path.join(a.root, "*")))
    for i, clip in enumerate(clips):
        if os.path.isdir(clip):
            rows.extend(scan_clip(clip, a.stride))
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(clips)} clips", flush=True)
    rows.sort(key=lambda r: (-r["score"], r["nearest"]))
    three = [r for r in rows if len(r["kinds"]) == 3]
    print(f"扫描 {len(clips)} 个片段，多类帧 {len(rows)} 个，三类齐全 {len(three)} 个", flush=True)
    for r in (three[:a.top] or rows[:a.top]):
        print(json.dumps(r, ensure_ascii=False), flush=True)
    if a.out:
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        json.dump({"n_clips": len(clips), "n_multi": len(rows), "n_three": len(three),
                   "top": (three[:a.top] or rows[:a.top])},
                  open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("saved", a.out, flush=True)


if __name__ == "__main__":
    main()
