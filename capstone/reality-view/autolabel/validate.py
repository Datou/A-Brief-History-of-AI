"""自动标注验收：只在带 _audit_labels.json 的测试片段上运行（相当于人工标注的验证集）。
只出指标，不回写任何东西，训练/教师代码不 import 本文件。

指标：
  位姿：终点误差 / 路程（%）、ATE RMSE（m）、最大航向误差（°），并与纯 CAN 积分对照
  检测：BEV 旋转框 IoU 匹配下的 precision / recall（IoU 0.5 和 0.3），只统计 40 m 内、
        框内至少 10 个雷达回波的真值（看不见的不算漏检）
  跟踪：ID 切换数（同一真值物体先后被不同轨迹匹配的次数）

用法: python validate.py <片段目录或根目录> [--prefix te-,th-]
"""
import argparse
import json
import os

import numpy as np
from shapely.geometry import Polygon

from clip import Clip, apply_se2, inv_apply_se2, wrap
from track import boxes_at

CLS_MAP = {"motorcycle": "motorcycle"}   # 其余交通参与者都算 vehicle


def gt_to_w0(audit):
    """真值（仿真世界系 x,z,heading）→ W0（第 0 帧真值自车系）。"""
    e0 = audit[0]["ego"]
    h0, c0, s0 = e0["heading"], np.cos(e0["heading"]), np.sin(e0["heading"])

    def p(x, z):
        dx, dz = x - e0["x"], z - e0["z"]
        return np.array([dx * c0 + dz * s0, dx * s0 - dz * c0])

    def yaw(h):          # 物体前进方向在 W0 中的角度（从 +x 逆时针）
        return wrap(np.pi / 2 - (h - h0))

    ego = np.array([[*p(f["ego"]["x"], f["ego"]["z"]), wrap(-(f["ego"]["heading"] - h0))] for f in audit])
    objs = []
    for f in audit:
        fr = []
        for o in f["traffic"]:
            fr.append({"id": o["id"], "cls": CLS_MAP.get(o["type"], "vehicle"), "xy": p(o["x"], o["z"]), "yaw": yaw(o["heading"]),
                       "l": o["depth"], "w": o["width"], "h": o.get("height") or (1.7 if o.get("type") != "pedestrian" else 1.7)})
        for o in f["pedestrians"]:
            fr.append({"id": o["id"], "cls": "pedestrian", "xy": p(o["x"], o["z"]), "yaw": yaw(o["heading"]),
                       "l": o["depth"], "w": o["width"], "h": o.get("height") or (1.7 if o.get("type") != "pedestrian" else 1.7)})
        objs.append(fr)
    return ego, objs


def poly(x, y, yaw, l, w):
    c, s = np.cos(yaw), np.sin(yaw)
    pts = [(x + a * l / 2 * c - b * w / 2 * s, y + a * l / 2 * s + b * w / 2 * c) for a, b in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
    return Polygon(pts)


def iou(p, q):
    i = p.intersection(q).area
    return i / max(1e-9, p.area + q.area - i)


def visible_count(clip, i, ego_pose_true, o):
    """真值框内（自车系）雷达回波数。"""
    pts = clip.points(i)
    xy_e = inv_apply_se2(ego_pose_true, o["xy"][None])[0]
    yaw_e = o["yaw"] - ego_pose_true[2]
    c, s = np.cos(yaw_e), np.sin(yaw_e)
    dx, dy = pts[:, 0] - xy_e[0], pts[:, 1] - xy_e[1]
    u, v = dx * c + dy * s, -dx * s + dy * c
    return int(((np.abs(u) < o["l"] / 2 + 0.1) & (np.abs(v) < o["w"] / 2 + 0.1) & (pts[:, 2] > 0.2) & (pts[:, 2] < o["h"] + 0.2)).sum())


def evaluate(clip_dir):
    clip = Clip(clip_dir)
    with open(os.path.join(clip_dir, "_audit_labels.json"), encoding="utf-8") as f:
        audit = json.load(f)["frames"]
    with open(os.path.join(clip_dir, "autolabel.json"), encoding="utf-8") as f:
        al = json.load(f)
    ego, gt = gt_to_w0(audit)
    est, can = np.array(al["poses"]), np.array(al["can_poses"])
    path = np.linalg.norm(np.diff(ego[:, :2], axis=0), axis=1).sum()
    res = {"clip": os.path.basename(clip_dir), "path_m": round(float(path), 1)}
    for name, P in (("icp", est), ("can", can)):
        err = np.linalg.norm(P[:, :2] - ego[:, :2], axis=1)
        res[f"{name}_end_err_pct"] = round(float(100 * err[-1] / max(path, 1e-6)), 2)
        res[f"{name}_ate_m"] = round(float(np.sqrt((err ** 2).mean())), 3)
        res[f"{name}_max_yaw_deg"] = round(float(np.degrees(np.abs(wrap(P[:, 2] - ego[:, 2]))).max()), 2)

    tracks = al["tracks"]
    stats = {th: {"tp": 0, "fp": 0, "fn": 0} for th in (0.5, 0.3)}
    last_match, id_switch = {}, 0
    # 真值速度（中心差分），> 1 m/s 算运动物体 —— GS 教师真正依赖的是运动物体的框
    pos = [{o["id"]: o["xy"] for o in fr} for fr in gt]
    def gt_speed(i, oid):
        a, b = max(0, i - 1), min(clip.n - 1, i + 1)
        if oid in pos[a] and oid in pos[b] and b > a:
            return np.hypot(*(pos[b][oid] - pos[a][oid])) * clip.hz / (b - a)
        return 0.0
    mv = {"gt_tp": 0, "gt_fn": 0, "trk_tp": 0, "trk_fp": 0}
    for i in range(clip.n):
        G, care_not = [], []
        for o in gt[i]:
            # 只评 BEV 模型的 ±32 m 网格内、框内至少 10 个回波的真值；其余作为"不关心"区域：
            # 预测框落在它们上面既不算 TP 也不算 FP（KITTI/Waymo 的 don't-care 口径）
            xy_e = inv_apply_se2(ego[i], o["xy"][None])[0]
            if np.abs(xy_e).max() > 50:
                continue
            if np.abs(xy_e).max() > 31 or visible_count(clip, i, ego[i], o) < 10:
                care_not.append(poly(*o["xy"], o["yaw"], o["l"] + 0.5, o["w"] + 0.5))
                continue
            G.append(o)
        # 预测框：轨迹框在估计位姿下 → 估计自车系 → 用真值位姿放回 W0（只评检测，不让位姿误差混进来）
        D = []
        for t, x, y, yaw in boxes_at(tracks, i):
            xy_e = inv_apply_se2(est[i], np.array([[x, y]]))[0]
            xy_w = apply_se2(ego[i], xy_e[None])[0]
            D.append((t, poly(xy_w[0], xy_w[1], yaw - est[i][2] + ego[i][2], t["l"], t["w"])))
        Gp = [poly(*o["xy"], o["yaw"], o["l"], o["w"]) for o in G]
        for th in stats:
            used = set()
            for gi, g in enumerate(Gp):
                best, bj = th, None
                for dj, (t, d) in enumerate(D):
                    if dj in used or t["cls"] != G[gi]["cls"]:
                        continue
                    v = iou(g, d)
                    if v >= best:
                        best, bj = v, dj
                if bj is None:
                    stats[th]["fn"] += 1
                else:
                    used.add(bj)
                    stats[th]["tp"] += 1
                    if th == 0.3:
                        tid = D[bj][0]["id"]
                        if G[gi]["id"] in last_match and last_match[G[gi]["id"]] != tid:
                            id_switch += 1
                        last_match[G[gi]["id"]] = tid
            stats[th]["fp"] += sum(1 for dj, (t, d) in enumerate(D)
                                   if dj not in used and not any(d.intersects(q) for q in care_not))
        # 运动物体：真值召回（IoU≥0.3 有任一轨迹框，不要求轨迹被判为运动）+ "运动"轨迹的精度
        for gi, g in enumerate(Gp):
            if gt_speed(i, G[gi]["id"]) > 1.0:
                hit = any(iou(g, d) >= 0.3 for t, d in D)
                mv["gt_tp" if hit else "gt_fn"] += 1
        allg = Gp + care_not
        for t, d in D:
            if t["moving"]:
                mv["trk_tp" if any(iou(g, d) >= 0.3 for g in allg) else "trk_fp"] += 1
    for th, s in stats.items():
        res[f"P@{th}"] = round(s["tp"] / max(1, s["tp"] + s["fp"]), 3)
        res[f"R@{th}"] = round(s["tp"] / max(1, s["tp"] + s["fn"]), 3)
    res["moving_R@0.3"] = round(mv["gt_tp"] / max(1, mv["gt_tp"] + mv["gt_fn"]), 3)
    res["moving_trk_P@0.3"] = round(mv["trk_tp"] / max(1, mv["trk_tp"] + mv["trk_fp"]), 3)
    res["moving_gt"] = mv["gt_tp"] + mv["gt_fn"]
    res["id_switches"] = id_switch
    res["gt_visible"] = stats[0.5]["tp"] + stats[0.5]["fn"]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--prefix", default="te-,th-,smoke")
    a = ap.parse_args()
    if os.path.isfile(os.path.join(a.path, "index.json")):
        dirs = [a.path]
    else:
        pre = a.prefix.split(",")
        dirs = [os.path.join(a.path, d) for d in sorted(os.listdir(a.path)) if any(d.startswith(p) for p in pre)]
    rows = []
    for d in dirs:
        if not (os.path.isfile(os.path.join(d, "_audit_labels.json")) and os.path.isfile(os.path.join(d, "autolabel.json"))):
            continue
        r = evaluate(d)
        rows.append(r)
        print(json.dumps(r, ensure_ascii=False))
    if len(rows) > 1:
        keys = [k for k in rows[0] if k != "clip"]
        print("mean", json.dumps({k: round(float(np.mean([r[k] for r in rows])), 3) for k in keys}))


if __name__ == "__main__":
    main()
