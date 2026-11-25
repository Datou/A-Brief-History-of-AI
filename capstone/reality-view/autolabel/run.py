"""对一个或多个片段跑完整自动标注，写 <片段>/autolabel.json。

流程（两轮）：
  1. CAN 积分 + 雷达 ICP → 位姿 v1
  2. 逐帧检测（bev-v5 + 连通域 + 拟合框）→ 世界系 → 跟踪 → 离线平滑
  3. 用全部轨迹框剔除动态/物体点，重跑 ICP → 位姿 v2；检测换到 v2 世界系重新跟踪与平滑
只读片段日志本身，不读 _audit_labels.json。

用法: python run.py <片段目录或根目录> [--skip-done]
"""
import argparse
import json
import os
import time

import numpy as np

from clip import Clip, apply_se2
from detect import Detector
from persistence import Persistence
from poses import lidar_odometry
from track import associate, boxes_at, points_in_boxes, refine, to_world


def autolabel(clip, det, verbose=False):
    t0 = time.time()
    dt = 1.0 / clip.hz
    # 第一轮只用来把检测放进世界系做跟踪：粗配准够用（冒烟片段实测 ATE 4.8 cm，14 s）
    poses1, can_poses, st1 = lidar_odometry(clip, voxel=0.5, window=5)
    dets = [det.detect(clip, i)[0] for i in range(clip.n)]
    tracks = refine(associate(to_world(dets, poses1), dt), poses1, clip.n, dt, clip.lidar["mountAhead"])

    def exclude(i, pts, poses=poses1, tracks=tracks):
        b = boxes_at(tracks, i)
        if not b:
            return np.zeros(len(pts), bool)
        return points_in_boxes(apply_se2(poses[i], pts[:, :2]), pts[:, 2], b, margin=0.5)

    # 第二轮给教师用：0.4 m 体素、6 帧窗口（ATE 2.6 cm，21 s；0.25/10 是 1.0 cm 但 53 s）
    poses2, _, st2 = lidar_odometry(clip, exclude=exclude, voxel=0.4, window=6)
    tracks = refine(associate(to_world(dets, poses2), dt), poses2, clip.n, dt, clip.lidar["mountAhead"])
    # 运动判定的最后一道关：占据持续性。真在动的物体不会长时间占着同一片地；
    # 一直被占据的位置是静态物体（随视角变形的团块看起来在"滑"，但它踩着的地方始终有东西）。
    pers = Persistence(clip, poses2)
    for t in tracks:
        t["persistence"] = round(pers.track_score(t), 3)
        if t["moving"] and (t["persistence"] > 0.5 or len(t["frames"]) < 8):
            t["moving"] = False
            t["demoted"] = True
    out = {
        "version": 1, "frame": "W0 = ego frame of frame 0; pose = (x, y, yaw) maps ego_i -> W0; yaw CCW",
        "poses": poses2.round(4).tolist(), "can_poses": can_poses.round(4).tolist(),
        "icp_fitness": st2["fitness"].round(3).tolist(),
        "tracks": tracks,
        "detections": [[{k: (round(v, 3) if isinstance(v, float) else v) for k, v in d.items()} for d in fr] for fr in dets],
        "seconds": round(time.time() - t0, 1),
    }
    if verbose:
        mv = sum(t["moving"] for t in tracks)
        print(f"{clip.dir}: {len(tracks)} 条轨迹（运动 {mv}），ICP 回退 {int((st2['fitness'] < 0).sum())} 帧，{out['seconds']} s")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--skip-done", action="store_true")
    ap.add_argument("--prefix", default=None, help="只处理名字以此开头的片段，逗号分隔")
    ap.add_argument("--shard", default="0/1", help="k/n：多进程并行时只处理第 k 份")
    a = ap.parse_args()
    if os.path.isfile(os.path.join(a.path, "index.json")):
        clips = [a.path]
    else:
        pre = a.prefix.split(",") if a.prefix else None
        clips = [os.path.join(a.path, d) for d in sorted(os.listdir(a.path))
                 if os.path.isfile(os.path.join(a.path, d, "index.json")) and (not pre or any(d.startswith(p) for p in pre))]
    k, n = map(int, a.shard.split("/"))
    clips = clips[k::n]
    det = Detector()
    for d in clips:
        dst = os.path.join(d, "autolabel.json")
        if a.skip_done and os.path.isfile(dst):
            continue
        # 先看 index.json 的帧数再建 Clip：0 帧片段（出发即撞车）的 ranges.bin 是空文件，mmap 会直接抛错
        with open(os.path.join(d, "index.json"), encoding="utf-8") as f:
            if len(json.load(f)["frames"]) < 60:    # 撞车截断的短片段不进训练（data.py 的 MIN_FRAMES 同值）
                continue
        clip = Clip(d)
        res = autolabel(clip, det, verbose=True)
        with open(dst, "w", encoding="utf-8") as f:
            json.dump(res, f)


if __name__ == "__main__":
    main()
