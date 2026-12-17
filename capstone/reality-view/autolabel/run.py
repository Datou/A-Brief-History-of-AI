"""对一个或多个片段跑完整自动标注，写 <片段>/autolabel.json。

流程（两轮）：
  1. CAN 积分 + 雷达 ICP → 位姿 v1
  2. 逐帧检测（bev-v5 + 连通域 + 拟合框）→ 世界系 → 跟踪 → 离线平滑
  3. 用全部轨迹框剔除动态/物体点，重跑 ICP → 位姿 v2；检测换到 v2 世界系重新跟踪与平滑
只读片段日志本身，不读 _audit_labels.json。

用法: python run.py <片段目录或根目录> [--skip-done]
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

from clip import Clip, apply_se2
from detect import Detector, DETECTION_REVISION, LABEL_REVISION
from completion import extend_supported
from persistence import Persistence
from posegraph import pose_graph
from track import TRACKING_REVISION, boxes_at, build_tracks, points_in_boxes
TRACKING_HASH = hashlib.sha256(Path(__file__).with_name('track.py').read_bytes()).hexdigest()
DETECTION_HASH = hashlib.sha256(Path(__file__).with_name('detect.py').read_bytes()).hexdigest()


def detect_clip(clip, det, verbose):
    # Detections depend on sensors/weights, not the subsequently fitted poses.
    # Resume long runs without accepting stale predictions after a code/data/
    # weight change. A partial cache is never presented as autolabel.json.
    signature = dict(revision=DETECTION_REVISION, source_hash=DETECTION_HASH,
                     files={os.path.abspath(p): [os.stat(p).st_size, os.stat(p).st_mtime_ns]
                            for p in (os.path.join(clip.dir, 'index.json'), os.path.join(clip.dir, 'ranges.bin'), det.ckpt)})
    path = os.path.join(clip.dir, 'autolabel_detections.json')
    dets = []
    devices = {det.dev}
    if os.path.isfile(path):
        with open(path, encoding='utf-8') as f:
            cache = json.load(f)
        cached_signature = dict(cache['signature'])
        previous_device = cached_signature.pop('device', None)
        if cached_signature == signature:
            dets = cache['detections']
            devices.update(cache.get('devices', [previous_device] if previous_device else []))
            if len(dets) > clip.n:
                raise ValueError(f'Detection cache longer than clip: {path}')
    for i in range(len(dets), clip.n):
        dets.append(det.detect(clip, i)[0])
        if (i + 1) % 25 == 0 or i + 1 == clip.n:
            with open(path + '.tmp', 'w', encoding='utf-8') as f:
                json.dump(dict(signature=signature, devices=sorted(devices), detections=dets), f)
            os.replace(path + '.tmp', path)
            if verbose:
                print(f'{clip.dir}: 检测 {i + 1}/{clip.n}', flush=True)
    return dets


def autolabel(clip, det, verbose=False):
    t0 = time.time()
    dt = 1.0 / clip.hz
    if verbose:
        print(f'{clip.dir}: 位姿初估 {clip.n} 帧', flush=True)
    # 位姿：CAN + 多跨度激光雷达配准的位姿图（posegraph.py）。逐帧 scan-to-map ICP 在开阔路段沿前进方向滑：
    # 审计片段上小镇 ATE 108-143 cm、高速 4-20 m；位姿图把小镇降到 4-7 cm、城市 1 cm，高速 1.1-1.6 m（仍待改进）。
    poses1, can_poses, st1 = pose_graph(clip)
    if verbose:
        print(f'{clip.dir}: 传感器检测', flush=True)
    dets = detect_clip(clip, det, verbose)
    tracks = build_tracks(dets, poses1, dt, clip.lidar["mountAhead"])

    def exclude(i, pts, poses=poses1, tracks=tracks):
        b = boxes_at(tracks, i)
        if not b:
            return np.zeros(len(pts), bool)
        return points_in_boxes(apply_se2(poses[i], pts[:, :2]), pts[:, 2], b, margin=0.5)

    # 第二轮：剔除动态物体点后再解一次，用第一轮结果做初值
    if verbose:
        print(f'{clip.dir}: 去动态点后位姿复核', flush=True)
    poses2, _, st2 = pose_graph(clip, exclude=exclude, init=poses1)
    tracks = build_tracks(dets, poses2, dt, clip.lidar["mountAhead"])
    tracks = extend_supported(tracks, clip, poses2)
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
        "label_revision": LABEL_REVISION,
        "tracking_revision": TRACKING_REVISION,
        "tracking_source_hash": TRACKING_HASH,
        "detection_revision": DETECTION_REVISION,
        "detection_source_hash": DETECTION_HASH,
        "detector": {"weights": det.ckpt, "device": det.dev},
        "poses": poses2.round(4).tolist(), "can_poses": can_poses.round(4).tolist(),
        "pose_graph": st2,
        "tracks": tracks,
        "detections": [[{k: (round(v, 3) if isinstance(v, float) else v) for k, v in d.items()} for d in fr] for fr in dets],
        "seconds": round(time.time() - t0, 1),
    }
    if verbose:
        mv = sum(t["moving"] for t in tracks)
        print(f"{clip.dir}: {len(tracks)} 条轨迹（运动 {mv}），位姿图 {st2['edges']} 条边、比例误差 {st2['scale_err'] * 100:+.2f}%，{out['seconds']} s", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--skip-done", action="store_true")
    ap.add_argument("--prefix", default=None, help="只处理名字以此开头的片段，逗号分隔")
    ap.add_argument("--shard", default="0/1", help="k/n：多进程并行时只处理第 k 份")
    ap.add_argument("--threads", type=int, default=4, help="PyTorch CPU线程；OMP_NUM_THREADS应在启动前设置")
    ap.add_argument("--device", choices=('cuda', 'cpu'), default='cuda', help='显存被其他任务占用时可用CPU完成标注')
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.threads)
    if os.path.isfile(os.path.join(a.path, "index.json")):
        clips = [a.path]
    else:
        pre = a.prefix.split(",") if a.prefix else None
        clips = [os.path.join(a.path, d) for d in sorted(os.listdir(a.path))
                 if os.path.isfile(os.path.join(a.path, d, "index.json")) and (not pre or any(d.startswith(p) for p in pre))]
    k, n = map(int, a.shard.split("/"))
    clips = clips[k::n]
    det = Detector(a.device)
    for d in clips:
        dst = os.path.join(d, "autolabel.json")
        if a.skip_done and os.path.isfile(dst):
            with open(dst, encoding="utf-8") as f:
                saved = json.load(f)
            if ("pose_graph" in saved and saved.get('label_revision') == LABEL_REVISION
                    and saved.get('tracking_revision') == TRACKING_REVISION):
                if (saved.get('tracking_source_hash') == TRACKING_HASH
                        and saved.get('detection_revision') == DETECTION_REVISION
                        and saved.get('detection_source_hash') == DETECTION_HASH):
                    continue
        # 先看 index.json 的帧数再建 Clip：0 帧片段（出发即撞车）的 ranges.bin 是空文件，mmap 会直接抛错
        with open(os.path.join(d, "index.json"), encoding="utf-8") as f:
            if len(json.load(f)["frames"]) < 60:    # 撞车截断的短片段不进训练（data.py 的 MIN_FRAMES 同值）
                continue
        clip = Clip(d)
        try:
            res = autolabel(clip, det, verbose=True)
        except Exception as e:            # 单个片段失败（如内存不足）记下来继续，不拖垮整个分片
            print(f"{d}: 失败 {type(e).__name__}: {e}", flush=True)
            continue
        with open(dst + '.tmp', "w", encoding="utf-8") as f:
            json.dump(res, f)
        os.replace(dst + '.tmp', dst)


if __name__ == "__main__":
    main()
