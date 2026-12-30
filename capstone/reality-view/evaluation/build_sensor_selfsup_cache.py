"""Build RGB/LiDAR/CAN-only records for self-supervised SceneStudent training.

The builder reads sensor logs and detection tracks only.  It never loads a
teacher_scene zip and never reads a simulator reference image.  A later frame
is used as an additional observation target, which is valid self-supervision.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch

from scene_packet import CASES, measurements, plan, OUT
from geometry640_facades import envelopes
from scene_features import objects, road_features


def records():
    seen = set()
    for split, name, t in plan():
        if split == 'test' or (name, t) in seen:
            continue
        seen.add((name, t))
        yield ('val' if split == 'val' else 'train'), name, t


def make(name, t):
    scans, poses, _ = measurements(name, t, False)
    if len(scans) < 2:
        raise RuntimeError(f'{name} f{t} has no temporal context')
    # The input intentionally excludes the newest scan.  Its RGB/LiDAR return
    # is the held-out observation used in the photometric loss.
    old_scans, old_poses = scans[:-1], poses[:-1]
    old_blocks = envelopes(old_scans, old_poses)
    _, bx, rx = objects(old_scans, old_blocks)
    road_in = road_features(old_scans, old_poses)
    road_target = road_features(scans, poses)
    return dict(
        bx=torch.from_numpy(bx.astype('float32')),
        rx=torch.from_numpy(rx.astype('float32')),
        road_in=torch.from_numpy(road_in.astype('uint8')),
        road_target=torch.from_numpy(road_target.astype('uint8')),
        meta=dict(clip=name, frame=int(t), n_scans=len(scans),
                  objects=int(len(bx)), roofs=int(len(rx))),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=OUT/'sensor_selfsup')
    ap.add_argument('--limit', type=int, default=0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    index = {'version': 'sensor-selfsup-v1', 'train': [], 'val': []}
    made = 0
    for split, name, t in records():
        if args.limit and made >= args.limit:
            break
        dst = args.out/f'{split}-{name}-f{t:03d}.pt'
        if not dst.exists():
            torch.save(make(name, t), dst)
        index[split].append(dict(file=dst.name, clip=name, frame=t))
        made += 1
        print(split, name, t, flush=True)
    (args.out/'index.json').write_text(json.dumps(index, indent=2))
    print({k: len(v) for k, v in index.items()}, flush=True)


if __name__ == '__main__':
    main()
