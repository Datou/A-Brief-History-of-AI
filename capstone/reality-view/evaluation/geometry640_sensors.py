"""Build sensor-only intermediates. No simulator assets, poses, track files or labels."""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'unified'))
from causal_data import CausalClip, matrix
from clip import Clip
from fsd_views import orbit_camera

LOGS = Path('E:/reality-data/rgb-reviewed-20261207')
WORK = Path.home() / '.codex/data/reality-geometry640-20261227'
DEPTH = Path.home() / '.codex/data/reality-open-repros-20261211/models/depth-large'
CASES = {'tr-10206-town': (18, 41, 56, 76), 'tr-10207-city': (25, 41, 56, 76),
         'tr-queue-10300-city': (69,)}


def make_stream(name, frame, work=WORK):
    path = LOGS / name
    clip = Clip(path)
    dets = [json.loads((work / name / f'det-{i}.json').read_text()) for i in range(frame + 1)]
    return CausalClip(path, detections=dets + [[] for _ in range(clip.n - len(dets))],
                      stable_objects=True, merge_fragments=True)


def history(frame):
    return sorted({frame - lag for lag in (0, 2, 5, 9, 14, 20, 28, 39, 54, 70) if frame >= lag})


def rgb(clip, frame, cam):
    return cv2.imread(str(clip.image_path(frame, cam)))[:, :, ::-1].copy()


@torch.inference_mode()
def estimate(model, clip, frame):
    # DINOv2 patch grid. Aspect ratio matches the actual six camera images.
    inputs = np.stack([cv2.resize(rgb(clip, frame, j), (700, 420), interpolation=cv2.INTER_CUBIC)
                       for j in range(6)])
    x = torch.from_numpy(inputs).cuda().float() / 255
    x = (x - x.new_tensor([.485, .456, .406])) / x.new_tensor([.229, .224, .225])
    outs = []
    for batch in x.permute(0, 3, 1, 2).split(2):
        pred = model(batch.half()).predicted_depth.float()
        outs.append(torch.nn.functional.interpolate(pred[:, None], (288, 480), mode='bicubic',
                                                    align_corners=False)[:, 0])
    depth = torch.cat(outs)
    if not torch.isfinite(depth).all():
        raise ValueError('Invalid depth')
    return depth.cpu().numpy().astype(np.float16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', type=Path, default=WORK)
    ap.add_argument('--depth-model', type=Path, default=DEPTH)
    ap.add_argument('--clips', nargs='+', default=list(CASES))
    args = ap.parse_args()
    torch.set_num_threads(4)
    from detect import Detector
    detector = Detector()
    for name in args.clips:
        folder = args.work / name
        folder.mkdir(parents=True, exist_ok=True)
        clip = Clip(LOGS / name)
        for t in range(max(CASES[name]) + 1):
            path = folder / f'det-{t}.json'
            if not path.exists():
                detections, _ = detector.detect(clip, t)
                path.write_text(json.dumps(detections, default=float))
        print('Detected', name, flush=True)
    del detector
    from transformers import AutoModelForDepthEstimation
    model = AutoModelForDepthEstimation.from_pretrained(args.depth_model, local_files_only=True,
                                                       dtype=torch.float16).cuda().eval()
    for name in args.clips:
        clip = Clip(LOGS / name)
        for t in sorted({i for frame in CASES[name] for i in history(frame)}, reverse=True):
            path = args.work / name / f'inverse-{t}.npy'
            if not path.exists():
                inv = estimate(model, clip, t)
                np.save(path, inv)
                print(name, t, float(inv.min()), float(inv.max()), flush=True)


if __name__ == '__main__':
    main()
