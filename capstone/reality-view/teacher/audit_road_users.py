"""Audit held-out road markings and per-class actor coverage across road clips."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

from eval_preservation import lane_contrast
from fit import psnr
from render import load_teacher
from track import moving_tracks


@torch.no_grad()
def audit(clip, name, stride=4):
    metadata = json.loads((clip / name / 'metrics.json').read_text(encoding='utf-8'))
    if 'class_aware' in metadata:
        policy = metadata['class_aware']
    else:
        labels = json.loads((clip / 'autolabel.json').read_text(encoding='utf-8'))
        policies = [value for value in (False, True) if len(moving_tracks(labels, promote_short=True, class_aware=value))
                    == metadata['n_moving_tracks']]
        if not policies:
            raise ValueError('Legacy checkpoint is incompatible with current track labels')
        policy = policies[0]
    gs, scene = load_teacher(clip, name=name, class_aware=policy)
    classes = ('vehicle', 'motorcycle', 'pedestrian')
    counts = {kind: sum(t['cls'] == kind for t in scene.tracks) for kind in classes}
    measures = []
    images = []
    owner = gs.params['owner']
    for frame, camera in scene.test_views[::stride]:
        alive = [i for i, t in enumerate(scene.tracks) if t['cls'] in classes and scene.track_pose(i, frame) is not None]
        feature = torch.stack([owner == i for i in alive], dim=-1).float() if alive else None
        rgb, _, _, _ = gs.render(frame, scene.viewmats[frame, camera], scene.K, scene.W, scene.H,
                                 scene.c2w[frame, camera], extra=feature)
        target = scene.images[frame, camera].float() / 255
        image = rgb[..., :3].clamp(0, 1)
        lanes = [lane_contrast(x, target, (.2, .61, .8, .92)) for x in (target, image)] if camera == 0 else None
        actors = []
        for j, idx in enumerate(alive):
            mass = rgb[..., 3 + j]
            core = mass > .3
            if int(core.sum()) < 30:
                continue
            y, x = core.nonzero().unbind(-1)
            roi = [max(0, int(x.min()) - 8), max(0, int(y.min()) - 8),
                   min(scene.W, int(x.max()) + 9), min(scene.H, int(y.max()) + 9)]
            actors.append(dict(id=scene.tracks[idx]['id'], index=idx, cls=scene.tracks[idx]['cls'], pixels=int(core.sum()), roi=roi,
                               core_psnr=psnr(image[core], target[core])))
        measures.append(dict(frame=frame, camera=camera, psnr=psnr(image, target), lanes=lanes, actors=actors))
        if camera == 0 and len(images) < 3:
            images.append((frame, target, image))
    report = dict(clip=clip.name, teacher=name, class_aware=policy, track_counts=counts,
                  stride=stride, scope='Held-out onboard views. Actor cores come from teacher contribution and cannot certify missing actors.', views=measures)
    thumbnails = [(f'{clip.name} / frame {frame}', [Image.fromarray(x.mul(255).byte().cpu().numpy()) for x in (target, pred)])
                  for frame, target, pred in images]
    return report, thumbnails


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', nargs=2, action='append', required=True, metavar=('CLIP', 'TEACHER'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    reports, failures, images = [], [], []
    for path, name in args.case:
        try:
            report, views = audit(Path(path), name)
            reports.append(report)
            images.extend(views)
            print(report['clip'], report['track_counts'], len(report['views']), 'held-out views', flush=True)
        except ValueError as error:
            failures.append(dict(clip=path, teacher=name, error=str(error)))
            print(path, error, flush=True)
    args.out.with_suffix('.json').write_text(json.dumps(dict(cases=reports, failures=failures), indent=2), encoding='utf-8')
    if images:
        panel = Image.new('RGB', (960, 25 + len(images) * 310), '#181818')
        draw = ImageDraw.Draw(panel)
        draw.text((8, 6), 'Held-out logged RGB', fill='white')
        draw.text((488, 6), 'Gaussian reconstruction', fill='white')
        for row, (label, pair) in enumerate(images):
            y = 25 + row * 310
            draw.text((8, y + 4), label, fill='white')
            for col, image in enumerate(pair):
                panel.paste(image.resize((480, 288)), (col * 480, y + 22))
        panel.save(args.out.with_suffix('.jpg'), quality=93)
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
