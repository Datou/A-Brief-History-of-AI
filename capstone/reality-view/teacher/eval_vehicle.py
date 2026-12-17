"""Compare a refined vehicle on held-out logs and an existing registered orbit capture."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F

from ab_cars import c2e_of
from eval_appearance import reference_views
from eval_preservation import lane_contrast
from fit import psnr
from refine_vehicle import edge_error
from render import load_teacher
from scene import ego_to_w0, intrinsics


def verify_isolation(clip, source, candidate, track):
    before, after = (torch.load(clip / name / 'gaussians.pt', map_location='cpu', weights_only=True)
                     for name in (source, candidate))
    fixed = before['owner'] != track
    if before.keys() != after.keys():
        raise ValueError('Checkpoint fields differ')
    for key in before:
        a, b = before[key], after[key]
        if key in ('means', 'quats', 'scales', 'opacities', 'colors'):
            a, b = a[fixed], b[fixed]
        elif key == 'pose_delta':
            other = torch.arange(len(a)) != track
            a, b = a[other], b[other]
        torch.testing.assert_close(a, b, rtol=0, atol=0, equal_nan=True)
    if (clip / source / 'sky.pt').read_bytes() != (clip / candidate / 'sky.pt').read_bytes():
        raise ValueError('Sky checkpoint changed')
    return int(fixed.sum())


def image(rgb):
    return Image.fromarray(rgb.clamp(0, 1).mul(255).byte().cpu().numpy())


def render(gs, frame, c2w, k, w, h, track):
    feature = (gs.params['owner'] == track).float()[:, None]
    output, _, _, _ = gs.render(frame, torch.linalg.inv(c2w), k, w, h, c2w, extra=feature)
    return output[..., :3].clamp(0, 1), output[..., 3]


def vehicle_roi(mass, pad=9):
    y, x = (mass > .08).nonzero().unbind(-1)
    if not len(x):
        raise ValueError('Vehicle absent from control view')
    h, w = mass.shape
    return (max(0, int(x.min()) - pad), max(0, int(y.min()) - pad),
            min(w, int(x.max()) + 1 + pad), min(h, int(y.max()) + 1 + pad))


@torch.no_grad()
def evaluate(clip, source, candidate, reference, frame, output):
    record = json.loads((clip / candidate / 'vehicle_refinement.json').read_text(encoding='utf-8'))
    if record['source'] != source:
        raise ValueError('Evaluation source differs from the logged training source')
    track = record['track_index']
    protected = verify_isolation(clip, source, candidate, track)
    policy = record.get('class_aware', False)
    baseline, scene = load_teacher(clip, name=source, class_aware=policy)
    updated, _ = load_teacher(clip, name=candidate, class_aware=policy)
    if scene.tracks[track]['id'] != record['track_id']:
        raise ValueError('Stored vehicle does not match the log')

    show, orbit = [], []
    views = reference_views(scene, reference) if reference else [
        dict(frame=frame, az=0, el=angle, dist=16, lookAhead=10, lookX=2, lookH=.7,
             fov=60, w=512, h=288) for angle in (10, 25, 45, 65)]
    for v in views:
        if v['frame'] != frame or v['az'] != 0 or v['dist'] != 16 or v['el'] not in (10, 25, 45, 65):
            continue
        w, h = v['w'], v['h']
        local, _ = c2e_of(v['az'], v['el'], v['dist'], v.get('lookX', 0), v['lookAhead'], v['fov'])
        local[2, 3] += v['lookH'] - .7
        c2w = torch.as_tensor(ego_to_w0(scene.poses[frame]) @ local, device=baseline.dev, dtype=torch.float32)
        k = torch.as_tensor(intrinsics(w, h, v['fov']), device=baseline.dev)
        a, mass_a = render(baseline, frame, c2w, k, w, h, track)
        b, mass_b = render(updated, frame, c2w, k, w, h, track)
        if (mass_a > .08).sum() < 30:
            continue
        target = None
        if reference:
            with Image.open(reference / v['img']) as ref:
                target = torch.as_tensor(np.array(ref.convert('RGB')), device=baseline.dev).float() / 255
        roi = vehicle_roi(mass_a)
        x0, y0, x1, y1 = roi
        crop = (slice(y0, y1), slice(x0, x1))
        weights = torch.ones_like(mass_a[crop])
        influence = torch.maximum(mass_a, mass_b)
        outside = F.max_pool2d(influence[None, None], 5, 1, 2)[0, 0] < .001
        lane = [lane_contrast(rgb, target, (.29, .39, .47, .93)) for rgb in (a, b)] if reference else [None, None]
        orbit.append(dict(elevation=v['el'], roi=roi,
                          roi_psnr=[psnr(rgb[crop], target[crop]) for rgb in (a, b)] if reference else None,
                          roi_edge_mae=[float(edge_error(rgb[crop], target[crop], weights)) for rgb in (a, b)] if reference else None,
                          vehicle_coverage_ratio=float(mass_b.sum() / mass_a.sum()),
                          outside_mae=float((a[outside] - b[outside]).abs().mean()) if outside.any() else None,
                          lane_contrast=[x['contrast'] if x is not None else None for x in lane]))
        if reference:
            target_image = image(target).crop(roi)
        else:
            target_image = Image.new('RGB', (180, 60), '#181818')
            ImageDraw.Draw(target_image).text((5, 20), 'No registered reference', fill='white')
        show.append((f'Orbit {frame} / {v["el"]} deg', [target_image, image(a).crop(roi), image(b).crop(roi)]))

    for row in record['heldout']:
        i, c = row['frame'], row['camera']
        w, h, c2w, k = scene.W, scene.H, scene.c2w[i, c], scene.K
        a, mass = render(baseline, i, c2w, k, w, h, track)
        b, _ = render(updated, i, c2w, k, w, h, track)
        roi = vehicle_roi(mass)
        target = scene.images[i, c].float() / 255
        show.append((f'Held-out onboard {i} / cam {c}', [image(rgb).crop(roi) for rgb in (target, a, b)]))

    metrics = dict(track_id=record['track_id'], frozen_nontarget_gaussians=protected, orbit=orbit,
                   heldout=record['heldout'])
    output.with_suffix('.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    w, h = 255, 154
    panel = Image.new('RGB', (w * 3, 27 + len(show) * h), '#181818')
    draw = ImageDraw.Draw(panel)
    for index, text in enumerate(('Observed / reference', 'Starting teacher', 'Vehicle refinement')):
        draw.text((index * w + 7, 6), text, fill='white')
    for row, (label, images) in enumerate(show):
        y = 27 + row * h
        draw.text((7, y + 4), label, fill='white')
        for col, crop in enumerate(images):
            scale = min((w - 14) / crop.width, (h - 24) / crop.height)
            crop = crop.resize((max(1, round(crop.width * scale)), max(1, round(crop.height * scale))), Image.Resampling.NEAREST)
            panel.paste(crop, (col * w + 7, y + 20))
    panel.save(output)
    print(json.dumps(metrics, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('clip', type=Path)
    parser.add_argument('--source', required=True)
    parser.add_argument('--candidate', required=True)
    parser.add_argument('--frame', required=True, type=int)
    parser.add_argument('--reference', type=Path, help='Optional registered orbit evaluation images')
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    evaluate(args.clip, args.source, args.candidate, args.reference, args.frame, args.out)


if __name__ == '__main__':
    main()
