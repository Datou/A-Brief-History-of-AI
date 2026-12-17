"""Check lane contrast and visible vehicle coverage across paired teacher renders."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ab_cars import c2e_of, speckle_detail
from eval_appearance import reference_views
from render import load_teacher
from scene import ego_to_w0, intrinsics


def vehicle_parameters(clip, source, candidate):
    a, b = (torch.load(clip / name / 'gaussians.pt', map_location='cpu', weights_only=True)
            for name in (source, candidate))
    torch.testing.assert_close(a['owner'], b['owner'], rtol=0, atol=0)
    dynamic = a['owner'] >= 0
    for key, value in a.items():
        if key in ('means', 'quats', 'scales', 'opacities', 'colors'):
            torch.testing.assert_close(value[dynamic], b[key][dynamic], rtol=0, atol=0)
        elif key != 'owner':
            torch.testing.assert_close(value, b[key], rtol=0, atol=0, equal_nan=True)
    if (clip / source / 'sky.pt').read_bytes() != (clip / candidate / 'sky.pt').read_bytes():
        raise ValueError('Sky checkpoint changed')
    return int(dynamic.sum())


def lane_contrast(rgb, target, roi):
    """Contrast of bright neutral marks relative to pavement a few pixels to each side."""
    reference = target.mean(-1)
    luminance = rgb.mean(-1)
    height, width = reference.shape
    x0, y0, x1, y1 = roi
    region = (slice(round(y0 * height), round(y1 * height)), slice(round(x0 * width), round(x1 * width)))
    dx = max(3, round(width / 95))
    def contrast(image):
        return image - .5 * (image.roll(dx, dims=1) + image.roll(-dx, dims=1))
    saturation = target.amax(-1) - target.amin(-1)
    paint = (reference > .6) & (contrast(reference) > .15) & (saturation < .16)
    chosen = paint[region]
    if chosen.sum() < 12:
        return None
    return {'pixels': int(chosen.sum()), 'contrast': float(contrast(luminance)[region][chosen].mean())}


@torch.no_grad()
def inspect(gs, scene, frame, c2w, k, width, height, rasterize_mode):
    alive = [i for i, t in enumerate(scene.tracks)
             if t.get('cls') in ('vehicle', 'motorcycle') and scene.track_pose(i, frame) is not None]
    owners = gs.params['owner']
    vehicle = torch.stack([owners == i for i in alive], dim=-1).float() if alive else None
    rgb, _, _, _ = gs.render(frame, torch.linalg.inv(c2w), k, width, height, c2w=c2w, extra=vehicle,
                              rasterize_mode=rasterize_mode)
    mass = rgb[..., 3:].sum(dim=(0, 1)).tolist()
    return rgb[..., :3].clamp(0, 1), dict(zip(alive, mass))


@torch.no_grad()
def evaluate(clip, source, variants, reference):
    examples, reports = {}, {}
    for label, checkpoint in [('control', source), *variants]:
        if checkpoint == source and examples:
            mode = 'antialiased'
        else:
            mode = 'classic'
        protected = vehicle_parameters(clip, source, checkpoint)
        gs, scene = load_teacher(clip, name=checkpoint)
        rows = {}
        for frame, camera in scene.test_views[::4]:
            c2w = scene.c2w[frame, camera]
            rgb, vehicles = inspect(gs, scene, frame, c2w, scene.K, scene.W, scene.H, mode)
            target = scene.images[frame, camera].float() / 255
            lane = lane_contrast(rgb, target, (.20, .61, .80, .92)) if camera == 0 else None
            rows[f'log-{frame}-{camera}'] = {'vehicles': vehicles, 'lane': lane}

        if reference:
            orbit = [v for v in reference_views(scene, reference)
                     if v['az'] == 0 and v['dist'] == 16 and v['el'] in (25, 45, 65)]
        else:
            orbit = [dict(frame=104, az=0, el=el, dist=dist, lookAhead=ahead, lookH=.7, fov=60, w=640, h=320)
                     for el, dist, ahead in [(10, 10, 18), (25, 16, 10), (45, 16, 10)]]
        for v in orbit:
            frame, width, height = v['frame'], v['w'], v['h']
            local, _ = c2e_of(v['az'], v['el'], v['dist'], v.get('lookX', 0), v['lookAhead'], v['fov'])
            local[2, 3] += v['lookH'] - .7
            c2w = torch.as_tensor(ego_to_w0(scene.poses[frame]) @ local, device=gs.dev, dtype=torch.float32)
            k = torch.as_tensor(intrinsics(width, height, v['fov']), device=gs.dev)
            rgb, vehicles = inspect(gs, scene, frame, c2w, k, width, height, mode)
            lane = None
            wall = None
            if reference:
                with Image.open(reference / v['img']) as image:
                    target = torch.as_tensor(np.array(image.convert('RGB')), device=gs.dev).float() / 255
                lane = lane_contrast(rgb, target, (.29, .39, .47, .93))
            else:
                wall = speckle_detail(rgb.cpu().numpy())
            rows[f"orbit-{frame}-{v['el']}"] = {'vehicles': vehicles, 'lane': lane, 'speckle_proxy': wall}

        if label == 'control':
            examples = rows
        checked = [(key, actor, mass, rows[key]['vehicles'][actor])
                   for key, row in examples.items() for actor, mass in row['vehicles'].items() if mass >= 25]
        lane_by_type = {}
        for kind in ('log', 'orbit'):
            lane = [(row, examples[k]['lane']['contrast']) for k, row in rows.items()
                    if k.startswith(kind) and row['lane'] is not None]
            lane_by_type[kind] = {'views': len(lane), 'contrast_delta': float(np.mean(
                [r['lane']['contrast'] - baseline for r, baseline in lane])) if lane else None}
        reports[label] = {'checkpoint': checkpoint, 'rasterize_mode': mode,
                          'frozen_dynamic_gaussians': protected, 'track_view_pairs': len(checked),
                          'vehicle_mass_min_ratio': min((actual / base for _, _, base, actual in checked), default=None),
                          'dropped_below_90pct': [[key, actor, actual / base] for key, actor, base, actual in checked
                                                   if actual < .9 * base],
                          'lane': lane_by_type, 'views': rows}
        print(label, 'vehicle pairs', len(checked), 'lane contrast', lane_by_type, flush=True)
        del gs, scene
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('clip', type=Path)
    parser.add_argument('--source', required=True)
    parser.add_argument('--candidate', nargs=2, action='append', required=True, metavar=('LABEL', 'CHECKPOINT'))
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(args.clip, args.source, args.candidate, args.reference)
    args.out.write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
