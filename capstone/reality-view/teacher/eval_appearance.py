"""Compare a refined teacher with its source on identical held-out views."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

from ab_cars import c2e_of
from fit import psnr
from render import load_teacher
from scene import ego_to_w0, intrinsics


def check_checkpoints(clip, source, candidate):
    a, b = (torch.load(clip / name / 'gaussians.pt', map_location='cpu', weights_only=True)
            for name in (source, candidate))
    if a.keys() != b.keys() or any(not torch.equal(a[k], b[k]) for k in a if k != 'colors'):
        raise ValueError('Gaussian geometry, opacity, ownership or metadata changed')
    if not torch.equal(a['colors'][a['owner'] >= 0], b['colors'][b['owner'] >= 0]):
        raise ValueError('Dynamic color changed')
    if (clip / source / 'sky.pt').read_bytes() != (clip / candidate / 'sky.pt').read_bytes():
        raise ValueError('Sky changed')
    return int((a['colors'] != b['colors']).any(-1).sum())


def reference_views(scene, root):
    log = json.loads((root / 'index.json').read_text(encoding='utf-8'))
    original = scene.clip.idx
    if log['calib'] != original['calib'] or log['frames'] != original['frames']:
        raise ValueError('Reference capture does not match the logged calibration and episode')
    views = json.loads((root / '_gt.json').read_text(encoding='utf-8'))['views']
    for frame in {v['frame'] for v in views}:
        for camera, path in enumerate(log['frames'][frame]['imgs']):
            logged = Path(scene.clip.image_path(frame, camera)).read_bytes()
            if logged != (root / path).read_bytes():
                raise ValueError(f'Reference RGB does not match logged frame {frame}, camera {camera}')
    return views


@torch.no_grad()
def evaluate(gs, scene, views, reference, show, rasterize_mode='classic'):
    cameras = []
    for frame, camera in scene.test_views:
        rgb, _, _, _ = gs.render(frame, scene.viewmats[frame, camera], scene.K, scene.W, scene.H,
                                 c2w=scene.c2w[frame, camera], rasterize_mode=rasterize_mode)
        cameras.append(psnr(rgb.clamp(0, 1), scene.images[frame, camera].float() / 255))

    images, scores = {}, []
    for idx, v in enumerate(views):
        frame, width, height = v['frame'], v['w'], v['h']
        c2e, _ = c2e_of(v['az'], v['el'], v['dist'], v.get('lookX', 0), v['lookAhead'], v['fov'])
        c2e[2, 3] += v['lookH'] - 0.7
        c2w = torch.as_tensor(ego_to_w0(scene.poses[frame]) @ c2e, device=gs.dev, dtype=torch.float32)
        K = torch.as_tensor(intrinsics(width, height, v['fov']), device=gs.dev)
        rgb, _, _, _ = gs.render(frame, torch.linalg.inv(c2w), K, width, height, c2w=c2w,
                                 rasterize_mode=rasterize_mode)
        rgb = rgb.clamp(0, 1)
        if idx in show:
            images[idx] = Image.fromarray(rgb.mul(255).byte().cpu().numpy())
        if reference:
            with Image.open(reference / v['img']) as file:
                target = torch.as_tensor(np.array(file.convert('RGB')), device=gs.dev).float() / 255
            lower = slice(height // 3, None)
            luma, target_luma = rgb.mean(-1)[lower], target.mean(-1)[lower]
            sat = (rgb.amax(-1) - rgb.amin(-1))[lower]
            target_sat = (target.amax(-1) - target.amin(-1))[lower]
            white_error = (luma > 0.60) & (sat < 0.16) & (luma - target_luma > 0.15)
            chroma_error = (sat - target_sat > 0.14) & (target_sat < 0.15)
            scores.append(dict(psnr=psnr(rgb, target), white=float(white_error.float().mean()),
                               chroma=float(chroma_error.float().mean())))
    print(f'Held-out cameras: {np.mean(cameras):.3f} dB, {len(cameras)} images', flush=True)
    return np.mean(cameras).item(), images, scores


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('clip', type=Path)
    ap.add_argument('--source', required=True)
    comparison = ap.add_mutually_exclusive_group(required=True)
    comparison.add_argument('--candidate')
    comparison.add_argument('--antialiased', action='store_true', help='Render both arms from the same checkpoint')
    ap.add_argument('--reference', type=Path)
    ap.add_argument('--class-aware', action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument('--refit', action='store_true', help='Compare separate fits that can change Gaussian geometry')
    ap.add_argument('--out', required=True, type=Path)
    a = ap.parse_args()
    if a.antialiased and a.refit:
        ap.error('--refit requires two checkpoints')
    if a.antialiased:
        a.candidate = a.source
    changed = None if a.refit else check_checkpoints(a.clip, a.source, a.candidate)
    gs, sc = load_teacher(a.clip, name=a.source, class_aware=a.class_aware)
    if a.reference:
        views = reference_views(sc, a.reference)
        show = [i for i, v in enumerate(views) if v['az'] == 0 and v['el'] in (25, 45, 65) and v['dist'] == 16]
    else:
        views = [dict(frame=f, az=0, el=el, dist=dist, lookX=x, lookAhead=y, lookH=0.7, fov=60, w=640, h=320)
                 for f, el, dist, x, y in [(44, 25, 16, 0, 10), (44, 50, 16, 0, 10), (104, 12, 14, 6.6, 25),
                                          (104, 10, 10, 0, 18), (104, 45, 16, 0, 10)]]
        show = list(range(len(views)))
    baseline, b_images, b_scores = evaluate(gs, sc, views, a.reference, show)
    if not a.antialiased:
        del gs, sc
        gs, sc = load_teacher(a.clip, name=a.candidate, class_aware=a.class_aware)
    modes = ['classic', 'antialiased' if a.antialiased else 'classic']
    candidate, c_images, c_scores = evaluate(gs, sc, views, a.reference, show, modes[1])

    width, height = views[show[0]]['w'], views[show[0]]['h']
    panel = Image.new('RGB', (width * (3 if a.reference else 2), 32 + len(show) * (height + 22)), '#191919')
    draw = ImageDraw.Draw(panel)
    titles = ['A: classic', 'B: antialiased'] if a.antialiased else ['A', 'B']
    for col, title in enumerate(titles + (['Reference'] if a.reference else [])):
        draw.text((col * width + 8, 8), title, fill='white')
    for row, idx in enumerate(show):
        v = views[idx]
        y = 32 + row * (height + 22)
        draw.text((8, y), f"Frame {v['frame']} / elevation {v['el']} deg / distance {v['dist']} m", fill='white')
        panel.paste(b_images[idx], (0, y + 22))
        panel.paste(c_images[idx], (width, y + 22))
        if a.reference:
            with Image.open(a.reference / v['img']) as file:
                panel.paste(file, (width * 2, y + 22))
    report = dict(mapping={'A': a.source, 'B': a.candidate}, rasterize_modes=modes, changed_color_count=changed,
                  heldout_camera_psnr=[baseline, candidate], heldout_camera_count=len(sc.test_views))
    if a.reference:
        report['orbit'] = {}
        for name, chosen in [('low', [i for i, v in enumerate(views) if v['el'] < 45]),
                             ('high', [i for i, v in enumerate(views) if v['el'] >= 45])]:
            report['orbit'][name] = dict(n=len(chosen), **{
                key: [float(np.mean([scores[i][key] for i in chosen])) for scores in (b_scores, c_scores)]
                for key in ('psnr', 'white', 'chroma')})
    a.out.parent.mkdir(parents=True, exist_ok=True)
    panel.save(a.out, quality=94)
    a.out.with_suffix('.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
