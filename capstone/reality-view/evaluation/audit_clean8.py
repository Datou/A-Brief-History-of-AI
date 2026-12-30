"""Recheck the original proxy pairs, or build strictly visible eight-frame holdouts."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image
import torch

from render_clean8_truth import LOGS, SETS, CausalClip, make_plan
from fsd_views import YAW_ANCHORS
from build_clean8_cache import load_reconstructor, build_one, H, W, CKPT
from orbit_visibility_audit import visibility, CLEAR_THRESHOLD


def render(plan, d, port):
    # No source renders are needed here. Preserve target semantics for new pairs.
    plan = dict(plan, calib=[])
    d.mkdir(parents=True, exist_ok=True)
    path = d / 'plan.json'
    if not (d / 'render-checks.json').exists():
        path.write_text(json.dumps(plan))
        subprocess.run(['node', str(Path(__file__).with_name('render_ego_probe.mjs')),
                        f'--port={port}', f'--out={d}', f'--plan={path}'],
                       check=True, stdout=subprocess.DEVNULL)
    elif json.loads(path.read_text()) != plan:
        raise ValueError(f'Stale plan in {d}')
    checks = json.loads((d / 'render-checks.json').read_text())['checks']
    frames = list(range(plan['anchor'] + 1, plan['anchor'] + 9))
    if [c['frame'] for c in checks] != frames or not all(
            max(c['pose_max_error'], c['intrinsic_max_error']) < 1e-5 for c in checks):
        raise ValueError(f'Invalid camera checks in {d}')
    return frames


def audit_window(plan, d, port, original=None):
    frames = render(plan, d, port)
    rows = []
    for f in frames:
        fr = f'{f:05d}'
        if original:
            for prefix in ['truth', 'truth-with-ego']:
                file = f'{prefix}-{fr}.png'
                if not np.array_equal(np.asarray(Image.open(original / file).convert('RGB')),
                                      np.asarray(Image.open(d / file).convert('RGB'))):
                    raise ValueError(f'Replay mismatch in {original / file}')
        rows.append(visibility(original or d, d, fr))
    return dict(clip=plan['clip'], anchor=plan['anchor'], yaw=plan['camera'].get('yaw_deg', 0),
                clear=all(r['clear'] for r in rows), frames=rows)


def cases(split):
    if split == 'unseen-yaw':
        return [(c, a, y) for c, _ in SETS['validation'] for a in (40, 55)
                for y in (-135, -45, 45, 135)]
    if split == 'orbit-train':
        # Balanced yaw coverage on the original training clips only. Rotate anchors
        # across clips so a given yaw does not always see the same point in a drive.
        yaws = [y for y in YAW_ANCHORS if y]
        return [(c, anchors[(i + j) % len(anchors)], yaws[(i * 4 + j) % len(yaws)])
                for i, (c, anchors) in enumerate(SETS['train']) for j in range(4)]
    if split == 'extra':
        return [(c, a, 0) for c, _ in SETS['validation'] for a in (40, 55)]
    if split == 'orbit':
        return [(c, a, y) for y in YAW_ANCHORS if y for c, anchors in SETS['validation'] for a in anchors]
    return [(c, a, 0) for c, anchors in SETS[split] for a in anchors]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--proxy', type=Path, required=True)
    ap.add_argument('--work', type=Path, required=True)
    ap.add_argument('--split', choices=['train', 'validation', 'extra', 'orbit', 'orbit-train', 'unseen-yaw'], required=True)
    ap.add_argument('--port', type=int, default=5189)
    args = ap.parse_args()
    torch.set_num_threads(4)
    paired = args.split in ('orbit', 'extra', 'orbit-train', 'unseen-yaw')
    rows, streams, samples = [], {}, []
    out = args.work / f'cache-{args.split}'
    if paired:
        out.mkdir(parents=True, exist_ok=True)
        model, step = load_reconstructor()
    for clip, anchor, yaw in cases(args.split):
        name = f'{clip}-f{anchor}'
        if paired:
            if clip not in streams:
                streams[clip] = CausalClip(LOGS / clip)
            stream = streams[clip]
            plan = make_plan(clip, anchor, stream, yaw=yaw)
            d = args.work / 'views' / f'yaw{yaw:+.0f}' / name
            row = audit_window(plan, d, args.port)
            if row['clear']:
                rec = build_one(model, stream, d)
                rec['meta']['file'] = f'{name}-yaw{yaw:+.0f}.pt'
                torch.save(rec, out / rec['meta']['file'])
                samples.append(rec['meta'])
        else:
            original = args.proxy / 'truth' / name
            plan = json.loads((original / 'plan.json').read_text())
            plan.update(trace_source_labels=False, trace_instances=False)
            row = audit_window(plan, args.work / 'probe' / name, args.port, original)
        rows.append(row)
        print(name, yaw, row['clear'], max(r['occluded'] for r in row['frames']), flush=True)
    if paired:
        (out / 'index.json').write_text(json.dumps(dict(model_step=step, checkpoint=str(CKPT),
                                                       height=H, width=W, samples=samples), indent=2))
    report = dict(split=args.split, threshold=CLEAR_THRESHOLD, windows=rows)
    (args.work / f'{args.split}-audit.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
