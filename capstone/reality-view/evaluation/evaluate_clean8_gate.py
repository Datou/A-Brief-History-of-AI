"""Compare frozen predictions on exactly the same windows, before seed averaging."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from clean8_gate import Correction, local_mean, rig_condition
from train_clean8_gate import audited_records, frozen_painter, sample, to_gpu

SEEDS = (0, 1, 2)


def metrics(pred, target, kind):
    err = pred - target
    pixels = err.abs().mean(2)
    scores = dict(l1=float(pixels.mean()),
                  edge=float(sum(err.diff(dim=d).abs().mean() for d in (-2, -1)) / 2),
                  temporal=float(err.diff(dim=1).abs().mean()),
                  frames=pixels.mean((-2, -1)).flatten().tolist())
    for cls, name in ((1, 'ground'), (2, 'vehicle'), (7, 'building')):
        mask = kind == cls
        scores[name] = [float(pixels[mask].sum()), int(mask.sum())]
    return scores


def summarize(rows, method):
    # Deterministic methods have one row of frame errors, stochastic ones have three.
    results = [r[method] for r in rows]
    baseline = np.array([r['coarse'][0]['frames'] for r in rows])[:, None]
    delta = np.array([[s['frames'] for s in samples] for samples in results]) - baseline
    if not np.isfinite(delta).all():
        raise ValueError('Non-finite frame error')
    flat = [s for samples in results for s in samples]
    scores = {k: float(np.mean([s[k] for s in flat])) for k in ('l1', 'edge', 'temporal')}
    for k in ('ground', 'vehicle', 'building'):
        total, n = np.sum([s[k] for s in flat], axis=0)
        scores[k] = float(total / n) if n else None
    return dict(**scores, delta=float(delta.mean()), worst_delta=float(delta.max()),
                all_seed_wins=int((delta < 0).all(axis=1).sum()),
                window_wins=int((delta < 0).all(axis=(1, 2)).sum()),
                wins=int((delta < 0).sum()), trials=delta.size,
                non_regression=bool((delta <= 0).all()), strict_win=bool((delta < 0).all()))


def board(path, title, images, caption='seed 0'):
    w, h = 320, 192
    sheet = Image.new('RGB', (1140, 54 + (h + 5) * len(images)), '#101821')
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 18)
    draw.text((14, 5), title + '    |    ' + caption, font=font, fill='white')
    for col, i in enumerate((0, 3, 7)):
        x = 160 + col * (w + 6)
        draw.text((x, 28), f't + {i+1}', font=font, fill='#79cdeb')
        for row, (name, t) in enumerate(images.items()):
            y = 54 + row * (h + 5)
            if not col:
                draw.text((12, y + 84), name, font=font, fill='white')
            arr = (t[0, i].permute(1, 2, 0).cpu().numpy() * 255).round().astype('uint8')
            sheet.paste(Image.fromarray(arr).resize((w, h), Image.Resampling.NEAREST), (x, y))
    sheet.save(path)


@torch.no_grad()
def evaluate(proxy, work, out, split, local_ablation=False):
    records = audited_records(proxy, work, split)
    painter, digest = frozen_painter(proxy)
    heads = {}
    for mode in ('blend', 'direct'):
        cfg = json.loads((out / f'{mode}.json').read_text())
        if mode == 'blend' and cfg['parent_sha256'] != digest:
            raise ValueError('Painter mismatch')
        if mode == 'blend':
            rig_local = local_ablation or cfg.get('rig_local', False)
        if {c for c, _ in cfg['train']} & {r['meta']['clip'] for r in records}:
            raise ValueError('Training/validation clip overlap')
        net = Correction(mode)
        net.load_state_dict(torch.load(out / f'{mode}.pt', weights_only=True))
        heads[mode] = net.eval().cuda()
    rows = []
    dest = out / 'rig-ablation' if local_ablation else out
    images = dest / split
    images.mkdir(parents=True, exist_ok=True)
    for rec in records:
        meta = rec['meta']
        yaw = meta.get('yaw', 0)
        name = f"{meta['clip']}-f{meta['anchor']}-yaw{yaw:+.0f}"
        cond, target, kind = to_gpu(rec)
        painter_cond = rig_condition(cond, yaw) if rig_local else cond
        x = cond['coarse']
        direct = heads['direct'](cond)
        row = dict(name=name, yaw=yaw, coarse=[metrics(x, target, kind)],
                   direct=[metrics(direct, target, kind)], painter=[], half=[], smooth_half=[], blend=[])
        for seed in SEEDS:
            pred = sample(painter, painter_cond, seed=seed)
            blend = heads['blend'](cond, pred)
            row['painter'].append(metrics(pred, target, kind))
            row['half'].append(metrics((x + pred) / 2, target, kind))
            row['smooth_half'].append(metrics((x + local_mean(pred)) / 2, target, kind))
            row['blend'].append(metrics(blend, target, kind))
            if seed == SEEDS[0]:
                board(images / f'{name}.png', name, {'Truth': target, 'Gaussian': x, 'Painter 31M': pred,
                                                    'Gated blend': blend, 'Direct residual': direct})
        rows.append(row)
    summary = {m: summarize(rows, m) for m in ('coarse', 'painter', 'half', 'smooth_half', 'blend', 'direct')}
    result = dict(split=split, rig_local=rig_local, windows=len(rows), frames=8 * len(rows), seeds=SEEDS,
                  summary=summary, rows=rows)
    (dest / f'{split}.json').write_text(json.dumps(result, indent=2, allow_nan=False))
    print(split, len(rows), json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--proxy', type=Path, required=True)
    ap.add_argument('--work', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--local-ablation', action='store_true', help='Force rig-local rays without retraining')
    ap.add_argument('--split', choices=['validation', 'extra', 'orbit'], nargs='+', required=True)
    args = ap.parse_args()
    torch.set_num_threads(4)
    for split in args.split:
        evaluate(args.proxy, args.work, args.out, split, args.local_ablation)
