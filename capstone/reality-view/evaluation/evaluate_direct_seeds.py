"""Evaluate deterministic residual heads across independent TRAINING seeds."""
import argparse
import json
from pathlib import Path

import torch

from clean8_gate import Correction
from evaluate_clean8_gate import board, metrics, summarize
from train_clean8_gate import audited_records, to_gpu


def load_runs(runs):
    configs, nets = [], []
    for run in runs:
        cfg = json.loads((run / 'direct.json').read_text())
        if cfg['mode'] != 'direct' or cfg['parent_sha256'] is not None:
            raise ValueError('Expected standalone residual heads')
        if configs and any(cfg.get(key, False) != configs[0].get(key, False)
                           for key in ('train', 'train_yaw', 'steps', 'lr', 'regional', 'memory')):
            raise ValueError('Training configurations differ')
        net = Correction('direct', memory=cfg.get('memory', False))
        net.load_state_dict(torch.load(run / 'direct.pt', weights_only=True))
        nets.append(net.cuda().eval())
        configs.append(cfg)
    seeds = [cfg['seed'] for cfg in configs]
    if len(set(seeds)) != len(seeds):
        raise ValueError('Duplicate training seeds')
    return nets, seeds, configs[0]


@torch.no_grad()
def evaluate(args):
    nets, seeds, cfg = load_runs(args.runs)
    if args.limit and not cfg.get('memory'):
        raise ValueError('Projection limit requires memory weights')
    args.out.mkdir(parents=True, exist_ok=True)
    for split in args.split:
        records = audited_records(args.proxy, args.work, split, cfg.get('memory', False), args.limit)
        if {c for c, _ in cfg['train']} & {r['meta']['clip'] for r in records}:
            raise ValueError('Training/validation clip overlap')
        rows = []
        for rec in records:
            m = rec['meta']
            name = f"{m['clip']}-f{m['anchor']}-yaw{m.get('yaw', 0):+.0f}"
            cond, target, kind = to_gpu(rec)
            outputs = [net(cond) for net in nets]
            mean = torch.stack(outputs).mean(0)
            rows.append(dict(name=name, coarse=[metrics(cond['coarse'], target, kind)],
                             individual=[metrics(p, target, kind) for p in outputs],
                             ensemble=[metrics(mean, target, kind)]))
            images = {'Truth': target, 'Gaussian': cond['coarse']}
            if 'memory' in cond:
                images['Memory'] = cond['memory'][:, :, :3]
                rows[-1]['memory'] = [metrics(images['Memory'], target, kind)]
            if args.images:
                folder = args.out / split
                folder.mkdir(exist_ok=True)
                board(folder / f'{name}.png', name, dict(images, Corrected=mean),
                      caption=f'{len(nets)} training runs')
        summary = {method: summarize(rows, method) for method in ('coarse', 'individual', 'ensemble')}
        if cfg.get('memory', False):
            summary['memory'] = summarize(rows, 'memory')
        per_seed = {seed: summarize([dict(r, individual=[r['individual'][i]]) for r in rows], 'individual')
                    for i, seed in enumerate(seeds)}
        result = dict(split=split, training_seeds=seeds, regional=cfg.get('regional', False),
                      limited=args.limit, summary=summary, per_seed=per_seed, rows=rows)
        (args.out / f'{split}.json').write_text(json.dumps(result, indent=2, allow_nan=False))
        for name, s in summary.items():
            print(split, name, *(round(s[k], 6) if s[k] is not None else None
                                 for k in ('l1', 'edge', 'temporal', 'ground', 'vehicle', 'building', 'worst_delta')),
                  s['wins'], '/', s['trials'], 'all', s['all_seed_wins'], flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--proxy', type=Path, required=True)
    ap.add_argument('--work', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--runs', nargs='+', type=Path, required=True)
    ap.add_argument('--images', action='store_true')
    ap.add_argument('--limit', action='store_true')
    ap.add_argument('--split', nargs='+', choices=['validation', 'extra', 'orbit', 'unseen-yaw'],
                    default=['validation', 'extra', 'orbit', 'unseen-yaw'])
    torch.set_num_threads(4)
    evaluate(ap.parse_args())
