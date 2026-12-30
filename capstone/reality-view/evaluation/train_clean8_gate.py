"""Train both correction heads on audited training windows only. No val selection."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from clean8_gate import Correction, rig_condition
from train_clean8_proxy import Painter, load_cache, sample, to_gpu


def audited_records(proxy, work, split, memory=False, limit=False):
    report = json.loads((work / f'{split}-audit.json').read_text())
    if report['threshold'] != .01 or report['split'] != split:
        raise ValueError('Incorrect visibility audit')
    def key(m):
        return m['clip'], m['anchor'], m.get('yaw', 0)

    windows = report['windows']
    allowed = {}
    for w in windows:
        frames = list(range(w['anchor'] + 1, w['anchor'] + 9))
        if [int(f['frame']) for f in w['frames']] != frames:
            raise ValueError('Incomplete window')
        clear = all(f['full'] > 0 and f['clear'] and f['occluded'] <= .01 for f in w['frames'])
        if w['clear'] != clear:
            raise ValueError('Inconsistent visibility audit')
        if clear:
            allowed[key(w)] = frames
    root = proxy if split in ('train', 'validation') else work
    records, idx = load_cache(root / f'cache-{split}')
    records = [r for r in records if key(r['meta']) in allowed]
    if (not records or idx['model_step'] != 27187 or len(records) != len(allowed)
            or {key(r['meta']): r['meta']['frames'] for r in records} != allowed):
        raise ValueError('Pair cache and audit disagree')
    if memory:
        from clean8_memory import filename
        for r in records:
            path = work / ('memory-limited' if limit else 'memory') / filename(r['meta'])
            r['condition']['memory'] = torch.load(path, weights_only=True)
    return records


def frozen_painter(proxy):
    path = proxy / 'run-31m-v1/best.pt'
    with path.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    expected = json.loads((proxy / 'evidence/summary.json').read_text())['model']['checkpoint_sha256']
    if digest != expected:
        raise ValueError('Unexpected parent checkpoint')
    ck = torch.load(path, map_location='cpu', weights_only=False)
    model = Painter(width=ck['config']['width'])
    model.load_state_dict(ck['model'])
    return model.cuda().eval().requires_grad_(False), digest


def loss_fn(pred, target, coarse, kind=None):
    err = pred - target
    l1 = err.abs().mean((2, 3, 4))
    baseline = (coarse - target).abs().mean((2, 3, 4))
    # Penalize regressions per frame, even when an entire window improves.
    risk = (l1 - baseline).relu().mean()
    edge = sum(err.diff(dim=d).abs().mean() for d in (-2, -1)) / 2
    temporal = err.diff(dim=1).abs().mean()
    loss = l1.mean() + 2 * risk + .15 * edge + .1 * temporal
    if kind is not None:
        # Semantic labels are training targets only. Cap the influence of a
        # vanishingly small region and penalize regressions within each frame.
        delta = err.abs().mean(2) - (coarse - target).abs().mean(2)
        for cls, weight in ((2, .12), (7, .18)):
            mask = kind == cls
            denom = mask.sum((-2, -1)).clamp_min(64)
            change = (delta * mask).sum((-2, -1)) / denom
            loss = loss + weight * (change + 2 * change.relu()).mean()
    return loss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--proxy', type=Path, required=True)
    ap.add_argument('--work', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--steps', type=int, default=1000)
    ap.add_argument('--seed', type=int, default=20261227)
    ap.add_argument('--direct-only', action='store_true', help='Skip Painter and the blend head')
    ap.add_argument('--regional', action='store_true', help='Include vehicle and building losses')
    ap.add_argument('--memory', action='store_true', help='Use additional multi-observation LiDAR features')
    ap.add_argument('--mixed', action='store_true', help='Include audited orbit training windows and use rig-local rays')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    if args.memory and not args.direct_only:
        ap.error('--memory requires --direct-only')
    records = audited_records(args.proxy, args.work, 'train', args.memory)
    if args.mixed:
        records += audited_records(args.proxy, args.work, 'orbit-train', args.memory)
    train = [to_gpu(r) for r in records]
    if not args.direct_only:
        model, digest = frozen_painter(args.proxy)
        # Cache one frozen sample per window. No future labels are passed into sample.
        proposals = [sample(model, rig_condition(cond, r['meta'].get('yaw', 0)), seed=101)
                     for (cond, _, _), r in zip(train, records)]
        del model
    modes = ('direct',) if args.direct_only else ('blend', 'direct')
    for mode in modes:
        torch.manual_seed(args.seed)
        net = Correction(mode, memory=args.memory).cuda()
        optimizer = torch.optim.AdamW(net.parameters(), lr=.002)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.steps)
        history = []
        for step in range(1, args.steps + 1):
            i = torch.randint(len(train), ()).item()
            cond, target, kind = train[i]
            pred = net(cond, proposals[i] if mode == 'blend' else None)
            loss = loss_fn(pred, target, cond['coarse'], kind if args.regional else None)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
            if step % 100 == 0 or step == args.steps:
                history.append(dict(step=step, loss=float(loss.detach())))
                print(mode, history[-1], flush=True)
        cfg = dict(mode=mode, steps=args.steps, seed=args.seed, lr=.002,
                   parent_sha256=digest if mode == 'blend' else None,
                   sample_seed=101 if mode == 'blend' else None,
                   parameters=sum(p.numel() for p in net.parameters()), log=history,
                   regional=args.regional, memory=args.memory, rig_local=args.mixed and mode == 'blend',
                   train_yaw=[r['meta'].get('yaw', 0) for r in records],
                   train=[[r['meta']['clip'], r['meta']['anchor']] for r in records])
        torch.save(net.cpu().state_dict(), args.out / f'{mode}.pt')
        (args.out / f'{mode}.json').write_text(json.dumps(cfg, indent=2))


if __name__ == '__main__':
    main()
