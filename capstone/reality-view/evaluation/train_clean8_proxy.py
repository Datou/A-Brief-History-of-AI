"""Tens-of-millions conditional pixel MeanFlow proxy for 8-frame target-view chunks.

Train ONLY on the default target view (fsd_chase_fit_v2), with the frozen
Reconstructor's causal Gaussian RGB as condition and simulator truth-without-ego
as target. Baseline to beat is the Gaussian coarse image itself. This is a
proxy/pilot, not the final 1B generator and not an autoregressive long rollout.

Historical reproduction only: the original training cache includes four
occluded windows. For audited runs use audit_clean8.py and train_clean8_gate.py.
"""
import argparse, json, math, sys, time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent.parents[2]
sys.path.insert(0, str(ROOT / 'capstone/reality-view/unified'))
from causal_video import Painter, endpoint_loss, sample, geometry_view_condition


def load_cache(root):
    root = Path(root)
    idx = json.loads((root / 'index.json').read_text())
    recs = []
    for meta in idx['samples']:
        name = f"{meta['clip']}-f{meta['anchor']}"
        r = torch.load(root / meta.get('file', f'{name}.pt'), map_location='cpu', weights_only=False)
        assert r['meta'] == meta
        recs.append(r)
    return recs, idx


def to_gpu(rec, height=None, width=None):
    c = rec['condition']
    cond = {k: v.cuda(non_blocking=True) if torch.is_tensor(v) else v for k, v in c.items()}
    target = rec['target'].cuda(non_blocking=True)
    kind = rec['kind'].cuda(non_blocking=True)
    if target.ndim == 4:
        target = target[None]; kind = kind[None]
    if height is not None and width is not None and (target.shape[-2], target.shape[-1]) != (height, width):
        b, f, c, h0, w0 = target.shape
        for key in ('coarse', 'warp', 'mask'):
            x = cond[key]; bc, fc, cc, _, _ = x.shape
            cond[key] = F.interpolate(x.reshape(bc * fc, cc, x.shape[-2], x.shape[-1]),
                                      size=(height, width), mode='bilinear', align_corners=False).reshape(bc, fc, cc, height, width)
        x = cond['spatial']; cond['spatial'] = F.interpolate(x, size=(height, width), mode='bilinear', align_corners=False)
        target = F.interpolate(target.reshape(b * f, c, h0, w0), size=(height, width),
                               mode='bilinear', align_corners=False).reshape(b, f, c, height, width)
        kind = F.interpolate(kind.float().reshape(b * f, 1, h0, w0), size=(height, width),
                             mode='nearest').reshape(b, f, height, width).long()
    return cond, target, kind


@torch.no_grad()
def evaluate(model, records, seeds=(0, 1, 2), height=None, width=None, sample_steps=1):
    was = model.training; model.eval()
    rows = []
    for rec in records:
        cond, target, kind = to_gpu(rec, height, width)
        coarse = cond['coarse']  # [1,F,3,H,W]; target [1,F,3,H,W]
        cframe = (coarse[0] - target[0]).abs().mean(1).mean((1, 2)).cpu()
        per_seed = []
        for seed in seeds:
            pred = sample(model, cond, seed=seed, steps=sample_steps)
            per_seed.append((pred[0] - target[0]).abs().mean(1).mean((1, 2)).cpu())
        per_seed = torch.stack(per_seed)
        pred_mean_frame = per_seed.mean(0)
        row = dict(clip=rec['meta']['clip'], anchor=rec['meta']['anchor'],
                   coarse_l1=float(cframe.mean()), pred_l1=float(pred_mean_frame.mean()),
                   delta=float(pred_mean_frame.mean() - cframe.mean()),
                   wins=int((pred_mean_frame < cframe).sum()), frames=len(cframe),
                   coarse_frame=[float(x) for x in cframe],
                   pred_frame=[float(x) for x in pred_mean_frame],
                   seed_std=float(per_seed.mean(1).std(unbiased=False)) if len(seeds) > 1 else 0.0,
                   seed_l1=[float(x.mean()) for x in per_seed])
        rows.append(row)
        del cond, target, kind
    model.train(was)
    return dict(rows=rows, mean_coarse=float(np.mean([r['coarse_l1'] for r in rows])),
                mean_pred=float(np.mean([r['pred_l1'] for r in rows])),
                mean_delta=float(np.mean([r['delta'] for r in rows])),
                wins=int(sum(r['wins'] for r in rows)), frames=int(sum(r['frames'] for r in rows)),
                anchor_wins=int(sum(r['delta'] < 0 for r in rows)), anchors=len(rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train-cache', required=True); ap.add_argument('--val-cache', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--width', type=int, default=384)
    ap.add_argument('--steps', type=int, default=300)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--eval-every', type=int, default=25)
    ap.add_argument('--save-every', type=int, default=100)
    ap.add_argument('--seed', type=int, default=20261218)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--sample-power', type=float, default=0.0,
                    help='optional difficulty weighting: p(sample) proportional to 1/coarse_l1**power')
    ap.add_argument('--height', type=int, default=96)
    ap.add_argument('--width-px', type=int, default=160)
    ap.add_argument('--sample-steps', type=int, default=1)
    ap.add_argument('--gate', type=Path, default=None,
                    help='require a passed reconstruction_gate.json before training')
    a = ap.parse_args()
    if a.gate is not None:
        gate = json.loads(a.gate.read_text())
        if not gate.get('passed', False):
            raise RuntimeError(f'reconstruction gate failed: {a.gate}')
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4); torch.manual_seed(a.seed)
    train, tr_idx = load_cache(a.train_cache); val, va_idx = load_cache(a.val_cache)
    cfg = dict(width=a.width, context_dim=302, frames=8,
               steps=a.steps, lr=a.lr, seed=a.seed, train_samples=len(train), val_samples=len(val),
               height_px=a.height, width_px=a.width_px, sample_steps=a.sample_steps,
               train_index=str(Path(a.train_cache).resolve()), val_index=str(Path(a.val_cache).resolve()),
               checkpoint_scene_step=tr_idx['model_step'], init='random Painter; no old/pretrained weights',
               objective='causal_video.endpoint_loss (MeanFlow JVP regularizer + one-NFE endpoint RGB/edge/temporal)',
               baseline='Gaussian coarse RGB rendered by frozen Reconstructor at fsd_chase_fit_v2')
    model = Painter(context_dim=302, width=a.width).cuda(); model.train()
    nparam = sum(p.numel() for p in model.parameters())
    cfg['parameters'] = nparam; cfg['sample_power'] = a.sample_power
    if a.sample_power > 0:
        probs = torch.tensor([1.0 / (r['meta']['coarse_l1'] ** a.sample_power) for r in train], dtype=torch.float64)
        probs = probs / probs.sum()
        print('DIFFICULTY_SAMPLING power', a.sample_power, 'minmax_prob', float(probs.min()), float(probs.max()), flush=True)
    else:
        probs = None
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(.9, .95), weight_decay=.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1., (s + 1) / 10.) * (0.5 * (1 + math.cos(math.pi * s / max(a.steps, 1)))))
    start = 0
    if a.resume and (out / 'latest.pt').exists():
        ck = torch.load(out / 'latest.pt', map_location='cuda', weights_only=False)
        assert ck['config']['parameters'] == nparam
        model.load_state_dict(ck['model']); opt.load_state_dict(ck['optimizer']); start = ck['step']
        # Warm restart: keep weights/Adam moments but restart cosine over the remaining steps
        # at the fresh CLI lr. (Loading the old near-zero end-of-cosine lr would freeze training.)
        for pg in opt.param_groups: pg['lr'] = a.lr
        remaining = max(1, a.steps - start)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1., (s + 1) / 10.) *
                                                   (0.5 * (1 + math.cos(math.pi * s / remaining))))
        cfg['resume_from_step'] = start
        (out / 'experiment.json').write_text(json.dumps(cfg, indent=2))
    else:
        (out / 'experiment.json').write_text(json.dumps(cfg, indent=2))
    if not (out / 'eval-init.json').exists():
        ev0 = evaluate(model, val, height=a.height, width=a.width_px, sample_steps=a.sample_steps); (out / 'eval-init.json').write_text(json.dumps(ev0, indent=2))
        print('INIT', {k: ev0[k] for k in ('mean_coarse', 'mean_pred', 'mean_delta', 'wins', 'frames', 'anchor_wins')}, flush=True)

    logp = out / 'train_log.jsonl'
    t0 = time.time(); last_eval = None
    best_val = (ck.get('eval', {}).get('mean_pred') if a.resume and (out / 'latest.pt').exists() else None)
    best_step = start if best_val is not None else None
    with logp.open('a') as log:
        for step in range(start, a.steps):
            if probs is not None:
                pick = torch.multinomial(probs, 1, generator=torch.Generator().manual_seed(a.seed + step)).item()
                rec = train[pick]
            else:
                rec = train[torch.randint(len(train), (1,)).item()]
            cond, target, kind = to_gpu(rec, a.height, a.width_px)
            opt.zero_grad(set_to_none=True)
            g = torch.Generator(device='cuda').manual_seed(1000003 + step)
            loss, values = endpoint_loss(model, cond, target, g, kind=kind)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            old_lr = opt.param_groups[0]['lr']
            opt.step(); sched.step()
            recrow = dict(step=step + 1, loss=float(loss.detach()), grad_norm=float(gn), lr=old_lr, sec=time.time() - t0, **values)
            log.write(json.dumps(recrow) + '\n'); log.flush()
            if (step + 1) % 10 == 0 or step == start:
                print('STEP', step + 1, 'loss', round(float(loss.detach()), 4), 'endpoint_l1', round(values.get('endpoint_l1', float('nan')), 4),
                      'coarse?', round(rec['meta']['coarse_l1'], 4), 'sec', round(time.time() - t0, 1), flush=True)
            if (step + 1) % a.eval_every == 0 or step + 1 == a.steps:
                ev = evaluate(model, val, height=a.height, width=a.width_px, sample_steps=a.sample_steps)
                last_eval = ev
                (out / f'eval-step{step+1:05d}.json').write_text(json.dumps(ev, indent=2))
                print('EVAL', step + 1, 'coarse', round(ev['mean_coarse'], 4), 'pred', round(ev['mean_pred'], 4),
                      'delta', round(ev['mean_delta'], 4), 'wins', ev['wins'], '/', ev['frames'], 'anchors', ev['anchor_wins'], '/', ev['anchors'], flush=True)
                ck = dict(config=cfg, step=step + 1, model=model.state_dict(), optimizer=opt.state_dict(),
                          eval=ev, seconds=time.time() - t0)
                torch.save(ck, out / 'latest.pt')
                if best_val is None or ev['mean_pred'] < best_val:
                    best_val = ev['mean_pred']; best_step = step + 1
                    torch.save(ck, out / 'best.pt')
                    (out / 'best.json').write_text(json.dumps(dict(step=step + 1, mean_coarse=ev['mean_coarse'],
                        mean_pred=ev['mean_pred'], delta=ev['mean_delta'], wins=ev['wins'], frames=ev['frames'],
                        anchor_wins=ev['anchor_wins'], anchors=ev['anchors']), indent=2))
                (out / 'progress.json').write_text(json.dumps(dict(step=step + 1, total=a.steps, sec=time.time() - t0, eval=ev), indent=2))
            elif (step + 1) % a.save_every == 0:
                torch.save(dict(config=cfg, step=step + 1, model=model.state_dict(), optimizer=opt.state_dict(),
                                seconds=time.time() - t0), out / 'latest.pt')
    if last_eval is None: last_eval = evaluate(model, val, height=a.height, width=a.width_px, sample_steps=a.sample_steps)
    (out / 'summary.json').write_text(json.dumps(dict(config=cfg, eval=last_eval, seconds=time.time() - t0), indent=2))
    print('DONE', json.dumps({k: last_eval[k] for k in ('mean_coarse', 'mean_pred', 'mean_delta', 'wins', 'frames', 'anchor_wins')}), flush=True)


if __name__ == '__main__':
    main()
