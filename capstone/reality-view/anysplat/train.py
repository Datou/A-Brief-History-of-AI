"""Train one shared AnySplat LoRA; atomic adapter/Adam/RNG checkpoints, no per-scene fitting."""
import argparse
from collections import defaultdict
from contextlib import redirect_stdout
from datetime import datetime, timezone
import gc
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import traceback

from runtime import load_base, SHA, COMMIT
import numpy as np
import torch
from PIL import Image, ImageDraw
from adapter import inject, disabled, trainable, adapter_state, load_adapter
from objective import predict, objective
from samples import Samples, pair, device, read

torch.set_num_threads(2)
VERSION = 'anysplat-lora-synchronous-v5-metric-depth'


def atomic_json(value, path):
    path = Path(path); tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2), encoding='utf-8'); os.replace(tmp, path)


def atomic_save(value, path):
    path = Path(path); tmp = path.with_suffix(path.suffix + '.tmp')
    torch.save(value, tmp); os.replace(tmp, path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def predict_quiet(model, sample):
    # Keep upstream instrumentation available without producing gigabytes per run.
    captured = io.StringIO()
    with redirect_stdout(captured):
        result = predict(model, sample)
    return result


def detached(result):
    return {k: v.detach() for k, v in result.items()}


@torch.no_grad()
def reference(model, sample):
    with disabled(model):
        return detached(predict_quiet(model, sample))


def picture(path, sample, before, after, note, before_title='Official base', after_title='Shared LoRA'):
    # Metrics include BOTH cameras. Showing only the first hid false actor labels
    # in the second camera; include the semantic support used by the objective.
    views = sample['image'].shape[1]; h, w = sample['image'].shape[-2:]
    image = Image.new('RGB', (w * 4, (h + 24) * views + 20), '#20232a'); draw = ImageDraw.Draw(image)
    colors = torch.tensor([[0, 0, 0], [.8, .8, .8], [1, .15, .15], [1, .8, 0], [0, 1, 1]],
                          device=sample['kind'].device)
    for v in range(views):
        rgb = sample['image'][0, v]; kind = sample['kind'][0, v]
        overlay = torch.where((kind > 0)[None], rgb * .5 + colors[kind].permute(2, 0, 1) * .5, rgb)
        panels = [rgb, before['rgb'][0, v], after['rgb'][0, v], overlay]
        for j, (title, panel) in enumerate(zip(['Sensor RGB', before_title, after_title, 'Labels: road gray/car red/moto yellow/person cyan'], panels)):
            top = 20 + v * (h + 24)
            image.paste(Image.fromarray((panel.detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype('uint8')), (j * w, top + 24))
            draw.text((j * w + 4, top + 4), f'View {v}: {title}', fill='white')
    draw.text((4, 3), note, fill='white'); image.save(path)


@torch.no_grad()
def evaluate(model, selected, out, step):
    values = defaultdict(list); baselines = defaultdict(list); cases = []
    for i, (row, cam, side) in enumerate(selected):
        sample = device(pair(row, cam, side)); base = reference(model, sample)
        pred = predict_quiet(model, sample)
        _, metrics = objective(pred, sample, base); _, bmetrics = objective(base, sample, base)
        for k, v in metrics.items(): values[k].append(v)
        for k, v in bmetrics.items(): baselines[k].append(v)
        cases.append(dict(clip=row['clip'], frame=row['frame'], cam=cam, after=metrics, base=bmetrics))
        if i < 4:
            picture(out / f'validation-{i}.png', sample, base, pred, f'Validation only; step {step}; {row["clip"]} f{row["frame"]}')
    summary = {k: float(np.mean(v)) for k, v in values.items()}
    original = {k: float(np.mean(v)) for k, v in baselines.items()}
    atomic_json(dict(step=step, metrics=summary, base=original, cases=cases,
                     protocol='Unseen clips, synchronous observed-view reconstruction. Not unseen-camera or temporal generalization.'), out / 'validation.json')
    return summary, original


def smoke(model, samples, optimizer, out, frozen, initialized=False):
    rng = np.random.default_rng(91)
    # Exercise two real classes/pairs, both before and after one adapter update.
    sample = None
    for micro in (1, 4):
        row, cam, side, cls = samples.choose(rng, micro)
        sample = device(pair(row, cam, side)); base = reference(model, sample)
        with torch.no_grad():
            zero = predict_quiet(model, sample)
        if micro == 1 and not initialized:
            max_error = float((zero['rgb'] - base['rgb']).abs().max())
            assert all(not p.count_nonzero() for n,p in trainable(model).items() if n.endswith('.b'))
            # The zero-delta algebra is bitwise checked in check_adapter.py;
            # the full CUDA scatter renderer has measured ~2e-6 run-to-run noise.
            assert max_error <= 1e-5, max_error
        optimizer.zero_grad(set_to_none=True); torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        prediction = predict_quiet(model, sample); loss, metrics = objective(prediction, sample, base)
        assert loss.isfinite(); loss.backward()
        gradients = [p.grad for p in trainable(model).values() if p.grad is not None]
        assert gradients and all(g.isfinite().all() for g in gradients)
        assert sum(float(g.norm()) for g in gradients) > 0
        assert all(p.grad is None and p._version == version for _, p, version in frozen)
        norm = torch.nn.utils.clip_grad_norm_(list(trainable(model).values()), 1., error_if_nonfinite=True)
        optimizer.step()
        assert all(p.grad is None and p._version == version for _, p, version in frozen)
        info = dict(cls=cls, clip=row['clip'], frame=row['frame'], cam=cam, loss=metrics,
                    grad_norm=float(norm), seconds=time.monotonic()-start,
                    peak_allocated_gb=torch.cuda.max_memory_allocated()/1e9,
                    peak_reserved_gb=torch.cuda.max_memory_reserved()/1e9)
        print('REAL BACKWARD '+json.dumps(info), flush=True)
        atomic_json(info, out / f'smoke-class{cls}.json')
        del prediction, loss, zero, base; gc.collect()
    state = adapter_state(model); atomic_save(state, out / 'smoke-adapter.pt')
    with torch.no_grad():
        a = predict_quiet(model, sample)['rgb']
        repeat = predict_quiet(model, sample)['rgb']
        load_adapter(model, torch.load(out / 'smoke-adapter.pt', weights_only=True, map_location='cpu'))
        assert all(torch.equal(p.detach().cpu(), state[n]) for n,p in trainable(model).items())
        b = predict_quiet(model, sample)['rgb']
    repeat_error = float((a-repeat).abs().max())
    reload_error = float((a-b).abs().max())
    # GPU scatter fusion is not bitwise deterministic. Verify exact stored tensor
    # equality above AND bound image differences to a tiny numeric tolerance.
    assert reload_error <= 1e-5 and repeat_error <= 1e-5, (repeat_error,reload_error)
    with disabled(model), torch.no_grad():
        raw = predict_quiet(model, sample)
    with torch.no_grad(): adapted = predict_quiet(model, sample)
    picture(out / 'smoke.png', sample, raw, adapted, 'Real two-update smoke, not a quality result')
    atomic_json(dict(passed=True, zero_adapter_max_rgb_error=None if initialized else max_error,
                     initialized_from_adapter=initialized,
                     frozen_tensors=len(frozen), reload_tensors_identical=True,
                     repeat_rgb_max_error=repeat_error,reload_rgb_max_error=reload_error,
                     updates=2, trainable_parameters=sum(p.numel() for p in trainable(model).values())), out / 'smoke-passed.json')
    print('REAL SMOKE PASSED', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', type=Path, required=True); ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--steps', type=int, default=3000); ap.add_argument('--accum', type=int, default=4)
    ap.add_argument('--lr', type=float, default=2e-5); ap.add_argument('--eval-every', type=int, default=100)
    ap.add_argument('--seed', type=int, default=91); ap.add_argument('--rank', type=int, default=8)
    ap.add_argument('--init-adapter', type=Path)
    ap.add_argument('--calibrated',action='store_true')
    ap.add_argument('--stable-fusion',action='store_true')
    ap.add_argument('--metric-depth-unit',type=float)
    ap.add_argument('--smoke', action='store_true'); ap.add_argument('--resume', action='store_true')
    args = ap.parse_args(); args.out.mkdir(parents=True, exist_ok=True)
    if args.steps <= 0 or args.accum <= 0 or args.lr <= 0: raise ValueError('Positive training budget required')
    if args.metric_depth_unit is not None and (not args.calibrated or not math.isfinite(args.metric_depth_unit) or args.metric_depth_unit<=0):
        raise ValueError('Metric depth needs measured cameras and a positive finite common unit')
    checkpoint = args.out / 'latest.pt'
    if checkpoint.exists() and not args.resume: raise ValueError('Existing run requires explicit --resume')
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    rng = np.random.default_rng(args.seed)
    samples = Samples(args.manifest); val = samples.validation()
    source = Path(__file__).parent
    hashes = {f.name: sha(f) for f in source.glob('*.py')}
    initialization = None
    if args.init_adapter:
        initial = torch.load(args.init_adapter,weights_only=False,map_location='cpu')
        if initial['base_sha'] != SHA or initial['rank'] != args.rank:
            raise ValueError('Incompatible initial adapter')
        initialization = dict(path=str(args.init_adapter),sha256=sha(args.init_adapter),source_step=initial['step'],
                              optimizer='Fresh AdamW for changed objective; not exact continuation')
    plan = dict(version=VERSION, base_sha=SHA, upstream_commit=COMMIT, manifest=str(args.manifest),
                initialization=initialization,
                manifest_sha=sha(args.manifest), code_hashes=hashes, steps=args.steps, accum=args.accum,
                lr=args.lr, rank=args.rank, seed=args.seed, eval_every=args.eval_every,
                measured_camera_geometry=args.calibrated,
                metric_depth_unit=args.metric_depth_unit,
                stable_voxel_fusion=args.stable_fusion,
                training=('Same-time RGB backbone with LiDAR geometry normalization BEFORE Gaussians and LiDAR losses; no temporal fusion or buildings fitting.' if args.metric_depth_unit is not None else
                          'Same-time adjacent RGB, LiDAR supervision; camera policy explicitly fixed by measured_camera_geometry. No temporal fusion or buildings fitting.'),
                class_banks={str(cls):dict(clips=len(bank),frames=sum(len(rows) for rows in bank.values())) for cls, bank in samples.banks.items()},
                promotion_gate='Each class/marking L1 <= base*1.10+.005 AND stage_initial*1.05+.001; actor coverage drop <=.03, road <=.02 AND initial drop <=.02; pose rotation L1 <= base*1.50+.01. Three consecutive failed validations stop safely.',
                validation=[dict(clip=r['clip'],frame=r['frame'],cam=c,side=s) for r,c,s in val])
    if args.resume and json.loads((args.out/'plan.json').read_text()) != plan: raise ValueError('Resume contract changed')
    atomic_json(plan, args.out / 'plan.json')
    print('LOADING VERIFIED OFFICIAL MODEL', flush=True)
    model = load_base(); targets = inject(model, args.rank); model = model.cuda().eval()
    model.measured_camera_geometry=args.calibrated
    model.metric_depth_unit=args.metric_depth_unit
    model.stable_voxel_fusion=args.stable_fusion
    if args.init_adapter:
        if initial['targets'] != targets: raise ValueError('Initial adapter targets changed')
        load_adapter(model,initial['adapter']);del initial
    params = list(trainable(model).values()); assert sum(p.numel() for p in params) == 2359296 * args.rank // 8
    frozen = [(n, p, p._version) for n, p in model.named_parameters() if not p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=.01)
    if args.smoke:
        smoke(model, samples, optimizer, args.out, frozen,bool(args.init_adapter)); return
    step = 0; best = math.inf; elapsed_before = 0.; history = []; rejected = 0
    counts = defaultdict(int)
    if args.resume:
        ck = torch.load(checkpoint, weights_only=False, map_location='cpu')
        assert ck['plan'] == plan
        load_adapter(model, ck['adapter']); optimizer.load_state_dict(ck['optimizer'])
        step = ck['step']; best = ck['best']; history = ck['history']; elapsed_before = ck['elapsed_seconds']
        counts.update(ck['class_microbatches']); rejected = ck['rejected_validations']
        rng.bit_generator.state = ck['numpy_rng']; torch.set_rng_state(ck['torch_rng']); torch.cuda.set_rng_state_all(ck['cuda_rng'])
    start = time.monotonic(); status = dict(state='starting', step=step, target=args.steps, pid=os.getpid())
    atomic_json(status, args.out / 'status.json')

    def save(state):
        elapsed = elapsed_before + time.monotonic() - start
        ck = dict(plan=plan, adapter=adapter_state(model), optimizer=optimizer.state_dict(), step=step,
                  best=best, history=history, numpy_rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(),
                  class_microbatches=dict(counts), rejected_validations=rejected,
                  cuda_rng=torch.cuda.get_rng_state_all(), elapsed_seconds=elapsed)
        atomic_save(ck, checkpoint)
        status.update(state=state, step=step, elapsed_seconds=elapsed,
                      updated_utc=datetime.now(timezone.utc).isoformat(), checkpoint=str(checkpoint))
        atomic_json(status, args.out / 'status.json')

    def best_artifact():
        return dict(base_sha=SHA,adapter=adapter_state(model),rank=args.rank,targets=targets,step=step,
                    input_policy=dict(measured_camera_geometry=args.calibrated,stable_voxel_fusion=args.stable_fusion,metric_depth_unit=args.metric_depth_unit),
                    version=VERSION,manifest_sha=plan['manifest_sha'],initialization=initialization)

    try:
        if step == 0:
            metrics, original = evaluate(model, val, args.out, step)
            best = metrics['loss']; history.append(dict(step=0, validation=metrics, base=original))
            save('running'); atomic_save(best_artifact(), args.out / 'best-adapter.pt')
        for step in range(step+1, args.steps+1):
            if (args.out / 'STOP').exists():
                step -= 1; save('stopped'); print('SAFE STOP',step,flush=True); return
            # Warm up, then cosine decay to 10% of the peak LR.
            warm = min(1., step / 50)
            progress = max(0., (step-50) / max(1,args.steps-50))
            lr = args.lr * warm * (.1 + .9 * .5 * (1+math.cos(math.pi*progress)))
            for group in optimizer.param_groups: group['lr'] = lr
            optimizer.zero_grad(set_to_none=True); values = defaultdict(list); torch.cuda.reset_peak_memory_stats()
            for micro in range(args.accum):
                row, cam, side, cls = samples.choose(rng, (step-1)*args.accum+micro)
                sample = device(pair(row, cam, side)); base = reference(model, sample)
                prediction = predict_quiet(model, sample); loss, metrics = objective(prediction, sample, base)
                if not loss.isfinite(): raise FloatingPointError('Nonfinite training loss')
                (loss / args.accum).backward()
                for k,v in metrics.items(): values[k].append(v)
                counts[str(cls)] += 1
                del prediction, loss, base, sample
            norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            if not any(p.grad is not None and p.grad.abs().max() > 0 for p in params): raise ValueError('No adapter gradients')
            assert all(p.grad is None and p._version == v for _,p,v in frozen)
            optimizer.step()
            metrics = {k:float(np.mean(v)) for k,v in values.items()}
            status.update(step=step, last_train=metrics, lr=lr, grad_norm=float(norm), class_microbatches=dict(counts),
                          peak_allocated_gb=torch.cuda.max_memory_allocated()/1e9, peak_reserved_gb=torch.cuda.max_memory_reserved()/1e9)
            if step % 5 == 0:
                status.update(state='running',updated_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=elapsed_before+time.monotonic()-start)
                atomic_json(status,args.out/'status.json')
                print(json.dumps(dict(step=step,loss=metrics['loss'],lr=lr,grad_norm=float(norm),peak_gb=status['peak_allocated_gb'])),flush=True)
            if step % args.eval_every == 0 or step == args.steps:
                metrics, original = evaluate(model,val,args.out,step)
                starting = history[0]['validation']
                violations = []
                for k,v in metrics.items():
                    if k in ('road_l1','vehicle_l1','motorcycle_l1','pedestrian_l1','marking_l1') and v > original[k]*1.10+.005:
                        violations.append(k)
                    if k in ('road_l1','vehicle_l1','motorcycle_l1','pedestrian_l1','marking_l1') and v > starting[k]*1.05+.001:
                        violations.append(k+'_stage_regression')
                    if k.endswith('_coverage') and v < original[k]-(.02 if k=='road_coverage' else .03):
                        violations.append(k)
                    if k.endswith('_coverage') and v < starting[k]-.02:
                        violations.append(k+'_stage_regression')
                if metrics['pose_rotation_l1'] > original['pose_rotation_l1']*1.5+.01:
                    violations.append('pose_rotation_l1')
                rejected = rejected+1 if violations else 0
                history.append(dict(step=step,validation=metrics,base=original,violations=violations));status['validation']=metrics
                status['validation_gate_violations'] = violations
                if not violations and metrics['loss'] < best:
                    best=metrics['loss'];atomic_save(best_artifact(),args.out/'best-adapter.pt')
                print('VALIDATION '+json.dumps(history[-1]),flush=True)
                if rejected >= 3:
                    save('quality_stopped');print('STOPPED after three failed preservation gates',flush=True);return
            if step % 50 == 0 or step == args.steps: save('running')
        save('complete');print('TRAINING COMPLETE',step,flush=True)
    except BaseException as error:
        # Leave the last complete checkpoint intact; partial gradients are not resumable.
        status.update(state='failed',error=repr(error),traceback=traceback.format_exc())
        atomic_json(status,args.out/'status.json');raise


if __name__ == '__main__':
    main()
