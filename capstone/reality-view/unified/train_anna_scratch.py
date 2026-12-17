"""Fresh shared GS training with ANNA, paired scratch control and chase review.

No pretrained checkpoint is accepted. Source geometry remains sensor anchored;
all network parameters and both Adam optimizers start fresh. Default-chase
renders are the primary review artifact, never claimed to have dense RGB GT.
"""
import argparse
import json
import math
import os
import random
import time
from collections import OrderedDict
from pathlib import Path

import torch

from anna import alignment_loss
from anna_model import Activations, Reconstructor, VERSION
from chase import camera, metrics, predict, save_images, target as chase_target
from data import REVISION, atomic_save, fingerprint
from fast_sampling import prepare_members, sample_members
from model import reconstruction_loss, render, target_to_device, to_device
from motion import code_hash
from train import read_episode, verify_sensors
from train_anna import write_json
import bev_common


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--steps', type=int, default=50000)
    ap.add_argument('--eval-every', type=int, default=1000)
    ap.add_argument('--seed', type=int, default=91210)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--stop-at', type=int, help='Optional bounded smoke run; saves a resumable stop')
    args = ap.parse_args()
    if args.steps < 2000 or args.eval_every < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        ap.error('Need >=2000 steps, positive eval interval and LR')
    if args.stop_at is not None and not 1 <= args.stop_at <= args.steps:
        ap.error('stop-at outside budget')
    torch.set_num_threads(2); torch.manual_seed(args.seed)
    manifest = json.loads(Path(args.manifest).read_text(encoding='utf-8'))
    if manifest['revision'] != REVISION or manifest.get('motion_code_hash') != code_hash():
        raise ValueError('Need current heading/motion-corrected sensor cache')
    splits = {s: [r for r in manifest['episodes'] if r['split'] == s] for s in ('train', 'validation', 'test')}
    groups = {s: {r['clip'] for r in rows} for s, rows in splits.items()}
    if any(not rows for rows in splits.values()) or any(groups[a] & groups[b] for a, b in [('train', 'validation'), ('train', 'test'), ('validation', 'test')]):
        raise ValueError('Need complete, clip-disjoint train/validation/test splits')
    # Data hashes include every input episode, not just paths in the manifest.
    input_hashes = {r['path']: fingerprint(r['path']) for r in manifest['episodes']}
    here = Path(__file__).resolve().parent
    code = {str(p.relative_to(here.parent)): fingerprint(p) for folder in (here, here.parent / 'teacher', here.parent / 'autolabel') for p in sorted(folder.glob('*.py'))}
    contract = dict(format='anna-scratch-chase-v1', seed=args.seed, steps=args.steps, eval_every=args.eval_every,
                    lr=args.lr, final_lr=args.lr / 10, manifest=str(Path(args.manifest).resolve()),
                    manifest_sha=fingerprint(args.manifest), input_hashes=input_hashes, code=code,
                    sensor_decoder_sha=fingerprint(bev_common.__file__),
                    sensor_class_table_sha=fingerprint(bev_common.sensors_js_path()),
                    config=dict(width=128, queries=256), strengths=[0., .3], warmup=1000, full_at=2000,
                    camera=camera()[2], initialization='fresh random network; no pretrained tensors or Adam state',
                    primary_acceptance='Default settled chase RGB/alpha visual review; no automatic production promotion',
                    sparse_metrics='Reprojected held-out measured returns only; incomplete visibility/coverage, no novel RGB GT',
                    upstream='the-puzzler/ANNA@7d2f109b22e354c0d9d2502bd41289be8039bb20')
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    if (out / 'STOP').exists():
        raise ValueError('STOP present; explicit removal required before resume')
    if (out / 'experiment.json').exists():
        if not args.resume or json.loads((out / 'experiment.json').read_text()) != contract:
            raise ValueError('Existing run requires --resume and identical code/data/config')
    elif args.resume:
        raise ValueError('No experiment to resume')
    else:
        write_json(out / 'experiment.json', contract)
        write_json(out / 'data_manifest.json', dict(splits, configuration=contract))
    # Seeded zero-residual heads preserve the measured scaffold initially. Encoder
    # and canonical queries are fresh; from-scratch does not randomize sensor points.
    initial = Reconstructor(**contract['config']).state_dict()
    arms = []
    for name, strength in [('none', 0.), ('anna-0.3', .3)]:
        model = Reconstructor(**contract['config']).cuda(); model.load_state_dict(initial, strict=True)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        arm = dict(name=name, strength=strength, model=model, optimizer=optimizer, step=0)
        (out / name).mkdir(exist_ok=True)
        if args.resume:
            ck = torch.load(out / name / 'latest.pt', map_location='cuda', weights_only=False)
            if ck['experiment'] != contract:
                raise ValueError('Checkpoint contract changed')
            model.load_state_dict(ck['model'], strict=True); optimizer.load_state_dict(ck['optimizer'])
            arm['step'] = ck['step']
        arms.append(arm)
    if len({a['step'] for a in arms}) != 1:
        raise ValueError('Partial paired checkpoint save; refuse mismatched steps')
    if not args.resume:
        atomic_save(dict(model=initial, config=contract['config'], seed=args.seed), out / 'initial-random.pt')
    start = arms[0]['step']
    categories = {cls: {} for cls in (1, 2, 3, 4)}
    for row in splits['train']:
        for cls in row['kinds']:
            if cls in categories:
                categories[cls].setdefault(row['clip'], []).append(row)
    if any(len(clips) < 2 for clips in categories.values()):
        raise ValueError('Each class needs two distinct training clips')
    rng = random.Random(args.seed)
    schedule = []
    for step in range(1, args.steps + 1):
        cls = rng.choice([1, 2, 2, 3, 4])
        clips = rng.sample(sorted(categories[cls]), 2)
        rows = [rng.choice(categories[cls][c]) for c in clips]
        schedule.append((cls, rows))
    write_json(out / 'schedule.json', schedule)
    cache, verified = OrderedDict(), {}

    def raw_episode(row):
        key = row['path']
        if key not in cache:
            if fingerprint(key) != input_hashes[key]:
                raise ValueError('Episode changed during training')
            raw = read_episode(row, surfaces=True, pixel_footprints=True, context_pixels=2., verified_sensors=verified)
            cache[key] = (raw, prepare_members(raw))
            if len(cache) > 96:
                cache.popitem(last=False)
        cache.move_to_end(key)
        return cache[key]

    # Freeze review cases before any prediction; only validation clips can be used.
    # Include road, all actor classes, queue and roundabout, no test-based selection.
    review = []
    for clip in sorted(groups['validation']):
        rows = [r for r in splits['validation'] if r['clip'] == clip]
        for cls in (1, 2, 3, 4):
            matching = [r for r in rows if cls in r['kinds']]
            if matching:
                choice = matching[len(matching) // 2]
                if choice not in review:
                    review.append(choice)
    # Training queue/roundabout diagnostics are explicitly separate from selection.
    diagnostics = []
    for token in ('queue', 'roundabout'):
        rows = [r for r in splits['train'] if token in r['clip']]
        if rows:
            diagnostics.append(rows[len(rows) // 2])
    write_json(out / 'review-cases.json', dict(validation=review, training_diagnostics=diagnostics))
    validation_cache = {}
    begin = time.time()
    log = open(out / 'training.jsonl', 'a', encoding='utf-8', buffering=1)

    @torch.no_grad()
    def review_and_save(step):
        verify_sensors(verified)
        results = {}
        for arm in arms:
            model = arm['model']; model.eval(); cases = []
            for row in splits['validation'] + diagnostics:
                if row['path'] not in validation_cache:
                    raw, _ = raw_episode(row)
                    validation_cache[row['path']] = (raw, chase_target(raw)[0])
                raw, destination = validation_cache[row['path']]
                episode = to_device(raw, 'cuda'); g = model(episode)
                prediction = predict(g, episode, destination)
                values = metrics(prediction, destination)
                split = 'validation' if row in splits['validation'] else 'train-diagnostic'
                cases.append(dict(clip=row['clip'], frame=row['frame'], path=row['path'], split=split, metrics=values))
                if row in review or row in diagnostics:
                    folder = out / 'review' / f'step-{step:06d}' / arm['name'] / f'{row["clip"]}-{row["frame"]:04d}'
                    save_images(folder, prediction, destination)
                del episode, g, prediction
            results[arm['name']] = cases
            ck = dict(version=VERSION, config=model.config, model=model.state_dict(), optimizer=arm['optimizer'].state_dict(),
                      step=step, experiment_step=step, experiment=contract, anna_strength=arm['strength'],
                      surfaces=True, pixel_footprints=True, context_pixels=2., actor_textures=True,
                      articulated_single=False, include_stationary=True, motion_consistency=True,
                      motion_code_hash=code_hash(), manifest_hash=contract['manifest_sha'],
                      initialization='random', primary_acceptance=contract['primary_acceptance'])
            atomic_save(ck, out / arm['name'] / 'latest.pt')
            atomic_save(ck, out / arm['name'] / f'step-{step:06d}.pt')
        write_json(out / 'review' / f'step-{step:06d}' / 'sparse-diagnostics.json', results)
        # No best.pt: partial sparse metrics cannot select a visually complete novel
        # view. Human chase review is required before accepting a production model.
        log.write(json.dumps(dict(step=step, event='chase_review_saved', seconds=time.time() - begin)) + '\n')
        print('CHASE REVIEW SAVED', step, flush=True)

    if start == 0:
        review_and_save(0)
    write_json(out / 'status.json', dict(state='running', step=start, target=args.steps, pid=os.getpid(), last_review=start))
    last_review = start
    for step in range(start + 1, args.steps + 1):
        cls, rows = schedule[step - 1]
        loaded = [raw_episode(row) for row in rows]
        nodes = [sample_members(members, step * 2 + j) for j, (_, members) in enumerate(loaded)]
        for arm in arms:
            model, optimizer = arm['model'], arm['optimizer']
            lr = args.lr * (.1 + .9 * .5 * (1 + math.cos(math.pi * step / args.steps)))
            for group in optimizer.param_groups:
                group['lr'] = lr
            model.train(); optimizer.zero_grad(set_to_none=True)
            capture = Activations(model); features = [[], [], []]; tasks = []
            try:
                for j, ((raw, _), selected) in enumerate(zip(loaded, nodes)):
                    cams = [i for i, t in enumerate(raw['targets']) if int((t['kind'] == cls).sum()) >= 8]
                    if not cams:
                        raise ValueError('Sampled class has no observed support')
                    cam = random.Random(step * 2 + j).choice(cams)
                    episode = to_device(raw, 'cuda'); observed = target_to_device(raw['targets'][cam], 'cuda')
                    g = model(episode)
                    for i, h in enumerate(capture.values):
                        features[i].append(h[selected.cuda()])
                    capture.values.clear()
                    with torch.no_grad():
                        reference = render(model(episode, baseline=True), episode, observed)[3]
                    task, _ = reconstruction_loss(render(g, episode, observed), observed, reference_ownership=reference)
                    if g['prior'].any():
                        task = task + .01 * g['opacities'][g['prior']].mean()
                    tasks.append(task)
                task_loss = torch.stack(tasks).mean()
                regularizer = alignment_loss([torch.cat(h) for h in features], torch.Generator(device='cuda').manual_seed(100000 + step), ks=(128, 25, 5))
                lam = arm['strength'] * min(1., max(0., (step - 1000) / 1000))
                loss = task_loss + lam * regularizer
                if not torch.isfinite(loss):
                    raise FloatingPointError(f'Nonfinite loss at {step}/{arm["name"]}')
                loss.backward(); norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                if step == 1 or step % 25 == 0:
                    entry = dict(step=step, arm=arm['name'], task=float(task_loss.detach()), anna=float(regularizer.detach()),
                                 lam=lam, gradient_norm=float(norm), lr=lr, seconds=time.time() - begin)
                    log.write(json.dumps(entry) + '\n'); print(json.dumps(entry), flush=True)
            finally:
                capture.close()
            del g, features, tasks, task, loss, task_loss, regularizer, reference, episode, observed
        stopping = (out / 'STOP').exists() or (args.stop_at is not None and step >= args.stop_at)
        if step in (100, 500, 2000) or step % args.eval_every == 0 or step == args.steps or stopping:
            review_and_save(step); last_review = step
        if step % 25 == 0 or stopping or step == args.steps:
            write_json(out / 'status.json', dict(state='stopped' if stopping else 'running', step=step, target=args.steps,
                       pid=os.getpid(), seconds=time.time() - begin, last_review=last_review, lr=lr))
        if stopping:
            break
    verify_sensors(verified)
    write_json(out / 'status.json', dict(state='complete' if step == args.steps else 'stopped', step=step,
               target=args.steps, last_review=last_review, seconds=time.time() - begin))
    log.close()


if __name__ == '__main__':
    main()
