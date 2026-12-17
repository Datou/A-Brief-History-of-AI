"""Paired, cross-clip shared GS training: none / ANNA .03 / ANNA .3.

No scene-specific parameters. Geometry policy and source tensors are frozen;
target sensors only enter reconstruction losses. A single predeclared schedule
feeds every arm, including the same two clips and cameras at every update.
"""
import argparse
import copy
import json
import math
import random
import time
from pathlib import Path

import torch

from anna import EncoderActivations, alignment_loss, sample_nodes
from data import atomic_save, fingerprint
from model import Reconstructor, reconstruction_loss, render, target_to_device, to_device
from motion import code_hash
from train import evaluate, read_episode, verify_sensors


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2), encoding='utf-8')
    temporary.replace(path)


def learning_rate(step, start, end, initial, final):
    if final is None:
        return initial
    fraction = min(1., max(0., (step - start) / (end - start)))
    return final + .5 * (initial - final) * (1 + math.cos(math.pi * fraction))


def continuation(parent, strengths, initial, initial_path, split_path, steps, lr, warmup, full_at, stopped=False):
    """Explicit new stage; never weaken exact --resume or change old artifacts."""
    root = Path(parent)
    previous = json.loads((root / 'experiment.json').read_text(encoding='utf-8'))
    expected = dict(initial_hash=fingerprint(initial_path), split_hash=fingerprint(split_path),
                    motion_code_hash=code_hash(), regularizer_hash=fingerprint(Path(__file__).with_name('anna.py')),
                    lr=lr, warmup=warmup, full_at=full_at)
    for key, value in expected.items():
        if previous[key] != value:
            raise ValueError(f'Continuation changes {key}')
    # The trainer may add continuation/metadata handling, not change network/data math.
    for name in ('model.py', 'train.py', 'resolution.py', 'surfaces.py'):
        snapshot = root / 'implementation' / name
        if not snapshot.exists() or fingerprint(snapshot) != fingerprint(Path(__file__).with_name(name)):
            raise ValueError(f'Continuation implementation differs: {name}')
    if not stopped and steps <= previous['steps']:
        raise ValueError('Continuation must extend the completed step budget')
    status = json.loads((root / 'status.json').read_text(encoding='utf-8')) if stopped else None
    if stopped and (status['state'] != 'stopped' or steps != previous['steps'] or status['step'] >= steps):
        raise ValueError('Execution-only continuation needs a saved stop and the same budget')
    loaded, hashes = {}, {}
    for strength in strengths:
        if strength not in previous['strengths']:
            raise ValueError('Continuation needs an existing regularizer arm')
        name = 'none' if strength == 0 else f'anna-{strength:g}'
        latest = torch.load(root / name / 'latest.pt', map_location='cpu', weights_only=False)
        best = torch.load(root / name / 'best.pt', map_location='cpu', weights_only=False)
        for ck in (latest, best):
            if (ck['experiment'] != previous or ck['anna_strength'] != strength
                    or ck['manifest_hash'] != initial['manifest_hash'] or ck['config'] != initial['config']
                    or ck['version'] != initial['version'] or ck.get('motion_code_hash') != code_hash()):
                raise ValueError(f'Incompatible parent checkpoint: {name}')
        expected_step = status['step'] if stopped else previous['steps']
        if latest['experiment_step'] != expected_step:
            raise ValueError('Parent stage must have matching completed/safely stopped checkpoints')
        if 'optimizer' not in latest or best['validation']['loss'] != latest['best']:
            raise ValueError('Parent optimizer/best selection is incomplete')
        loaded[name] = dict(latest=latest, best=best)
        hashes[name] = {key: fingerprint(root / name / (key + '.pt')) for key in ('latest', 'best')}
    lineage = dict(path=str(root.resolve()), experiment_hash=fingerprint(root / 'experiment.json'),
                   start_step=status['step'] if stopped else previous['steps'], checkpoints=hashes,
                   parent_state='stopped' if stopped else 'complete')
    return loaded, lineage


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True, help='Frozen motion-corrected initial shared run')
    ap.add_argument('--out', required=True)
    ap.add_argument('--steps', type=int, default=2500)
    ap.add_argument('--eval-every', type=int, default=500)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--warmup', type=int, default=1000)
    ap.add_argument('--full-at', type=int, default=2000)
    ap.add_argument('--strengths', type=float, nargs='+', default=[0., .03, .3])
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--extend-from', help='New directory, continuing completed paired arms and Adam states')
    ap.add_argument('--lr-final', type=float, help='Cosine decay to this LR at --steps; off by default')
    ap.add_argument('--decay-from', type=int, default=2500)
    ap.add_argument('--milestones', type=int, nargs='*', default=[])
    ap.add_argument('--continue-stopped', action='store_true', help='New execution stage at the same budget after safe STOP')
    ap.add_argument('--fast-sampling', action='store_true', help='Index-identical source membership cache/vectorized interleaving')
    args = ap.parse_args()
    if not (0 <= args.warmup < args.full_at <= args.steps):
        ap.error('Require 0 <= warmup < full-at <= steps')
    if len(set(args.strengths)) != len(args.strengths) or any(not math.isfinite(s) or s < 0 for s in args.strengths):
        ap.error('Strengths must be unique and nonnegative')
    if not args.strengths or args.eval_every < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        ap.error('Need arms, a positive evaluation interval and finite positive LR')
    if args.lr_final is not None and (not 0 < args.lr_final <= args.lr or not 0 <= args.decay_from < args.steps):
        ap.error('Cosine decay needs 0 < final LR <= LR and 0 <= decay-from < steps')
    if any(s < 1 or s > args.steps or s % args.eval_every for s in args.milestones):
        ap.error('Milestones must be evaluated steps within the budget')
    torch.set_num_threads(2)
    torch.manual_seed(91)
    initial_path = Path(args.run) / 'best.pt'
    initial = torch.load(initial_path, map_location='cpu', weights_only=False)
    if not initial.get('motion_consistency') or initial.get('motion_code_hash') != code_hash():
        raise ValueError('Need current frozen source-motion checkpoint')
    split = json.loads((Path(args.run) / 'data_manifest.json').read_text(encoding='utf-8'))
    train, val = split['train'], split['validation']
    assert not {r['clip'] for r in train} & {r['clip'] for r in val + split['test']}
    if not train or not val:
        raise ValueError('Need disjoint training and validation clips')
    parents, lineage = {}, None
    if args.continue_stopped and not args.extend_from:
        ap.error('--continue-stopped requires --extend-from')
    if args.extend_from:
        if Path(args.extend_from).resolve() == Path(args.out).resolve():
            raise ValueError('Continuation must use a new output directory')
        parents, lineage = continuation(args.extend_from, args.strengths, initial, initial_path,
                                        Path(args.run) / 'data_manifest.json', args.steps,
                                        args.lr, args.warmup, args.full_at, stopped=args.continue_stopped)
        if args.continue_stopped:
            previous = json.loads((Path(args.extend_from) / 'experiment.json').read_text(encoding='utf-8'))
            for key in ('steps', 'strengths', 'lr_final', 'decay_from', 'eval_every', 'milestones'):
                if previous[key] != vars(args)[key]:
                    raise ValueError(f'Execution-only continuation changes {key}')
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    if (out / 'STOP').exists():
        raise ValueError('STOP is present; explicitly remove it before starting/resuming')
    contract = {k: v for k, v in vars(args).items() if k != 'resume'}
    contract.update(initial_hash=fingerprint(initial_path), motion_code_hash=code_hash(),
                    trainer_hash=fingerprint(__file__), regularizer_hash=fingerprint(Path(__file__).with_name('anna.py')),
                    split_hash=fingerprint(Path(args.run) / 'data_manifest.json'),
                    upstream='the-puzzler/ANNA@7d2f109b22e354c0d9d2502bd41289be8039bb20',
                    note='Single paired seed; batch=2 distinct clips; source-only encoder activations; k=128,5; 512 anchors / 1024 pool maximum.')
    if args.fast_sampling:
        contract['fast_sampling_hash'] = fingerprint(Path(__file__).with_name('fast_sampling.py'))
    if lineage is not None:
        contract['continuation'] = lineage
    plan_path = out / 'experiment.json'
    if plan_path.exists():
        if not args.resume or json.loads(plan_path.read_text(encoding='utf-8')) != contract:
            raise ValueError('Existing experiment: exact contract and --resume required')
    elif args.resume:
        raise ValueError('No experiment to resume')
    else:
        write_json(plan_path, contract)
    categories = {cls: {} for cls in (1, 2, 3, 4)}
    for row in train:
        for cls in row['kinds']:
            if cls in categories:
                categories[cls].setdefault(row['clip'], []).append(row)
    rng = random.Random(912)
    schedule = []
    for step in range(1, args.steps + 1):
        cls = rng.choice([c for c, clips in categories.items() if len(clips) >= 2])
        clips = rng.sample(sorted(categories[cls]), 2)
        schedule.append([cls, [rng.choice(categories[cls][c]) for c in clips]])
    if lineage is not None:
        previous_schedule = json.loads((Path(args.extend_from) / 'schedule.json').read_text(encoding='utf-8'))
        if previous_schedule[:lineage['start_step']] != schedule[:lineage['start_step']]:
            raise ValueError('Continuation source sampling prefix changed')
    write_json(out / 'schedule.json', schedule)
    cache, verified, validation_cache, sampling_members = {}, {}, {}, {}
    if args.fast_sampling:
        from fast_sampling import prepare_members, sample_members
    options = dict(surfaces=initial['surfaces'], pixel_footprints=initial['pixel_footprints'],
                   context_pixels=initial['context_pixels'])

    def raw_episode(row):
        if row['path'] not in cache:
            cache[row['path']] = read_episode(row, verified_sensors=verified, **options)
        return cache[row['path']]

    def validate(model):
        return evaluate(model, val, 'cuda', episode_cache=validation_cache, **options)

    arms = []
    for strength in args.strengths:
        name = 'none' if strength == 0 else f'anna-{strength:g}'
        directory = out / name; directory.mkdir(exist_ok=True)
        model = Reconstructor(**initial['config']).cuda()
        model.load_state_dict(initial['model'], strict=True)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        arm_split = copy.deepcopy(split)
        arm_split['configuration'].update(anna_strength=strength, paired_experiment=str(out))
        arm_split['initial_shared_checkpoint'] = {'path': str(initial_path), 'hash': contract['initial_hash']}
        write_json(directory / 'data_manifest.json', arm_split)
        arm = dict(name=name, strength=strength, directory=directory, model=model,
                   optimizer=optimizer, step=0, best=float('inf'))
        if args.resume:
            ck = torch.load(directory / 'latest.pt', weights_only=False, map_location='cuda')
            if ck['experiment'] != contract:
                raise ValueError('Checkpoint experiment mismatch')
            model.load_state_dict(ck['model']); optimizer.load_state_dict(ck['optimizer'])
            arm.update(step=ck['experiment_step'], best=ck['best'])
        elif lineage is not None:
            ck = parents[name]['latest']
            model.load_state_dict(ck['model'], strict=True); optimizer.load_state_dict(ck['optimizer'])
            arm.update(step=ck['experiment_step'], best=ck['best'])
            inherited = dict(parents[name]['best'], experiment=contract)
            inherited['initial_source_profile'] = inherited.pop('source_profile_override', inherited.get('initial_source_profile'))
            atomic_save(inherited, directory / 'best.pt')
        arm['validation'] = ck['validation'] if args.resume or lineage is not None else None
        arms.append(arm)
    # Refuse partial checkpoints rather than silently pairing different updates.
    if len({arm['step'] for arm in arms}) != 1:
        raise ValueError('Partial paired save: arms are at different updates')

    def save(arm, step, validation):
        improved = validation['loss'] < arm['best']
        arm['best'] = min(arm['best'], validation['loss'])
        ck = {k: v for k, v in initial.items() if k not in ('model', 'optimizer', 'python_rng', 'torch_rng', 'cuda_rng', 'source_profile_override')}
        # The initial source-policy ablation had unchanged learned tensors. That
        # claim is initialization history, not a claim about newly trained weights.
        ck['initial_source_profile'] = initial.get('source_profile_override')
        ck.update(model=arm['model'].state_dict(), optimizer=arm['optimizer'].state_dict(),
                  step=initial['step'] + step, experiment_step=step,
                  best=arm['best'], validation=validation, experiment=contract, anna_strength=arm['strength'])
        atomic_save(ck, arm['directory'] / 'latest.pt')
        if improved:
            atomic_save(ck, arm['directory'] / 'best.pt')
        if step in args.milestones:
            atomic_save(ck, arm['directory'] / f'step-{step:06d}.pt')
        arm['validation'] = validation
        log.write(json.dumps(dict(arm=arm['name'], step=step, validation=validation, best=arm['best'])) + '\n')
        print('VALIDATION ' + json.dumps(dict(arm=arm['name'], step=step, best=arm['best'], metrics=validation)), flush=True)

    log = open(out / 'training.jsonl', 'a', encoding='utf-8', buffering=1)
    start = arms[0]['step']
    if start == 0:
        validation = validate(arms[0]['model'])
        for arm in arms:
            save(arm, 0, validation)
    elif not args.resume:
        for arm in arms:
            save(arm, start, arm['validation'])
    begin = time.time()
    write_json(out / 'status.json', dict(state='running', step=start, target=args.steps))
    for step in range(start + 1, args.steps + 1):
        cls, rows = schedule[step - 1]
        raws = [raw_episode(row) for row in rows]
        if args.fast_sampling:
            for row, raw in zip(rows, raws):
                if row['path'] not in sampling_members:
                    sampling_members[row['path']] = prepare_members(raw)
            nodes = [sample_members(sampling_members[row['path']], step * 2 + j) for j, row in enumerate(rows)]
        else:
            nodes = [sample_nodes(raw, step * 2 + j) for j, raw in enumerate(raws)]
        cameras = []
        for j, raw in enumerate(raws):
            candidates = [i for i, t in enumerate(raw['targets']) if int((t['kind'] == cls).sum()) >= 8]
            if not candidates:
                candidates = [i for i, t in enumerate(raw['targets']) if int((t['kind'] >= 1).sum()) >= 32]
            if not candidates:
                raise ValueError(f'No supported target in {rows[j]}')
            cameras.append(random.Random(step * 2 + j).choice(candidates))
        episodes = [to_device(raw, 'cuda') for raw in raws]
        targets = [target_to_device(raw['targets'][cam], 'cuda') for raw, cam in zip(raws, cameras)]
        for arm in arms:
            model, optimizer = arm['model'], arm['optimizer']
            current_lr = learning_rate(step, args.decay_from, args.steps, args.lr, args.lr_final)
            for group in optimizer.param_groups:
                group['lr'] = current_lr
            model.train(); optimizer.zero_grad(set_to_none=True)
            capture = EncoderActivations(model)
            features = [[], []]; tasks = []
            try:
                for episode, target, selected in zip(episodes, targets, nodes):
                    g = model(episode)
                    for i, h in enumerate(capture.values):
                        features[i].append(h[selected.to(h.device)])
                    capture.values.clear()
                    with torch.no_grad():
                        reference = render(model(episode, baseline=True), episode, target)[3]
                    loss, _ = reconstruction_loss(render(g, episode, target), target, reference_ownership=reference)
                    if g['prior'].any():
                        loss = loss + .01 * g['opacities'][g['prior']].mean()
                    tasks.append(loss)
                task = torch.stack(tasks).mean()
                layers = [torch.cat(h) for h in features]
                generator = torch.Generator(device='cuda').manual_seed(100000 + step)
                regularizer = alignment_loss(layers, generator)
                lam = arm['strength'] * min(1., max(0., (step - args.warmup) / (args.full_at - args.warmup)))
                loss = task + lam * regularizer
                if not torch.isfinite(loss):
                    raise FloatingPointError(f'Nonfinite {arm["name"]} at {step}')
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                if step == 1 or step % 25 == 0:
                    entry = dict(step=step, arm=arm['name'], clips=[r['clip'] for r in rows],
                                 task=float(task.detach()), anna=float(regularizer.detach()), lam=lam,
                                 gradient_norm=float(norm), lr=current_lr, seconds=round(time.time() - begin, 2))
                    log.write(json.dumps(entry) + '\n'); print(json.dumps(entry), flush=True)
            finally:
                capture.close()
            del g, features, layers, tasks, loss, task, regularizer, reference
        del episodes, targets
        stopping = (out / 'STOP').exists()
        if step % args.eval_every == 0 or step == args.steps or stopping:
            verify_sensors(verified)
            if code_hash() != contract['motion_code_hash']:
                raise ValueError('Source motion implementation changed while training')
            for arm in arms:
                save(arm, step, validate(arm['model']))
        if step % 25 == 0 or stopping or step == args.steps:
            write_json(out / 'status.json', dict(state='stopped' if stopping else 'running', step=step,
                       target=args.steps, lr=current_lr, seconds=round(time.time() - begin, 2),
                       validation={a['name']: a['validation'] for a in arms}))
        if stopping:
            break
    verify_sensors(verified)
    log.close()
    complete = step == args.steps if start < args.steps else True
    write_json(out / 'status.json', dict(state='complete' if complete else 'stopped', step=step if start < args.steps else start,
               target=args.steps, validation={a['name']: a['validation'] for a in arms}))
    print('PAIRED TRAINING COMPLETE' if complete else 'PAIRED TRAINING STOPPED', flush=True)


if __name__ == '__main__':
    main()
