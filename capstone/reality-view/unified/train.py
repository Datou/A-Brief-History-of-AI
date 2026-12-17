"""Train ONE reconstructor across clips; resume model/optimizer/RNG without scene fitting."""
import argparse
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from data import REVISION, Clip, atomic_save, fingerprint, load_episode, sensor_signature
from model import VERSION, Reconstructor, reconstruction_loss, render, target_to_device, to_device


def load_manifest(path, validation):
    manifest = json.loads(Path(path).read_text(encoding='utf-8'))
    if manifest['revision'] != REVISION:
        raise ValueError('Incompatible episode manifest')
    train, val, test = [], [], []
    for row in manifest['episodes']:
        if row['clip'] in validation:
            val.append(row)
        elif row['clip'].startswith('te-'):
            test.append(row)
        elif row['clip'].startswith('tr-'):
            train.append(row)
    if not train or not val:
        raise ValueError('Need disjoint training and validation clips')
    assert not {r['clip'] for r in train} & {r['clip'] for r in val}
    return train, val, test


def verify_sensors(snapshot):
    for clip_dir, expected in snapshot.items():
        if sensor_signature(Clip(clip_dir)) != expected:
            raise ValueError(f'Sensor files changed during evaluation: {clip_dir}')


def read_episode(row, surfaces=False, verified_sensors=None, pixel_footprints=False, context_pixels=None):
    if context_pixels is not None and not pixel_footprints:
        raise ValueError('Context footprint requires source pixel footprints')
    from derived_cache import read
    episode = read(row['path'], surfaces)
    derived = episode is not None
    if episode is None:
        episode = load_episode(row['path'])
    if episode['revision'] != REVISION:
        raise ValueError('Stale episode version')
    if episode.get('motion_consistency'):
        from motion import REVISION as MOTION_REVISION, code_hash
        if episode['motion_revision']!=MOTION_REVISION or episode['motion_code_hash']!=code_hash():
            raise ValueError('Stale source motion policy; rebuild its cache')
    for key, name in (('label_hash', 'autolabel.json'), ('index_hash', 'index.json')):
        if episode[key] != fingerprint(Path(episode['clip']) / name):
            raise ValueError(f'Stale sensor/label cache: {row["path"]}')
    previous = None if verified_sensors is None else verified_sensors.get(episode['clip'])
    if previous != episode['sensor_signature']:
        if episode['sensor_signature'] != sensor_signature(Clip(episode['clip'])):
            raise ValueError(f'Sensor files changed: {row["path"]}')
        if verified_sensors is not None:
            verified_sensors[episode['clip']] = episode['sensor_signature']
    assert episode['frame'] not in episode['source_frames']
    if surfaces and not derived:
        from surfaces import surface_parameters
        scales, quats, planar = surface_parameters(episode)
        episode.update(surface_scales=scales, surface_quats=quats, surface_planar=planar)
    if pixel_footprints:
        from resolution import source_footprint
        episode['scale_cap']=source_footprint(episode,context_pixels=context_pixels)
    return episode


@torch.no_grad()
def evaluate(model, rows, device, baseline=False, max_views=3, cases=None, surfaces=False, episode_cache=None,
             pixel_footprints=False, context_pixels=None):
    metrics = defaultdict(list)
    model.eval()
    verified = {}
    for row in rows:
        cache_key = (row['path'], surfaces, pixel_footprints, context_pixels)
        if episode_cache is None:
            raw = read_episode(row, surfaces=surfaces, verified_sensors=verified,pixel_footprints=pixel_footprints,context_pixels=context_pixels)
        else:
            if cache_key not in episode_cache:
                episode_cache[cache_key] = read_episode(row, surfaces=surfaces, verified_sensors=verified,pixel_footprints=pixel_footprints,context_pixels=context_pixels)
            raw = episode_cache[cache_key]
            verified[raw['clip']] = raw['sensor_signature']
        episode = to_device(raw, device)
        gaussians = model(episode, baseline=baseline)
        scaffold = gaussians if baseline else model(episode, baseline=True)
        # Cover each present class before filling the remaining slots; a large car must
        # not hide a small person in the opposite camera from validation entirely.
        views = []
        for cls in (4, 3, 2, 1):
            counts = [int((target['kind'] == cls).sum()) for target in raw['targets']]
            cam = int(np.argmax(counts))
            if counts[cam] >= 8 and cam not in views:
                views.append(cam)
        ranked = sorted(range(len(raw['targets'])), key=lambda k:
                       (int((raw['targets'][k]['kind'] >= 2).sum()),
                        int((raw['targets'][k]['kind'] == 1).sum())), reverse=True)
        for cam in ranked:
            if len(views) >= max_views:
                break
            if cam not in views:
                views.append(cam)
        for cam in views:
            target = target_to_device(raw['targets'][cam], device)
            if not (target['kind'] >= 1).any():
                continue
            prediction = render(gaussians, episode, target)
            reference = prediction[3] if baseline else render(scaffold, episode, target)[3]
            loss, values = reconstruction_loss(prediction, target, reference_ownership=reference)
            metrics['loss'].append(float(loss))
            for k, value in values.items():
                metrics[k].append(value)
            if cases is not None:
                cases.append({'clip': row['clip'], 'frame': row['frame'], 'cam': cam,
                              'path': row['path'], 'loss': float(loss), **values})
        del episode, gaussians, scaffold
    summary = {k: float(np.mean(v)) for k, v in metrics.items()}
    for name in ('ground', 'vehicle', 'motorcycle', 'pedestrian'):
        if name + '_mse' in summary:
            summary[name + '_psnr'] = -10 * math.log10(max(summary[name + '_mse'], 1e-10))
    summary['views'] = len(metrics['loss'])
    verify_sensors(verified)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--validation', nargs='+', default=['tr-10206-town', 'tr-10207-city'])
    ap.add_argument('--steps', type=int, default=3000)
    ap.add_argument('--eval-every', type=int, default=250)
    ap.add_argument('--lr', type=float, default=.0003)
    ap.add_argument('--width', type=int, default=64)
    ap.add_argument('--queries', type=int, default=128)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--init-from', help='Explicitly reuse a compatible earlier shared network on a new cache/version')
    ap.add_argument('--require-classes', type=int, nargs='+', default=[1, 2, 3, 4])
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--surfaces', action='store_true', help='Source-local anisotropic surface initialization')
    ap.add_argument('--pixel-footprints',action='store_true',help='Actor covariance cap from native SOURCE pixel size')
    ap.add_argument('--context-pixels',type=float,help='Also cap fixed-context covariance in SOURCE pixels')
    args = ap.parse_args()
    if args.context_pixels is not None and (not math.isfinite(args.context_pixels) or args.context_pixels<=0 or not args.pixel_footprints):
        ap.error('--context-pixels requires a positive size and --pixel-footprints')
    torch.set_num_threads(2)
    random.seed(91); np.random.seed(91); torch.manual_seed(91)
    train, val, test = load_manifest(args.manifest, set(args.validation))
    for cls in args.require_classes:
        if not any(cls in row.get('kinds', []) for row in train):
            raise ValueError(f'Training class {cls} has no supported windows')
        if not any(cls in row.get('kinds', []) for row in val):
            raise ValueError(f'Validation class {cls} has no supported windows')
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    split = {'train': train, 'validation': val, 'test': test, 'version': VERSION,
             'manifest_hash': fingerprint(args.manifest), 'configuration': vars(args)}
    split_path = out / 'data_manifest.json'
    model = Reconstructor(args.width, args.queries).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    start = 0
    best = float('inf')
    if args.init_from:
        if args.resume:
            ap.error('--init-from and --resume are mutually exclusive')
        previous = torch.load(args.init_from, weights_only=False, map_location=args.device)
        if previous['config'] != model.config:
            raise ValueError('Warm start network shape mismatch')
        model.load_state_dict(previous['model'], strict=True)
        split['initial_shared_checkpoint'] = {'path': args.init_from, 'hash': fingerprint(args.init_from),
                                               'version': previous['version'], 'step': previous['step']}
    if args.resume:
        ck = torch.load(out / 'latest.pt', weights_only=False, map_location=args.device)
        saved_split = json.loads(split_path.read_text(encoding='utf-8'))
        if saved_split['manifest_hash'] != split['manifest_hash'] or saved_split['validation'] != val:
            raise ValueError('Resume requires the exact same dataset and split')
        if bool(saved_split['configuration'].get('surfaces')) != args.surfaces:
            raise ValueError('Resume surface geometry mode must match')
        if bool(saved_split['configuration'].get('pixel_footprints')) != args.pixel_footprints:
            raise ValueError('Resume source pixel footprint mode must match')
        if saved_split['configuration'].get('context_pixels') != args.context_pixels:
            raise ValueError('Resume context pixel footprint mode must match')
        if ck['version'] != VERSION or ck['config'] != model.config:
            raise ValueError('Incompatible model configuration')
        model.load_state_dict(ck['model']); optimizer.load_state_dict(ck['optimizer'])
        start, best = ck['step'], ck['best']
        random.setstate(ck['python_rng']); torch.set_rng_state(ck['torch_rng'].cpu())
        if 'cuda_rng' in ck and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([x.cpu() for x in ck['cuda_rng']])
    elif (out / 'latest.pt').exists():
        raise ValueError('Existing checkpoint: use --resume or a new output directory')
    else:
        split_path.write_text(json.dumps(split, indent=2), encoding='utf-8')
    categories = {i: defaultdict(list) for i in (1, 2, 3, 4)}
    for row in train:
        for kind in row.get('kinds', [1, 2]):
            if kind in categories:
                categories[kind][row['clip']].append(row)
    # CPU cache; only one episode is on GPU. Clip-balanced before episode/view sampling.
    cache = {}
    log = open(out / 'training.jsonl', 'a', encoding='utf-8', buffering=1)
    if not start:
        baseline = evaluate(model, val, args.device, baseline=True, surfaces=args.surfaces,pixel_footprints=args.pixel_footprints,context_pixels=args.context_pixels)
        (out / 'baseline.json').write_text(json.dumps(baseline, indent=2), encoding='utf-8')
        print('BASELINE ' + json.dumps(baseline), flush=True)
    begin = time.time()
    for step in range(start + 1, args.steps + 1):
        selected_class = random.choice([k for k, v in categories.items() if v])
        class_clips = categories[selected_class]
        row = random.choice(class_clips[random.choice(sorted(class_clips))])
        if row['path'] not in cache:
            cache[row['path']] = read_episode(row, surfaces=args.surfaces,pixel_footprints=args.pixel_footprints,context_pixels=args.context_pixels)
        raw = cache[row['path']]
        episode = to_device(raw, args.device)
        cameras = [i for i, t in enumerate(raw['targets']) if (t['kind'] >= 1).sum() >= 32]
        if not cameras:
            raise ValueError(f'No supported training views: {row["path"]}')
        # Pick an actual view of the class selected above, including rare VRUs.
        actor_cameras = [i for i in cameras if (raw['targets'][i]['kind'] == selected_class).sum() >= 8]
        cam = random.choice(actor_cameras or cameras)
        target = target_to_device(raw['targets'][cam], args.device)
        model.train(); optimizer.zero_grad(set_to_none=True)
        gaussians = model(episode)
        with torch.no_grad():
            reference = render(model(episode, baseline=True), episode, target)[3]
        loss, values = reconstruction_loss(render(gaussians, episode, target), target,
                                            reference_ownership=reference)
        prior = gaussians['prior']
        if prior.any():
            loss = loss + .01 * gaussians['opacities'][prior].mean()
        if not torch.isfinite(loss):
            raise FloatingPointError(f'Non-finite loss at step {step}: {row}')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if step % 25 == 0:
            entry = {'step': step, 'clip': row['clip'], 'loss': float(loss.detach()),
                     'seconds': round(time.time() - begin, 2), **values}
            log.write(json.dumps(entry) + '\n')
            print(json.dumps(entry), flush=True)
        del episode, target, gaussians, loss
        if step % args.eval_every == 0 or step == args.steps:
            validation = evaluate(model, val, args.device, surfaces=args.surfaces,pixel_footprints=args.pixel_footprints,context_pixels=args.context_pixels)
            improved = validation['loss'] < best
            best = min(best, validation['loss'])
            ck = {'version': VERSION, 'config': model.config, 'model': model.state_dict(),
                  'optimizer': optimizer.state_dict(), 'step': step, 'best': best,
                  'python_rng': random.getstate(), 'torch_rng': torch.get_rng_state(),
                  'cuda_rng': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                  'validation': validation, 'manifest_hash': fingerprint(args.manifest)}
            ck['surfaces'] = args.surfaces
            ck['pixel_footprints'] = args.pixel_footprints
            ck['context_pixels'] = args.context_pixels
            ck['actor_textures'] = bool(json.loads(Path(args.manifest).read_text(encoding='utf-8')).get('actor_textures') is True)
            ck['articulated_single'] = bool(json.loads(Path(args.manifest).read_text(encoding='utf-8')).get('articulated_single'))
            ck['include_stationary'] = bool(json.loads(Path(args.manifest).read_text(encoding='utf-8')).get('include_stationary'))
            manifest=json.loads(Path(args.manifest).read_text(encoding='utf-8'))
            ck['motion_consistency']=bool(manifest.get('motion_consistency'))
            if ck['motion_consistency']:ck['motion_code_hash']=manifest['motion_code_hash']
            atomic_save(ck, out / 'latest.pt')
            if improved:
                atomic_save(ck, out / 'best.pt')
            result = {'step': step, 'validation': validation, 'best': best}
            log.write(json.dumps(result) + '\n'); print('VALIDATION ' + json.dumps(result), flush=True)
    log.close()


if __name__ == '__main__':
    main()
