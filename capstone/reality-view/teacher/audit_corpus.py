"""Inventory every clip, decode all cached orbit views, and rank reproducible teacher failures."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def cached_clip(clip):
    result = dict(path=str(clip), clip=clip.name, labeled=(clip / 'autolabel.json').exists(),
                  cache_views=0, decoded=0, missing=0, corrupt=0, low_confidence=0)
    cache = clip / 'teacher/orbit.json'
    metrics = clip / 'teacher/metrics.json'
    if metrics.exists():
        result['historical_psnr'] = read_json(metrics).get('psnr_heldout')
    if not cache.exists():
        result['cache_status'] = 'absent'
        return result
    data = read_json(cache)
    result['cache_views'] = len(data['views'])
    signals = []
    for view in data['views']:
        try:
            with Image.open(clip / view['img']) as image:
                image.draft('RGB', (96, 56))
                image = image.convert('RGB').resize((96, 56))
                rgb = np.array(image, dtype=np.float32) / 255
            with Image.open(clip / view['conf']) as image:
                confidence = np.asarray(image.convert('L'), dtype=np.float32) / 255
            result['decoded'] += 1
            low = float(confidence.mean()) < .5
            result['low_confidence'] += int(low)
            lower = rgb[19:]
            # Raw screening signals include real markings and real colored objects.
            bright = float(((lower.mean(-1) > .65) & (np.ptp(lower, axis=-1) < .16)).mean())
            colored = float((np.ptp(lower, axis=-1) > .35).mean())
            signals.append(dict(frame=view['frame'], img=view['img'], confidence=float(confidence.mean()),
                                bright_neutral=bright, high_saturation=colored))
        except FileNotFoundError:
            result['missing'] += 1
        except OSError:
            result['corrupt'] += 1
    result['cache_status'] = 'decoded' if result['decoded'] == result['cache_views'] else 'incomplete'
    result['worst_confidence_views'] = sorted(signals, key=lambda r: r['confidence'])[:3]
    result['screening_scope'] = 'Cache confidence and color signals have no registered RGB reference'
    return result


def select_teacher(clip):
    from track import moving_tracks
    labels = clip / 'autolabel.json'
    if not labels.exists():
        return None, 'missing_labels'
    data = read_json(labels)
    tracks = {policy: moving_tracks(data, promote_short=True, class_aware=policy) for policy in (False, True)}
    # These selected fresh baselines already have explicit track identity records.
    preferred = clip / 'teacher_multiclass_20261204'
    folders = [preferred] if (preferred / 'gaussians.pt').exists() else list(clip.iterdir())
    options = []
    for folder in folders:
        if not folder.is_dir() or not (folder / 'gaussians.pt').exists() or not (folder / 'metrics.json').exists():
            continue
        meta = read_json(folder / 'metrics.json')
        if not isinstance(meta.get('psnr_heldout'), (int, float)):
            continue
        policy = meta.get('class_aware')
        candidates = [policy] if policy is not None else [False, True]
        for policy in candidates:
            current = tracks[policy]
            if meta.get('n_moving_tracks') != len(current):
                continue
            if 'track_ids' in meta and meta['track_ids'] != [t['id'] for t in current]:
                continue
            options.append((policy, meta['psnr_heldout'], folder.name, meta))
    if not options:
        present = any(clip.glob('*/gaussians.pt'))
        return None, 'incompatible_or_unscored_checkpoint' if present else 'missing_checkpoint'
    # Prefer a source that includes the promoted actor classes, then its logged holdout score.
    options.sort(key=lambda row: (row[0], row[1]), reverse=True)
    policy, _, name, meta = options[0]
    return dict(teacher=name, policy=policy, identity='stored_ids' if 'track_ids' in meta else 'legacy_count_only'), None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, action='append', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--stage', choices=('cache', 'render'), required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    clips = [clip for root in args.root for clip in sorted(root.iterdir())
             if clip.is_dir() and (clip / 'index.json').exists()]
    if args.stage == 'cache':
        reports = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for result in pool.map(cached_clip, clips):
                reports.append(result)
                if len(reports) % 25 == 0:
                    print(f'Cache checked {len(reports)}/{len(clips)} clips', flush=True)
        (args.out / 'cache.json').write_text(json.dumps(reports, indent=2), encoding='utf-8')
        print('Decoded', sum(r['decoded'] for r in reports), 'views across', len(clips), 'clips', flush=True)
        return

    from audit_road_users import audit
    from render import load_teacher
    import torch
    lane_cases, actor_cases, inventory, reports = [], [], [], []
    for index, clip in enumerate(clips):
        selection, failure = select_teacher(clip)
        entry = dict(path=str(clip), clip=clip.name, selection=selection, status=failure)
        if selection:
            try:
                # The audit infers legacy policy by count. A true/false tie has identical lists in these sources.
                report, _ = audit(clip, selection['teacher'], stride=1)
                reports.append(report)
                entry['status'] = 'rendered_all_holdout'
                for view in report['views']:
                    lanes = view['lanes']
                    if lanes and all(lanes) and lanes[0]['contrast'] > .1:
                        lane_cases.append(dict(path=str(clip), clip=clip.name, teacher=selection['teacher'],
                                               frame=view['frame'], camera=view['camera'],
                                               contrast_ratio=lanes[1]['contrast'] / lanes[0]['contrast'],
                                               reference_contrast=lanes[0]['contrast']))
                    for actor in view['actors']:
                        if actor['pixels'] >= 100:
                            actor_cases.append(dict(path=str(clip), clip=clip.name, teacher=selection['teacher'],
                                                    frame=view['frame'], camera=view['camera'], **actor))
                print(clip.name, selection['teacher'], len(report['views']), 'held-out views', flush=True)
            except (ValueError, OSError) as error:
                entry['status'] = 'render_failed'
                entry['error'] = str(error)
            torch.cuda.empty_cache()
        inventory.append(entry)
        (args.out / 'inventory.json').write_text(json.dumps(inventory, indent=2), encoding='utf-8')
    lanes = sorted(lane_cases, key=lambda row: row['contrast_ratio'])
    actors = sorted(actor_cases, key=lambda row: row['core_psnr'])
    ranking = dict(lanes=lanes, vehicles=[r for r in actors if r['cls'] == 'vehicle'],
                   motorcycles=[r for r in actors if r['cls'] == 'motorcycle'],
                   pedestrians=[r for r in actors if r['cls'] == 'pedestrian'])
    (args.out / 'rankings.json').write_text(json.dumps(ranking, indent=2), encoding='utf-8')
    (args.out / 'holdout.json').write_text(json.dumps(reports, indent=2), encoding='utf-8')

    selected = []
    for kind in ('lanes', 'vehicles', 'motorcycles', 'pedestrians'):
        seen = set()
        for row in ranking[kind]:
            identity = (row['clip'], row.get('id'))
            if identity in seen:
                continue
            selected.append((kind, row))
            seen.add(identity)
            if len(seen) == 4:
                break
    panel = Image.new('RGB', (960, 26 + 250 * len(selected)), '#181818')
    draw = ImageDraw.Draw(panel)
    draw.text((8, 6), 'Held-out logged RGB', fill='white')
    draw.text((488, 6), 'Gaussian reconstruction', fill='white')
    for number, (kind, row) in enumerate(selected):
        gs, scene = load_teacher(row['path'], name=row['teacher'], class_aware=select_teacher(Path(row['path']))[0]['policy'])
        with torch.no_grad():
            f, c = row['frame'], row['camera']
            rendered = gs.render(f, scene.viewmats[f, c], scene.K, scene.W, scene.H, scene.c2w[f, c])[0]
            y = 26 + number * 250
            draw.text((8, y + 3), f'{kind} / {row["clip"]} / frame {f} camera {c} / id {row.get("id", "road")}', fill='white')
            for col, tensor in enumerate((scene.images[f, c].float() / 255, rendered.clamp(0, 1))):
                image = Image.fromarray(tensor.mul(255).byte().cpu().numpy())
                if 'roi' in row:
                    image = image.crop(row['roi'])
                image.thumbnail((470, 225))
                panel.paste(image, (col * 480 + 5, y + 22))
        del gs, scene
        torch.cuda.empty_cache()
    panel.save(args.out / 'worst-cases.jpg', quality=94)
    print('Full inventory', len(inventory), 'rendered', len(reports), flush=True)


if __name__ == '__main__':
    main()
