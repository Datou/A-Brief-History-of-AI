"""Read-only RGB review of LiDAR actor tracks. Never edits labels or reads sidecars.

CLIP scores are review evidence, not calibrated probabilities or deletion rules.
First-return LiDAR projections determine the visible crops; every source and
model revision is recorded so false positives and missed real actors stay auditable.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'unified'))
from data import Clip, assign, ego_to_w0, fingerprint, project
from motion import strict_tracks

MODEL = 'openai/clip-vit-base-patch32'
REVISION = '3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268'
NAMES = ['car', 'sports car', 'taxi', 'SUV', 'van', 'truck', 'bus',
         'motorcycle', 'person', 'building', 'garage', 'wall', 'tree',
         'bush', 'street lamp', 'traffic light', 'road']
TEMPLATES = ['a photo of a {}.', 'a low poly video game {}.']


def extract(manifest, out):
    records = json.loads(manifest.read_text())['records']
    grouped = defaultdict(list)
    for row in records:
        grouped[row['clip']].append(row)
    result = []
    for name, rows in sorted(grouped.items()):
        # Only the compact sensor cache's declared directory is used, never metadata sidecars.
        import gzip, io
        with gzip.open(rows[0]['path'], 'rb') as f:
            raw = torch.load(io.BytesIO(f.read()), weights_only=False, map_location='cpu')
        directory = Path(raw['directory'])
        labels = json.loads((directory / 'autolabel.json').read_text())
        if raw['label_hash'] != fingerprint(directory / 'autolabel.json'):
            raise ValueError(f'Labels changed: {name}')
        clip = Clip(str(directory)); tracks = strict_tracks(labels, clip.hz, True)
        candidates = defaultdict(list)
        K = raw['K'].numpy()
        for row in rows:
            frame = row['frame']; points = clip.points(frame)
            points = points[(points[:, 3] > 1) & (points[:, 3] < 48), :3]
            M = ego_to_w0(labels['poses'][frame])
            world = points @ M[:3, :3].T + M[:3, 3]
            owners = assign(world, tracks, frame)
            for cam, cal in enumerate(clip.calib):
                c2e = np.vstack([cal['c2e'], [0, 0, 0, 1]])
                uv, z, valid = project(points, np.linalg.inv(c2e), K, 420, 252)
                ids = np.flatnonzero(valid)
                ids = ids[np.argsort(z[ids], kind='stable')]
                pixel = uv[ids, 1].astype(int) * 420 + uv[ids, 0].astype(int)
                _, first = np.unique(pixel, return_index=True); ids = ids[first]
                for ti in np.unique(owners[ids]):
                    if ti < 0:
                        continue
                    visible = ids[owners[ids] == ti]
                    if len(visible) < 12:
                        continue
                    xy = uv[visible]
                    lo, hi = xy.min(0), xy.max(0)
                    if min(hi - lo) < 5:
                        continue
                    pad = np.maximum((hi - lo) * .1, 3)
                    box = np.concatenate([np.maximum(lo - pad, 0), np.minimum(hi + pad + 1, [420, 252])]).astype(int)
                    candidates[int(ti)].append(dict(frame=frame, cam=cam, box=box.tolist(),
                                                    points=len(visible), split=row['split']))
        for ti, track in enumerate(tracks):
            views = candidates[ti]
            # Spread observations in time; retain the largest view in each bin.
            frames = sorted({v['frame'] for v in views})
            selected = []
            for subset in np.array_split(frames, min(6, len(frames)) or 1):
                choices = [v for v in views if v['frame'] in subset]
                if choices:
                    selected.append(max(choices, key=lambda v: v['points']))
            folder = out / 'crops' / name
            folder.mkdir(parents=True, exist_ok=True)
            for v in selected:
                image = Image.open(clip.image_path(v['frame'], v['cam'])).convert('RGB').resize((420, 252), Image.Resampling.BICUBIC)
                path = folder / f'{track["id"]}-f{v["frame"]}-c{v["cam"]}.png'
                image.crop(v['box']).save(path); v['crop'] = str(path)
                v['image'] = clip.image_path(v['frame'], v['cam'])
            result.append(dict(clip=name, id=track['id'], cls=track['cls'], moving=track['moving'],
                               dimensions=[track[k] for k in ('l', 'w', 'h')],
                               label_sha=raw['label_hash'], available_views=len(views), views=selected))
        print(f'EXTRACT {name}: {len(tracks)} tracks', flush=True)
    payload = dict(manifest=str(manifest), manifest_sha=fingerprint(manifest),
                   code_sha=fingerprint(__file__), tracks=result, reads_simulator_metadata=False)
    (out / 'crops.json').write_text(json.dumps(payload, indent=2))
    return payload


@torch.inference_mode()
def classify(payload, out):
    from transformers import CLIPModel, CLIPProcessor
    model = CLIPModel.from_pretrained(MODEL, revision=REVISION, local_files_only=True).cuda().eval()
    processor = CLIPProcessor.from_pretrained(MODEL, revision=REVISION, local_files_only=True, use_fast=False)
    prompts = [t.format(n) for n in NAMES for t in TEMPLATES]
    text = model.get_text_features(**{k: v.cuda() for k, v in processor(text=prompts, return_tensors='pt', padding=True).items()})
    text = torch.nn.functional.normalize(text, dim=-1).reshape(len(NAMES), len(TEMPLATES), -1).mean(1)
    text = torch.nn.functional.normalize(text, dim=-1)
    views = [v for t in payload['tracks'] for v in t['views']]
    for start in range(0, len(views), 64):
        batch = views[start:start + 64]
        images = [Image.open(v['crop']).convert('RGB') for v in batch]
        inp = processor(images=images, return_tensors='pt')
        features = model.get_image_features(pixel_values=inp['pixel_values'].cuda())
        scores = (torch.nn.functional.normalize(features, dim=-1) @ text.T).cpu().numpy()
        for v, score in zip(batch, scores):
            v['scores'] = dict(zip(NAMES, map(float, score)))
            v['top'] = NAMES[int(score.argmax())]
            v['actor_minus_background'] = float(score[:9].max() - score[9:].max())
        print(f'CLASSIFY {min(start + 64, len(views))}/{len(views)}', flush=True)
    for t in payload['tracks']:
        t['median_margin'] = float(np.median([v['actor_minus_background'] for v in t['views']])) if t['views'] else None
        t['top_votes'] = dict(Counter(v['top'] for v in t['views']))
    payload.update(model=MODEL, revision=REVISION, names=NAMES, templates=TEMPLATES,
                   warning='Zero-shot similarity only. No automatic label removals. Missing detections are not background proof.')
    (out / 'audit.json').write_text(json.dumps(payload, indent=2))
    ranked = sorted(payload['tracks'], key=lambda t: t['median_margin'] if t['median_margin'] is not None else 1)
    for page in range((len(ranked) + 39) // 40):
        sheet = Image.new('RGB', (1200, 10 * 145), '#20232a'); draw = ImageDraw.Draw(sheet)
        for i, t in enumerate(ranked[page * 40:(page + 1) * 40]):
            x, y = (i % 4) * 300, (i // 4) * 145
            draw.text((x + 2, y + 2), f'{t["clip"]} #{t["id"]} {t["cls"]}', fill='white')
            draw.text((x + 2, y + 17), f'margin {t["median_margin"]} {t["top_votes"]}', fill='white')
            for j, v in enumerate(t['views'][:2]):
                im = Image.open(v['crop']).convert('RGB'); im.thumbnail((145, 105))
                sheet.paste(im, (x + j * 150, y + 36))
        sheet.save(out / f'review-{page:02d}.jpg', quality=90)
    print('AUDIT COMPLETE', len(ranked), 'tracks', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--manifest', type=Path, required=True); ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--reuse-crops', action='store_true')
    args = ap.parse_args(); args.out.mkdir(parents=True, exist_ok=True); torch.set_num_threads(2)
    payload = json.loads((args.out / 'crops.json').read_text()) if args.reuse_crops else extract(args.manifest, args.out)
    if payload['manifest_sha'] != fingerprint(args.manifest):
        raise ValueError('Manifest changed')
    classify(payload, args.out)


if __name__ == '__main__':
    main()
