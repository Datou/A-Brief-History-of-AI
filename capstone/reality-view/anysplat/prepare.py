"""Extract synchronous RGB/first-return supervision from frozen sensor episodes."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import numpy as np
from PIL import Image
import torch
torch.set_num_threads(1)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'unified'))
from data import load_episode, fingerprint, sensor_signature, Clip

VERSION = 'anysplat-synchronous-v1'


def atomic_json(data, path):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2), encoding='utf-8')
    os.replace(tmp, path)


def prepare_one(row, out):
    path = Path(out) / Path(row['path']).name
    source_sha = fingerprint(row['path'])
    if path.exists():
        with gzip.open(path, 'rb') as f:
            saved = torch.load(io.BytesIO(f.read()), map_location='cpu', weights_only=False)
        if saved['source_sha'] == source_sha and saved['version'] == VERSION:
            return saved['record']
        raise ValueError(f'Existing incompatible target cache: {path}')
    raw = load_episode(row['path'])
    assert raw['label_hash'] == fingerprint(Path(raw['clip']) / 'autolabel.json')
    assert raw['index_hash'] == fingerprint(Path(raw['clip']) / 'index.json')
    clip = Clip(raw['clip'])
    assert raw['sensor_signature'] == sensor_signature(clip)
    assert (raw['width'], raw['height']) == (480, 288)
    rgb, depth, kinds = [], [], []
    counts = []
    for t in raw['targets']:
        rgb.append(torch.from_numpy(np.asarray(Image.fromarray(t['rgb'].numpy()).resize((420, 252), Image.Resampling.BICUBIC)).copy()))
        kinds.append(torch.from_numpy(np.asarray(Image.fromarray(t['kind'].numpy().astype('uint8')).resize((420, 252), Image.Resampling.NEAREST)).copy()))
        # Sparse first-return downsampling: retain the nearest measured return per output pixel.
        z = t['depth'].numpy(); yy, xx = np.nonzero(np.isfinite(z))
        index = np.floor(yy * .875).astype(int) * 420 + np.floor(xx * .875).astype(int)
        resized = np.full(420 * 252, np.inf, np.float32)
        np.minimum.at(resized, index, z[yy, xx]); depth.append(torch.from_numpy(resized.reshape(252, 420)))
        counts.append([int((kinds[-1] == cls).sum()) for cls in range(5)])
    record = dict(path=str(path), clip=row['clip'], frame=row['frame'], near=row.get('near', False), split=row['split'], counts=counts)
    K = raw['K'].clone(); K[:2] *= .875
    c2e = torch.tensor(np.array([np.vstack([c['c2e'], [0, 0, 0, 1]]) for c in clip.calib]), dtype=torch.float32)
    saved = dict(version=VERSION, source_sha=source_sha, record=record, rgb=torch.stack(rgb), depth=torch.stack(depth),
                 kind=torch.stack(kinds), K=K, c2e=c2e, sensor_signature=raw['sensor_signature'],
                 label_hash=raw['label_hash'], index_hash=raw['index_hash'], source_episode=row['path'], directory=raw['clip'])
    tmp = path.with_suffix(path.suffix + '.tmp')
    with gzip.open(tmp, 'wb', compresslevel=1) as f:
        torch.save(saved, f)
    os.replace(tmp, path)
    return record


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', type=Path, required=True); ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args(); args.out.mkdir(parents=True, exist_ok=True)
    rows = json.loads(args.manifest.read_text())['episodes']
    # Near/base windows at the same timestamp have identical synchronous supervision.
    rows = list({(r['clip'], r['frame'], r['split']): r for r in rows}.values())
    splits = {s: {r['clip'] for r in rows if r['split'] == s} for s in ('train', 'validation', 'test')}
    assert all(not splits[a] & splits[b] for a, b in [('train', 'validation'), ('train', 'test'), ('validation', 'test')])
    records = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(prepare_one, r, str(args.out)) for r in rows]):
            records.append(future.result())
            if len(records) % 20 == 0:
                print(f'{len(records)}/{len(rows)} synchronous samples', flush=True)
    records.sort(key=lambda r: (r['split'], r['clip'], r['frame']))
    for r in records:
        r['cache_sha'] = fingerprint(r['path'])
    atomic_json(dict(version=VERSION, source_manifest=str(args.manifest), source_manifest_sha=fingerprint(args.manifest),
                     records=records, note='Same timestamp across cameras; RGB is both observed input and reconstruction supervision. LiDAR is supervision, not network input. No simulator data.'), args.out / 'manifest.json')
    print('SYNCHRONOUS TARGET CACHE COMPLETE', len(records), flush=True)


if __name__ == '__main__':
    main()
