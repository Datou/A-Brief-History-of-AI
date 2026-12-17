"""Balanced class/clip sampling; all camera pairs share exactly one timestamp."""
from collections import defaultdict
from functools import lru_cache
import gzip
import io
import json
import hashlib
from pathlib import Path
import numpy as np
import torch


@lru_cache(maxsize=16)
def read(path):
    with gzip.open(path, 'rb') as f:
        return torch.load(io.BytesIO(f.read()), map_location='cpu', weights_only=False)


def pair(row, cam, side=1):
    raw = read(row['path'])
    # Camera IDs in these frozen logs follow the six 60-degree surround directions.
    other = (cam + side) % 6
    ids = [cam, other]
    image = raw['rgb'][ids].permute(0, 3, 1, 2).float().div(255)[None]
    return dict(image=image, depth=raw['depth'][ids][None], kind=raw['kind'][ids].long()[None],
                c2e=raw['c2e'][ids][None], K=raw['K'].expand(1, 2, 3, 3).clone())


def device(sample):
    return {k: v.cuda(non_blocking=True) for k, v in sample.items()}


class Samples:
    def __init__(self, path):
        self.manifest = json.loads(Path(path).read_text())
        self.rows = self.manifest['records']
        for row in self.rows:
            with Path(row['path']).open('rb') as f:
                if hashlib.file_digest(f, 'sha256').hexdigest() != row['cache_sha']:
                    raise ValueError(f'Supervision cache changed: {row["path"]}')
        self.banks = {cls: defaultdict(list) for cls in range(1, 5)}
        for row in self.rows:
            if row['split'] != 'train':
                continue
            for cls in range(1, 5):
                cams = [i for i, c in enumerate(row['counts']) if c[cls] >= (64 if cls == 1 else 8)]
                if cams:
                    self.banks[cls][row['clip']].append((row, cams))
        if any(not b for b in self.banks.values()):
            raise ValueError('Missing a training class')
        train_clips = {r['clip'] for r in self.rows if r['split'] == 'train'}
        assert not train_clips & {r['clip'] for r in self.rows if r['split'] != 'train'}

    def choose(self, rng, micro):
        cls = (1, 2, 2, 3, 4)[micro % 5]
        bank = self.banks[cls]; clips = sorted(bank)
        clip = clips[int(rng.integers(len(clips)))]; choices = bank[clip]
        row, cams = choices[int(rng.integers(len(choices)))]; cam = cams[int(rng.integers(len(cams)))]
        side = 1 if rng.integers(2) else -1
        return row, cam, side, cls

    def validation(self, limit=12):
        selected, seen = [], set()
        rows = [r for r in self.rows if r['split'] == 'validation']
        for cls in (4, 3, 2, 1):
            eligible = [(r, c) for r in rows for c, counts in enumerate(r['counts']) if counts[cls] >= 16]
            # Spread each class across clips before selecting a second view from one clip.
            per_clip = defaultdict(list)
            for r,c in eligible:
                per_clip[r['clip']].append((r,c))
            spread = [values[i] for i in range(max(map(len,per_clip.values()),default=0))
                      for _,values in sorted(per_clip.items()) if i<len(values)]
            for r, c in spread:
                key = (r['clip'], r['frame'], c)
                if key not in seen:
                    selected.append((r, c, 1)); seen.add(key)
                if len(selected) >= (4 - cls + 1) * 3:
                    break
        return selected[:limit]
