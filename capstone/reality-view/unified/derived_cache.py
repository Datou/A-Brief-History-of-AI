"""Optional exact CPU preprocessing cache, keyed by full source bytes and transform code.

Only explicit prepare_cache.py writes it. Readers can always use original episodes.
Cached inputs contain no network outputs, gradients or evaluation identities.
"""
from pathlib import Path
import hashlib
import os
import shutil
import torch

DEFAULT = Path.home() / '.codex/data/reality-unified-derived-cache-v1'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cache_path(source, surfaces, directory=None):
    code = digest(Path(__file__).with_name('surfaces.py')) if surfaces else 'raw'
    key = hashlib.sha256((digest(source) + code).encode()).hexdigest()
    return Path(directory or DEFAULT) / (key + '.pt')


def read(source, surfaces, directory=None):
    destination = cache_path(source, surfaces, directory)
    if destination.exists():
        episode = torch.load(destination, weights_only=False, map_location='cpu')
        return episode
    return None


def write(episode, source, surfaces, directory=None):
    destination = cache_path(source, surfaces, directory)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(destination.parent).free < 1024**3:
        raise RuntimeError('Derived cache stopped with less than 1 GiB free; original episodes are unchanged')
    tmp = destination.with_suffix(f'.{os.getpid()}.tmp')
    torch.save(episode, tmp)
    os.replace(tmp, destination)
    return destination
