"""Check index identity, including ragged groups and the shared RNG order."""
import json
from pathlib import Path

import torch

from anna import sample_nodes
from data import load_episode
from fast_sampling import prepare_members, sample_members


def check(raw):
    members = prepare_members(raw)
    for budget in (1, 7, 128, 200):
        for seed in (0, 81, 8434):
            assert torch.equal(sample_nodes(raw, seed, budget), sample_members(members, seed, budget))


def main():
    torch.set_num_threads(2)
    raw = dict(kind=torch.tensor([0, 1, 2, 2, 2, 3, 4]),
               group=torch.tensor([0] * 8 + [1] * 401 + [2] * 250 + [3] * 3 + [4] * 101 + [5] + [6] * 2))
    check(raw)
    root = Path.home() / '.codex/data/reality-anna-long-20261206'
    schedule = json.loads((root/'schedule.json').read_text())
    paths = dict.fromkeys(row['path'] for _, rows in schedule[4000:4003] for row in rows)
    for path in paths:
        check(load_episode(path))
    empty = dict(kind=torch.tensor([0]), group=torch.zeros(10, dtype=torch.long))
    try:
        sample_members(prepare_members(empty), 0)
    except ValueError:
        pass
    else:
        raise AssertionError('Empty supported source must fail')
    print(f'PASS exact indices for ragged/singleton groups, 4 budgets, 3 seeds, {len(paths)} real windows; empty-source rejection')


if __name__ == '__main__':
    main()
