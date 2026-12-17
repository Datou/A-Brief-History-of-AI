"""Real-checkpoint continuation: identical next Adam update, LR and rejection checks."""
import json
from pathlib import Path

import torch

from model import Reconstructor
from train_anna import continuation, learning_rate


def main():
    torch.set_num_threads(2)
    root = Path.home() / '.codex/data/reality-anna-20261206'
    initial_path = Path('E:/reality-data/runs/unified-road-actors-v9-motion/best.pt')
    initial = torch.load(initial_path, map_location='cpu', weights_only=False)
    args = (root, [0., .3], initial, initial_path, initial_path.parent / 'data_manifest.json')
    loaded, lineage = continuation(*args, 50000, .0001, 1000, 2000)
    assert lineage['start_step'] == 2500
    assert learning_rate(2500, 2500, 50000, 1e-4, 1e-5) == 1e-4
    assert abs(learning_rate(50000, 2500, 50000, 1e-4, 1e-5) - 1e-5) < 1e-15
    assert abs(learning_rate(26250, 2500, 50000, 1e-4, 1e-5) - 5.5e-5) < 1e-15
    assert learning_rate(50000, 2500, 50000, 1e-4, None) == 1e-4
    for name, parent in loaded.items():
        direct = torch.load(root / name / 'latest.pt', map_location='cpu', weights_only=False)
        models, optimizers = [], []
        for ck in (direct, parent['latest']):
            model = Reconstructor(**ck['config']); model.load_state_dict(ck['model'])
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
            optimizer.load_state_dict(ck['optimizer'])
            models.append(model); optimizers.append(optimizer)
        for model, optimizer in zip(models, optimizers):
            # A common synthetic gradient checks the stored Adam moments and step,
            # rather than merely proving that load_state_dict returned successfully.
            optimizer.zero_grad(set_to_none=True)
            for parameter in model.parameters():
                parameter.grad = parameter.detach().cos() * .0001
            optimizer.step()
        assert all(torch.equal(a, b) for a, b in zip(models[0].parameters(), models[1].parameters()))
    for budget, lr, warmup, full in [(2500, 1e-4, 1000, 2000), (50000, .0002, 1000, 2000),
                                    (50000, 1e-4, 999, 2000)]:
        try:
            continuation(*args, budget, lr, warmup, full)
        except ValueError:
            pass
        else:
            raise AssertionError('Incompatible continuation must fail')
    prefix = json.loads((root / 'schedule.json').read_text())
    assert len(prefix) == 2500
    print('PASS real parent lineage; identical next Adam update; LR endpoints/midpoint; incompatible extension rejection')


if __name__ == '__main__':
    main()
