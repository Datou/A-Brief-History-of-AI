"""Camera/source-render parity, target isolation and fresh paired update checks."""
import json
from pathlib import Path
import re

import numpy as np
import torch

from anna import alignment_loss
from anna_model import Activations, Reconstructor
from chase import camera, metrics, predict, target
from data import Clip
from fast_sampling import prepare_members, sample_members
from model import reconstruction_loss, render, target_to_device, to_device
from train import read_episode


def main():
    torch.set_num_threads(2); torch.manual_seed(91210)
    repo = Path(__file__).resolve().parents[3]
    controls = (repo / '_audit/jev/src/camera-input.js').read_text(encoding='utf-8')
    scene = (repo / '_audit/jev/src/scene.js').read_text(encoding='utf-8')
    match = re.search(r'chase:\s*\{\s*yaw:\s*([\d.]+),\s*pitch:\s*([\d.]+),\s*distance:\s*([\d.]+)', controls)
    assert tuple(map(float, match.groups())) == (0., .48, 20.)
    assert 'new THREE.PerspectiveCamera(52,' in scene
    assert 'const ahead = this.mode === "map" ? 0 : 5' in scene
    assert 'Math.sin(view.pitch) * view.distance + 0.7' in scene
    c2e, K, spec = camera()
    assert np.linalg.det(c2e[:3, :3]) > .9999
    optical = np.linalg.inv(c2e) @ np.r_[spec['look_ego_m'], 1.]
    assert optical[2] > 0 and np.max(np.abs(optical[:2])) < 1e-5
    manifest = json.loads(Path('C:/Users/doggi/.codex/data/reality-rgb-reviewed-cache-20261207/manifest.json').read_text())
    rows = [next(r for r in manifest['episodes'] if r['clip'] == clip and r['frame'] == frame)
            for clip, frame in [('tr-10206-town', 44), ('tr-roundabout-10312-city', 126)]]
    raws = [read_episode(r, surfaces=True, pixel_footprints=True, context_pixels=2.) for r in rows]
    raw = raws[0]; destination, _ = target(raw)
    front = np.vstack([Clip(raw['clip']).calib[0]['c2e'], [0., 0., 0., 1.]])
    M = np.linalg.inv(raw['targets'][0]['view'].numpy()) @ np.linalg.inv(front)
    points = np.random.default_rng(4).normal(size=(128, 3)); points[:, 1] += 12
    world = points @ M[:3, :3].T + M[:3, 3]
    a = world @ destination['view'].numpy()[:3, :3].T + destination['view'].numpy()[:3, 3]
    b = (points - c2e[:3, 3]) @ c2e[:3, :3]
    np.testing.assert_allclose(a, b, atol=2e-6)
    # RGB changes cannot alter the target camera/depth/support diagnostics.
    changed = dict(raw, targets=[dict(t, rgb=torch.zeros_like(t['rgb'])) for t in raw['targets']])
    alternate, _ = target(changed)
    for key in destination:
        assert torch.equal(destination[key], alternate[key])
    initial = Reconstructor().state_dict()
    assert 'surface.4.weight' in initial and 'completion.4.weight' in initial
    assert initial['encoder.0.weight'].shape == (128, 17)
    models = [Reconstructor().cuda() for _ in range(2)]
    for model in models:
        model.load_state_dict(initial, strict=True)
    episode = to_device(raw, 'cuda')
    with torch.no_grad():
        g = models[0](episode)
        assert all(torch.isfinite(v).all() for k, v in g.items() if v.is_floating_point())
        assert (g['scales'] > 0).all() and ((g['opacities'] >= 0) & (g['opacities'] <= 1)).all()
        for cls in (2, 3, 4):
            if (episode['kind'] == cls).any():
                assert (g['prior'] & (episode['kind'][g['group']] == cls)).any()
        # Held-out target tensors are excluded by to_device; source predictions
        # must be invariant when those target images are changed.
        original_g = models[0](to_device(changed, 'cuda'))
        for key in g:
            torch.testing.assert_close(g[key], original_g[key], rtol=0, atol=0)
        # predict() fixes the product resolution; direct equivalent at that resolution.
        product = dict(episode, K=destination['K'].cuda(), width=640, height=360)
        expected = render(g, product, {'view': destination['view'].cuda()})
        actual = predict(g, episode, destination)
        for a, b in zip(actual, expected):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        assert metrics(actual, destination)
    for model in models:
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        assert not optimizer.state
        capture = Activations(model); features = [[], [], []]; tasks = []
        try:
            for j, raw in enumerate(raws):
                episode = to_device(raw, 'cuda')
                selected = sample_members(prepare_members(raw), 2 + j).cuda()
                g = model(episode)
                for i, h in enumerate(capture.values):
                    features[i].append(h[selected])
                capture.values.clear()
                cam = max(range(6), key=lambda i: int((raw['targets'][i]['kind'] >= 2).sum()))
                observed = target_to_device(raw['targets'][cam], 'cuda')
                task, _ = reconstruction_loss(render(g, episode, observed), observed)
                tasks.append(task)
            reg = alignment_loss([torch.cat(h) for h in features], torch.Generator(device='cuda').manual_seed(12), ks=(128, 25, 5))
            loss = torch.stack(tasks).mean() + .3 * reg
            assert torch.isfinite(loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            assert optimizer.state
        finally:
            capture.close()
    assert any(not torch.equal(v, initial[k].cuda()) for k, v in models[0].state_dict().items())
    max_update_difference = max(float((v - models[1].state_dict()[k]).abs().max()) for k, v in models[0].state_dict().items())
    # CUDA scatter order can introduce tiny differences; never weaken exact initial pairing.
    assert max_update_difference < 2e-6, max_update_difference
    print(json.dumps(dict(passed=True, camera=spec, fresh_parameters=sum(v.numel() for v in initial.values()),
                          paired_update_max_difference=max_update_difference, finite_full_anna_backward=True,
                          rgb_independent_support=True, support=metrics(actual, destination)), indent=2))


if __name__ == '__main__':
    main()
