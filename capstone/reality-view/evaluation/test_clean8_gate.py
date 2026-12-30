"""CPU regression tests for the strict visibility and per-seed evaluation rules."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from clean8_gate import Correction, local_mean, rig_condition
from evaluate_clean8_gate import summarize
from orbit_visibility_audit import visibility
from fsd_views import YAW_ANCHORS, orbit_camera
from audit_clean8 import cases
from train_clean8_gate import loss_fn
from clean8_memory import fuse_layers, history_frames, limit_footprints


class GateChecks(unittest.TestCase):
    def test_projection_limit_preserves_shape_and_other_layers(self):
        scene = dict(means=torch.tensor([[0., 0., .25], [0., 0., 50.], [0., 0., .25]]),
                     scales=torch.tensor([[.4, .2, .01]]).repeat(3, 1))
        out = limit_footprints(scene, 2, torch.eye(4), torch.diag(torch.tensor([120., 120., 1.])))
        self.assertLessEqual(out['scales'][0, 0].item() * 120 / .25, 3.)
        torch.testing.assert_close(out['scales'][0, 1], out['scales'][0, 0] / 2)
        torch.testing.assert_close(out['scales'][1:], scene['scales'][1:])
        self.assertEqual(out['means'].data_ptr(), scene['means'].data_ptr())

    def test_memory_votes_and_prefix(self):
        for anchor in (1, 5, 75):
            frames = history_frames(anchor)
            self.assertEqual(max(frames), anchor)
            self.assertGreaterEqual(min(frames), 1)
        def layer(n, color=.2):
            return dict(means=torch.zeros(n, 3), colors=torch.full((n, 3), color),
                        quats=torch.tensor([[1., 0, 0, 0]]).repeat(n, 1),
                        group=torch.zeros(n, dtype=torch.long), opacities=torch.ones(n))
        single = fuse_layers([layer(10)])
        self.assertEqual(len(single['means']), 1)
        torch.testing.assert_close(single['opacities'], fuse_layers([layer(1)])['opacities'])
        confirmed = fuse_layers([layer(2), layer(1)])
        contrary = fuse_layers([layer(2, .95), layer(1)])
        self.assertGreater(confirmed['opacities'].item(), contrary['opacities'].item())
        self.assertGreater(confirmed['opacities'].item(), single['opacities'].item())
        self.assertLess(contrary['colors'].max().item(), .25)
        old = fuse_layers([layer(1), layer(0)])
        self.assertLess(old['opacities'].item(), single['opacities'].item())

    def test_visibility_boundary_and_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            Image.new('RGB', (10, 10)).save(root / 'truth-00001.png')
            full = np.full((10, 10), 5, dtype=np.uint8)
            Image.fromarray(full).save(root / 'ego-full-00001.png')
            for missing, clear in ((1, True), (2, False)):
                full[0, :missing] = 0
                Image.fromarray(full).save(root / 'truth-with-ego-00001.png')
                self.assertEqual(visibility(root, root, '00001')['clear'], clear)
            Image.new('RGB', (10, 10)).save(root / 'ego-full-00001.png')
            self.assertFalse(visibility(root, root, '00001')['clear'])

    def test_seed_average_cannot_hide_regression(self):
        def example(first):
            return dict(frames=[first] + [.05] * 7, l1=.05, edge=0., temporal=0.,
                        ground=[0, 0], vehicle=[0, 0], building=[0, 0])
        row = dict(coarse=[dict(frames=[.1] * 8)], blend=[example(.01), example(.01), example(.11)])
        s = summarize([row], 'blend')
        self.assertEqual((s['wins'], s['all_seed_wins'], s['window_wins']), (23, 7, 0))
        self.assertFalse(s['non_regression'])
        row['blend'][2] = example(.1)
        s = summarize([row], 'blend')
        self.assertTrue(s['non_regression'])
        self.assertFalse(s['strict_win'])

    def test_residual_bounds_and_no_target_inputs(self):
        x = torch.rand(2, 8, 3, 12, 16)
        c = dict(coarse=x, mask=torch.zeros_like(x[:, :, :1]), warp=torch.zeros_like(x))
        direct = Correction('direct')
        torch.testing.assert_close(direct(c), x)
        pred = torch.rand_like(x)
        blend = Correction('blend')
        with self.assertRaises(ValueError):
            blend(c)
        torch.testing.assert_close(blend(c, pred), (x + local_mean(pred)) / 2)
        with torch.no_grad():
            direct.net[-1].bias.fill_(20)
            delta = (direct(c) - x).abs()
            self.assertLessEqual(delta.max().item(), .350001)
            self.assertTrue((direct(c) <= 1).all())

    def test_orbit_metadata(self):
        for yaw in (-90, 0, 90):
            c2e, _, spec = orbit_camera(yaw)
            np.testing.assert_allclose(c2e[:3, 3], spec['position_ego_m'])
            self.assertAlmostEqual(float(np.sign(c2e[0, 3])), float(np.sign(yaw)))

    def test_rig_coordinates_preserve_rendered_view(self):
        rays = torch.randn(5, 7, 3)
        base = rays @ torch.tensor(orbit_camera()[0][:3, :3]).T
        for yaw in YAW_ANCHORS:
            world = rays @ torch.tensor(orbit_camera(yaw)[0][:3, :3]).T
            spatial = torch.zeros(1, 6, 5, 7)
            spatial[0, :3] = world.permute(2, 0, 1)
            cond = dict(spatial=spatial, coarse=torch.rand(1, 8, 3, 5, 7))
            local = rig_condition(cond, yaw)
            torch.testing.assert_close(local['spatial'][0, :3], base.permute(2, 0, 1))
            torch.testing.assert_close(spatial[0, :3], world.permute(2, 0, 1))
            self.assertIs(local['coarse'], cond['coarse'])

    def test_splits(self):
        train = cases('train') + cases('orbit-train')
        val = cases('validation') + cases('extra') + cases('orbit')
        self.assertFalse({r[0] for r in train} & {r[0] for r in val})
        self.assertEqual(len(set(train)), 56)
        self.assertEqual(len(set(val)), 44)
        self.assertEqual({r[2] for r in train}, set(YAW_ANCHORS))
        unseen = cases('unseen-yaw')
        self.assertEqual(len(set(unseen)), 16)
        self.assertFalse({r[2] for r in unseen} & set(YAW_ANCHORS))
        self.assertFalse({r[0] for r in unseen} & {r[0] for r in train})

    def test_region_loss(self):
        # A tiny target region may be absent from entire frames.
        target = torch.zeros(1, 8, 3, 8, 8)
        pred = torch.ones_like(target, requires_grad=True)
        kind = torch.zeros(1, 8, 8, 8, dtype=torch.long)
        base = loss_fn(pred, target, target)
        torch.testing.assert_close(loss_fn(pred, target, target, kind), base)
        kind[:, 0] = 2
        kind[:, 1] = 7
        risk = loss_fn(pred, target, target, kind)
        torch.testing.assert_close(risk - base, torch.tensor(3 * (.12 + .18) / 8))
        risk.backward()
        self.assertTrue(torch.isfinite(pred.grad).all())


if __name__ == '__main__':
    unittest.main()
