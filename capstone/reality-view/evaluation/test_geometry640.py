"""Sensor boundary, geometry and scoring regression checks."""
from pathlib import Path
from unittest.mock import patch
import unittest
import numpy as np
from geometry640_sensors import history, make_stream, LOGS, WORK
from geometry640_scene import Scan, align
from geometry640_score import counts, scores
from geometry640_vehicles import Body, paint_color
from causal_data import prepare


class GeometryChecks(unittest.TestCase):
    def test_prefix(self):
        for t in range(100):
            ids = history(t)
            self.assertEqual(ids, sorted(set(ids)))
            self.assertEqual(max(ids), t)
            self.assertGreaterEqual(min(ids), 0)

    def test_paint_and_mesh(self):
        paint = paint_color([np.array([[175,45,28]]*25+[[15,15,18]]*30)])
        np.testing.assert_array_equal(paint, [175,45,28])
        b = Body()
        b.build(dict(size=[4.,2.,1.65], color=paint, bike=False, cabin=[-.3,.22]))
        vertices = np.array(b.triangles)
        self.assertTrue(np.isfinite(vertices).all())
        self.assertAlmostEqual(vertices[...,2].max(), 1.65)
        self.assertLessEqual(abs(vertices[...,0]).max(), 2.02)
        self.assertEqual(len(b.triangles), len(b.colors))

    def test_body_pixels_and_depth(self):
        rgb = np.zeros((2,2,3), np.uint8)
        z = np.full((2,2), 10.)
        c = counts(rgb, rgb, np.array([[2,3],[7,1]]), z,
                   dict(depth=z, owner=np.array([[2,7],[2,1]])))
        m = scores(c)
        self.assertEqual(m['recall'], .5)
        self.assertEqual(m['precision'], .5)
        self.assertAlmostEqual(m['iou'], 1/3)
        self.assertEqual(m['body_depth'], .5)

    @unittest.skipUnless((WORK/'tr-10206-town/inverse-18.npy').exists() and LOGS.is_dir(),
                         'local sensor data required')
    def test_no_label_or_future_reads(self):
        from geometry640_sensors import Clip
        name, end = 'tr-10206-town', 18
        original, seen = Path.open, []
        get_path, get_range = Clip.image_path, Clip.range_image
        def guard(path, *args, **kwargs):
            key = path.as_posix().lower()
            self.assertFalse(any(s in key for s in ('/reference/', 'autolabel.json', '_coverage.json')))
            if path.name.startswith('det-') or path.name.startswith('inverse-'):
                self.assertLessEqual(int(path.stem.split('-')[-1]), end)
            return original(path, *args, **kwargs)
        def image_path(clip, t, cam):
            self.assertLessEqual(t, end)
            seen.append((t, cam))
            return get_path(clip, t, cam)
        def scan(clip, t):
            self.assertLessEqual(t, end)
            return get_range(clip, t)
        with patch.object(Path, 'open', guard), patch.object(Clip, 'image_path', image_path), \
                patch.object(Clip, 'range_image', scan):
            stream = make_stream(name, end)
            now = Scan(stream, name, end, WORK)
            np.testing.assert_allclose(align(now, now), np.eye(4), atol=1e-5)
            self.assertEqual(set(seen), {(end, i) for i in range(6)})
            seen.clear()
            _, meta = prepare(stream, end, 2)
            self.assertNotIn([end, 2], meta['source_inputs'])
            self.assertNotIn((end, 2), seen)
            _, meta = prepare(stream, end, None, external_view=True)
            self.assertEqual(len(meta['source_inputs']), 12)
