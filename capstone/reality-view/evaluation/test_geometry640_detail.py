"""Numerical checks for texture projection, symmetry and mesh rendering."""
import unittest
from types import SimpleNamespace
import numpy as np
from scipy.spatial import cKDTree
from geometry640_texture import lookup, transfer
from geometry640_profiles import Sections
from geometry640_scene import F


class DetailTests(unittest.TestCase):
    def test_ring_centres_and_fov(self):
        inputs=np.zeros((288,480*6,3),np.uint8)
        for j in range(6):
            inputs[:,480*j:480*(j+1)]=j*40
        scene=SimpleNamespace(frames=inputs, focal=320.)
        a=np.arange(6)*np.pi/3
        vec=np.stack([np.sin(a),np.cos(a),np.zeros_like(a)],1)
        sample,ok=lookup(scene,np.vstack([vec,[0,1,2]]))
        self.assertEqual(ok.tolist(),[True]*6+[False])
        np.testing.assert_array_equal(sample[:6,0],np.arange(6)*40)

    def test_symmetry_preserves_longitudinal_coordinate(self):
        xyz=np.array([[-2,1,1],[2,1,1]],F)
        atlas=cKDTree(xyz),np.array([[255,0,0],[0,100,0]],np.uint8)
        q=np.array([[2,-1,1]],F)
        self.assertGreater(transfer(q,atlas)[1][0],1.9)
        color,d=transfer(q,atlas,True)
        self.assertEqual(d[0],0)
        self.assertGreater(color[0,1],99)
        self.assertEqual(q[0,1],-1)

    def test_vehicle_sections(self):
        for shape in ['bike','bus','long','compact','crossover','truck','saloon','hatch']:
            h=3 if shape in ('truck','bus') else 1.6
            body=Sections()
            body.build(dict(size=[5.,2.,h],color=np.array([160,50,45],F),shape=shape,
                            glass=np.array([24,32,51],F),bike=shape=='bike',
                            cabin=[-.25,.17],source_direction=[-7,0,1.5]))
            self.assertTrue(np.isfinite(body.triangles).all())
            self.assertEqual(len(body.triangles),len(body.colors))
            self.assertTrue(np.isfinite(body.colors).all())
