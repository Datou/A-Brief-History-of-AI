import unittest
from types import SimpleNamespace
import numpy as np
import torch
from gap_fill import combine
from gap_model import Repair
from gap_planes import planes
from gap_backoff import fallback
from gap_audit import NAMES
from prior_split import TRAIN,TEST


class GapTests(unittest.TestCase):
    def test_disjoint(self):
        self.assertFalse({n.split('-')[1] for n in TRAIN+TEST}&{n.split('-')[1] for n in NAMES})

    def test_plane(self):
        y,z=np.meshgrid(np.linspace(-5,5,91),np.linspace(.1,5,60))
        p=np.stack([y*0+7,y,z],-1)
        c=np.zeros_like(p)+90
        obs=list(planes(p,c,y==y))
        self.assertEqual(len(obs),1)
        self.assertAlmostEqual(obs[0]['x'],7)
        c[:,:,1]=155
        self.assertEqual(list(planes(p,c,y==y)),[])

    def test_protected(self):
        owner=np.array([0,1,2,3,7,7,8,9],np.uint8)
        v=SimpleNamespace(owner=np.full_like(owner,8),z=np.ones(8)*8,image=np.ones((8,3)))
        m=combine(v,np.array([30,5,19,20,8.6,16,8.01,40]),owner,np.zeros((8,3)))
        self.assertEqual(m.tolist(),[True,False,False,False,False,True,False,False])
        np.testing.assert_array_equal(v.owner[~m],owner[~m])

    def test_model_mask(self):
        model=Repair().eval()
        with torch.no_grad():
            model.net[-1].bias.fill_(1.)
            x=torch.rand(1,11,19,21)
            x[:,10,:,:10]=0
            y=model(x)
        self.assertTrue(torch.equal(x[:,:3,:,:10],y[:,:,:,:10]))
        self.assertTrue((y>=0).all() and (y<=1).all())

    def test_partial_wall(self):
        p=dict(x=8,side=0,n=4000,lo=-6,hi=6,peak=3,top=3)
        self.assertIsNone(fallback(p,np.empty((0,37))))
