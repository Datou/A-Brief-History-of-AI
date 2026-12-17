"""Synthetic geometry checks. No simulator required."""
import unittest
import sys
from pathlib import Path

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'unified'))
from static_surfels import _bridge, _footprints, rotation_quaternion, replace_facades


class SurfaceChecks(unittest.TestCase):
    def setUp(self):
        self.xyz=torch.zeros(4,8,3)
        self.xyz[:,:,0]=torch.arange(8)*.45
        self.xyz[:,:,1]=7
        self.xyz[:,:,2]=torch.arange(4)[:,None]*.08+2.8
        self.keep=torch.ones((4,8),dtype=torch.bool)
        self.keep[:,0]=False

    def layer(self):
        pts=self.xyz[self.keep]
        n=len(pts)
        return dict(means=pts,colors=torch.ones_like(pts)*.2,quats=torch.tensor([[1.,0,0,0]]).repeat(n,1),
                    scales=torch.full_like(pts,.08),opacities=torch.ones(n),group=torch.zeros(n,dtype=torch.long),
                    prior=torch.zeros(n,dtype=torch.bool))

    def extra(self):
        layer=self.layer()
        result=_bridge(self.xyz,self.keep,layer)
        self.assertTrue(all(len(v)==len(result['means']) for v in result.values()))
        return result['means'][len(layer['means']):]

    def test_collinear(self):
        new=self.extra()
        self.assertGreater(len(new),0)
        self.assertTrue((new[:,1]==7).all())
        self.assertTrue(((new[:,0]>.45)&(new[:,0]<3.16)).all())

    def test_no_return(self):
        self.keep[:,4]=False
        self.assertFalse(((self.extra()[:,0]>1.35)&(self.extra()[:,0]<2.25)).any())

    def test_gap(self):
        self.xyz[:,4:,0]+=5
        x=self.extra()[:,0]
        self.assertFalse(((x>1.35)&(x<6.8)).any())

    def test_corner(self):
        self.xyz[:,4:,1]+=1.5
        x=self.extra()[:,0]
        self.assertFalse(((x>1.35)&(x<1.8)).any())

    def test_single_ring(self):
        self.keep[1:]=False
        self.assertEqual(len(self.extra()),0)

    def test_axes(self):
        q=rotation_quaternion(torch.stack([torch.eye(3),torch.diag(torch.tensor([-1.,-1.,1.]))]))
        torch.testing.assert_close(q,torch.tensor([[1.,0,0,0],[0.,0,0,1.]]))
        ray=torch.nn.functional.normalize(self.xyz,dim=2)
        R,scales=_footprints(self.xyz,ray,self.keep,self.xyz.norm(dim=2),-1,1)
        torch.testing.assert_close(torch.linalg.det(R),torch.ones(len(R)))
        self.assertTrue((scales>0).all())

    def test_protect_low_context_and_actors(self):
        g=self.layer()
        g['means'][0,2]=.9
        g['group'][-1]=2
        n=len(g['means'])-1
        data=dict(context_xyz=g['means'][:n],transform=torch.eye(4).repeat(3,1,1))
        layer=self.layer()
        layer['means'][:,2]=.85
        kept=replace_facades(g,data,layer)
        for k in g:torch.testing.assert_close(kept[k],g[k])


if __name__=='__main__':
    unittest.main()
