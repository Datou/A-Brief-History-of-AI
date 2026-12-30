import unittest
import numpy as np
from prior_split import TRAIN,TEST,FRAMES,YAWS
from prior_features import encode, CAR_N, ROOF_N
from prior_mesh import decode_car,roof_grid,loft
from prior_parking import camera,LowSpeedView


class ShapeTests(unittest.TestCase):
    def test_split(self):
        self.assertTrue(set(n.split('-')[1] for n in TEST).isdisjoint(
            n.split('-')[1] for n in TRAIN))
        self.assertEqual(len(TEST)*len(FRAMES)*len(YAWS),36)

    def test_descriptor(self):
        rng=np.random.default_rng(6)
        p=rng.random((120,3))-.5
        c=rng.random((120,3))
        for k in ['car','roof']:
            x=encode(p,c,np.ones(3),k,np.ones(3))
            self.assertEqual(x.shape,(295,))
            np.testing.assert_allclose(x,encode(p[::-1],c[::-1],np.ones(3),k,np.ones(3)))

    def test_loft(self):
        b=dict(size=[4.,2.,1.5],T=np.eye(4),color=[255,0,0])
        y=np.r_[1,1,1,.05,-.1,np.ones(CAR_N*6)]
        car=decode_car(b,y)
        np.testing.assert_allclose(car['T'][:2,3],[.2,-.2])
        np.testing.assert_array_equal(b['T'],np.eye(4))
        class Capture:
            def mesh(self,v,c,tag):
                self.v,self.c,self.tag=v,c,tag
        v=Capture()
        loft(v,car,16)
        self.assertEqual(v.v.shape,v.c.shape)
        self.assertTrue(np.isfinite(v.v).all())
        self.assertEqual(v.tag,16)
        self.assertTrue(((v.c>=0)&(v.c<=255)).all())

    def test_mirror_grid(self):
        y=np.r_[np.linspace(.6,1.4,ROOF_N**2),.1,.2,.3]
        def get(x):
            return roof_grid((np.array([x,0]),np.array([x+8,6]),6,None,None),y)[0]
        a,b=get(3),get(-11)
        np.testing.assert_allclose(a[:,:,2],b[::-1,:,2])
        np.testing.assert_allclose(a[:,:,0],-b[::-1,:,0])

    def test_parking(self):
        v=LowSpeedView()
        self.assertEqual(v.step(.1,.2),0)
        self.assertEqual(v.step(3,.2),0)
        for _ in range(10):
            v.step(-.5,.2)
        self.assertEqual(v.step(1.8,.1),1)
        for _ in range(6):
            v.step(3,.2)
        self.assertEqual(v.blend,0)
        for t in np.linspace(0,1,11):
            P,K,_=camera(t)
            np.testing.assert_allclose(P[:3,:3].T@P[:3,:3],np.eye(3),atol=2e-6)
            self.assertTrue(np.isfinite(P).all())
        np.testing.assert_allclose(camera(1)[0][:3,2],[0,0,-1],atol=1e-6)
