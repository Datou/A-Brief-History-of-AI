import unittest
import numpy as np

from geometry640_poles import fit


class PoleTests(unittest.TestCase):
    @staticmethod
    def points(x,y,full):
        points=[]
        for frame in range(3):
            for z in np.arange(.2,6.31 if full else 4.8,.075):
                for dx in (-.14,.14):
                    points.append([x+dx,y-.14,z,50,60,95,frame])
            if full:
                for d in np.linspace(.3,2.1,24):
                    points.append([x-d*np.sign(x),y,6.64,62,78,103,frame])
        return np.array(points)

    def test_no_arm_without_evidence(self):
        self.assertEqual(fit(self.points(4,8,False)),[])

    def test_matching_profile(self):
        poles=fit(np.concatenate([self.points(4,8,False),self.points(-9,18,True)]))
        # Distant measured lamp is evidence only.
        self.assertEqual(len(poles),1)
        self.assertEqual(len(poles[0]['supporting_lights']),1)
        short=next(p for p in poles if p['source'] is None)
        np.testing.assert_allclose(short['profile'],[6.64,2.1],atol=.05)

    def test_wall_rejected(self):
        points=np.concatenate([self.points(x,8,True) for x in np.arange(3,5,.13)])
        self.assertEqual(fit(points),[])
