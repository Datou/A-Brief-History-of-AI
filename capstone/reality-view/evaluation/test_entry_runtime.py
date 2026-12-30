"""Small deterministic checks for the display queue and stationary vehicle retention."""
from threading import Event
import unittest
import numpy as np
from rv_async import LatestView
from vehicle3d import Tracker


class ReplayChecks(unittest.TestCase):
    def test_overwrite_pending_only(self):
        started,release=Event(),Event()
        handled=[]
        def render(i):
            if i==0:
                started.set()
                if not release.wait(5):raise TimeoutError()
            handled.append(i)
        with LatestView(render) as display:
            self.assertTrue(display.submit(0))
            self.assertTrue(started.wait(5))
            for i in range(1,8):self.assertTrue(display.submit(i))
            release.set()
        self.assertEqual(display.dropped,6)
        self.assertEqual(handled,[0,7])
        self.assertFalse(display.submit(8))

    def test_display_failure(self):
        def fail(_):
            raise ValueError('broken renderer')
        display=LatestView(fail)
        display.submit(1)
        with self.assertRaises(RuntimeError):display.close()
        self.assertFalse(display.submit(2))

    def test_occlusion_expires_or_clears(self):
        # Two visible faces of a stationary cuboid. x right and y forward.
        x=np.r_[np.linspace(4,8,48),np.full(21,4)]
        y=np.r_[np.full(48,2),np.linspace(2,3.8,21)]
        cloud=np.array([[a,b,h,100,155,180,2] for a,b in zip(x,y) for h in (.42,.75,1.4)])
        empty=np.empty((0,7))
        for clear in [True,False]:
            tracker=Tracker()
            for i in range(15):
                objects=tracker.step(i*.2,0.,0.,cloud)
            self.assertEqual(len(objects),1)
            for i in range(15,27):
                objects=tracker.step(i*.2,0.,0.,empty,lambda *_:clear)
                self.assertEqual(len(objects),int(not clear))
            for i in range(27,44):
                objects=tracker.step(i*.2,0.,0.,empty,lambda *_:False)
            self.assertEqual(objects,[])

if __name__=='__main__':unittest.main()

