import unittest
import numpy as np
from shared_display import cutaway

class TestDisplay(unittest.TestCase):
    def setUp(self):
        self.labels=np.full((160,240),8,np.uint8)
        self.depth=np.full(self.labels.shape,8,np.float32)
        self.ez=np.full_like(self.depth,np.inf)
        self.ez[60:100,90:150]=14
        self.raw=np.full((*self.labels.shape,3),25,np.uint8)

    def run_layer(self,guard=None):
        return cutaway(self.raw,self.labels,np.zeros_like(self.depth),self.raw/255,
           self.depth,np.full_like(self.raw,240),self.ez,np.full_like(self.raw,90),
           extra_protect=guard)

    def test_protected(self):
        for k in (0,1,2,3,4,5,6,7):
            with self.subTest(k=k):
                self.labels[65:95,116:124]=k
                b,a,r=self.run_layer()
                self.assertGreater(r['restored'],0)
                np.testing.assert_array_equal(b[65:95,116:124],a[65:95,116:124])

    def test_lidar_guard(self):
        guard=np.zeros_like(self.labels,bool)
        guard[60:100,100:110]=True
        b,a,r=self.run_layer(guard)
        np.testing.assert_array_equal(b[guard],a[guard])
        self.assertGreater(r['restored'],0)

    def test_reversible_and_local(self):
        _,first,r=self.run_layer()
        self.assertEqual(r['restored'],2400)
        self.assertEqual(first[40,120,0],90)
        self.assertEqual(first[5,120,0],25)
        self.depth[:]=20
        before,after,r=self.run_layer()
        np.testing.assert_array_equal(before,after)
        self.depth[:]=8
        np.testing.assert_array_equal(first,self.run_layer()[1])

    def test_no_cut_if_only_users_occlude_ego(self):
        self.labels[60:100,90:150]=2
        before,after,r=self.run_layer()
        self.assertEqual(r['changed'],0)
        np.testing.assert_array_equal(before,after)

if __name__=='__main__': unittest.main()
