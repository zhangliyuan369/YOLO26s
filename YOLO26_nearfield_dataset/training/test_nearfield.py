"""Dense-v6 geometry, reference, detection and empty-crop controls."""
import unittest

import cv2
import numpy as np

from nearfield_data import GAPS,SPLITS,setup,textures
from nearfield_fit import analyze,flatten,peaks
from nearfield_register import register
from joint_audit import matched


class NearfieldTest(unittest.TestCase):
    def test_placement(self):
        self.assertTrue(set(SPLITS['dev']).isdisjoint(SPLITS['eval']))
        for seeds in SPLITS.values():
            for seed in seeds:
                inside,edge,d,r,_,_,_ = setup(seed)
                for gap in GAPS:
                    self.assertLess(sum(r),16*gap)
                    for mid in (inside,edge):
                        xy = mid+np.array([[-.5],[.5]])*gap*d
                        self.assertTrue(((xy>2)&(xy<254)).all())
                        self.assertAlmostEqual(np.linalg.norm(xy[1]-xy[0]),gap)
                self.assertLess(np.minimum(edge,256-edge).min(),10)

    def test_no_signal(self):
        blank = np.full((256,256),130,np.uint8)
        self.assertEqual(analyze(blank)['adaptive'],[])
        self.assertEqual(analyze(blank,blank)['adaptive'],[])
        self.assertFalse(register(blank,blank)[2])
        with self.assertRaises(ValueError):
            flatten(blank,blank[:32])

    def test_shift_direction(self):
        fields,_,_ = textures(815101)
        a,b = [np.rint(x*135).astype(np.uint8) for x in fields['shift']]
        aligned,translation,ok = register(a,b)
        self.assertTrue(ok)
        np.testing.assert_allclose(translation,[1.5,-1.],atol=.15)
        self.assertLess(cv2.norm(a,aligned),cv2.norm(a,b))

    def test_tight_pair_and_one_to_one(self):
        a = np.zeros((32,32),np.float32)
        a[12,10],a[12,16] = .05,.04
        self.assertEqual(peaks(a,[],2,4),[[10.5,12.5],[16.5,12.5]])
        gt = np.array([[10.,12.],[16.,12.]])
        c,_,_ = matched(gt,[[13.,12.]])
        self.assertEqual((c['hits3'],c['exact3']),(1,0))
