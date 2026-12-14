"""Numerical and split checks for the wide-field experiment."""
import unittest

import numpy as np
from scipy.spatial.distance import pdist

from joint_audit import matched
from wide_data import SPLITS, geometry, plan
from wide_fit import elliptic_field, optical, regions, resolve, suppress
from joint_fit import components


class WideTest(unittest.TestCase):
    def test_paired_scenes_and_spacing(self):
        self.assertTrue(set(SPLITS['cal']).isdisjoint(SPLITS['eval']))
        for seeds in SPLITS.values():
            for seed in seeds:
                z,base = plan(seed)
                self.assertTrue(85<=z<=135)
                self.assertEqual(geometry(base,0),[])
                for gap in (12,20):
                    rows = geometry(base,gap)
                    pts = np.array([[r['x'],r['y']] for r in rows])
                    self.assertTrue(((pts>18)&(pts<750)).all())
                    self.assertGreater(pdist(pts).min(),9)
                    for j in set(r['cluster'] for r in rows):
                        xy = pts[[r['cluster']==j for r in rows]]
                        self.assertAlmostEqual(np.linalg.norm(xy[0]-xy[1]),gap)

    def test_shape_jacobian_and_isotropic_limit(self):
        p = np.array([[35.,40.,.2,-.1,-3.6],[47.,40.,-.06,.1,-4.]])
        xy = np.random.default_rng(4).uniform(28,53,(80,2))
        q = np.column_stack((p,np.zeros((2,2))))
        k = .024
        wave,_ = elliptic_field(q,k,xy)
        np.testing.assert_allclose(wave,components(np.r_[p.ravel(),k],xy)[0])
        q[:,5:] = [[.16,.12],[-.13,.05]]
        _,jac = elliptic_field(q,k,xy,jac=True)
        for i in range(q.size):
            h = np.zeros_like(q)
            h.flat[i] = 1e-6
            f1 = abs(elliptic_field(q+h,k,xy)[0])**2
            f0 = abs(elliptic_field(q-h,k,xy)[0])**2
            # The lookup table uses interpolated values and tabulated slopes.
            np.testing.assert_allclose(jac[:,i],(f1-f0)/2e-6,rtol=.005,atol=.00035)

    def test_blank_and_confidence(self):
        gray = np.full((768,768),120,np.uint8)
        self.assertEqual(optical(gray),[])
        self.assertEqual(resolve(gray,[]),[])
        self.assertEqual(regions([[20,25,60,55,.24]]),[])
        self.assertEqual(suppress([(10,12,.1),(11,13,.3),(25,25,.2)],5),
                         [(11,13,.3),(25,25,.2)])

    def test_extra_center_not_a_success(self):
        gt = np.array([[32.,45.],[43.,45.]])
        counts,_,_ = matched(gt,[[32.,45.],[43.,45.],[43.,45.]])
        self.assertEqual((counts['hits1'],counts['fp3'],counts['exact1']),(2,1,0))
