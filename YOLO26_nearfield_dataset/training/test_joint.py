"""Dense-v3 geometry and optical fit regressions."""
import unittest

import numpy as np

import dense_dataset
import dense_v2_data
import joint_data
from joint_fit import METHODS, fit, normalize, proposals
from pair_distance_study import scene


class JointTest(unittest.TestCase):
    def test_disjoint_design(self):
        seen = set()
        for splits in (dense_dataset.SEEDS, dense_v2_data.SPLITS, joint_data.SPLITS):
            for seeds in splits.values():
                self.assertTrue(seen.isdisjoint(seeds))
                seen.update(seeds)
        for seeds in joint_data.SPLITS.values():
            for seed in seeds:
                cases = set(joint_data.design(seed))
                self.assertEqual(len(cases), 70)
                self.assertEqual(sum(len(s) for z,g,s in cases if g), 189)
                origin, uv, radii, *_ = joint_data.layout(seed)
                self.assertEqual(len(radii), 4)
                for gap in joint_data.GAPS:
                    xy = origin + uv*gap
                    self.assertAlmostEqual(np.linalg.norm(xy[1]-xy[0]), gap)
                    self.assertTrue(((xy>0) & (xy<256)).all())

    def test_no_initial_centers(self):
        gray = np.zeros((256,256),np.uint8)
        for boxes in ([], [[12,12,75,75,.8]]):
            self.assertEqual(proposals(gray,boxes,[]), {m:[] for m in METHODS})

    def test_joint_refinement(self):
        gray, xy, _ = scene(513101,20,'CW',110)
        p,k = fit(normalize(gray),xy+[.7,-.6])
        self.assertTrue(.012 < k < .036)
        self.assertTrue((p[:,3] > 0).all())
        self.assertLess(np.linalg.norm(p[:,:2]-xy,axis=1).max(), .6)

    def test_residual_recovery_in_detector_mask(self):
        gray, xy, _ = scene(513101,20,'CW',110)
        start = xy[:1]+[.7,-.6]
        def points(box):
            result = proposals(gray, [box], start)
            self.assertEqual(len(result['coherent']),1)
            return np.array([p[:2] for p in result['corrected'] if p[2]>=.018])
        self.assertEqual(len(points([100,95,111,108,.9])),1)
        recovered = points([64,64,144,144,.9])
        self.assertEqual(len(recovered),2)
        self.assertLess(np.linalg.norm(recovered-xy,axis=1).max(),1)
