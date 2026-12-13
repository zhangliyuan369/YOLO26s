"""Fast synthetic checks, independent of checkpoints and pre-rendered image files."""
import unittest

import numpy as np

from dense_dataset import GAPS, SEEDS, design, layout, scene_id
from dense_localize import FIXED, TUNED, assign, localize, suppress
from dense_score import measure, select


class DenseTest(unittest.TestCase):
    def test_disjoint_groups_and_geometry(self):
        names = set()
        self.assertFalse(set(SEEDS['cal']) & set(SEEDS['eval']))
        for seeds in SEEDS.values():
            for seed in seeds:
                cases = list(design(seed))
                self.assertEqual(len(cases), 61)
                self.assertEqual(sum(s == 'empty' for _, _, s in cases), 1)
                names.update(scene_id(seed, *case) for case in cases)
                origin, offsets, radii, *_ = layout(seed)
                for gap in GAPS:
                    xy = origin + offsets * gap
                    d = np.linalg.norm(xy[:, None] - xy[None], axis=-1)
                    np.testing.assert_allclose(d[np.triu_indices(3, 1)], gap)
                    self.assertGreater(gap*16, 2*radii.max())
        self.assertEqual(len(names), 2196)

    def test_zero_candidates(self):
        self.assertEqual(localize(np.zeros((256,256), np.uint8), []),
                         {k: [] for k in FIXED + TUNED})
        self.assertEqual(measure(np.empty((0,2)), [])['exact1'], 1)
        self.assertEqual(measure(np.array([[0,0]]), [])['exact1'], 0)
        self.assertEqual(measure(np.empty((0,2)), [[1,1,.5]])['fp3'], 1)

    def test_peak_conflict(self):
        score = np.zeros((50,50),np.float32)
        score[25,20], score[25,30] = 10., 7.
        boxes = [[10,15,30,35,.9],[11,15,31,35,.7]]
        self.assertEqual(len(assign(score,boxes,False)), 1)
        free = assign(score,boxes,True)
        np.testing.assert_allclose(np.asarray(free)[:,:2], [[20.5,25.5],[30.5,25.5]])
        self.assertEqual(len(suppress(free+[[20,25,.6]])), 2)

    def test_strict_matching(self):
        xy = np.array([[0.,0.],[14.,0.],[7.,12.]])
        pred = [[1,0,.9],[14,0,.8],[7,12,.7]]
        self.assertEqual(measure(xy,pred)['exact1'], 1)
        dupe = measure(xy,pred+[pred[0]])
        self.assertEqual((dupe['hits1'],dupe['fp3'],dupe['exact1']), (3,1,0))
        self.assertEqual(measure(xy,[pred[0]]*3)['hits3'],1)
        with self.assertRaises(ValueError):
            measure(np.array([[0.,0.],[6.,0.]]),pred)

    def test_calibration_budget(self):
        base = dict(threshold=.1, frames=100, fp3=5, exact1_multi=34, exact3_multi=43)
        bad = dict(base, threshold=.05, fp3=6, exact1_multi=80)
        self.assertEqual(select([bad,base,dict(base,threshold=.2)])['threshold'], .2)


if __name__ == '__main__':
    unittest.main()
