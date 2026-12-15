"""Regression checks for translated windows, frozen decisions and paired aggregation."""
import unittest
from unittest.mock import patch

import numpy as np

from paired_audit import compare, score
from paired_field import SEEDS,design,frames,overlap,validate
from paired_refit import WEIGHTS, CUTS, METHODS, predict, spectral, update
from fringe_net import load
from tangent_fit import infer
from tangent_rule import choose


class WindowTests(unittest.TestCase):
    def test_all_four_directions_and_distances(self):
        for seed in SEEDS:
            mid,direction,origins,*_ = design(seed)
            for gap in (0,6,8,10,12):
                centers = mid+gap*np.array([[-.5],[.5]])*direction
                for name,o in zip(('inside','edge'),origins,strict=True):
                    validate(dict(seed=seed,window=name,xy=(centers-o).tolist()))
        with self.assertRaises(AssertionError):
            validate(dict(seed=911002,window='inside',xy=[[-6,80]]))

    def test_shared_exposure(self):
        for seed in range(911000,911004):
            g = frames(seed)
            r,a = next(g)
            s,b = next(g)
            overlap(r,a,s,b)
            with self.assertRaises(AssertionError):
                overlap(r,a,s,b^1)

    def test_v9_replay(self):
        net = load(WEIGHTS[871001])
        r,a = next((r,a) for r,a in frames(911002) if r['gap']==8 and r['window']=='edge')
        base = infer(net,a)
        pred = predict(net,a)
        self.assertTrue(pred['double'])
        for key in ('single','double','projected'):
            self.assertEqual(base[key],pred[key])
        self.assertEqual(len(choose(base,'projected',CUTS)),pred['chosen'])
        checks = list(score(dict(**r,pred=pred)))
        self.assertEqual(len(checks),len(METHODS))
        self.assertEqual(len({c['under'] for _,c,_ in checks}),1)

    def test_constant_and_geometry_fallback(self):
        self.assertLess(abs(spectral(np.full((256,256),122,np.uint8))).max(),1e-5)
        old = np.array([[4.,6.],[11.,7.]])
        for invalid in ([[-1,6],[11,7]],[[1,1],[2,2]],[[np.nan,2],[7,8]]):
            with patch('paired_refit.fit',return_value=(np.array(invalid),.02)):
                np.testing.assert_array_equal(update(None,old,.02),old)

    def test_paired_difference(self):
        a = np.tile([1,1,0,1],(40,1))
        b = np.tile([0,1,1,0],(40,1))
        row = compare(1,'toy',a,b)
        self.assertEqual((row['wins'],row['losses'],row['delta_pp']),(80,40,25))
        self.assertEqual((row['low'],row['high']),(25,25))
