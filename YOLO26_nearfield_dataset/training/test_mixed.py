"""Check paired generation, frozen controls and box-free inference."""
import unittest

import numpy as np

from dense_dataset import scene_id
import joint_data
import mixed_data
from joint_fit import proposals
from mixed_fit import candidates, evidence, gate
from pair_distance_study import scene
from weak_predict import locate


class MixedTest(unittest.TestCase):
    def test_pairs(self):
        seen = set(range(515000,515012))
        for seeds in joint_data.SPLITS.values():
            seen.update(seeds)
        for seeds in mixed_data.SEEDS.values():
            self.assertTrue(seen.isdisjoint(seeds))
            seen.update(seeds)
            for seed in seeds:
                cases = list(mixed_data.design(seed))
                self.assertEqual(len(set(cases)),103)
                self.assertEqual(len({scene_id(seed,*c).casefold() for c in cases}),103)
                self.assertEqual(sum(len(s) for z,g,s in cases if z),260)
                for z in mixed_data.depths(seed):
                    for g in (12,20):
                        self.assertEqual(sum(d==z and k==g for d,k,_ in cases),20)

    def test_phase_control(self):
        for s in 'pP':
            pos = mixed_data.transmission(613000,0,s)
            neg = mixed_data.transmission(613000,0,'n' if s=='p' else 'N')
            self.assertEqual(pos,(1.,-neg[1]))
        self.assertEqual(mixed_data.transmission(613000,0,'a'),(.8,0.))

    def test_odd_parity(self):
        x = np.random.default_rng(7).normal(size=(256,256))
        params = np.array([[100.,100.,.1,.03,-3.7]])
        before = evidence(x,params,.02)
        x[np.indices(x.shape).sum(0)%2==0] = 150.
        self.assertEqual(evidence(x,params,.02),before)

    def test_original_branch(self):
        gray,_,_ = scene(610001,20,'CW',110)
        boxes = [[20,20,236,236,.9]]
        initial = [p[:2] for p in locate(gray,boxes)]
        self.assertTrue(initial)
        old = proposals(gray,boxes,initial)
        new = candidates(gray,boxes)
        self.assertEqual(new['v3'],[p[:2] for p in old['corrected'] if p[2]>=.018])
        self.assertEqual(new['amp_raw'],old['amplitude'])
        self.assertEqual(new['rescue'],new['evidence'])

    def test_no_box_and_blank(self):
        result = candidates(np.full((256,256),128,np.uint8),[])
        self.assertTrue(all(not v for v in result.values()))
        gray,xy,_ = scene(610002,20,'CW',110)
        result = candidates(gray,[])
        self.assertFalse(result['evidence'])
        p = gate(result,'rescue',{'rescue':.004})
        self.assertGreaterEqual(len(p),1)
        self.assertLess(np.linalg.norm(np.asarray(p)[:,None,:]-xy,axis=2).min(),1)
