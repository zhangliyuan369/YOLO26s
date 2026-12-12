"""Checks for data leakage, camera equivalence, loss semantics, and scoring."""
import unittest

import numpy as np
import torch

from multi_peak_study import propose
from pair_distance_study import scene
from peak_evaluation import choose, measure, suppress
from peak_features import DIM, features
from peak_head import consistency
from ring_center_study import responses
from source_families import SEEDS, STATES, groups, render


class FamiliesTest(unittest.TestCase):
    def test_scene_split(self):
        seeds = [seed for split in SEEDS.values() for seed in split]
        self.assertEqual(len(set(seeds)), len(seeds))
        for split in ('cal','probe'):
            for gap in (18,24,32,44):
                z = [d for _, g, d in groups(split) if g == gap]
                self.assertEqual(z.count(80), z.count(120))
                self.assertEqual(z.count(80), z.count(100))

    def test_paired_render_matches_single_scene(self):
        gray, xy, _ = render(270015, 18, 80, samples=2)
        for i, state in enumerate(STATES[:-1]):
            single = 1-state.index('-') if '-' in state else None
            image, expected, _ = scene(270015,18,state.replace('-','C'),80,samples=2,single=single)
            np.testing.assert_array_equal(gray[i], image)
            np.testing.assert_equal(xy[[c != '-' for c in state]], expected)
        np.testing.assert_array_equal(gray[-1],render(270015,44,120,samples=1)[0][-1])

    def test_fixed_peak_reproduction_and_empty(self):
        image, _, _ = scene(270000, 18, 'CW', 80, samples=1)
        boxes = [[60,60,190,190],[90,100,160,145]]
        _, pts, x = features(image,boxes)
        maps = dict(responses(image.astype(np.float32)))
        original = propose(maps['radial'],boxes,1/3)
        sel = suppress(pts[:,:2], pts[:,4], [1/3])[:,0]
        self.assertEqual(len(original), int(sel.sum()))
        self.assertEqual(x.shape, (len(pts),DIM))
        np.testing.assert_equal(np.floor(original),np.floor(pts[sel,:2]))
        self.assertEqual(features(image,[])[2].shape,(0,DIM))

    def test_pair_constraints(self):
        pred = torch.zeros(4, 9, 2, 3)
        for k,state in enumerate(STATES):
            for j,c in enumerate(state):
                pred[:,k,j,0] = 5 if c != '-' else -5
        y = pred.clone()
        self.assertAlmostEqual(consistency(pred,y).item(),0.)
        pred[:,4:, :,0] = 5
        self.assertGreater(consistency(pred,y).item(),0.)
        pred[:, :4, :,1] = 1
        self.assertGreater(consistency(pred,y).item(),.5)

    def test_matching_and_budget(self):
        pos = np.array([[20.,20.],[20.5,20.],[45.,20.]])
        result = measure(np.ones((3,1),bool),pos,pos[[0,2]],'CW')
        np.testing.assert_equal(result[0], [3,0,0,1,1,1,1])
        empty = measure(np.empty((0,1),bool),pos[:0],pos[[0,2]],'--')
        np.testing.assert_equal(empty[0],[0,1,1,0,0,0,-1])
        stats = np.zeros((1,2,7))
        stats[0,0,1] = stats[0,0,4] = 1
        self.assertEqual(choose(np.array([[0,18,100,1,1]]),stats,np.array([.1,.2])),1)
