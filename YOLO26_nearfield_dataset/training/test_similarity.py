"""Checks independent of any V8 score."""
import unittest

import numpy as np

from similarity_audit import decision, strict
from similarity_run import A, B, HIGH, LOW, disk, fields, intensity


class SimilarityTest(unittest.TestCase):
    def test_new_seeds(self):
        self.assertFalse(set(A)&set(B))
        self.assertGreater(min(A),875063)
        self.assertEqual((len(A),len(B)),(24,16))

    def test_passive_masks(self):
        rho = np.linspace(0,1,100)
        for phase in (-60,0,60):
            for ratio in (.45,1.):
                t = 1 - .54*ratio*np.exp(1j*np.deg2rad(phase))*rho
                self.assertLessEqual(abs(t).max(),1.)

    def test_ideal_similarity(self):
        for theta in (0,.36,1.2):
            direction = np.array([np.cos(theta),np.sin(theta)])
            axis = np.linspace(-24,24,97)
            _,large = fields(axis,np.zeros(2),direction,10,LOW)
            _,small = fields(.8*axis,np.zeros(2),direction,8,HIGH)
            for ratio in (.45,1.):
                for angle in (-60,0,60):
                    np.testing.assert_allclose(intensity(large,ratio,angle),
                                               intensity(small,ratio,angle),rtol=0,atol=2e-12)

    def test_equally_spaced_pixels_do_not_scale(self):
        x = np.arange(-12,13)
        self.assertGreater(np.linalg.norm(disk(x,x,LOW)-disk(x,x,HIGH)), .05)

    def test_quadrature(self):
        x = np.linspace(-24,24,73)
        for k in (LOW,HIGH):
            coarse, fine = disk(x,x,k), disk(x,x,k,96)
            self.assertLess(np.linalg.norm(coarse-fine)/np.linalg.norm(fine),.001)

    def test_count_control(self):
        s = dict(shape='circle',xy=[[3.,4.]],gain=.8)
        pair = dict(shape='circle',xy=[[3.,4.],[11.,4.]],gain=.78)
        self.assertEqual(decision([s,pair],(.06,.1)),s['xy'])
        self.assertEqual(decision([s,pair],(.06,.1),True),pair['xy'])
        self.assertEqual(decision([s],(.06,.1),True),[])
        self.assertEqual(strict(np.array(pair['xy']),[[11.,4.],[3.9,4.]],1.),1)
        self.assertEqual(strict(np.array(pair['xy']),[[11.,4.],[3.9,4.]],.8),0)
