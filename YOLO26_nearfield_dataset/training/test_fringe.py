"""Regression tests for synthetic V7 generation, count penalties and CPU replay."""
import unittest

import numpy as np
import torch

import fringe_audit
from fringe_data import MATCHED, STRESS, TEST, balanced
from fringe_fit import compete, maps, maxima, remove_lines, select
from fringe_net import load, training_patch
from fringe_run import RELEASE, choose


class FringeTest(unittest.TestCase):
    def test_groups(self):
        self.assertEqual(len(set(TEST) | set(STRESS) | set(MATCHED)), 88)
        self.assertFalse(set(range(813000, 813008)) & set(TEST))
        rng1, rng2 = np.random.default_rng(125), np.random.default_rng(125)
        a, b = training_patch(rng1), training_patch(rng2)
        self.assertEqual(a.shape, (3,64,64))
        np.testing.assert_array_equal(a, b)

    def test_contrast_match(self):
        it = balanced(MATCHED.start)
        s, p = next(it), next(it)
        self.assertEqual((len(s[3]), len(p[3])), (1,2))
        self.assertAlmostEqual(np.linalg.norm(s[4]-1), np.linalg.norm(p[4]-1))
        self.assertAlmostEqual(np.linalg.norm(np.subtract(*p[3])), 6)
        np.testing.assert_allclose(s[3][0], np.mean(p[3], axis=0))

    def test_count_vs_shape(self):
        a = dict(shape='circle', xy=[[4.,5.]], gain=.4)
        b = dict(shape='ellipse', xy=[[4.,5.]], gain=.6)
        c = dict(shape='circle', xy=[[4.,5.],[10.,5.]], gain=.64)
        rows = [a,b,c]
        self.assertEqual(select(rows,.1,.02), b)
        self.assertEqual(select(rows,.1,.1), c)
        self.assertEqual(select(rows,.7,0.)['xy'], [])
        self.assertEqual(select(rows,.3,0.,'circle'), a)
        for method in ['joint','ellipse','circle']:
            e = {'cnn':rows}
            self.assertEqual(choose(e,method,[.1,.1]),fringe_audit.predict(e,method,[.1,.1])[0])

    def test_no_candidate(self):
        a = np.full((256,256), 140, np.uint8)
        self.assertEqual(compete(remove_lines(a)), [])
        self.assertEqual(maxima(np.zeros((256,256), np.float32)), [])
        net = load(RELEASE/'fringe.npz')
        with self.assertRaises(ValueError):
            maps(net, a[4:])
        f, h = maps(net, a)
        self.assertTrue(np.isfinite(f).all() and np.isfinite(h).all())
        self.assertEqual(f.shape, a.shape)
        self.assertFalse(net.training)
        self.assertEqual(next(net.parameters()).device, torch.device('cpu'))

    def test_heat_order(self):
        a = np.zeros((32,32), np.float32)
        a[6,2], a[6,8] = .9, .7
        self.assertEqual([p[:2] for p in maxima(a)], [[2.5,6.5],[8.5,6.5]])

    def test_angular_order(self):
        from fringe_modes import modes
        y, x = np.mgrid[-40:41, -40:41]
        for order in (2, 4):
            signal = np.cos(order*np.arctan2(y,x))
            e2, e4 = modes(signal, [40.5,40.5])
            if order == 2:
                self.assertGreater(e2, 100*e4)
            else:
                self.assertGreater(e4, 100*e2)

    def test_direct_quadrature(self):
        from fringe_transfer import direct
        from joint_stress import render
        from pair_distance_study import PITCH, WAVELENGTH
        mid = np.array([130.3,129.7])
        k = np.pi*PITCH**2/(WAVELENGTH*110000)
        for weak, offsets, aspect in [(False, [[0,0]], 1.60), (True, [[-3.,0],[3.,0]], 1.)]:
            th = [.2]*len(offsets)
            a = direct(mid,offsets,2.5,th,aspect,k,weak)
            b = render(mid+offsets,[40.]*len(offsets),'WW' if weak else 'C',th,110,aspect)
            roi = np.s_[100:160,100:160]
            self.assertLess(np.linalg.norm((a-b)[roi])/np.linalg.norm((b-1)[roi]), .03)
