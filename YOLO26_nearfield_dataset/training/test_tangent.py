"""Checks of projected verification and exact decision replay."""
import unittest

import numpy as np

from fringe_fit import compete, maps
from fringe_net import load
from nearfield_data import scenes, textures
from pair_distance_study import camera
from tangent_fit import cosine, infer, residualize, tangent
from tangent_rule import HERE, choose
from wide_fit import elliptic_field


class ProjectionTest(unittest.TestCase):
    def test_nuisance_invariance_and_idempotence(self):
        rng = np.random.default_rng(910)
        j = rng.normal(size=(120,8))
        j[:,5] = 2*j[:,3]
        data = rng.normal(size=(120,2))
        original = residualize(data,j)
        np.testing.assert_allclose(j.T@original,0,atol=1e-10)
        shifted = residualize(data+j@rng.normal(size=(8,2)),j)
        np.testing.assert_allclose(original,shifted,atol=1e-10)
        np.testing.assert_allclose(residualize(original,j),original,atol=1e-10)
        self.assertAlmostEqual(cosine(original),cosine(shifted*[2.,.25]))

    def test_zero_residual(self):
        self.assertEqual(cosine(np.zeros((40,2))),-1.)

    def test_chirp_derivative(self):
        q = np.array([[8.4, 9.8, .08, -.035, -3.2, .07, .11]])
        xy = np.random.default_rng(502).uniform(0,20,(110,2))
        _,j = tangent(q,.023,xy)
        def value(k):
            return abs(elliptic_field(q,k,xy)[0])**2-1
        eps = 1e-7
        np.testing.assert_allclose(j[:,-1],(value(.023+eps)-value(.023-eps))/(2*eps),
                                   atol=1e-7,rtol=1e-6)

    def test_gate_and_exact_threshold(self):
        p = dict(single=[1.,[[2,4]]],double=[1.3,[[2,4],[10,5]]],projected=.24)
        self.assertEqual(len(choose(p,'projected',{'projected':.24})),1)
        self.assertEqual(len(choose(p,'projected',{'projected':.23})),2)
        p['double'][0] = .12
        p['single'][0] = .06
        self.assertFalse(choose(p,'projected',{'projected':.23}))

    def test_replay(self):
        net = load(HERE/'dense_v7/fringe.npz')
        bg,noise,_ = textures(881001)
        _,_,_,_,s = next(r for r in scenes(881001) if r[0]=='CW')
        image = camera(s,bg['fixed'][0],noise)
        rows = compete(maps(net,image)[0])
        p = infer(net,image)
        for n,key in [(1,'single'),(2,'double')]:
            group = [(r['gain']-.10*n*(r['shape']=='ellipse'),r['xy']) for r in rows if len(r['xy'])==n]
            self.assertTrue(group)
            g,xy = max(group,key=lambda r:r[0])
            self.assertAlmostEqual(g,p[key][0])
            np.testing.assert_allclose(xy,p[key][1],atol=1e-8)
