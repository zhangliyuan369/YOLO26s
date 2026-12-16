"""Closed-form and numerical controls for the independent camera and compact prediction."""
import unittest

import numpy as np
from scipy.special import j0

from disk_camera import disk,SPLITS,parameters
from disk_predict import localize
from disk_rule import choose,NETS
from fringe_net import load
from paired_refit import WEIGHTS
from refine_first import evidence
from paired_field import frames


class DiskTest(unittest.TestCase):
    def test_axis(self):
        for k in (.018,.023,.027):
            for r in (2.25,2.55,2.88):
                z=disk(np.zeros(1),np.zeros(1),r,k)[0,0]
                self.assertAlmostEqual(abs(z-(1-np.exp(1j*k*r*r))),0.,places=12)

    def test_independent_radial_bessel_integral(self):
        k=.024
        r=2.72
        x,w=np.polynomial.legendre.leggauss(96)
        s=(x+1)*r/2
        dx=np.array([0,3.5,-15.5,70,190,320])
        dy=np.array([.25,4.5,80,-187])
        rho=np.hypot(dx,dy[:,None])
        kernel=np.exp(1j*k*s**2)*s*w*r/2
        z=-2j*k*np.exp(1j*k*rho**2)*(j0(2*k*rho[:,:,None]*s)@kernel)
        np.testing.assert_allclose(disk(dx,dy,r,k),z,atol=2e-11,rtol=0)

    def test_phase_and_strength(self):
        cases=[parameters(seed)[-1] for seed in SPLITS['test']]
        counts=[sum(p['phase']==a and p['ratio']==b for p in cases)
                for a in (-45,0,45) for b in (.3,.45,.6)]
        self.assertEqual(counts,[8]*9)
        self.assertTrue(all(sum(p['radius'])<6 for p in cases))

    def test_shortcut(self):
        net=load(WEIGHTS[NETS[0]])
        img=next(a for r,a in frames(911001) if r['gap']==6 and r['window']=='edge')
        pred,branch=localize(img,net)
        self.assertIn(branch,['empty','single','retained','rescued'])
        self.assertEqual(choose(evidence(img,net),'after_gain',{}),pred)
        self.assertEqual(localize(np.full_like(img,128),None),([],'empty'))
