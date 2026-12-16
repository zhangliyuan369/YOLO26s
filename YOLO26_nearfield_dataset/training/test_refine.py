import unittest
import numpy as np

from paired_field import frames
from paired_refit import predict, WEIGHTS
from fringe_net import load
from refine_first import strength, weight, evidence
from refine_rescue import METHODS, rescue
from refine_rule import decision, ORIGINAL


def example():
    return dict(single=[.5,[[50,40]]],double=[.75,[[50,40],[56,40]]],
                constant=[[50.1,40],[56.1,40]],adaptive=[[50.2,40],[56.2,40]],
                projected=.25,early=.25,late=.5,late_raw=.5)


class RefineTests(unittest.TestCase):
    def test_detector_only(self):
        self.assertAlmostEqual(weight(.010,10),.10)
        self.assertAlmostEqual(weight(.04,6),.40)
        self.assertAlmostEqual(weight(.04,10),.75)
        self.assertLess(strength(np.full((256,256),120,np.uint8)),1e-6)

    def test_timing_changes_count_only(self):
        p=example()
        cuts={'early':.25,'late':.25}
        self.assertEqual(decision(p,'early',cuts),p['single'][1])
        self.assertEqual(decision(p,'late',cuts),p['adaptive'])
        cuts['early']=.24
        self.assertEqual(decision(p,'early',cuts),decision(p,'late',cuts))

    def test_rescue_strict_cut(self):
        p=example()
        self.assertEqual(rescue(p,'joint',{'joint':.0625}),p['single'][1])
        self.assertEqual(rescue(p,'joint',{'joint':.0624}),p['adaptive'])
        p['double'][0]=.49
        self.assertEqual(rescue(p,'joint',{'joint':0}),p['single'][1])

    def test_preserve_decisions(self):
        p=example()
        p['projected']=ORIGINAL+.001
        for method in METHODS:
            self.assertEqual(rescue(p,method,{}),p['constant'])
        p['projected']=0.
        p['single'][0]=.06
        p['double'][0]=.12
        for method in METHODS:
            self.assertEqual(rescue(p,method,{}),[])

    def test_v10_exact_replay(self):
        net=load(WEIGHTS[871001])
        r,a=next((r,a) for r,a in frames(911002) if r['gap']==8 and r['window']=='edge')
        old=predict(net,a)
        current=evidence(a,net)
        for key in ('single','double','projected'):
            self.assertEqual(current[key],old[key])
        self.assertEqual(current['constant'],old['updates']['fusion'])
        self.assertEqual(len(rescue(current,'v10',{})),old['chosen'])
