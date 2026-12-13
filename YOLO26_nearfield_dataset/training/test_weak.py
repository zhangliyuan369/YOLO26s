import unittest

import cv2
import numpy as np
import torch

import dense_dataset
import dense_v2_data
from dense_localize import localize
from weak_evaluate import sweep
from weak_features import extract
from weak_head import head, symmetry, targets


class WeakTest(unittest.TestCase):
    def test_split_and_geometry(self):
        groups = [set(s) for s in (*dense_dataset.SEEDS.values(), *dense_v2_data.SPLITS.values())]
        self.assertEqual(len(set.union(*groups)), sum(map(len,groups)))
        for seed in set.union(*groups[2:]):
            _,d,*_ = dense_v2_data.asymmetric(seed)
            self.assertGreater(np.linalg.norm(d[2]),1)
            self.assertGreater(np.linalg.norm(d[2]-d[1]),1)
            self.assertAlmostEqual(np.linalg.norm(d[1]),1)

    def test_features_match_v1(self):
        cv2.setNumThreads(1)
        image = np.full((96,96),140,np.uint8)
        cv2.circle(image,(45,45),10,200,2)
        boxes = [[15,15,77,77,.9]]
        p, x = extract(image, boxes)
        np.testing.assert_allclose(p[:,:3], localize(image, boxes)['fusion'])
        self.assertEqual(x.shape, (len(p),4,17,17))
        self.assertTrue(np.isfinite(x).all())
        self.assertEqual(extract(image,[])[0].shape,(0,6))

    def test_offset_transform(self):
        x = torch.zeros(1,1,17,17)
        x[0,0,7,10] = 1
        d = torch.tensor([[2.,-1.]])
        for k in range(8):
            y,delta = symmetry(x,d,k)
            px,py = (delta[0]+8).int().tolist()
            self.assertEqual(y[0,0,py,px],1)
            torch.testing.assert_close(symmetry(None,delta,k,True),d)

    def test_head_and_labels(self):
        for c,w,total in ((1,48,5187),(1,158,16847),(4,48,16851)):
            net = head(c,w)
            self.assertEqual(sum(p.numel() for p in net.parameters()),total)
            self.assertEqual(net(torch.zeros(3,c,17,17)).shape,(3,3))
        p = np.array([[2.,2.],[8.,8.]])
        np.testing.assert_allclose(targets(np.array([[3.,1.5]]),p),[[1,1,-.5],[0,0,0]])
        self.assertFalse(targets(np.empty((0,2)),p).any())

    def test_sweep_rejects_extra_prediction(self):
        meta = [dict(count=0),dict(count=2,x1=1,y1=2,x2=15,y2=2)]
        low,high = sweep(meta,[0,3],np.array([.9,.7,.2]),np.array([[1,2],[15,2],[1,2]]),np.array([.1,.5]))
        self.assertEqual((low['exact1_multi'],low['fp3']),(0,1))
        self.assertEqual((high['exact1_multi'],high['fp3']),(1,0))


if __name__ == '__main__':
    unittest.main()
