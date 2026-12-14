"""Exploratory spacing interaction. Use common seeds and keep border/interior together."""
from collections import defaultdict
import json

import numpy as np

from fringe_audit import ROOT, SEEDS, predict, unpack
from joint_audit import matched


def comparison(split):
    costs = json.loads((ROOT/'results/lock.json').read_text())['costs']
    grouped = defaultdict(list)
    for row in unpack(ROOT/'results',split):
        if len(row['xy']) != 2:
            continue
        hits = []
        for name in ('joint','notch'):
            pts, _ = predict(row['e'],name,costs[name])
            hits.append(matched(np.array(row['xy']),pts)[0]['exact1'])
        grouped[row['seed'],row['gap']].append(hits)
    by_gap = np.asarray([[grouped[s,k] for k in (6,8,10,12)] for s in SEEDS[split]])
    assert by_gap.shape==(32,4,2,2)
    delta = by_gap[...,0]-by_gap[...,1]
    near, far = delta[:,:2].mean((1,2)), delta[:,2:].mean((1,2))
    print(split,'joint / Fourier, 6-8 and 10-12 px',by_gap.reshape(32,2,4,2).sum((0,2)))
    for label,values in [('6-8',near),('10-12',far),('interaction',near-far)]:
        boot = np.random.default_rng(872).choice(values,(10000,32)).mean(1)
        print(label,'pp',round(100*values.mean(),3),np.percentile(100*boot,[2.5,97.5]).round(3))


if __name__=='__main__':
    for group in ('test','stress'):
        comparison(group)
