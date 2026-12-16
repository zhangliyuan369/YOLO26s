"""Independent solver diagnostics and a post hoc network-removal control."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path

import numpy as np

from disk_audit import groups,interval,output
from disk_camera import SPLITS,signal
from disk_rule import ROOT,choose
from joint_audit import matched
from tangent_rule import records


def convergence():
    rows=[]
    for seed in SPLITS['cal']:
        a=signal(seed,'CW',6)
        b=signal(seed,'CW',6,n=140)
        c=signal(seed,'CW',6,n=140,sampling=4)
        d=signal(seed,'CW',6,n=140,sampling=6)
        assert np.max(abs(a-b))<1e-8
        rows.append(dict(seed=seed,quad_max=float(np.max(abs(a-b))),
                         pixel2_vs4_max=float(np.max(abs(b-c))),
                         pixel2_vs4_rms=float(np.sqrt(np.mean((b-c)**2))),
                         pixel4_vs6_rms=float(np.sqrt(np.mean((c-d)**2)))))
    return rows


def optical(folder):
    sums=defaultdict(Counter)
    diffs=defaultdict(list)
    pairs=records(folder/'test_871001.jsonl.gz')
    control=records(folder/'optical.jsonl.gz')
    for r,o in zip(pairs,control,strict=True):
        assert (r['file'],r['pixels'])==(o['file'],o['pixels'])
        truth=np.asarray(r['xy']).reshape(-1,2)
        c=matched(truth,o['xy'])[0]
        c['under']=int(len(o['xy'])<len(truth))
        model=matched(truth,choose(r['pred'],'after_gain',{}))[0]
        for g in groups(r):
            if g.startswith(('ratio','phase')):
                continue
            sums[g].update(c)
            diffs[g].append(model['exact1']-c['exact1'])
    return [dict(group=g,**c,**interval(np.array(diffs[g]).reshape(72,-1).mean(1)))
            for g,c in sums.items()]


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',type=Path,default=ROOT/'results')
    p.add_argument('--write',action='store_true')
    args=p.parse_args()
    output(args.results/'optical.csv',optical(args.results),args.write)
    output(args.results/'convergence.csv',convergence(),args.write)
