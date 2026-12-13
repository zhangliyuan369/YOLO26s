"""Independent checks of all dense-v2 frame-level counts without a detector or PNGs."""
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
import zipfile

import numpy as np
from scipy.optimize import linear_sum_assignment


def audit(folder):
    with zipfile.ZipFile(folder/'inputs.zip') as archive:
        annotations = {r['scene']:r for r in csv.DictReader(archive.read('v2-data/eval.csv').decode().splitlines())}
    with (folder/'results/summary.csv').open() as f:
        summary = {(r['mode'],r['group']):r for r in csv.DictReader(f)}
    assert len(annotations)==1464 and len(summary)==360
    fields = ('frames','sources','exact1','exact3','hits1','hits3','fp3','over','mixed','weak1')
    totals = defaultdict(lambda: np.zeros(len(fields),dtype=int))
    seen = set()
    with gzip.open(folder/'results/centers.jsonl.gz','rt') as f:
        for line in f:
            mode,name,locations = json.loads(line)
            assert (mode,name) not in seen
            seen.add((mode,name))
            r = annotations[name]
            n = int(r['count'])
            xy = np.array([[float(r[f'x{i+1}']),float(r[f'y{i+1}'])] for i in range(n)]).reshape(-1,2)
            pos = np.asarray(locations).reshape(-1,2)
            d = np.linalg.norm(xy[:,None]-pos[None],axis=-1)
            def hits(t):
                i,j = linear_sum_assignment((d>t).astype(int))
                return int((d[i,j]<=t).sum())
            one,three = hits(1),hits(3)
            mixed = r['state'] in ('CW','WC')
            weak = mixed and (d[r['state'].index('W')]<=1).any()
            values = [1,n,n==one==len(pos),n==three==len(pos),one,three,len(pos)-three,
                      len(pos)>n,mixed,weak]
            groups = ['all', f'count_{n}']
            if n>1:
                groups.extend(['multi','seed_'+r['seed'],'gap_'+r['gap_px'],'z_'+r['z_mm']])
            for k in groups:
                totals[mode,k] += values
    assert len(seen)==14640 and totals.keys()==summary.keys()
    for k,r in summary.items():
        np.testing.assert_array_equal(totals[k],[int(r[label]) for label in fields])
    print(len(seen), 'frame-method checks,', len(totals), 'groups')
    seeds = sorted({k for _,k in totals if k.startswith('seed_')})
    for base in ('v1_fixed','relative','gray','gray_wide','score_at_xy'):
        diff = np.array([totals['optical_xy',k][2]-totals[base,k][2] for k in seeds])/54
        boot = np.random.default_rng(13).choice(diff,(10000,len(seeds))).mean(1)
        print('vs',base,'win/tie/loss',sum(diff>0),sum(diff==0),sum(diff<0),
              'change (pp)',round(100*diff.mean(),2),np.round(100*np.quantile(boot,[.025,.975]),2))


if __name__ == '__main__':
    audit(Path(__file__).resolve().parent/'dense_v2')
