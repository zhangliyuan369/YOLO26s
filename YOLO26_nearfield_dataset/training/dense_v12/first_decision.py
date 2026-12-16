"""Post hoc first-decision replay. No refit, second check, training or new threshold."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from tangent_rule import choose, records
from joint_audit import matched

LOCK = json.loads((ROOT.parent / 'dense_v9/results/lock.json').read_text())['thresholds']
METHODS = ['gain','projected']


def replay(rows, subset, group):
    picked = [r for r in rows if subset(r)]
    seeds = sorted({r['seed'] for r in picked})
    assert len(seeds) == 72
    by = {s: [] for s in seeds}
    for r in picked:
        xy = np.asarray(r['xy']).reshape(-1,2)
        values = []
        for m in METHODS:
            pred = choose(r['pred'],m,LOCK)
            score = matched(xy,pred)[0]
            values.append(score['over' if group == 'split' else 'exact1'])
        by[r['seed']].append(values)
    x = np.asarray(list(by.values()))
    assert x.shape[:2] == (72, len(picked)//72)
    changes = x[:,:,1]-x[:,:,0]
    avg = changes.mean(1)*100
    draws = np.random.default_rng(931).integers(0,len(seeds),(10000,len(seeds)))
    lo,hi = np.percentile(avg[draws].mean(1),[2.5,97.5])
    gain,projection = x.sum(axis=(0,1))
    return dict(group=group,n=len(picked),gain=gain,projection=projection,
                plus=(changes>0).sum(),minus=(changes<0).sum(),
                groups_up=(avg>0).sum(),groups_down=(avg<0).sum(),
                delta_pp=round(avg.mean(),4),low=round(lo,4),high=round(hi,4))


def report():
    cases = {'pair': lambda r: len(r['xy'])==2,
             'split': lambda r: len(r['xy'])==1,
             'single': lambda r: len(r['xy'])==1,
             'empty': lambda r: len(r['xy'])==0,
             'gap6': lambda r: r['gap']==6,
             'smooth': lambda r: r['field']=='smooth' and len(r['xy'])==2,
             'texture': lambda r: r['field']=='texture' and len(r['xy'])==2,
             'inside': lambda r: r['window']=='inside' and len(r['xy'])==2,
             'edge': lambda r: r['window']=='edge' and len(r['xy'])==2}
    # Recover the first experiment's published control before changing domains.
    old = records(ROOT.parent/'dense_v9/results/standard.jsonl.gz')
    for n, expected in [(2,[412,427]),(1,[7,0])]:
        values = [sum(matched(np.array(r['xy']),choose(r['pred'],m,LOCK))[0]
                      ['exact1' if n==2 else 'over'] for r in old if len(r['xy'])==n)
                  for m in METHODS]
        assert values == expected
    for net in (871001,871002,871003):
        rows = records(ROOT/f'results/test_{net}.jsonl.gz')
        assert len({r['file'] for r in rows}) == len(rows) == 2016
        assert {r['seed'] for r in rows} == set(range(931000,931072))
        if net == 871001:
            meta = [(r['file'],r['pixels'],r['xy']) for r in rows]
        assert meta == [(r['file'],r['pixels'],r['xy']) for r in rows]
        for group,sub in cases.items():
            yield dict(net=net,**replay(rows,sub,group))


if __name__ == '__main__':
    result = list(report())
    writer = csv.DictWriter(sys.stdout,fieldnames=list(result[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(result)
