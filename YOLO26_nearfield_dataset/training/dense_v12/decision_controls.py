"""Post hoc ablations on C. Recover missing B scores from the original B single images only."""
import argparse
import csv
import gzip
import json
import multiprocessing
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from math import dist

import numpy as np
from threadpoolctl import threadpool_limits

from confirmation_run import ROOT, check_code, disk_camera, tangent_run
from tangent_rule import records, choose, score

DATA = ROOT/'results'
METHODS = ('gain','raw','no_shape','restored','projected')
KEYS = ('single','double','projected')


def replay(job):
    folder,seed=job
    rows=[r for r in disk_camera.save(job) if len(r['xy'])==1]
    assert len(rows)==8
    return tangent_run.batch((folder,rows))


def recover(folder,workers):
    check_code()
    folder.mkdir(parents=True,exist_ok=True)
    parent = {r['file']:r for r in records(DATA/'test_871001.jsonl.gz') if len(r['xy'])==1}
    assert len(parent)==576
    jobs = [(folder,i) for i in range(931000,931072)]
    with threadpool_limits(limits=1), ProcessPoolExecutor(workers,initializer=tangent_run.initialize,
            mp_context=multiprocessing.get_context('fork')) as pool, gzip.open(folder/'controls.jsonl.gz','xt') as f:
        for rows in pool.map(replay,jobs):
            for r in rows:
                old=parent.pop(r['file'])
                assert old['pixels']==r['pixels']
                for k in KEYS:
                    a,b=old['pred'].get(k),r['pred'].get(k)
                    if a is None:
                        assert b is None
                    elif k=='projected':
                        np.testing.assert_allclose(a,b,rtol=0,atol=1e-8)
                    else:
                        for x,y in zip(a,b,strict=True):
                            np.testing.assert_allclose(x,y,rtol=0,atol=1e-8)
                print(json.dumps(r,allow_nan=False,separators=(',',':')),file=f)
            print('verified',rows[0]['seed'],file=sys.stderr,flush=True)
    assert not parent


def eligible(p):
    a,b=p['single'],p['double']
    assert not b or a
    return bool(a and b and (a[0]>.06 or b[0]>.12))


def accurate(r):
    b=r['pred']['double']
    if not b:
        return False
    return min(max(dist(x,y) for x,y in zip(r['xy'],q,strict=True))
               for q in (b[1],b[1][::-1]))<=1


def summarize(dev,rows):
    old={r['file']:r for r in records(DATA/'test_871001.jsonl.gz') if len(r['xy'])==1}
    assert len(dev)==len(old)==len({r['file'] for r in dev})==576
    assert all(old[r['file']]['pixels']==r['pixels'] and len(r['xy'])==1 for r in dev)
    assert not {r['pixels'] for r in dev}.intersection(r['pixels'] for r in rows)
    assert len(rows)==len({r['file'] for r in rows})==2016
    pairs = sorted([r for r in rows if len(r['xy'])==2],key=lambda r:r['seed'])
    assert Counter(r['seed'] for r in pairs)=={s:16 for s in range(931072,931144)}
    tests = [r for r in rows if len(r['xy'])==1]
    ok = np.array([accurate(r) and eligible(r['pred']) for r in pairs])
    eligible_mask=np.array([eligible(r['pred']) for r in pairs])
    assert all(eligible_mask[i] or r['pred']['double'] is None for i,r in enumerate(pairs))
    fields = np.array([r['field'] for r in pairs])
    keep,cuts,splits={},{},{}
    for m in METHODS:
        values=sorted((score(r['pred'],m) for r in dev if eligible(r['pred'])),reverse=True)
        cuts[m]=values[6]
        def double(r):
            return len(choose(r['pred'],m,cuts))==2
        assert sum(map(double,dev))==6
        assert all(not double(r) for r in rows if not r['xy'])
        keep[m]=np.array([double(r) for r in pairs])
        splits[m]=sum(map(double,tests))
    assert (ok&keep['gain']).sum()==722 and (ok&keep['projected']).sum()==924
    draws=np.random.default_rng(932).integers(0,72,(10000,72))
    # Disjoint error counts in the text. These use the fitted double before the decision.
    for field,expected in [('smooth',(0,27,0,549)),('texture',(31,158,12,375))]:
        mask=fields==field
        seen=tuple(int((mask&v).sum()) for v in [~eligible_mask,eligible_mask&~ok,
                  ok&~keep['projected'],ok&keep['projected']])
        assert seen==expected
    assert sum(r['gap']==6 and flag for r,flag in zip(pairs,ok))==226
    for m in METHODS:
        hit=ok&keep[m]
        dif=(ok&keep['projected']).astype(int)-hit.astype(int)
        delta=dif.reshape(72,16).mean(axis=1)*100
        lo,hi=np.percentile(delta[draws].mean(axis=1),[2.5,97.5])
        yield dict(method=m,cut=cuts[m],split=splits[m],correct=hit.sum(),
                   smooth=hit[fields=='smooth'].sum(),texture=hit[fields=='texture'].sum(),
                   fewer=(~keep[m]).sum(),outside=(~ok&keep[m]).sum(),
                   rejected_accurate=(ok&~keep[m]).sum(),available=ok.sum(),
                   projected_minus_method=round(delta.mean(),4),low=round(lo,4),high=round(hi,4))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--recover',type=Path,help='new scratch directory to regenerate B controls')
    p.add_argument('--workers',type=int,default=4)
    args=p.parse_args()
    source=DATA/'controls.jsonl.gz'
    if args.recover:
        recover(args.recover,args.workers)
        source=args.recover/'controls.jsonl.gz'
    tab=list(summarize(records(source),records(DATA/'confirm.jsonl.gz')))
    out=csv.DictWriter(sys.stdout,fieldnames=list(tab[0]),lineterminator='\n')
    out.writeheader()
    out.writerows(tab)
