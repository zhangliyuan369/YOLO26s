"""Replay the primary and secondary comparisons of confirmation.md."""
import argparse
import csv
import hashlib
import io
import itertools
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from split_sensitivity import Sample, DATA, LOCK, METHODS, matched, choose, records
from confirmation_run import check_code, disk_camera

SEEDS = range(931072,931144)
DRAWS = np.random.default_rng(932).integers(0,len(SEEDS),(10000,len(SEEDS)))


def validate(rows,dev,images):
    assert len(rows)==len({r['file'] for r in rows})==len({r['pixels'] for r in rows})==2016
    known = dev.pixels | {r['pixels'] for r in records(DATA/'cal_871001.jsonl.gz')}
    assert not known.intersection(r['pixels'] for r in rows)
    columns = ('seed','state','gap','field','window')
    spec = [(s,k,d,b,w) for s,(k,d),b,w in itertools.product(
        SEEDS,disk_camera.CASES,disk_camera.FIELDS,disk_camera.WINDOWS)]
    assert [tuple(r[k] for k in columns) for r in rows]==spec
    groups = Counter()
    for r in rows:
        xy,origins,pars=disk_camera.geometry(r['seed'],r['state'],r['gap'])
        assert all(r[k]==v for k,v in pars.items())
        assert r['origin']==origins[disk_camera.WINDOWS.index(r['window'])].tolist()
        np.testing.assert_allclose(r['xy'],(xy-r['origin']).tolist(),rtol=0,atol=1e-9)
        disk_camera.validate(r)
        if r['state']=='empty' and r['field']=='smooth' and r['window']=='inside':
            groups[r['ratio'],r['phase']]+=1
        if images:
            with Image.open(images/r['file']) as im:
                a=np.array(im)
            assert hashlib.sha256(a.tobytes()).hexdigest()==r['pixels']
            if r['window']=='inside':
                prev=r,a
            else:
                disk_camera.overlap(*prev,r,a)
    assert len(groups)==9 and set(groups.values())=={8}


def estimate(values):
    assert values.shape==(72,)
    lo,hi=np.percentile(values[DRAWS].mean(axis=1),[2.5,97.5])
    return dict(delta_pp=round(float(values.mean()),4),low=round(float(lo),4),high=round(float(hi),4),
                groups_up=int(sum(values>0)),groups_down=int(sum(values<0)))


def score_set(rows,tag,cuts):
    result = []
    for r in rows:
        xy=np.asarray(r['xy']).reshape(-1,2)
        flags=[]
        for method in METHODS:
            pred=choose(r['pred'],method,cuts)
            s=matched(xy,pred)[0]
            flags.append([s['exact1'],s['over'],int(len(pred)<len(xy))])
        result.append(flags)
    a=np.array(result)
    n=np.array([len(r['xy']) for r in rows])
    groups=[('pair',n==2,0),('split',n==1,1),('single',n==1,0),('single_miss',n==1,2),
            ('empty_fp',n==0,1)]
    for key,v in [('field','smooth'),('field','texture'),('window','inside'),('window','edge'),('gap',6)]:
        groups.append(('gap6' if v==6 else v,(n==2)&np.array([r[key]==v for r in rows]),0))
    estimates={}
    for name,mask,m in groups:
        z=a[mask,:,m]
        assert len(set(Counter(r['seed'] for r,b in zip(rows,mask) if b).values()))==1
        delta=z[:,1]-z[:,0]
        estimates[name]=delta.reshape(72,-1).mean(axis=1)*100
        yield dict(rule=tag,group=name,n=len(z),gain_cut=cuts['gain'],projected_cut=cuts['projected'],
                   gain=z[:,0].sum(),projected=z[:,1].sum(),plus=sum(delta>0),minus=sum(delta<0),
                   **estimate(estimates[name]))
    yield dict(rule=tag,group='smooth_minus_texture',n=72,gain_cut=cuts['gain'],projected_cut=cuts['projected'],
               gain='',projected='',plus='',minus='',**estimate(estimates['smooth']-estimates['texture']))


def audit(images=None):
    check_code()
    dev=Sample('test_871001',931000,72)
    rows=records(DATA/'confirm.jsonl.gz')
    validate(rows,dev,images)
    for k in [6,0,1,12]:
        cuts=dev.cut(k)
        assert np.all((dev.scores[dev.n==1]>cuts).sum(0)==k)
        if k==6:
            assert tuple(cuts)==(.12397426339935924,.25730628438065617)
        yield from score_set(rows,'cap'+str(k),dict(zip(METHODS,cuts)))
    yield from score_set(rows,'original_A',LOCK)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--images',type=Path)
    parser.add_argument('--write',action='store_true')
    args=parser.parse_args()
    out=list(audit(args.images))
    stream=io.StringIO()
    w=csv.DictWriter(stream,fieldnames=list(out[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(out)
    dest=DATA/'confirmation.csv'
    if args.write:
        with dest.open('x') as f:
            f.write(stream.getvalue())
    else:
        assert dest.read_text()==stream.getvalue()
    print(stream.getvalue())
