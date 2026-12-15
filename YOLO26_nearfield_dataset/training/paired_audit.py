"""Recompute Dense-v10 scores, paired cluster intervals and all crop checks."""
import argparse
from collections import Counter,defaultdict
import csv
import io
import itertools
import json
import hashlib
from pathlib import Path

import numpy as np
from joint_audit import matched
from paired_field import SEEDS,SHAPES,WINDOWS,FIELDS,GAPS,validate,overlap,design
from tangent_rule import choose,records,sha,HERE

ROOT = HERE/'dense_v10'
NETS = (871001,871002,871003)
METHODS = ('v9','repeat','spectrum','fusion','restart')
CUTS = json.loads((HERE/'dense_v9/results/lock.json').read_text())['thresholds']
DRAWS = np.random.default_rng(910).integers(0,len(SEEDS),(10000,len(SEEDS)))


def key(row):
    return tuple(row[k] for k in ('seed','shape','state','gap','field','window'))


def check(rows,images=None):
    spec = [('none','empty',0)]+[(s,c,g) for s in SHAPES
            for c,g in [('C',0),('W',0)]+[('CW',g) for g in GAPS]]
    assert [key(r) for r in rows]==[(seed,*case,b,w) for seed,case,b,w in
                                    itertools.product(SEEDS,spec,FIELDS,WINDOWS)]
    assert len({r['pixels'] for r in rows})==len(rows)
    if images:
        from PIL import Image
        assert rows==list(map(json.loads,(images/'test.jsonl').read_text().splitlines()))
    for seed,group in itertools.groupby(rows,key=lambda r:r['seed']):
        mid,direction,origins,*_ = design(seed)
        for r in group:
            validate(r)
            assert r['file']=='_'.join(map(str,key(r)))+'.png'
            assert r['origin']==origins[WINDOWS.index(r['window'])].tolist()
            xy = np.asarray(r['xy']).reshape(-1,2)
            assert len(xy)==dict(empty=0,C=1,W=1,CW=2)[r['state']]
            if len(xy):
                truth = mid+np.array([[-.5],[.5]])[:len(xy)]*r['gap']*direction
                np.testing.assert_allclose(xy+r['origin'],truth,atol=1e-8,rtol=0)
            if images:
                with Image.open(images/r['file']) as im:
                    a = np.array(im)
                assert a.shape==(256,256) and a.dtype==np.uint8
                assert hashlib.sha256(a.tobytes()).hexdigest()==r['pixels']
                if r['window']=='inside':
                    inside = r,a
                else:
                    overlap(*inside,r,a)


def score(r):
    n = len(r['xy'])
    truth = np.asarray(r['xy']).reshape(-1,2)
    p = r['pred']
    fixed = choose(p,'projected',CUTS)
    assert p['chosen']==len(fixed)
    assert bool(p['double'])==('updates' in p)
    if p['single'] and p['double']:
        assert -1<=p['projected']<=1
    if p['double']:
        assert set(p['updates'])==set(METHODS[1:])
    for method in METHODS:
        pair = None
        if p['double']:
            pair = p['double'][1] if method=='v9' else p['updates'][method]
            q = np.array(pair)
            assert q.shape==(2,2) and (q>=0).all() and (q<256).all()
            assert np.linalg.norm(q[0]-q[1])>=4
        pred = pair if len(fixed)==2 else fixed
        assert len(pred)==p['chosen']
        c,_,err = matched(truth,pred)
        cap = int(n==2 and pair is not None and matched(truth,pair)[0]['exact1'])
        c.update(cap=cap,under=int(len(pred)<n),
                 coord_fail=int(n==len(pred) and not c['exact1']),
                 rejected=int(cap and len(pred)!=2))
        if n==2:
            assert c['exact1']+c['rejected']==cap
        yield method,c,err


def interval(delta):
    assert delta.shape==(len(SEEDS),)
    lo,hi = np.percentile(delta[DRAWS].mean(1)*100,[2.5,97.5])
    return dict(delta_pp=round(100*delta.mean(),4),low=round(lo,4),high=round(hi,4))


def compare(net,label,a,b):
    # Shape is geometry x within-geometry cases, matched in the same order.
    assert a.shape==b.shape and a.shape[0]==len(SEEDS)
    return dict(net=net,contrast=label,frames=a.size,
                wins=int((a>b).sum()),losses=int((a<b).sum()),
                **interval((a-b).mean(1)))


def contrasts(net,y):
    # Axis order: method, geometry, shape, gap, field, window.
    def flat(a):
        return a.reshape(len(SEEDS),-1)
    fused = y[METHODS.index('fusion')]
    repeat = y[METHODS.index('repeat')]
    for m,arr in zip(METHODS,y,strict=True):
        if m!='fusion':
            yield compare(net,'fusion-'+m,flat(fused),flat(arr))
    # Exploratory strata, keeping the same paired resampling unit.
    for axis,levels in [(1,SHAPES),(2,GAPS),(3,FIELDS),(4,WINDOWS)]:
        for i,level in enumerate(levels):
            yield compare(net,'fusion-repeat_'+str(level),flat(fused.take(i,axis)),flat(repeat.take(i,axis)))
    for axis,label in [(1,'ellipse-circle'),(3,'texture-smooth'),(4,'edge-inside')]:
        for name,a in [('fusion',fused),('v9',y[0]),('gain',fused-repeat)]:
            yield compare(net,name+'_'+label,flat(a.take(1,axis)),flat(a.take(0,axis)))


def audit(folder,images):
    for file,digest in json.loads((ROOT/'lock.json').read_text()).items():
        assert sha(HERE/file)==digest,file
    tables,tests,arrays = [],[],[]
    for net in NETS:
        rows = records(folder/f'{net}.jsonl.gz')
        meta = [{k:v for k,v in r.items() if k!='pred'} for r in rows]
        if not arrays:
            reference = meta
            check(meta,images)
        else:
            assert meta==reference
        stats = defaultdict(Counter)
        errors = defaultdict(list)
        pairs = defaultdict(list)
        for r in rows:
            n = len(r['xy'])
            groups = [['empty'],['single','single_'+r['state']],['pair',r['shape'],r['window'],
                      r['field'],'gap'+str(r['gap']),'_'.join([r['shape'],r['field'],r['window']])]][n]
            for method,c,err in score(r):
                if n==2:
                    pairs[method].append(c['exact1'])
                for g in groups:
                    stats[method,g].update(c)
                    errors[method,g].extend(err)
        for (method,g),c in stats.items():
            err = errors[method,g]
            med,p95 = np.percentile(err,[50,95]).round(5) if err else ('','')
            assert c['frames']==c['over']+c['under']+c['coord_fail']+c['exact1']
            tables.append(dict(net=net,method=method,group=g,**c,median3=med,p95_3=p95))
        y = np.array([pairs[m] for m in METHODS]).reshape(len(METHODS),len(SEEDS),2,4,2,2)
        arrays.append(y)
        tests.extend(contrasts(net,y))
    tests.extend(contrasts('mean',np.mean(arrays,axis=0)))
    return tables,tests


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--images',type=Path)
    p.add_argument('--results',type=Path,default=ROOT/'results')
    p.add_argument('--write',action='store_true')
    args = p.parse_args()
    for name,rows in zip(('summary','paired'),audit(args.results,args.images),strict=True):
        buf = io.StringIO()
        w = csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
        path = args.results/(name+'.csv')
        if args.write:
            with path.open('x',newline='') as f:
                f.write(buf.getvalue())
        else:
            assert path.read_text()==buf.getvalue()
        print(name,len(rows))
