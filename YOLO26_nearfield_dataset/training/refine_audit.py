"""Independent image checks and frame-level replay of all frozen V11 rules."""
import argparse
from collections import Counter,defaultdict
import csv
import hashlib
import io
import itertools
import json
from pathlib import Path

import numpy as np

from joint_audit import matched
from paired_field import SHAPES, FIELDS, WINDOWS, GAPS, validate, design, overlap
from refine_data import SPLITS
from refine_rule import NETS, ROOT, RULES, decision, lock, eligible
from tangent_rule import records


def check(split,meta,seen,folder,seeds=None):
    spec = [('none','empty',0)]+[(s,c,g) for s in SHAPES
            for c,g in [('C',0),('W',0)]+[('CW',g) for g in GAPS]]
    fields = ('shift',) if split=='transfer' else FIELDS
    keys = ('seed','shape','state','gap','field','window')
    assert [tuple(r[k] for k in keys) for r in meta]==[
        (seed,*case,b,w) for seed,case,b,w in itertools.product(SPLITS[split] if seeds is None else seeds,spec,fields,WINDOWS)]
    if folder:
        from PIL import Image
        assert meta==list(map(json.loads,(folder/'test.jsonl').read_text().splitlines()))
    for seed,group in itertools.groupby(meta,key=lambda r:r['seed']):
        mid,direction,origins,*_ = design(seed)
        for r in group:
            assert r['pixels'] not in seen
            seen.add(r['pixels'])
            assert r['file']=='_'.join(str(r[k]) for k in keys)+'.png'
            assert r['origin']==origins[WINDOWS.index(r['window'])].tolist()
            validate(r)
            xy = np.asarray(r['xy']).reshape(-1,2)
            assert len(xy)==dict(empty=0,C=1,W=1,CW=2)[r['state']]
            if len(xy):
                truth = mid+np.array([[-.5],[.5]])[:len(xy)]*r['gap']*direction
                np.testing.assert_allclose(xy+r['origin'],truth,atol=1e-8,rtol=0)
            if folder:
                with Image.open(folder/r['file']) as im:
                    a = np.array(im)
                assert a.shape==(256,256) and a.dtype==np.uint8
                assert hashlib.sha256(a.tobytes()).hexdigest()==r['pixels']
                if r['window']=='inside':
                    inside = r,a
                else:
                    overlap(*inside,r,a)


def scores(row,cuts):
    p = row['pred']
    truth = np.asarray(row['xy']).reshape(-1,2)
    n = len(truth)
    cap = {'constant':0,'adaptive':0}
    if p['double']:
        assert .099<=p['alpha']<=.751
        for key in cap:
            q = np.asarray(p[key])
            assert q.shape==(2,2) and (q>=0).all() and (q<256).all()
            assert np.linalg.norm(q[0]-q[1])>=4
            if n==2:
                cap[key]=matched(truth,q)[0]['exact1']
    if eligible(p):
        for key,_ in RULES.values():
            if key!='gain':
                assert -1<=p[key]<=1
    base = decision(p,'v10',cuts)
    rejected = int(n==2 and cap['constant'] and len(base)<2)
    for name,(_,which) in RULES.items():
        pred = decision(p,name,cuts)
        assert bool(pred)==bool(base)
        c,_,err = matched(truth,pred)
        c.update(cap=cap[which],under=int(len(pred)<n),coord_fail=int(len(pred)==n and not c['exact1']),
                 v10_rejected=rejected,rescued=int(rejected and c['exact1']))
        yield name,c,err


def groups(r):
    if r['state']=='empty':
        return ['empty']
    if r['state']!='CW':
        return ['single','single_'+r['state'],'single_'+r['field']]
    return ['pair',r['field'],r['shape'],r['window'],'gap'+str(r['gap']),
            r['field']+'_'+r['window'],r['field']+'_gap'+str(r['gap'])]


def summarize(rows,cuts,split,net):
    totals = defaultdict(Counter)
    errors = defaultdict(list)
    obs = defaultdict(list)
    for r in rows:
        for method,c,err in scores(r,cuts):
            for g in groups(r):
                totals[method,g].update(c)
                errors[method,g].extend(err)
                obs[method,g].append(c['over'] if g.startswith('single') or g=='empty' else c['exact1'])
    table = []
    count = len(SPLITS[split])
    for (method,g),c in totals.items():
        assert c['exact1']+c['over']+c['under']+c['coord_fail']==c['frames']
        if c['sources']==2*c['frames']:
            assert c['exact1']<=c['cap']
        med,p95 = np.percentile(errors[method,g],[50,95]).round(5) if errors[method,g] else ('','')
        table.append(dict(split=split,net=net,method=method,group=g,**c,median3=med,p95_3=p95))
    return table,{k:np.array(v).reshape(count,-1) for k,v in obs.items()}


def paired(split,net,obs):
    n = len(SPLITS[split])
    draws = np.random.default_rng(921).integers(0,n,(10000,n))
    for left,right in [('late',m) for m in RULES if m!='late']+[
            ('same_late','same_early'),('adaptive_only','v10'),('raw_after','recal'),('early','v10')]:
        for (name,group),a in obs.items():
            if name!=left:
                continue
            d = a-obs[right,group]
            delta = d.mean(1)
            lo,hi = np.percentile(100*delta[draws].mean(1),[2.5,97.5])
            yield dict(split=split,net=net,contrast=left+'-'+right,group=group,
                       metric='over' if group.startswith('single') or group=='empty' else 'exact1',
                       frames=d.size,up=int((d>0).sum()),down=int((d<0).sum()),
                       delta_pp=round(100*delta.mean(),4),low=round(lo,4),high=round(hi,4))


def audit(folder,data=None):
    config = json.loads((folder/'lock.json').read_text())
    assert config==lock(folder)
    seen=set()
    table,tests = [],[]
    for split in SPLITS:
        arrays=[]
        for net in NETS[:1] if split=='transfer' else NETS:
            rows=records(folder/split/f'{net}.jsonl.gz')
            meta=[{k:v for k,v in r.items() if k!='pred'} for r in rows]
            if not arrays:
                check(split,meta,seen,data/split if data else None)
                reference=meta
            else:
                assert meta==reference
            cuts=config['calibration'][str(net)]['cuts']
            t,a=summarize(rows,cuts,split,net)
            arrays.append(a)
            table.extend(t)
            if split!='cal':
                tests.extend(paired(split,net,a))
        if split=='test':
            means={k:np.mean([a[k] for a in arrays],axis=0) for k in arrays[0]}
            tests.extend(paired(split,'mean',means))
    return table,tests


def output(path,rows,write):
    buf=io.StringIO()
    w=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    if write:
        with path.open('x',newline='') as f:
            f.write(buf.getvalue())
    else:
        assert path.read_text()==buf.getvalue()
    print(path.name,len(rows))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path)
    p.add_argument('--results',type=Path,default=ROOT/'results')
    p.add_argument('--write',action='store_true')
    args=p.parse_args()
    for name,rows in zip(('summary','paired'),audit(args.results,args.data),strict=True):
        output(args.results/(name+'.csv'),rows,args.write)
