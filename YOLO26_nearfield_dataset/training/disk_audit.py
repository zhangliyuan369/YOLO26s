"""Replay no-retuning comparisons from V12 observations and frozen decisions."""
import argparse
from collections import Counter,defaultdict
import csv
import hashlib
import io
import itertools
import json
from pathlib import Path

import numpy as np

from disk_camera import CASES,SPLITS,FIELDS,WINDOWS,geometry
from disk_rule import ROOT,NETS,BASES,PRIMARY,choose,freeze
from paired_field import overlap,validate
from joint_audit import matched
from tangent_rule import records

N=len(SPLITS['test'])
DRAWS=np.random.default_rng(931).integers(0,N,(10000,N))


def check(meta,split,seen,images):
    seeds=SPLITS[split]
    spec=[(s,state,g,b,w) for s,(state,g),b,w in itertools.product(seeds,CASES,FIELDS,WINDOWS)]
    assert [(r['seed'],r['state'],r['gap'],r['field'],r['window']) for r in meta]==spec
    if images:
        from PIL import Image
        assert meta==list(map(json.loads,(images/split/'test.jsonl').read_text().splitlines()))
    balance=Counter()
    for r in meta:
        s,state,g,b,w=(r[k] for k in ('seed','state','gap','field','window'))
        assert r['file']==f'{s}_{state}_{g}_{b}_{w}.png'
        xy,origins,pars=geometry(s,state,g)
        assert all(r[k]==v for k,v in pars.items())
        assert r['origin']==origins[WINDOWS.index(w)].tolist()
        np.testing.assert_allclose((xy-r['origin']).tolist(),r['xy'],atol=1e-9,rtol=0)
        validate(r)
        assert r['pixels'] not in seen
        seen.add(r['pixels'])
        if state=='CW':
            assert abs(np.linalg.norm(xy[1]-xy[0])-g)<1e-8 and g>sum(r['radius'])
            balance[r['ratio'],r['phase']]+=1
        if images:
            with Image.open(images/split/r['file']) as im:
                a=np.array(im)
            assert a.shape==(256,256) and a.dtype==np.uint8
            assert hashlib.sha256(a.tobytes()).hexdigest()==r['pixels']
            if w=='inside':
                inside=r,a
            else:
                overlap(*inside,r,a)
    assert len(balance)==9 and set(balance.values())=={16*len(seeds)//9}


def groups(r):
    n=len(r['xy'])
    if not n:
        return ['empty']
    if n==1:
        return ['single','single_'+r['state'],'single_'+r['field']]
    return ['pair',r['window'],r['field'],'gap'+str(r['gap']),'ratio'+str(r['ratio']),
            'phase'+str(r['phase']),r['field']+'_gap'+str(r['gap']),r['field']+'_'+r['window'],
            'ratio'+str(r['ratio'])+'_phase'+str(r['phase'])]


def score(rows,net,settings,split):
    counts=defaultdict(Counter)
    errors=defaultdict(list)
    obs=defaultdict(list)
    for r in rows:
        p=r['pred']
        truth=np.asarray(r['xy']).reshape(-1,2)
        n=len(truth)
        original=choose(p,'v10',settings)
        for name in PRIMARY+(BASES if net==NETS[0] else ()):
            pred=choose(p,name,settings)
            coords=np.asarray(pred).reshape(-1,2)
            assert (coords>=0).all() and (coords<256).all()
            if name in PRIMARY and pred!=original:
                assert len(original)==1 and len(pred)==2
            c,ids,err=matched(truth,pred)
            c.update(under=int(len(pred)<n),coord_fail=int(n==len(pred) and not c['exact1']),
                     weak1=int(n==2 and 1 in ids))
            for group in groups(r):
                counts[name,group].update(c)
                errors[name,group].extend(err)
                obs[name,group].append(c['exact1'] if n==2 else c['over'])
    table=[]
    for (name,group),c in counts.items():
        assert c['frames']==c['under']+c['coord_fail']+c['over']+c['exact1']
        dist=errors[name,group]
        med,p95=np.percentile(dist,[50,95]).round(5) if dist else ('','')
        table.append(dict(split=split,net=net,method=name,group=group,**c,median3=med,p95_3=p95))
    return table,{k:np.array(v).reshape(len(SPLITS[split]),-1) for k,v in obs.items()
                  if not k[1].startswith(('ratio','phase'))}


def interval(d):
    assert d.shape==(N,)
    lo,hi=np.percentile(d[DRAWS].mean(1)*100,[2.5,97.5])
    return dict(delta_pp=round(d.mean()*100,4),low=round(lo,4),high=round(hi,4))


def comparisons(obs,net):
    for (name,group),a in obs.items():
        if name=='after_gain':
            continue
        d=obs['after_gain',group]-a
        yield dict(net=net,control=name,group=group,
                   metric='over' if group.startswith('single') or group=='empty' else 'exact1',
                   frames=d.size,up=int((d>0).sum()),down=int((d<0).sum()),**interval(d.mean(1)))


def factors(rows,net,settings):
    # Keep ratio / phase strata at the true number of geometries, not 72.
    scores=defaultdict(list)
    for r in rows:
        if not r['gap']:
            continue
        xy=np.array(r['xy'])
        for name in ('gain','after','v10','after_gain','joint'):
            hit=matched(xy,choose(r['pred'],name,settings))[0]['exact1']
            for group in ['ratio'+str(r['ratio']),'phase'+str(r['phase'])]:
                scores[name,group].append(hit)
    for (name,group),a in scores.items():
        if name=='after_gain':
            continue
        d=(np.asarray(scores['after_gain',group])-np.asarray(a)).reshape(-1,16).mean(1)
        assert len(d)==24
        draws=np.random.default_rng(931).integers(0,len(d),(10000,len(d)))
        lo,hi=np.percentile(100*d[draws].mean(1),[2.5,97.5])
        yield dict(net=net,control=name,group=group,seeds=len(d),delta_pp=round(100*d.mean(),4),
                   low=round(lo,4),high=round(hi,4))


def audit(folder,images):
    config=json.loads((folder/'lock.json').read_text())
    assert config==freeze(folder)
    seen=set()
    tables,tests,strata=[],[],[]
    for split in SPLITS:
        arrays=[]
        for net in (NETS[:1] if split=='cal' else NETS):
            rows=records(folder/f'{split}_{net}.jsonl.gz')
            meta=[{k:v for k,v in r.items() if k!='pred'} for r in rows]
            if not arrays:
                reference=meta
                check(meta,split,seen,images)
            else:
                assert meta==reference
            t,a=score(rows,net,config['baselines'],split)
            tables.extend(t)
            arrays.append(a)
            if split=='test':
                tests.extend(comparisons(a,net))
                strata.extend(factors(rows,net,config['baselines']))
        if split=='test':
            avg={k:np.mean([a[k] for a in arrays],axis=0) for k in arrays[-1]}
            tests.extend(comparisons(avg,'mean'))
    return tables,tests,strata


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
    p.add_argument('--images',type=Path)
    p.add_argument('--results',type=Path,default=ROOT/'results')
    p.add_argument('--write',action='store_true')
    args=p.parse_args()
    for name,rows in zip(('summary','paired','strata'),audit(args.results,args.images),strict=True):
        output(args.results/(name+'.csv'),rows,args.write)
