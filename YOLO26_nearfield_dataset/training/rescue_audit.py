"""Separate audit of the new 40-geometry follow-up and calibration influence."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
import json
import numpy as np

from joint_audit import matched
from refine_audit import check, groups, output
from refine_rule import NETS, ROOT, eligible, decision
from refine_rescue import FRESH, METHODS, rescue, freeze, rejected
from tangent_rule import records


def paired(net,obs):
    draws=np.random.default_rng(923).integers(0,len(FRESH),(10000,len(FRESH)))
    for other in METHODS:
        if other=='joint':
            continue
        for (name,g),a in obs.items():
            if name!='joint':
                continue
            d=a-obs[other,g]
            means=d.mean(1)
            lo,hi=np.percentile(100*means[draws].mean(1),[2.5,97.5])
            yield dict(net=net,contrast='joint-'+other,group=g,
                       metric='over' if g.startswith('single') or g=='empty' else 'exact1',
                       frames=d.size,up=int((d>0).sum()),down=int((d<0).sum()),
                       delta_pp=round(100*means.mean(),4),low=round(lo,4),high=round(hi,4))


def summarize(rows,cuts,net):
    stats=defaultdict(Counter)
    errors=defaultdict(list)
    obs=defaultdict(list)
    for r in rows:
        p=r['pred']
        xy=np.asarray(r['xy']).reshape(-1,2)
        n=len(xy)
        old=rescue(p,'v10',cuts)
        oldcap=int(n==2 and p['double'] is not None and matched(xy,p['constant'])[0]['exact1'])
        for method in METHODS:
            pred=rescue(p,method,cuts)
            if pred!=old:
                assert rejected(p) and len(old)==1 and len(pred)==2
                q=np.array(pred)
                assert q.shape==(2,2) and (q>=0).all() and (q<256).all()
                assert np.linalg.norm(q[0]-q[1])>=4
            c,_,e=matched(xy,pred)
            blocked=oldcap and len(old)<2
            c.update(added=int(pred!=old),under=int(n>len(pred)),
                     coord_fail=int(len(pred)==n and not c['exact1']),
                     v10_rejected=int(blocked),rescued=int(blocked and c['exact1']))
            for g in groups(r):
                stats[method,g].update(c)
                errors[method,g].extend(e)
                obs[method,g].append(c['over' if n<2 else 'exact1'])
    table=[]
    for (method,g),c in stats.items():
        assert c['exact1']+c['over']+c['under']+c['coord_fail']==c['frames']
        med,p95=np.percentile(errors[method,g],[50,95]).round(5) if errors[method,g] else ('','')
        table.append(dict(net=net,method=method,group=g,**c,median3=med,p95_3=p95))
    return table,{k:np.array(v).reshape(len(FRESH),-1) for k,v in obs.items()}


def influence(folder):
    # Each calibration scene contributes correlated single-ring variants.
    out=[]
    for net in NETS:
        cal=records(folder/'cal'/f'{net}.jsonl.gz')
        test=records(folder/'test'/f'{net}.jsonl.gz')
        for key in ['early','late']:
            valid=[r for r in cal if len(r['xy'])==1 and eligible(r['pred'])]
            for drop in [None]+sorted(set(r['seed'] for r in cal)):
                cut=sorted(r['pred'][key] for r in valid if r['seed']!=drop)[-2]
                exact,over=0,0
                for r in test:
                    n=len(r['xy'])
                    pred=decision(r['pred'],key,{key:cut})
                    if n==1:
                        over+=int(len(pred)>1)
                    if n==2 and len(pred)==2:
                        exact+=matched(np.asarray(r['xy']),pred)[0]['exact1']
                out.append(dict(net=net,method=key,removed=drop or 'none',threshold=round(cut,7),
                                pair_exact1=exact,single_over=over))
    return out


def audit(folder,data=None):
    config=json.loads((folder/'followup.json').read_text())
    assert config==freeze(folder)
    seen={r['pixels'] for s in ['test','cal','transfer']
          for r in records(folder/s/f'{NETS[0]}.jsonl.gz')}
    arrays,table,tests=[],[],[]
    for net in NETS:
        rows=records(folder/'validation'/f'{net}.jsonl.gz')
        meta=[{k:v for k,v in r.items() if k!='pred'} for r in rows]
        if not arrays:
            check('validation',meta,seen,data/'validation' if data else None,seeds=FRESH)
            ref=meta
        else:
            assert ref==meta
        t,a=summarize(rows,config['cuts'],net)
        arrays.append(a)
        table.extend(t)
        tests.extend(paired(net,a))
    tests.extend(paired('mean',{k:np.mean([a[k] for a in arrays],axis=0) for k in arrays[0]}))
    return table,tests,influence(folder)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path)
    p.add_argument('--results',type=Path,default=ROOT/'results')
    p.add_argument('--write',action='store_true')
    args=p.parse_args()
    for name,rows in zip(('validation','comparisons','influence'),audit(args.results,args.data),strict=True):
        output(args.results/(name+'.csv'),rows,args.write)
