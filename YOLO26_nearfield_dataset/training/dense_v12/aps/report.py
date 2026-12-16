"""Paired, geometry-level summaries of the exploratory equal-radius phase test."""
from pathlib import Path
from math import dist
import gzip,json
import numpy as np
import csv
ROOT=Path(__file__).resolve().parent
def read(path):
    with gzip.open(path,'rt') as f:return list(map(json.loads,f))
def stats(r):
    p=r['pred']
    a,b=p['single'],p['double']
    if not b or not a or (a[0]<=.06 and b[0]<=.12):return 0,0,0,None,None,None
    g=b[0]-a[0]
    s=p['projected']
    err=min(max(dist(x,y) for x,y in zip(r['xy'],z)) for z in [b[1],b[1][::-1]]) if len(r['xy'])==2 else np.inf
    ok=int(err<=1)
    return ok,int(ok and g>.12397426339935924),int(ok and s>.25730628438065617),g,s,err
def phase():
    data=read(ROOT/'phase.jsonl.gz')
    assert len(set((r['seed'],r['gap'],r['field'],r['window'],r['phase']) for r in data))==len(data)==576
    out=[]
    for gap in [6,12]:
        for field in ['all','smooth','texture']:
            for phi in [-45,0,45]:
                rr=[r for r in data if r['gap']==gap and (field=='all' or r['field']==field) and r['phase']==phi]
                vals=np.array([stats(r)[:3] for r in rr])
                assert len(rr)==(96 if field=='all' else 48)
                a,b,c=vals.sum(axis=0)
                out.append([gap,field,phi,len(rr),a,b,c])
    return out
def examples():
    rows=read(ROOT.parent/'results/confirm.jsonl.gz')
    for r in rows:
        ok,g,s,v,w,d=stats(r)
        if v is None: continue
        if (len(r['xy'])==1 and v>.12397426339935924) or (ok and not g and s and r['gap']==6 and r['window']=='inside' and r['ratio']==.30 and r['field']=='smooth'):
            print(r['file'],round(v,4),round(w,4),round(d,3),r['ratio'],r['phase'])
if __name__=='__main__':
    with open(ROOT/'phase.csv','w') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(['gap','background','phase','N','available','gain','projection'])
        writer.writerows(phase())
    examples()

def shared(gap):
    rows=read(ROOT/'phase.jsonl.gz')
    meta={}; triples={}
    for r in rows:
        if r['gap']!=gap: continue
        tag=r['seed'],r['field'],r['window']
        params=(r['k'],r['radius'],r['xy'])
        assert params==meta.setdefault(tag,params)
        triples.setdefault(tag,{})[r['phase']]=stats(r)
    assert len(triples)==96 and all(len(v)==3 for v in triples.values())
    good=[v for v in triples.values() if all(s[0] for s in v.values())]
    for phi in (-45,0,45):
        z=np.array([v[phi] for v in good])
        yield gap,phi,len(good),int(z[:,1].sum()),int(z[:,2].sum()),*np.median(z[:,3:6],axis=0)
if __name__=='__main__':
    with open(ROOT/'shared.csv','w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['gap','phase','all_three_valid','gain','projected','median_G','median_S','median_max_error'])
        for gap in [6,12]:
            w.writerows(shared(gap))
