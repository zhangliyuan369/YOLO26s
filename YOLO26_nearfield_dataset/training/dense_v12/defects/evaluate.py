"""Per-defect matching within 1 px and strict paired success from archived candidates."""
from pathlib import Path
from itertools import permutations
from math import dist
import numpy as np
import gzip, json, csv, sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parents[1]))
from tangent_rule import choose,score
def rows(path):
    with gzip.open(path,'rt') as f:return list(map(json.loads,f))
def save(file,header,rr):
    with (ROOT/file).open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(header.split(','))
        w.writerows(rr)
names=['gain','bic','raw','restored','projected']
def thresholds():
    rr=rows(ROOT.parent/'results'/'controls.jsonl.gz')
    assert len(rr)==576 and all(len(r['xy'])==1 for r in rr)
    ps=[r['pred'] for r in rr if r['pred']['single'] and r['pred']['double'] and
            (r['pred']['single'][0]>.06 or r['pred']['double'][0]>.12)]
    cuts={m:sorted(score(p,m) for p in ps)[-7] for m in names}
    assert all(sum(len(choose(r['pred'],m,cuts))==2 for r in rr)==6 for m in names)
    return cuts
def match(xy,pred,radius=1.):
    # Maximum cardinality one-to-one assignment, including the cases of 0 and 1 prediction.
    a,b=sorted([xy,pred],key=len)
    return max(sum(dist(x,y)<=radius for x,y in zip(a,z)) for z in permutations(b,len(a)))
def full(r,m,cuts):
    pr=choose(r['pred'],m,cuts)
    return len(pr)==len(r['truth'])==match(r['truth'],pr)
def point_counts(groups,cuts):
    out=[]
    for name,rr in groups.items():
        assert len(rr)==2016
        for sub in ['all','empty','C','W','CW','smooth','texture','inside','edge']:
            subset=[r for r in rr if sub in ('all',r['state'],r['field'],r['window'])]
            true=sum(len(r['xy']) for r in subset)
            for m in names:
                pp=[choose(r['pred'],m,cuts) for r in subset]
                n=sum(map(len,pp))
                h=[match(r['xy'],p) for r,p in zip(subset,pp)]
                tp=sum(h)
                correct=sum(t==len(r['xy'])==len(p) for t,r,p in zip(h,subset,pp))
                out.append([name,sub,m,cuts[m],len(subset),true,n,tp,n-tp,true-tp,round(100*tp/n,3) if n else '',round(100*tp/true,3) if true else '',correct])
    save('points.csv','group,subset,method,threshold,windows,truth,predicted,TP,FP,FN,precision_pct,recall_pct,all_correct',out)
def paired(rr,cuts):
    assert len(rr)==1152 and {r['seed'] for r in rr}==set(range(946000,946072))
    pp=list(zip(rr[::2],rr[1::2]))
    for a,b in pp:
        assert a['n']==1 and b['n']==2 and a['truth']==b['truth'][:1]
        assert all(a[k]==b[k] for k in ['seed','group','window','bg'])
        assert abs(dist(*b['truth'])-6)<1e-10
    assert len({(a['seed'],a['group'],a['window'],a['bg']) for a,b in pp})==576
    draws=np.random.default_rng(946).integers(0,72,(10000,72))
    out=[]
    for sub in ['all','C','P','smooth','texture','edge','inside']:
        ss=[(a,b) for a,b in pp if sub in ['all',a['group'],a['bg'],a['window']]]
        assert np.array_equal(np.array([a['seed'] for a,b in ss]),np.repeat(np.arange(946000,946072),len(ss)//72))
        both=lambda m:np.array([[full(a,m,cuts),full(b,m,cuts)] for a,b in ss])
        p=both('projected').all(1)
        for m in names:
            z=both(m)
            v=z.all(1)
            diff=(p.astype(float)-v).reshape(72,-1).mean(1)*100
            lo,hi=np.percentile(diff[draws].mean(1),[2.5,97.5])
            out.append([sub,m,len(ss),*z.sum(0),v.sum(),(v&~p).sum(),(p&~v).sum(),round(diff.mean(),3),round(lo,3),round(hi,3)])
    save('success.csv','subset,method,pairs,one_correct,two_correct,both_correct,only_this,only_projection,diff_pp,lo,hi',out)
if __name__=='__main__':
    cfg=thresholds()
    group={'C':rows(ROOT.parent/'results'/'confirm.jsonl.gz'),'P':rows(ROOT/'P.jsonl.gz')}
    point_counts(group,cfg)
    pairs=rows(ROOT/'pairs.jsonl.gz')
    z=[r['pixels'] for rs in [*group.values(),pairs,rows(ROOT.parent/'results'/'controls.jsonl.gz')] for r in rs]
    assert len(set(z))==len(z)
    paired(pairs,cfg)
