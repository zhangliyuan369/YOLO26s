"""Resample geometry groups. Do not fit thresholds on C."""
from report import ROOT,read,stats
import numpy as np
import csv
METHODS=['gain','bic','raw','restored','projected']
def scores(row):
    p=row['pred']
    a,b=p['single'],p['double']
    assert not b or a
    if not a or not b or (a[0]<=.06 and b[0]<=.12):
        return [-np.inf]*len(METHODS)
    return [b[0]-a[0]]+[p[k] for k in METHODS[1:]]
def summary():
    ctrl=sorted(read(ROOT.parent/'results/controls.jsonl.gz'),key=lambda r:r['seed'])
    test=sorted(read(ROOT.parent/'results/confirm.jsonl.gz'),key=lambda r:r['seed'])
    assert not {r['pixels'] for r in ctrl}&{r['pixels'] for r in test}
    assert all(len(r['xy'])==1 for r in ctrl)
    ref=np.array(list(map(scores,ctrl)))
    assert len(ref)==576
    a=np.array(list(map(scores,test)))
    n=np.array([len(r['xy']) for r in test])
    ok=np.array([stats(r)[0] for r in test],bool)
    assert ok.sum()==936 and (n==2).sum()==1152
    assert ((n==1).sum(),(n==0).sum())==(576,288)
    assert np.array_equal(np.unique([r['seed'] for r in test if len(r['xy'])==2],return_counts=True)[1],np.full(72,16))
    draws=np.random.default_rng(932).integers(0,72,(10000,72))
    for budget in [0,1,6,12]:
        cut=np.sort(ref,axis=0)[-budget-1]
        assert ((ref>cut).sum(axis=0)==budget).all()
        keep=a>cut
        assert not keep[n==0].any()
        valid=keep&ok[:,None]
        for j,m in enumerate(METHODS):
            v=valid[:,j]
            diff=(valid[:,-1].astype(float)-v)[n==2].reshape(72,16).mean(1)*100
            lo,hi=np.percentile(diff[draws].mean(axis=1),[2.5,97.5])
            yield [budget,m,cut[j],keep[n==1,j].sum(),keep[n==2,j].sum(),v.sum(),round(diff.mean(),4),round(lo,4),round(hi,4)]
if __name__=='__main__':
    with open(ROOT/'methods.csv','w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['allowed','method','threshold','split','two','both_within_1','delta_pp','lo','hi'])
        w.writerows(summary())
