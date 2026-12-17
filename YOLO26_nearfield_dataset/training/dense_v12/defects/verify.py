"""Check point matching with an independent assignment solver and bootstrap by geometry."""
from evaluate import ROOT,rows,save,match,choose,thresholds
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from collections import defaultdict
import csv,numpy as np
def read(name):
    with (ROOT/name).open() as f:return list(csv.DictReader(f))
def solve(r,m):
    truth=np.array(r.get('truth',r.get('xy'))).reshape(-1,2)
    pred=np.array(choose(r['pred'],m,cuts)).reshape(-1,2)
    d=cdist(truth,pred)
    a,b=linear_sum_assignment((d>1).astype(int))
    tp=int((d[a,b]<=1).sum())
    assert tp==match(truth,pred)
    return np.array([tp,len(pred),len(truth)])
cuts=thresholds()
draws=np.random.default_rng(946).integers(0,72,(10000,72))
out=[]
for g,raw in [('C',rows(ROOT.parent/'results'/'confirm.jsonl.gz')),('P',rows(ROOT/'P.jsonl.gz'))]:
    vals=[]
    for m in ['gain','projected']:
        blocks=defaultdict(list)
        for r in raw:blocks[r['seed']].append(solve(r,m))
        group=np.array([np.sum(blocks[s],axis=0) for s in sorted(blocks)])
        assert group.shape==(72,3) and np.all(group[:,2]==40)
        check,=[r for r in read('points.csv') if r['group']==g and r['subset']=='all' and r['method']==m]
        assert list(group.sum(0))==[int(check[k]) for k in ['TP','predicted','truth']]
        def metrics(arr):
            return 100*arr[...,0:1]/arr[...,1:]
        vals.append(np.vstack([metrics(group.sum(0)),metrics(group[draws].sum(1))]))
    delta=vals[1]-vals[0]
    for j,score in enumerate(['precision','recall']):
        ci=np.percentile(delta[1:,j],[2.5,97.5])
        out.append([g,score,*np.round([vals[0][0,j],vals[1][0,j],delta[0,j],*ci],4)])
save('intervals.csv','group,metric,gain,projected,difference_pp,lower95,upper95',out)
for m in cuts:
    grouped=defaultdict(dict)
    for r in rows(ROOT/'pairs.jsonl.gz'):
        tp,n,t=solve(r,m)
        grouped[tuple(r[k] for k in ('seed','group','bg','window'))][r['n']]=tp==n==t
    check,=[r for r in read('success.csv') if r['method']==m and r['subset']=='all']
    assert len(grouped)==576 and sum(v[1] and v[2] for v in grouped.values())==int(check['both_correct'])
print('Independent assignment counts agree for main and paired tests.')
