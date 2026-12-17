"""Train local HOG controls, calibrate on B, evaluate existing C and fresh P."""
import csv, gzip, json, sys
from pathlib import Path
import numpy as np
from sklearn.svm import SVC
from simulate import SETS,admitted
from math import dist
NAMES=['gain','bic','projection','lin4','rbf4','lin8','rbf8']
def read(root,name):
    with gzip.open(root/(name+'.jsonl.gz'),'rt') as f:
        return list(map(json.loads,f))
def xyok(r):
    pred=r['pred']['double']
    return len(r['xy'])==2 and bool(pred) and min(max(dist(a,b) for a,b in zip(r['xy'],p)) for p in (pred[1],pred[1][::-1]))<=1
def main(work,out):
    out.mkdir(exist_ok=False,parents=True)
    rec={name:read(work,name) for name in SETS}
    seen=set()
    for name,rr in rec.items():
        ids={r['seed'] for r in rr}
        assert ids==set(range(SETS[name],SETS[name]+72))
        assert not any(r['pixels'] in seen for r in rr)
        seen.update(r['pixels'] for r in rr)
        for s in ids:
            assert sum(r['seed']==s for r in rr)==dict(fit=24,cal=8,C=28,P=28)[name]
    idx={name:[i for i,r in enumerate(rr) if admitted(r['pred'])] for name,rr in rec.items()}
    y=np.array([len(rec['fit'][i]['xy'])==2 for i in idx['fit']]).astype(int)
    print('train single/double',np.bincount(y))
    def data(name,sl):
        xs=[np.load(work/(str(i)+'.npy'),mmap_mode='r')[:,sl] for i in range(SETS[name],SETS[name]+72)]
        assert len(idx[name])==sum(map(len,xs))
        return np.concatenate(xs).astype(np.float64)
    all_scores={n:np.full((len(rr),len(NAMES)),-np.inf) for n,rr in rec.items() if n!='fit'}
    for name,scores in all_scores.items():
        for i in idx[name]:
            p=rec[name][i]['pred']
            scores[i,:3]=p['double'][0]-p['single'][0],p['bic'],p['projected']
    for j,sl in enumerate((slice(0,30276),slice(30276,None))):
        x=data('fit',sl)
        gamma=1/(x.shape[1]*x.var())
        dots=x@x.T
        q=np.diag(dots)
        def kernels(a,b):
            yield a
            yield np.exp(-gamma*np.maximum(0,b[:,None]+q[None,:]-2*a))
        models=[SVC(C=.8,kernel='precomputed',class_weight='balanced',tol=.001).fit(k,y) for k in kernels(dots,q)]
        for name,scores in all_scores.items():
            z=data(name,sl)
            for offset,(m,k) in enumerate(zip(models,kernels(z@x.T,np.einsum('ij,ij->i',z,z)))):
                scores[idx[name],3+2*j+offset]=m.decision_function(k)
            del z
        del x
    cuts=np.sort(all_scores['cal'],axis=0)[-7]
    assert np.all((all_scores['cal']>cuts).sum(axis=0)==6)
    assert np.allclose(cuts[[0,2]],[.12397426339935924,.25730628438065617],rtol=0,atol=1e-12)
    print('cuts',cuts,flush=True)
    with gzip.open(out/'scores.csv.gz','xt') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['split','seed','state','gap','background','window','pixels','within1','eligible']+NAMES)
        for name,aa in all_scores.items():
            for r,a in zip(rec[name],aa):
                w.writerow([name,r['seed'],r['state'],r['gap'],r['field'],r['window'],r['pixels'],int(xyok(r)),int(np.isfinite(a[0]))]+
                           [str(float(v)) if np.isfinite(v) else '' for v in a])
    summarize(out)
def summarize(out):
    with gzip.open(out/'scores.csv.gz','rt') as f:
        rr=list(csv.DictReader(f))
    def scores(obs):
        return np.array([[float(r[n] or '-inf') for n in NAMES] for r in obs])
    b=scores([r for r in rr if r['split']=='cal'])
    assert len(b)==576
    draws=np.random.default_rng(1217).integers(0,72,(10000,72))
    with (out/'results.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['split','allowed','method','threshold','two_of_1152','both1','over1','split_of_576','two_on_empty_288','projection_minus_method_pp','lo95','hi95'])
        with (out/'subgroups.csv').open('w') as ff:
            u=csv.writer(ff,lineterminator='\n')
            u.writerow(['split','stratum','n','qualified','eligible_qualified']+NAMES)
            for name in ['C','P']:
                rows=[r for r in rr if r['split']==name]
                aa=scores(rows)
                n=np.array([0 if r['state']=='empty' else len(r['state']) for r in rows])
                ids=np.array([int(r['seed']) for r in rows])
                qual=np.array([bool(int(r['within1'])) for r in rows])
                assert list(np.bincount(n))==[288,576,1152]
                assert np.array_equal(ids, np.repeat(sorted(set(ids)),28)) and len(set(ids))==72
                for budget in [1,6,12]:
                    cut=np.sort(b,axis=0)[-budget-1]
                    assert np.all((b>cut).sum(axis=0)==budget)
                    keep=aa>cut
                    hit=keep&qual[:,None]
                    for j,method in enumerate(NAMES):
                        diff=((hit[:,2]*1.-hit[:,j])[n==2]).reshape(72,16).mean(1)*100
                        lo,hi=np.percentile(diff[draws].mean(1),[2.5,97.5])
                        v=keep[n==2,j].sum()
                        w.writerow([name,budget,method,cut[j],v,hit[:,j].sum(),v-hit[:,j].sum(),keep[n==1,j].sum(),keep[n==0,j].sum(),round(diff.mean(),4),round(lo,4),round(hi,4)])
                    if budget==6:
                        if name=='C':
                            assert list(hit.sum(0)[:3])==[722,817,924]
                        group={'all':n==2}
                        for key in ['gap','background','window']:
                            for val in sorted(set(r[key] for r in rows if r['state']=='CW')):
                                group[val]=(n==2)&np.array([r[key]==val for r in rows])
                        for key,ix in group.items():
                            u.writerow([name,key,ix.sum(),qual[ix].sum(),(qual[ix]&np.isfinite(aa[ix,0])).sum(),*hit[ix].sum(0)])
if __name__=='__main__':
    if len(sys.argv)==2:summarize(Path(sys.argv[1]))
    else:main(Path(sys.argv[1]),Path(sys.argv[2]))
