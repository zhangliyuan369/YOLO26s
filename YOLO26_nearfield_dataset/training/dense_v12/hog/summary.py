"""Reproduce post-hoc phase controls without regenerating images."""
import csv,gzip
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent/'results'
def read(name):
    with gzip.open(ROOT/name,'rt') as f:return list(csv.DictReader(f))
def matrix(rr):
    return np.array([[float(r[k] or '-inf') for k in ['gain','projection']] for r in rr])
def key(r):
    return (int(r['seed']),r['state'],r['background'],r['window'],r.get('gap',0))
def choose(rows,s,states):
    return sorted([r for r in rows if r['split']==s and r['state'] in states],key=key)
def run():
    a,b=read('scores.csv.gz'),read('phase_check.csv.gz')
    old={r['pixels'] for r in a}
    assert len(b)==len(set(r['pixels'] for r in b))==1152
    assert all((r['pixels'] in old)==(r['split']=='P') for r in b)
    ca=choose(a,'cal',['C','W'])
    cp=choose(b,'Pcal',['C','W'])
    assert len(ca)==len(cp)==576 and len(set(r['seed'] for r in cp))==72
    assert all(945000<=int(r['seed'])<945072 for r in cp)
    fixed=np.sort(matrix(ca),axis=0)[-7]
    reestimated=np.sort(matrix(cp),axis=0)[-7]
    assert np.all((matrix(cp)>reestimated).sum(0)==6)
    A=choose(b,'A',['C'])
    P=choose(b,'P',['C'])
    assert len(P)==len(A)==288
    assert list(map(key,A))==list(map(key,P))
    draws=np.random.default_rng(1217).integers(0,72,(10000,72))
    def ci(d):
        s=d.astype(float).reshape(72,-1).mean(1)*100
        return [round(v,4) for v in (s.mean(),*np.percentile(s[draws].mean(1),[2.5,97.5]))]
    with (ROOT/'phase_summary.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['calibration','test','outcome','n','gain_cut','proj_cut','gain_n','proj_n','only_gain','only_proj','delta_proj_minus_gain_pp','lo95','hi95'])
        for name,cuts in [('B',fixed),('Pcal',reestimated)]:
            for tag in ['C','P']:
                if name=='Pcal' and tag=='C':continue
                for states,event in [(['C','W'],'split'),(['C'],'strong_split'),(['W'],'weak_split'),(['CW'],'both1'),(['CW'],'over1')]:
                    r=choose(a,tag,states)
                    assert np.all(np.unique([x['seed'] for x in r],return_counts=True)[1]==len(r)//72)
                    t=matrix(r)>cuts
                    if states==['CW']:
                        q=np.array([x['within1']=='1' for x in r])
                        t&=(q if event=='both1' else ~q)[:,None]
                    g,p=t.T
                    w.writerow([name,tag,event,len(r),*cuts,g.sum(),p.sum(),(g&~p).sum(),(p&~g).sum(),*ci(p.astype(int)-g)])
    with (ROOT/'matched.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['method','pairs','amplitude_split','phase_split','only_amp','only_phase','delta_phase_minus_amp_pp','lo95','hi95'])
        for method,x,y in zip(['gain','projection'],(matrix(A)>fixed).T,(matrix(P)>fixed).T):
            w.writerow([method,len(x),x.sum(),y.sum(),(x&~y).sum(),(y&~x).sum(),*ci(y.astype(int)-x)])
if __name__=='__main__':run()
