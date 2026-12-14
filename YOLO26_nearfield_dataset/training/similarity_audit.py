"""NumPy/SciPy replay for Dense-v8. No neural network or simulator is imported."""
import argparse
from collections import Counter, defaultdict
import csv
import io
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from fringe_audit import predict, sha, unpack
from joint_audit import matched

HERE = Path(__file__).resolve().parent
ROOT = HERE/'dense_v8/results'
LOW, HIGH = .017, .0265625
BUDGET = dict(joint=[.06,.10], notch=[.90,.10])


def verify(root):
    lock = json.loads((root/'lock.json').read_text())
    for name, expected in lock['code'].items():
        assert sha((HERE/name).read_bytes()) == expected, name
    base = json.loads((HERE/'dense_v7/results/lock.json').read_text())
    for name, expected in base['code'].items():
        assert sha((HERE/name).read_bytes()) == expected, name
    assert lock['costs']=={'joint':[.06,.10], 'notch':[.50,.005]}
    assert all(lock['costs'][m]==base['costs'][m] for m in BUDGET)
    return lock['costs']


def calibrate():
    dev = unpack(HERE/'dense_v7/results','dev')
    grid = [.01,.03,.06,.1,.15,.2,.3,.4,.5,.6,.7,.8,.9,1,1.25,1.5,2,3]
    assert len(dev)==104
    for m in BUDGET:
        choices = []
        for a,b in itertools.product(grid,(0,.005,.02,.05,.1)):
            hits = [0]*3
            over = 0
            for r in dev:
                n = len(r['xy'])
                p,_ = predict(r['e'],m,(a,b))
                hits[n] += matched(np.array(r['xy']).reshape(-1,2),p)[0]['exact1']
                over += int(n==1 and len(p)>1)
            if hits[0]==8 and over<=4:
                choices.append((hits[2],hits[1],-over,a,b))
        assert list(max(choices)[-2:])==BUDGET[m]


def decision(rows, costs, forced=False):
    scores = []
    for opt in rows:
        n = len(opt['xy'])
        assert n in (1,2) and opt['shape'] in ('circle','ellipse')
        assert np.isfinite(opt['gain']) and np.isfinite(opt['xy']).all()
        if not forced or n==2:
            scores.append((opt['gain']-n*(costs[0]+costs[1]*(opt['shape']=='ellipse')),opt['xy']))
    if not forced:
        scores.insert(0,(0.,[]))
    return max(scores,key=lambda pair:pair[0],default=(0.,[]))[1]


def strict(truth, pred, tol):
    if len(pred)!=len(truth):
        return 0
    if not pred:
        return 1
    d = np.linalg.norm(truth[:,None]-np.asarray(pred)[None],axis=2)
    i,j = linear_sum_assignment(d>tol)
    return int(np.all(d[i,j]<=tol))


def check_split(records, split):
    if split=='repeat':
        spec = [('none',0,'empty')]
        for area in ('interior','border'):
            spec += [(area,0,s) for s in ('C','W')]+[(area,d,'CW') for d in (6,8,10,12)]
        ids = range(881000,881024)
        labels = [(r['seed'],r['region'],r['gap'],r['state']) for r in records]
    else:
        spec = list(itertools.product([8,10],[LOW,HIGH],[.45,1.],[-60,0,60]))
        ids = range(882000,882016)
        labels = [(r['seed'],r['gap'],r['k'],r['ratio'],r['angle']) for r in records]
    assert labels==[(s,*case) for s in ids for case in spec]
    assert [r['file'] for r in records]==[f'{s}_{j:02d}.png' for s in ids for j in range(len(spec))]
    for r in records:
        xy = np.array(r['xy']).reshape(-1,2)
        assert np.isfinite(xy).all() and ((xy>=0)&(xy<256)).all()
        assert len(xy)==(2 if r['gap'] else int(r['state']!='empty'))
        if len(xy)==2:
            assert abs(np.linalg.norm(xy[0]-xy[1])-r['gap'])<1e-8
    return ids


def groups(r, split):
    if split=='repeat':
        n = len(r['xy'])
        if n<2:
            return [('empty','single')[n]]
        return ['pair','near' if r['gap']<=8 else 'far',r['region'],'d'+str(r['gap'])]
    d,k,a,p = (r[v] for v in ('gap','k','ratio','angle'))
    return ['pair',f'd{d}_k{k}',f'ratio{a}',f'angle{p}',f'ratio{a}_angle{p}',f'd{d}_k{k}_ratio{a}_angle{p}']


def score(root, images=None):
    costs = verify(root)
    calibrate()
    stats, errors, scores = defaultdict(Counter), defaultdict(list), defaultdict(list)
    all_sha, contrasts = set(), []
    for split in ('repeat','factor'):
        rows = unpack(root,split)
        seeds = check_split(rows,split)
        if images:
            from PIL import Image
            manifest = list(map(json.loads,(images/(split+'.jsonl')).read_text().splitlines()))
            assert manifest==[{k:v for k,v in r.items() if k!='e'} for r in rows]
        for row in rows:
            assert row['pixels'] not in all_sha
            all_sha.add(row['pixels'])
            if images:
                with Image.open(images/row['file']) as im:
                    assert sha(np.asarray(im).tobytes())==row['pixels']
            xy = np.array(row['xy']).reshape(-1,2)
            scenarios = ['frozen','budget','known2'] if split=='repeat' else ['frozen']
            for scenario,method in itertools.product(scenarios,costs):
                if scenario=='known2' and len(xy)!=2:
                    continue
                pred = decision(row['e'][method],(BUDGET if scenario=='budget' else costs)[method],
                                forced=scenario=='known2')
                c,_,dist = matched(xy,pred)
                c['count_ok'] = int(len(pred)==len(xy))
                c['scaled'] = strict(xy,pred,np.sqrt(LOW/row.get('k',LOW)))
                for group in groups(row,split):
                    key = split,scenario,method,group
                    stats[key].update(c)
                    errors[key].extend(dist)
                    for metric in ('exact1','scaled'):
                        scores[key+(metric,row['seed'])].append(c[metric])
        def vec(method,group,scenario='frozen',metric='exact1'):
            lists = [scores[split,scenario,method,group,metric,s] for s in seeds]
            assert min(map(len,lists))>0 and len(set(map(len,lists)))==1
            return np.mean(lists,axis=1)
        def add(name,values):
            boot = np.random.default_rng(881).choice(values,(10000,len(values))).mean(1)
            lo,hi = np.percentile(boot*100,[2.5,97.5])
            contrasts.append(dict(split=split,contrast=name,seeds=len(values),
                                  diff_pp=round(values.mean()*100,4),low=round(lo,4),high=round(hi,4)))
        if split=='repeat':
            for case in ('frozen','budget','known2'):
                near,far = [vec('joint',g,case)-vec('notch',g,case) for g in ('near','far')]
                add(case+'_near',near)
                add(case+'_far',far)
                add(case+'_interaction',near-far)
                for m in costs:
                    for g in ('near','far'):
                        if case=='known2':
                            add(m+'_known2_minus_frozen_'+g,vec(m,g,case)-vec(m,g))
        else:
            for m in costs:
                for metric in ('exact1','scaled'):
                    add(m+'_similarity_'+metric,vec(m,f'd8_k{HIGH}',metric=metric)
                        -vec(m,f'd10_k{LOW}',metric=metric))
                add(m+'_equal_minus_weak',vec(m,'ratio1.0')-vec(m,'ratio0.45'))
                for p in (-60,60):
                    add(m+f'_phase{p}_minus_zero',vec(m,'angle'+str(p))-vec(m,'angle0'))
    assert len(all_sha)==696
    table = []
    for (split,case,m,g), counts in sorted(stats.items()):
        dist = errors[split,case,m,g]
        mid,p95 = np.round(np.percentile(dist,[50,95]),6) if dist else ('','')
        table.append(dict(split=split,scenario=case,method=m,group=g,**counts,median3=mid,p95_3=p95))
    return table,contrasts


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--results',type=Path,default=ROOT)
    p.add_argument('--images',type=Path)
    p.add_argument('--write',action='store_true')
    args = p.parse_args()
    for name,data in zip(('summary','contrasts'),score(args.results,args.images),strict=True):
        buf = io.StringIO()
        w = csv.DictWriter(buf,fieldnames=list(data[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(data)
        path = args.results/(name+'.csv')
        if args.write:
            with path.open('x',newline='') as f:
                f.write(buf.getvalue())
        else:
            assert path.read_text()==buf.getvalue()
        print(name,len(data),'rows verified')
