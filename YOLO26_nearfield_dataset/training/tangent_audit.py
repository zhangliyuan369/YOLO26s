"""Independent re-scoring of fixed hypotheses, split errors, paired inference and fronts."""
import argparse
from collections import Counter,defaultdict
import csv
import io
import itertools
import json
from pathlib import Path

import numpy as np

from joint_audit import matched
from tangent_rule import HERE, ROOT, METRICS, sha, records, score, calibrate, choose

SPLITS = {'standard':range(891000,891064),'stress':range(892000,892048),'direct':range(893000,893048)}
METHODS = ('frozen','bic0',*METRICS)


def lock_check(folder):
    lock = json.loads((folder/'lock.json').read_text())
    assert all(sha(HERE/name)==digest for name,digest in lock['code'].items())
    dev = folder/'development.jsonl.gz'
    assert sha(dev)==lock['development']
    rows = records(dev)
    assert calibrate(rows)==lock['thresholds']
    old = records(HERE/'dense_v8/results/repeat.jsonl.gz')
    for r,ref in zip(rows,old,strict=True):
        assert r['pixels']==ref['pixels']
        opt = [(0.,[])]
        for item in ref['e']['joint']:
            x = item['xy']
            opt.append((item['gain']-len(x)*(.06+.1*(item['shape']=='ellipse')),x))
        np.testing.assert_allclose(max(opt,key=lambda z:z[0])[1],choose(r['pred'],'frozen',{}),atol=1e-7)
    return lock['thresholds'],{r['pixels'] for r in rows}


def check(rows,split,seen,images):
    spec = [('empty',0,'none')]
    for area in (['interior'] if split=='direct' else ['interior','border']):
        spec += [('C',0,area),('W',0,area)]+[('CW',d,area) for d in (6,8,10,12)]
    assert [(r['seed'],r['state'],r['gap'],r['region']) for r in rows]==[
        (s,*key) for s in SPLITS[split] for key in spec]
    if images:
        from PIL import Image
        import hashlib
        meta = list(map(json.loads,(images/(split+'.jsonl')).read_text().splitlines()))
        assert meta==[{k:v for k,v in r.items() if k!='pred'} for r in rows]
    for r in rows:
        assert r['pixels'] not in seen
        seen.add(r['pixels'])
        if images:
            with Image.open(images/r['file']) as im:
                assert hashlib.sha256(np.asarray(im).tobytes()).hexdigest()==r['pixels']
        if split=='direct':
            assert r['angle']==(-60,0,60)[(r['seed']//3)%3] and r['ratio']==(.30,.45,.65)[r['seed']%3]
        assert len(r['xy'])=={'empty':0,'C':1,'W':1,'CW':2}[r['state']]
        if r['gap']:
            assert abs(np.linalg.norm(np.subtract(*r['xy']))-r['gap'])<1e-7
        p = r['pred']
        for n,item in enumerate((p['single'],p['double']),1):
            if item:
                assert len(item[1])==n and np.isfinite(item[0]) and np.isfinite(item[1]).all()
        if p['single'] and p['double']:
            assert all(np.isfinite(score(p,m)) for m in METRICS)


def front(rows,split,method):
    # Rank only cases that allow switching. Other cases stay at their frozen decision.
    events = []
    base = np.zeros(2,dtype=int)
    n = Counter()
    for r in rows:
        if not r['xy']:
            continue
        p = r['pred']
        pred = choose(p,'frozen',{})
        category = len(r['xy'])-1
        n[category]+=1
        if p['single'] and p['double'] and pred:
            weight = 1 if not category else matched(np.array(r['xy']),p['double'][1])[0]['exact1']
            events.append((score(p,method),category,weight))
        elif len(pred)==2:
            base[category]+=1 if not category else matched(np.array(r['xy']),pred)[0]['exact1']
    values = [base.copy()]
    for _,group in itertools.groupby(sorted(events,reverse=True),key=lambda z:z[0]):
        for _,i,w in group:
            base[i]+=w
        values.append(base.copy())
    for limit in [0,1,2,5,10,15,20]:
        valid = [v[1] for v in values if 100*v[0]<=limit*n[0]]
        yield dict(split=split,method=method,max_split_percent=limit,pairs=n[1],
                   exact1=max(valid) if valid else '')


def audit(folder,images=None):
    cuts,seen = lock_check(folder)
    counts,errs = defaultdict(Counter),defaultdict(list)
    tests,fronts = [],[]
    for split,seeds in SPLITS.items():
        rows = records(folder/(split+'.jsonl.gz'))
        check(rows,split,seen,images)
        seed_scores = defaultdict(list)
        for m in METRICS:
            fronts.extend(front(rows,split,m))
        for r in rows:
            xy = np.asarray(r['xy']).reshape(-1,2)
            n = len(xy)
            p = r['pred']
            main = ('empty','single','pair')[n]
            groups = [main]
            if n:
                groups.append(main+'_'+r['region'])
            if n==1:
                groups.append('single_'+r['state'])
            if n==2:
                groups.append('gap'+str(r['gap']))
                if split=='direct':
                    groups.extend(['ratio'+str(r['ratio']),'phase'+str(r['angle'])])
            opt = p['double' if n==2 else 'single']
            cap = int(n>0 and opt is not None and matched(xy,opt[1])[0]['exact1']==1)
            for m in METHODS:
                pred = choose(p,m,cuts)
                c,ids,e = matched(xy,pred)
                c.update(missing=int(len(pred)<n),cap=cap,rejected=int(cap and len(pred)!=n),
                         weak1=int(n==2 and 1 in ids))
                for g in groups:
                    counts[split,m,g].update(c)
                    errs[split,m,g].extend(e)
                seed_scores[m,main,r['seed']].append(c['over' if n==1 else 'exact1'])
        for baseline in METHODS:
            if baseline=='projected':
                continue
            for group in ('pair','single'):
                diff = np.array([np.mean(seed_scores['projected',group,s])-np.mean(seed_scores[baseline,group,s]) for s in seeds])
                boots = np.random.default_rng(891).choice(diff,(10000,len(diff))).mean(1)
                lo,hi = np.percentile(100*boots,[2.5,97.5])
                tests.append(dict(split=split,baseline=baseline,metric='pair_exact1' if group=='pair' else 'single_over',
                                  seeds=len(seeds),delta_pp=round(diff.mean()*100,4),low=round(lo,4),high=round(hi,4)))
    table = []
    for (split,m,g),c in sorted(counts.items()):
        dist = errs[split,m,g]
        median,p95 = np.percentile(dist,[50,95]).round(5) if dist else ('','')
        assert g=='empty' or c['exact1']+c['rejected']==c['cap']
        table.append(dict(split=split,method=m,group=g,**c,median3=median,p95_3=p95))
    return table,tests,fronts


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--results',type=Path,default=ROOT/'results')
    p.add_argument('--images',type=Path)
    p.add_argument('--write',action='store_true')
    args = p.parse_args()
    for name,rows in zip(('summary','paired','fronts'),audit(args.results,args.images),strict=True):
        buf = io.StringIO()
        w = csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
        path = args.results/(name+'.csv')
        if args.write:
            with path.open('x',newline='') as f:
                f.write(buf.getvalue())
        else:
            assert path.read_text()==buf.getvalue()
        print(name,len(rows))
