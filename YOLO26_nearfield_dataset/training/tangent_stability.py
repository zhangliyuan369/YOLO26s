"""Post hoc sensitivity to removal of half the calibration geometries. No refitting."""
import argparse
import csv
import io
import numpy as np
from tangent_rule import ROOT,records,score
from joint_audit import matched


def eligible(p):
    return bool(p['single'] and p['double'] and
                (p['single'][0]>.06 or p['double'][0]>.12))


def simulate():
    dev = records(ROOT/'results/development.jsonl.gz')
    draws = np.array([np.random.default_rng(91000+i).choice(24,12,replace=False) for i in range(1000)])
    for split in ['standard','stress','direct']:
        rows = records(ROOT/f'results/{split}.jsonl.gz')
        for method in ['gain','projected']:
            maxes = np.array([max([score(r['pred'],method) for r in dev
                                  if r['seed']==s and len(r['xy'])==1 and eligible(r['pred'])],default=-np.inf)
                              for s in range(881000,881024)])
            cuts = maxes[draws].max(axis=1)
            assert np.isfinite(cuts).all()
            for n,metric in [(1,'single_over'),(2,'pair_exact1')]:
                vals = []
                for r in rows:
                    if len(r['xy'])!=n:
                        continue
                    p = r['pred']
                    if eligible(p):
                        double = score(p,method)>cuts
                    else:
                        double = np.full(len(cuts),bool(p['double'] and p['double'][0]>.12))
                    if n==2 and (not p['double'] or not matched(np.asarray(r['xy']),p['double'][1])[0]['exact1']):
                        double = np.zeros(len(cuts),bool)
                    vals.append(double)
                pct = 100*np.mean(vals,axis=0)
                yield [split,method,metric,*np.round(np.percentile(pct,[5,50,95]),4)]


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--write',action='store_true')
    args=p.parse_args()
    buf=io.StringIO()
    w=csv.writer(buf,lineterminator='\n')
    w.writerow(['split','method','metric','p05','p50','p95'])
    w.writerows(simulate())
    out=ROOT/'results/stability.csv'
    if args.write:
        with out.open('x',newline='') as f:
            f.write(buf.getvalue())
    else:
        assert out.read_text()==buf.getvalue()
    print(buf.getvalue())
