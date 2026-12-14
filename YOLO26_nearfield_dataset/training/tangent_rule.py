"""Count decision. All branches use identical coordinates and frozen null filtering."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE/'dense_v9'
METRICS = ('gain','fraction','bic','raw','no_filter','no_shape','restored','projected')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def records(path):
    with gzip.open(path,'rt') as f:
        return list(map(json.loads,f))


def score(p,method):
    s,d = p['single'],p['double']
    if not s or not d:
        raise ValueError('Need both hypotheses')
    if method=='gain':
        return d[0]-s[0]
    if method=='fraction':
        return (d[0]-s[0])/max(d[0],.001)
    return p[method]


def choose(p,method,thresholds):
    s,d = p['single'],p['double']
    if (not s or s[0]<=.06) and (not d or d[0]<=.12):
        return []
    if not s or not d:
        return (s or d)[1]
    if method=='frozen':
        two = d[0]-.12 > s[0]-.06
    elif method=='bic0':
        two = p['bic']>0
    else:
        two = score(p,method)>thresholds[method]
    return (d if two else s)[1]


def calibrate(rows):
    singles = [r['pred'] for r in rows if len(r['xy'])==1]
    if len(singles)!=96 or {r['seed'] for r in rows}!=set(range(881000,881024)):
        raise ValueError('Use V8 repeat only')
    usable = [p for p in singles if p['single'] and p['double']
              and (p['single'][0]>.06 or p['double'][0]>.12)]
    return {key:max(score(p,key) for p in usable) for key in METRICS}


def freeze(development,output):
    v7 = json.loads((HERE/'dense_v7/results/lock.json').read_text())
    paths = ['tangent_run.py','tangent_fit.py','tangent_data.py','tangent_rule.py','similarity_run.py',
             'dense_v7/fringe.npz','dense_v8/results/repeat.jsonl.gz','dense_v9/protocol.md',*v7['code']]
    lock = dict(code={k:sha(HERE/k) for k in paths},development=sha(development),
                thresholds=calibrate(records(development)))
    with output.open('x') as f:
        json.dump(lock,f,indent=2)
    print(lock['thresholds'])


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    args = p.parse_args()
    freeze(args.folder/'development.jsonl.gz',args.folder/'lock.json')
