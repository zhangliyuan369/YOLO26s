"""Independent NumPy/SciPy replay of development calibration and held-out evidence."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np

from joint_audit import matched

ROOT = Path(__file__).resolve().parent/'dense_v7'
SEEDS = dict(test=range(872000, 872032), stress=range(873000, 873032), balanced=range(874000, 874024))


def sha(b):
    return hashlib.sha256(b).hexdigest()


def predict(e, method, params):
    if method in ('v6', 'restore'):
        return e[method], None
    cost, extra = params
    if method == 'heat':
        return [p[:2] for p in e['heat'] if p[2] >= cost], None
    if method.endswith('_same'):
        method, extra = method[:-5], 0.
    key = method if method in ('raw', 'notch') else 'cnn'
    opts = [(0., [], 'empty')]
    for r in e[key]:
        assert r['shape'] in ('circle', 'ellipse') and np.isfinite(r['gain'])
        if method in ('circle', 'ellipse') and method != r['shape']:
            continue
        n = len(r['xy'])
        assert n in (1, 2)
        opts.append((r['gain']-n*(cost+extra*int(r['shape']=='ellipse')), r['xy'], r['shape']))
    return max(opts, key=lambda r:r[0])[1:]


def unpack(folder, split):
    with gzip.open(folder/(split+'.jsonl.gz'), 'rt') as f:
        return list(map(json.loads, f))


def verify(folder, weights):
    lock = json.loads((folder/'lock.json').read_text())
    assert sha(weights.read_bytes())==lock['weights']
    assert sha((folder/'calibration.json').read_bytes())==lock['calibration']
    for name, v in lock['code'].items():
        assert sha((ROOT.parent/name).read_bytes())==v, name
    dev = unpack(folder, 'dev')
    with zipfile.ZipFile(ROOT.parent/'dense_v6/inputs.zip') as z:
        expected = [dict(r, key=r['query']) for r in map(json.loads, z.read('dev.jsonl').splitlines())
                    if r['background']=='fixed']
    assert len(dev)==104 and [{k:v for k,v in r.items() if k!='e'} for r in dev]==expected
    sweep = json.loads((folder/'calibration.json').read_text())
    assert set(sweep)==set(lock['costs'])=={'joint','raw','notch','restore','heat','circle','ellipse','v6'}
    for method, grid in sweep.items():
        for row in grid:
            hits = Counter()
            for r in dev:
                xy = np.asarray(r['xy']).reshape(-1, 2)
                pred, _ = predict(r['e'], method, row[-2:])
                hits[len(xy)] += matched(xy, pred)[0]['exact1']
            assert row[:3]==[8*hits[0]+2*hits[1]+hits[2], hits[2], hits[1]]
        assert max(grid)[-2:]==lock['costs'][method]
    return lock, {r['sha256'] for r in dev}


def audit(folder, weights):
    lock, seen = verify(folder, weights)
    records, differences = [], []
    methods = dict(lock['costs'])
    for shape in ('circle', 'ellipse'):
        methods[shape+'_same'] = methods['joint']
    for split, seeds in SEEDS.items():
        rows = unpack(folder, split)
        lines = ''.join(json.dumps({k:v for k,v in r.items() if k!='e'}, separators=(',', ':'))+'\n'
                        for r in rows)
        assert sha(lines.encode())==lock['data'][split]
        assert Counter(r['seed'] for r in rows)=={s:(8 if split=='balanced' else 13) for s in seeds}
        assert len(set(r['key'] for r in rows))==len(rows)
        counts = defaultdict(Counter)
        errors = defaultdict(list)
        per_seed = defaultdict(lambda:defaultdict(list))
        for r in rows:
            assert r['sha256'] not in seen
            seen.add(r['sha256'])
            xy = np.array(r['xy']).reshape(-1, 2)
            n = len(xy)
            assert n == (0 if r['state']=='empty' else len(r['state']))
            if n == 2:
                np.testing.assert_allclose(np.linalg.norm(xy[0]-xy[1]), r['gap'], atol=1e-7)
            main = ['empty', 'single', 'pair'][n]
            groups = [main]
            if n:
                groups += [main+'_'+r['region'], main+'_ar'+str(r['aspect'])]
            if n==2:
                groups += ['gap'+str(r['gap'])]
            for method, cost in methods.items():
                pred, shape = predict(r['e'], method, cost)
                c, ids, dist = matched(xy, pred)
                c.update(wrong_count=int(n!=len(pred)), ellipse=int(shape=='ellipse'),
                         weak1=sum(r['state'][i]=='W' for i in ids), weak=r['state'].count('W'))
                for group in groups:
                    counts[method, group].update(c)
                    errors[method, group].extend(dist)
                per_seed[method, main][r['seed']].append(c['exact1'])
        for (m,g), c in sorted(counts.items()):
            median, q95 = np.percentile(errors[m,g], [50,95]).round(6) if errors[m,g] else ('', '')
            records.append(dict(split=split, method=m, group=g, **c, median3=median, p95_3=q95))
        for g in ('single', 'pair'):
            for m in methods:
                if m=='joint':
                    continue
                diff = np.array([np.mean(per_seed['joint',g][s])-np.mean(per_seed[m,g][s]) for s in seeds])
                boot = np.random.default_rng(872).choice(diff, (10000, len(diff))).mean(1)
                lo, hi = np.percentile(100*boot, [2.5,97.5])
                differences.append(dict(split=split, group=g, baseline=m, seeds=len(seeds),
                                        joint_minus_baseline_pp=round(diff.mean()*100, 3),
                                        low=round(lo, 3), high=round(hi, 3)))
        print(split, len(rows), 'frames. Joint exact1',
              {k:counts['joint',k]['exact1'] for k in ['empty', 'single', 'pair']})
    assert len(seen)==1128
    return records, differences


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results', type=Path, default=ROOT/'results')
    p.add_argument('--weights', type=Path, default=ROOT/'fringe.npz')
    p.add_argument('--write', action='store_true')
    args = p.parse_args()
    for name, data in zip(('summary', 'paired'), audit(args.results, args.weights), strict=True):
        path = args.results/(name+'.csv')
        out = io.StringIO()
        writer = csv.DictWriter(out, fieldnames=list(data[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(data)
        if args.write:
            with path.open('x', newline='') as f:
                f.write(out.getvalue())
        else:
            assert path.read_text()==out.getvalue(), path
