"""Audit dense-v1 saved centers, then bootstrap paired differences by scene seed."""
import csv
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


def read(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def audit(root):
    truth = {r['scene']: r for r in read(root/'data/eval.csv')}
    rows = read(root/'results/scores.csv.gz')
    modes = sorted({r['mode'] for r in rows})
    seen, scores = set(), {}
    for row in rows:
        key = (row['scene'], row['mode'])
        r = truth[row['scene']]
        assert key not in seen and r['seed'] == row['seed'] and r['count'] == row['count']
        seen.add(key)
        n = int(r['count'])
        pos = np.array(json.loads(row['centers'])).reshape(-1, 2)
        xy = np.array([[float(r[f'x{i+1}']), float(r[f'y{i+1}'])] for i in range(n)]).reshape(-1,2)
        dist = np.linalg.norm(xy[:,None] - pos[None], axis=-1)
        for tol in (1, 3):
            i, j = linear_sum_assignment((dist > tol).astype(int))
            hits = int((dist[i, j] <= tol).sum())
            assert hits == int(row[f'hits{tol}'])
            assert (hits == len(pos) == n) == bool(int(row[f'exact{tol}']))
        assert int(row['fp3']) == len(pos)-hits
        if n >= 2:
            scores.setdefault((row['mode'],row['seed']), []).append(int(row['exact1']))
    assert len(seen) == 1464 * 6 and len(truth) == 1464
    seeds = sorted({v['seed'] for v in truth.values()})
    assert len(seeds) == 24 and all(len(x) == 54 for x in scores.values())
    means = {m: np.array([np.mean(scores[m,seed]) for seed in seeds]) for m in modes}
    for r in read(root/'results/summary.csv'):
        if r['group'] == 'multi':
            assert np.isclose(means[r['mode']].mean(), int(r['exact1']) / int(r['frames']))
    print('Verified', len(seen), 'frame-method pairs')
    for baseline in ('box','chirp100_near','chirp80_free'):
        delta = means['fusion'] - means[baseline]
        samples = np.random.default_rng(13).choice(delta, (10000, len(delta))).mean(1)
        print('fusion minus',baseline, 'wins', (delta>0).sum(), 'mean pp', round(delta.mean()*100,2),
              'bootstrap 95% interval (pp)', np.round(np.quantile(samples,[.025,.975])*100,2))


if __name__ == '__main__':
    audit(Path(__file__).resolve().parent/'dense_v1')
