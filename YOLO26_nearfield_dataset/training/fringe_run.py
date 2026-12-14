"""Calibrate with fixed V6 development images, then lock before the three V7 splits."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import platform
import zipfile

import cv2
import numpy as np
from PIL import Image
import scipy
import torch
from threadpoolctl import threadpool_limits

from fringe_fit import compete, maps, maxima, remove_lines, select
from fringe_net import load
from joint_audit import matched
from joint_fit import normalize
from nearfield_fit import analyze

HERE = Path(__file__).resolve().parent
RELEASE = HERE/'dense_v7'
SPLITS = ['test', 'stress', 'balanced']
METHODS = ['v6', 'raw', 'notch', 'heat', 'restore', 'circle', 'ellipse', 'joint']
COSTS = [.005, .01, .02, .04, .06, .08, .10, .15, .20, .30, .50, .70, 1.]
EXTRA = [0., .005, .015, .04, .10]
HEAT = [.05, .10, .15, .20, .25, .30, .40, .50]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(folder, row):
    path = folder / (row['key']+'.png')
    if digest(path) != row['sha256']:
        raise ValueError(path)
    with Image.open(path) as im:
        return np.asarray(im)


def infer(net, a):
    f, h = maps(net, a)
    restored = np.uint8(np.clip(np.rint((1+f)*140), 0, 255))
    return dict(heat=maxima(h), cnn=compete(f), raw=compete(normalize(a)),
                notch=compete(remove_lines(a)), restore=analyze(restored)['adaptive'],
                v6=analyze(a)['adaptive'])


def choose(e, method, costs):
    if method in ('restore', 'v6'):
        return e[method]
    cost, extra = costs
    if method == 'heat':
        return [p[:2] for p in e['heat'] if p[2] >= cost]
    family = method if method in ('circle', 'ellipse') else 'both'
    key = method if method in ('raw', 'notch') else 'cnn'
    return select(e[key], cost, extra, family)['xy']


def tune(dev):
    # Equal weight for null, single, and double. Ties prefer fewer double misses,
    # then fewer single misses, then the more conservative complexity cost.
    sweep = {}
    chosen = {}
    for method in METHODS:
        if method in ('restore', 'v6'):
            grid = [(0., 0.)]
        elif method == 'heat':
            grid = [(t, 0.) for t in HEAT]
        else:
            grid = [(t, b) for t in COSTS for b in ([0.] if method in ('circle', 'ellipse') else EXTRA)]
        scores = []
        for cost in grid:
            hits = [0, 0, 0]
            for r in dev:
                pred = choose(r['e'], method, cost)
                xy = np.array(r['xy']).reshape(-1, 2)
                hits[len(xy)] += matched(xy, pred)[0]['exact1']
            total = hits[0]*8 + hits[1]*2 + hits[2]
            scores.append([total, hits[2], hits[1], *cost])
        sweep[method] = scores
        chosen[method] = max(scores)[-2:]
    return chosen, sweep


def write_predictions(net, rows, data, path):
    with gzip.open(path, 'xt') as file:
        for i, r in enumerate(rows):
            e = infer(net, read(data, r))
            print(json.dumps(dict(**r, e=e), separators=(',', ':'), allow_nan=False), file=file)
            if i % 100 == 0:
                print(path.name, i)


def run(data, v6, out, weights):
    out.mkdir(exist_ok=False, parents=True)
    net = load(weights)
    with zipfile.ZipFile(HERE/'dense_v6/inputs.zip') as z:
        dev = [dict(r, key=r['query']) for r in map(json.loads, z.read('dev.jsonl').splitlines())
               if r['background']=='fixed']
    assert len(dev)==104
    write_predictions(net, dev, v6/'dev', out/'dev.jsonl.gz')
    with gzip.open(out/'dev.jsonl.gz', 'rt') as f:
        chosen, sweep = tune(list(map(json.loads, f)))
    print('parameters', chosen)
    (out/'calibration.json').write_text(json.dumps(sweep))
    paths = ['fringe_run.py', 'fringe_net.py', 'fringe_fit.py', 'fringe_data.py', 'joint_audit.py',
             'nearfield_data.py', 'nearfield_fit.py', 'joint_fit.py', 'mixed_fit.py', 'wide_fit.py',
             'joint_stress.py', 'pair_distance_study.py']
    lock = dict(costs=chosen, weights=digest(weights), calibration=digest(out/'calibration.json'),
                code={k:digest(HERE/k) for k in paths},
                data={k:digest(data/(k+'.jsonl')) for k in SPLITS},
                versions=[platform.python_version(), torch.__version__, np.__version__, scipy.__version__, cv2.__version__])
    (out/'lock.json').write_text(json.dumps(lock, indent=2))
    for split in SPLITS:
        rows = list(map(json.loads, (data/(split+'.jsonl')).read_text().splitlines()))
        write_predictions(net, rows, data, out/(split+'.jsonl.gz'))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('data', type=Path)
    p.add_argument('v6', type=Path, help='V6 dataset root with dev/ images')
    p.add_argument('out', type=Path)
    p.add_argument('--weights', type=Path, default=RELEASE/'fringe.npz')
    args = p.parse_args()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    with threadpool_limits(limits=1):
        run(args.data, args.v6, args.out, args.weights)
