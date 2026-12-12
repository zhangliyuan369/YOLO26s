"""Calibrate on a separate split, then apply frozen operating points to unseen groups."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from evaluate_baseline import save_csv
from peak_head import MODES, REPEATS, head
from ring_center_study import SEARCH
from source_families import GAPS, SEEDS, STATES, groups
from train_yolo26_baseline import sha256, write_json

FP_BUDGET = .05
NAMES = ('third', 'fifth', 'relative', 'adaptive') + tuple(f'{m}_{s}' for m in MODES for s in REPEATS)
FIELDS = ('predicted', 'exact_1px', 'exact_3px', 'fp_1px', 'fp_3px', 'overcount', 'weak_1px')


def grid(name):
    if name == 'third':
        return np.array([1/3])
    if name == 'fifth':
        return np.array([.2])
    if name == 'adaptive':
        return np.r_[np.arange(0, 40.1, .25), 1e12]
    return np.unique(np.r_[np.arange(1, 101)/100, 1/3, 1.1])


def outputs(data, out, name):
    pts = data['points']
    if name in NAMES[:4]:
        return pts[:, 5 if name == 'adaptive' else 4], pts[:, 2:4]
    net = head()
    net.load_state_dict(torch.load(out/f'{name}.pt', map_location='cpu', weights_only=True))
    with torch.inference_mode():
        y = net.eval()(torch.from_numpy(data['samples']))
    return y[:, 0].sigmoid().numpy(), pts[:, :2] + y[:, 1:].numpy()


def suppress(centers, scores, thresholds):
    """Same descending radial-response order and exclusion radius for every arm."""
    keep = scores[:, None].astype(float) >= np.asarray(thresholds)[None, :]
    d2 = np.square(centers[:, None] - centers[None, :]).sum(-1)
    for i in range(len(centers)):
        if keep[i].any():
            keep[i+1:] &= ~((d2[i, i+1:] < SEARCH**2)[:, None] & keep[i])
    return keep


def measure(keep, pos, xy, state):
    """All decisions are fixed before the scorer sees the number or position of sources."""
    present = np.array([s != '-' for s in state])
    truth = xy[present]
    if len(truth) == 2 and np.linalg.norm(truth[0]-truth[1]) <= 6:
        raise ValueError('Point acceptance disks overlap')
    distance = np.linalg.norm(pos[:, None] - truth[None, :], axis=2)
    count = keep.sum(0)
    hit1 = ((distance <= 1).T.astype(np.int32) @ keep) > 0
    hit3 = ((distance <= 3).T.astype(np.int32) @ keep) > 0
    weak = hit1[state.index('W')] if state in ('CW', 'WC') else np.full(len(count), -1)
    return np.column_stack((count, hit1.all(0) & (count == len(truth)), hit3.all(0) & (count == len(truth)),
                            count-hit1.sum(0), count-hit3.sum(0), count > len(truth), weak))


def scan(data, out, name, thresholds):
    scores, pos = outputs(data, out, name)
    start, records = 0, []
    for row, xy in zip(data['frames'], data['truths'], strict=True):
        sl = slice(start, start+row[4])
        keep = suppress(data['points'][sl, :2], scores[sl], thresholds)
        records.append(measure(keep, pos[sl], xy, STATES[row[3]]))
        start += row[4]
    if start != len(scores):
        raise ValueError('Wrong number of candidates')
    return np.stack(records)


def choose(frames, stats, thresholds):
    mixed = np.isin(frames[:, 3], [1, 2])
    dual = frames[:, 3] < 4
    fp = stats[:, :, FIELDS.index('fp_3px')].mean(0)
    success = stats[mixed, :, 1].mean(0)
    all_dual = stats[dual, :, 1].mean(0)
    allowed = np.flatnonzero(fp <= FP_BUDGET)
    if not len(allowed):
        raise ValueError('No feasible threshold')
    # Primary: strict mixed pairs; break ties on all pairs, FP count, then larger cutoff.
    return max(allowed, key=lambda i: (success[i], all_dual[i], -fp[i], thresholds[i]))


def load_split(cache, split, meta):
    with np.load(cache/f'{split}.npz') as f:
        if f['weights'].item() != meta['weights_sha256']:
            raise ValueError('Detector mismatch')
        data = dict(f)
    expected = [(s, g, z, j) for s, g, z in groups(split) for j in range(len(STATES))
                if j != 8 or g == GAPS[0]]
    np.testing.assert_array_equal(data['frames'][:, :4], expected)
    return data


def checkpoints(out):
    return {n: sha256(out/f'{n}.pt') for n in NAMES[4:]}


def calibrate(cache, out):
    meta = json.loads((out/'training.json').read_text())
    data = load_split(cache, 'cal', meta)
    choices = {}
    for name in NAMES:
        thresholds = grid(name)
        stats = scan(data, out, name, thresholds)
        k = 0 if len(thresholds) == 1 else choose(data['frames'], stats, thresholds)
        choices[name] = dict(threshold=float(thresholds[k]), fp3_per_frame=float(stats[:, k, 4].mean()))
    write_json(out/'locked.json', dict(grid_sha256=sha256(Path(__file__)), detector=meta['weights_sha256'],
               checkpoints=checkpoints(out), budget=FP_BUDGET, choices=choices, seeds=list(SEEDS['cal'])))
    print(choices)


def evaluate(cache, out):
    locked = json.loads((out/'locked.json').read_text())
    meta = json.loads((out/'training.json').read_text())
    if (locked['checkpoints'] != checkpoints(out) or locked['grid_sha256'] != sha256(Path(__file__))
            or locked['detector'] != meta['weights_sha256'] or set(locked['seeds']) & set(SEEDS['probe'])):
        raise ValueError('Changed inputs or invalid split after calibration')
    data = load_split(cache, 'probe', meta)
    rows = []
    for name in NAMES:
        t = locked['choices'][name]['threshold']
        stats = scan(data, out, name, [t])[:, 0]
        for frame, numbers in zip(data['frames'], stats, strict=True):
            seed, gap, z, j, _ = frame
            rows.append(dict(method=name, seed=seed, gap=gap, z=z, state=STATES[j],
                             **dict(zip(FIELDS, numbers, strict=True))))
        mixed = np.isin(data['frames'][:, 3], [1, 2])
        print(name, t, 'mixed, all dual, total fp3, single splits:',
              stats[mixed,1].sum(), stats[data['frames'][:,3]<4,1].sum(),
              stats[:,4].sum(), stats[np.isin(data['frames'][:,3], [4,5,6,7]),5].sum())
    save_csv(out/'probe.csv', rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase', choices=('calibrate', 'evaluate'))
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(2)
    (calibrate if args.phase == 'calibrate' else evaluate)(args.cache, args.out)
