"""Exploratory paired angular spectra. Uses the known midpoint, never a detection score."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import map_coordinates
import torch

from fringe_data import MATCHED, balanced
from fringe_fit import maps
from fringe_net import load
from fringe_run import RELEASE, digest, read


def modes(signal, origin):
    theta = np.arange(128)*(2*np.pi/128)
    radius = np.arange(5, 19)[:, None]
    x, y = np.asarray(origin)-.5
    polar = map_coordinates(signal.astype(float), [y+radius*np.sin(theta), x+radius*np.cos(theta)],
                            order=1, mode='constant')
    energy = (abs(np.fft.rfft(polar, axis=1)/128)**2).sum(0)
    return float(energy[2]), float(energy[4])


def collect(data, out):
    weights = RELEASE/'fringe.npz'
    lock = json.loads((RELEASE/'results/lock.json').read_text())
    if digest(weights)!=lock['weights'] or digest(data/'balanced.jsonl')!=lock['data']['balanced']:
        raise ValueError('Check weights and manifest')
    records = {r['key']:r for r in map(json.loads, (data/'balanced.jsonl').read_text().splitlines())}
    net = load(weights)
    with out.open('x', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['seed','gap','state','stage','offset','E2','E4'])
        for seed in MATCHED:
            a = np.random.default_rng([seed, 404]).uniform(0, 2*np.pi)
            jitter = np.array([np.cos(a), np.sin(a)])
            for state, gap, _, xy, clean in balanced(seed):
                row = records[f'{seed}_interior_{state}_{gap}']
                assert np.allclose(row['xy'], xy)
                frame = read(data, row)
                restored, _ = maps(net, frame)
                mid = np.mean(xy, axis=0)
                for stage, signal in [('clean', clean-1), ('camera', frame/140.-1), ('cnn', restored)]:
                    for offset in (0,1,2):
                        e2, e4 = modes(signal, mid + jitter*offset)
                        w.writerow([seed,gap,state,stage,offset,f'{e2:.9g}',f'{e4:.9g}'])


def summarize(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    scores = {}
    for row in rows:
        key = (row['stage'], int(row['offset']), int(row['gap']), int(row['seed']), row['state'])
        e2, e4 = float(row['E2']), float(row['E4'])
        assert e2+e4>0 and key not in scores
        scores[key] = e4/(e2+e4)
    assert len(scores)==1728
    for stage in ('clean','camera','cnn'):
        for offset in (0,1,2):
            values = np.array([[[scores[stage,offset,g,s,k] for k in ('C','WW')]
                                 for s in MATCHED] for g in (6,8,10,12)])
            wins = (values[:,:,1]>values[:,:,0]).astype(float)
            by_seed = wins.mean(0)
            boot = np.random.default_rng(874).choice(by_seed, (10000, len(MATCHED))).mean(1)
            print(stage, offset, 'single/pair median', np.median(values, axis=(0,1)).round(4),
                  'pair higher by gap', wins.sum(1).astype(int), 'total', int(wins.sum()),
                  'grouped interval %', np.percentile(100*boot,[2.5,97.5]).round(2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, help='Compute from PNGs into a new --output CSV')
    p.add_argument('--output', type=Path, default=RELEASE/'results/modes.csv')
    args = p.parse_args()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    if args.data:
        collect(args.data, args.output)
    summarize(args.output)
