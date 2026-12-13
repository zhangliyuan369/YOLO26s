"""Dense-v3 stress test. New seeds, asymmetric three- and four-source scenes."""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

import dense_dataset
import dense_detect

SPLITS = {'cal': range(513000,513012), 'eval': range(514000,514024)}
DEPTHS = (90,110,130)
GAPS = (14,20,26)
STATES = ('CW','WC','CWC','WCW','WWW','CWCW','WCCW')


def layout(seed):
    origin, _, _, bg, noise, scale = dense_dataset.layout(seed)
    rng = np.random.default_rng([seed, 309])
    theta = rng.uniform(0, 2*np.pi)
    phi = theta + np.deg2rad(rng.uniform(68, 108))
    u = np.array([np.cos(theta), np.sin(theta)])
    v = np.array([np.cos(phi), np.sin(phi)]) * rng.uniform(1.02, 1.30)
    offsets = np.array([[0.,0.], u, v, u+v+rng.uniform(-.09,.09,2)])
    return origin, offsets, rng.uniform(45,75,4), bg, noise, scale


def design(seed):
    yield 0, 0, 'empty'
    for z in DEPTHS:
        for state in ('C','W'):
            yield z, 0, state
        for gap in GAPS:
            for state in STATES:
                yield z, gap, state


SPEC = dict(seeds_by_split=SPLITS, version='dense-v3', cases=design)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--weights', type=Path)
    p.add_argument('--boxes', type=Path)
    p.add_argument('--device', default='cpu')
    args = p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    if args.weights and args.boxes:
        dense_detect.detect(args.data, args.weights, args.boxes, args.device, **SPEC)
    elif args.weights or args.boxes:
        p.error('Provide both weights and boxes to run detection')
    else:
        dense_dataset.build(args.data, args.workers, geometry=layout, **SPEC)
