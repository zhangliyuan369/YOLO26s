"""Return subpixel [x,y] positions from one native 256 px grayscale crop."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from threadpoolctl import threadpool_limits
from ultralytics import YOLO

from evaluate_baseline import CLASSES, CONF
from joint_fit import proposals
from joint_run import gate
from train_yolo26_baseline import sha256
from weak_predict import HERE, locate


def refine(gray, boxes):
    lock = json.loads((HERE/'dense_v3/results/lock.json').read_text())
    for name in ('joint_fit.py', 'joint_run.py', 'weak_predict.py', 'weak_head.py', 'weak_features.py',
                 'dense_v2/results/lock.json', 'dense_v2/models/head4.npz'):
        if sha256(HERE/name) != lock['inputs'][Path(name).name]:
            raise ValueError(f'Mismatch with calibrated release: {name}')
    initial = [p[:2] for p in locate(gray, boxes)]
    valid = [b for b in boxes if b[4] >= CONF]
    candidates = proposals(gray, valid, initial)
    return gate(candidates, 'corrected', lock['thresholds']['corrected'])


def detect(gray, weights):
    if sha256(weights) != json.loads((HERE/'dense_v1/boxes/run.json').read_text())['weights_sha256']:
        raise ValueError('Expected the frozen 50-epoch best.pt')
    model = YOLO(str(weights))
    if model.names != dict(enumerate(CLASSES)):
        raise ValueError('Unexpected classes')
    result = model.predict(np.repeat(gray[...,None], 3, axis=2), device='cpu', imgsz=256,
                           conf=.001, max_det=300, rect=False, half=False, verbose=False)[0]
    return sorted([[*b, s] for *b, s, c in result.boxes.data.tolist() if int(c)==0 and s>=CONF],
                  key=lambda b: -b[-1])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image', type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--boxes', type=Path, help='JSON mapping stem to ring boxes [l,t,r,b,confidence]')
    source.add_argument('--weights', type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    with Image.open(args.image) as im, threadpool_limits(limits=1):
        if im.mode != 'L' or im.size != (256,256):
            parser.error('Expected a 256 x 256 8-bit grayscale crop')
        gray = np.asarray(im)
        boxes = (json.loads(args.boxes.read_text())[args.image.stem] if args.boxes
                 else detect(gray, args.weights))
        print(json.dumps(refine(gray, boxes), allow_nan=False))
