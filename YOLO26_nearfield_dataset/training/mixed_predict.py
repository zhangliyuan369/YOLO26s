"""Dense-v4 inference on a native 256 x 256 grayscale crop."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from threadpoolctl import threadpool_limits

from joint_predict import detect
from mixed_fit import candidates, gate
from train_yolo26_baseline import sha256
from weak_head import HERE


def predict(gray, boxes=None):
    """Pass None for an optical-only run, [] for a detector with no accepted boxes."""
    lock = json.loads((HERE/'dense_v4/results/lock.json').read_text())
    for name, digest in lock['inputs'].items():
        if name not in ('dataset.json','run.json') and sha256(HERE/name)!=digest:
            raise ValueError(f'Changed after calibration: {name}')
    if gray.shape!=(256,256) or gray.dtype!=np.uint8:
        raise ValueError('Expected 256 x 256 uint8')
    result = candidates(gray,[] if boxes is None else boxes)
    source = 'optical' if boxes is None else ('detector' if result['v2'] else 'fallback')
    return dict(initialization=source,xy=gate(result,'rescue',lock['thresholds']))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image',type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--boxes',type=Path,help='JSON mapping stems to ring detections [l,t,r,b,confidence]')
    source.add_argument('--weights',type=Path,help='Original trained YOLO26s best.pt')
    source.add_argument('--optical',action='store_true',help='Run a full-crop search with no YOLO weights')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    with Image.open(args.image) as im, threadpool_limits(limits=1):
        if im.mode!='L' or im.size!=(256,256):
            parser.error('Use a native 256 x 256 grayscale crop')
        gray = np.asarray(im)
        if args.weights:
            boxes = detect(gray,args.weights)
        elif args.boxes:
            boxes = json.loads(args.boxes.read_text())[args.image.stem]
        else:
            boxes = None
        print(json.dumps(predict(gray,boxes),allow_nan=False))
