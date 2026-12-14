"""Predict native-pixel subpixel centers on one 768 x 768 grayscale image."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
from threadpoolctl import threadpool_limits

from wide_fit import optical, regions, resolve
from wide_run import CUT, HERE, SIZE, boxes, digest, load


def predict(gray,model=None,*,circle=False):
    if gray.dtype!=np.uint8 or gray.shape!=(SIZE,SIZE):
        raise ValueError('Expected 768 x 768 uint8 grayscale at native sampling')
    anchors = optical(gray) if model is None else regions(boxes(gray,model))
    pts = resolve(gray,anchors,not circle)
    return dict(search='optical' if model is None else 'yolo',envelope='circle' if circle else 'ellipse',
                anchors=len(anchors),xy=[[x,y] for x,y,s in pts if s>=CUT])


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image',type=Path)
    parser.add_argument('--weights',type=Path,help='Use trained YOLO26s proposals instead of optical search')
    parser.add_argument('--circle',action='store_true',help='Disable elliptic refinement')
    args = parser.parse_args()
    lock = json.loads((HERE/'dense_v5/results/lock.json').read_text())
    if any(digest(HERE/k)!=v for k,v in lock['files'].items()) or lock['threshold']!=CUT:
        parser.error('Code differs from the benchmark')
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    with threadpool_limits(limits=1), Image.open(args.image) as im:
        if im.mode!='L' or im.size!=(SIZE,SIZE):
            parser.error('Use a native 768 x 768 grayscale image')
        print(json.dumps(predict(np.asarray(im),load(args.weights) if args.weights else None,
                                 circle=args.circle),allow_nan=False))
