"""Run the released optical head on a 256 px grayscale frame and ring boxes."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from weak_features import extract
from weak_head import HERE, predict, restore
from train_yolo26_baseline import sha256


def locate(gray, boxes, release=HERE/'dense_v2'):
    if gray.dtype != np.uint8 or gray.shape != (256,256):
        raise ValueError('Expected 256 x 256 uint8 grayscale input at native sampling')
    b = np.array(boxes,dtype=float).reshape(-1,5)
    if (not np.isfinite(b).all() or np.any(b[:,:4]<0) or np.any(b[:,:4]>256)
            or np.any(b[:,2:4]<=b[:,:2]) or np.any((b[:,4]<0)|(b[:,4]>1))):
        raise ValueError('Invalid ring boxes')
    lock = json.loads((release/'results/lock.json').read_text())
    if sha256(release/'models/head4.npz') != lock['inputs']['head4.npz']:
        raise ValueError('Wrong optical head')
    pts,patches = extract(gray,b[b[:,4]>=.25])
    if not len(pts):
        return []
    y = predict(restore(release/'models',4),torch.from_numpy(patches))
    return [[float(x),float(v),float(s)] for (x,v),s in zip(pts[:,:2]+y[:,1:],y[:,0],strict=True)
            if s >= lock['thresholds']['optical_xy']]


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('image',type=Path)
    p.add_argument('boxes',type=Path,help='JSON mapping scene stems to ring detections')
    args = p.parse_args()
    torch.set_num_threads(1)
    with Image.open(args.image) as im:
        print(json.dumps(locate(np.asarray(im),json.loads(args.boxes.read_text())[args.image.stem])))
