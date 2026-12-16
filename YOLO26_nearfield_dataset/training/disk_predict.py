"""Single-crop compact V12 inference. The optical fit runs on CPU even with CUDA."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from threadpoolctl import threadpool_limits
import torch

from disk_rule import CUTS,ROOT
from fringe_fit import maps
from fringe_net import load
from paired_refit import WEIGHTS,spectral
from refine_first import solve,strength,weight
from refine_rule import ORIGINAL
from tangent_fit import propose,verify
from tangent_rule import HERE,choose,sha


def validate():
    lock=json.loads((ROOT/'results/lock.json').read_text())
    for name,digest in lock['code'].items():
        if sha(HERE/name)!=digest:
            raise ValueError(name)


def localize(image,net):
    """Return zero, one or two centers and the branch taken, without computing ablations."""
    if image.dtype!=np.uint8 or image.shape!=(256,256):
        raise ValueError('Expected grayscale 256 x 256 uint8 image')
    b=None
    if net is None:
        b=f=spectral(image)
    else:
        f,_=maps(net,image)
    rows,sites=propose(f)
    def best(n):
        return max((r for r in rows if len(r[1])==n),key=lambda r:r[0],default=None)
    def pack(r):
        return None if r is None else [r[0],r[1][:,:2].tolist()]
    s,d=best(1),best(2)
    p=dict(single=pack(s),double=pack(d))
    if (not s or s[0]<=.06) and (not d or d[0]<=.12):
        return [],'empty'
    if s and d:
        p['projected']=verify(image,f,sites,s,d)['projected']
    original=choose(p,'projected',{'projected':ORIGINAL})
    if len(original)==2:
        if b is None:
            b=spectral(image)
        return pack(solve(f,b,d,.75))[1],'retained'
    if d is None or d[0]<=s[0]:
        return original,'single'
    if b is None:
        b=spectral(image)
    gap=np.linalg.norm(d[1][0,:2]-d[1][1,:2])
    post=solve(f,b,d,weight(strength(image),gap))
    score=verify(128.*np.maximum(1.+b,.15),f,sites,s,post)['projected']
    if (d[0]-s[0])*max(0.,score)>CUTS['after_gain']:
        return pack(post)[1],'rescued'
    return original,'single'


def configure(device):
    if device.startswith('cuda'):
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable. No GPU timing has been recorded.')
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(1)
    cv2.setNumThreads(1)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('image',type=Path)
    p.add_argument('--device',choices=['cpu','cuda:0'],default='cpu')
    p.add_argument('--optical-only',action='store_true')
    args=p.parse_args()
    if args.optical_only and args.device!='cpu':
        p.error('Analytic control is CPU only')
    validate()
    configure(args.device)
    a=cv2.imread(str(args.image),cv2.IMREAD_UNCHANGED)
    if a is None:
        p.error('Unreadable input')
    net=None if args.optical_only else load(WEIGHTS[871001],args.device)
    with threadpool_limits(limits=1):
        xy,branch=localize(a,net)
    print(json.dumps(dict(xy=xy,count=len(xy),branch=branch)))
