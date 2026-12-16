"""Independent Fresnel integration of hard disks with nonintersecting source supports."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.special import fresnel
from threadpoolctl import threadpool_limits

from paired_field import SIDE, GAPS, WINDOWS, design, overlap, validate

SPLITS = {'cal':range(930000,930018),'test':range(931000,931072)}
FIELDS = ('smooth','texture')
CASES = [('empty',0),('C',0),('W',0)]+[('CW',d) for d in GAPS]


@lru_cache(None)
def nodes(n):
    x,w = np.polynomial.legendre.leggauss(n)
    return x*np.pi/2,w*np.pi/2


def disk(dx,dy,r,k,n=80):
    """Inner chord integral by Fresnel C/S; Gauss-Legendre over polar slice angle."""
    angle,weights=nodes(n)
    h=r*np.cos(angle)
    y=r*np.sin(angle)
    scale=np.sqrt(2*k/np.pi)

    def primitive(z):
        s,c=fresnel(scale*z)
        return (c+1j*s)/scale

    chord=primitive(dx[:,None]+h)-primitive(dx[:,None]-h)
    phase=np.exp(1j*k*(dy[:,None]-y)**2)
    return (k/(1j*np.pi))*((phase*(weights*h))@chord.T)


def parameters(seed):
    idx=seed-(930000 if seed<931000 else 931000)
    rng=np.random.default_rng([seed,120])
    mid,direction,origins,*_=design(seed)
    return (mid,direction,origins,dict(k=rng.uniform(.018,.027),radius=rng.uniform(2.25,2.88,2).tolist(),
            ratio=(.30,.45,.60)[idx%3],phase=(-45,0,45)[(idx//3)%3]))


def geometry(seed,state,gap):
    mid,axis,origins,pars=parameters(seed)
    if not state=='CW':
        xy=np.empty((0,2)) if state=='empty' else mid[None]
    else:
        xy=mid+np.array([[-.5],[.5]])*axis*gap
        assert gap>sum(pars['radius'])
    return xy,origins,pars


def signal(seed,state,gap,sampling=2,n=80):
    xy,origins,pars=geometry(seed,state,gap)
    if not len(xy):
        return np.ones((SIDE,SIDE))
    axis=(np.arange(SIDE*sampling)+.5)/sampling
    field=np.ones((len(axis),len(axis)),complex)
    for label,(x,y) in zip(state,xy,strict=True):
        a=1. if label=='C' else pars['ratio']*np.exp(1j*np.deg2rad(pars['phase']))
        field-=.55*a*disk(axis-x,axis-y,pars['radius'][int(label=='W')],pars['k'],n)
    return (abs(field)**2).reshape(SIDE,sampling,SIDE,sampling).mean((1,3))


def backgrounds(seed):
    rng=np.random.default_rng([seed,121])
    y,x=np.indices((SIDE,SIDE))
    base=1+.042*np.sin(.023*x+.018*y+rng.uniform(0,6.28))+.026*np.cos(.043*y-.009*x)
    base*=np.exp(.005*rng.normal(size=x.shape))
    stripes=base.copy()
    for amp in (.042,.032,.025,.020):
        a=rng.uniform(0,np.pi)
        u=x*np.cos(a)+y*np.sin(a)
        v=y*np.cos(a)-x*np.sin(a)
        stripes*=1+amp*np.cos(rng.uniform(.37,.85)*u+2.5*np.sin(.026*v)+rng.uniform(0,6.28))
    return base,stripes


def save(job):
    folder,seed=job
    backgrounds_=backgrounds(seed)
    rows=[]
    for i,(state,gap) in enumerate(CASES):
        xy,origins,pars=geometry(seed,state,gap)
        image=gaussian_filter(signal(seed,state,gap),.60)
        for j,(bg,name) in enumerate(zip(backgrounds_,FIELDS,strict=True)):
            rng=np.random.default_rng([seed,i,j,122])
            counts=rng.poisson(image*bg*11000)+rng.normal(0,13,image.shape)
            sensor=np.clip(np.rint(counts*142/11000),0,255).astype(np.uint8)
            for region,(x,y) in zip(WINDOWS,origins,strict=True):
                crop=sensor[y:y+256,x:x+256].copy()
                filename=f'{seed}_{state}_{gap}_{name}_{region}.png'
                row=dict(seed=seed,state=state,gap=gap,field=name,window=region,file=filename,
                         origin=[int(x),int(y)],xy=(xy-[x,y]).tolist(),**pars,
                         pixels=hashlib.sha256(crop.tobytes()).hexdigest())
                validate(row)
                if region=='inside':
                    inside=row,crop
                else:
                    overlap(*inside,row,crop)
                Image.fromarray(crop).save(folder/filename,compress_level=3)
                rows.append(row)
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--workers',type=int,default=5)
    args=p.parse_args()
    with threadpool_limits(limits=1), ProcessPoolExecutor(args.workers) as pool:
        for split,seeds in SPLITS.items():
            path=args.out/split
            path.mkdir(exist_ok=False,parents=True)
            with (path/'test.jsonl').open('x') as f:
                for rows in pool.map(save,[(path,s) for s in seeds]):
                    for r in rows:
                        print(json.dumps(r,separators=(',',':')),file=f)
                    print(rows[0]['seed'],flush=True)
