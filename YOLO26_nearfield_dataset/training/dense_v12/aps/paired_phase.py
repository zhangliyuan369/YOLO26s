"""Exploratory phase sweep. Reuse one noise realization within each phase triplet."""
import gzip
import json
import sys
import multiprocessing
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from threadpoolctl import threadpool_limits
from scipy.ndimage import gaussian_filter

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from confirmation_run import disk_camera as dc, tangent_run as tr, check_code
from tangent_fit import infer

SEEDS=range(942000,942024)
GAPS=(6,12)
PHASES=(-45,0,45)

def run_one(seed):
    side=dc.SIDE
    axis=(np.arange(2*side)+.5)/2
    bg=dc.backgrounds(seed)
    for_gap=[]
    for gap in GAPS:
        xy,origins,p=dc.geometry(seed,'CW',gap)
        R=p['radius'][0]
        assert 2*R < gap
        a,b=[-.55*dc.disk(axis-x,axis-y,R,p['k']) for x,y in xy]
        for f,(field,background) in enumerate(zip(dc.FIELDS,bg)):
            # Same underlying Poisson process at each pixel, coupled in order of mean.
            rng=np.random.default_rng([seed,128,f,gap])
            intens=[]
            for phi in PHASES:
                z=abs(1+a+.3*np.exp(1j*np.deg2rad(phi))*b)**2
                im=z.reshape(side,2,side,2).mean((1,3))
                intens.append(gaussian_filter(im,.60)*background*11000)
            mu=np.stack(intens)
            order=np.argsort(mu,axis=0)
            lam=np.take_along_axis(mu,order,axis=0)
            counts=np.cumsum(rng.poisson(np.diff(lam,axis=0,prepend=0)),axis=0)
            counts=np.take_along_axis(counts,np.argsort(order,axis=0),axis=0)
            counts=counts+rng.normal(0,13,(side,side))[None]
            for phi,frame in zip(PHASES,counts):
                for window,(x0,y0) in zip(dc.WINDOWS,origins):
                    c=np.clip(np.rint(frame[y0:y0+256,x0:x0+256]*142/11000),0,255).astype(np.uint8)
                    for_gap.append(dict(seed=seed,gap=gap,field=field,window=window,phase=phi,
                         radius=R,k=p['k'],xy=(xy-[x0,y0]).tolist(),pred=infer(tr.NET,c)))
    return for_gap

if __name__=='__main__':
    check_code()
    with threadpool_limits(1), ProcessPoolExecutor(4,initializer=tr.initialize,
            mp_context=multiprocessing.get_context('fork')) as pool,gzip.open(sys.argv[1],'xt') as f:
        for batch in pool.map(run_one,SEEDS):
            for row in batch:
                print(json.dumps(row,separators=(',',':'),allow_nan=False),file=f)
            print(batch[0]['seed'],flush=True)
