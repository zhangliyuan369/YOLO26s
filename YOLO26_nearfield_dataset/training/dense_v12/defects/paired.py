"""Matched single- and double-defect scenes. Each inference sees only one frame."""
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
import sys, gzip, json, hashlib
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from confirmation_run import check_code, disk_camera as dc, tangent_run as tr
from tangent_fit import infer
SEEDS=range(946000,946072)

def frames(seed):
    xy,orig,p=dc.geometry(seed,'CW',6)
    bgs=dc.backgrounds(seed)
    g=(np.arange(2*dc.SIDE)+.5)/2
    x1,x2=[dc.disk(g-x,g-y,r,p['k']) for (x,y),r in zip(xy,p['radius'])]
    rho=p['ratio']
    for group,(a,b) in [('C',[-.55,-.55*rho*np.exp(1j*np.deg2rad(p['phase']))]),
                          ('P',np.expm1(2j*np.arcsin(.55*np.array([1.,rho])/2)))]:
        fields=[1+a*x1,1+a*x1+b*x2]
        if group=='P':assert np.allclose(np.abs([1+a,1+b]),1.)
        light=np.stack([gaussian_filter((abs(f)**2).reshape(dc.SIDE,2,dc.SIDE,2).mean((1,3)),.6) for f in fields])
        for j,bg in enumerate(bgs):
            rng=np.random.default_rng([seed,17,j,int(group=='P')])
            mu=11000*light*bg
            common=np.min(mu,axis=0)
            base=rng.poisson(common)+rng.normal(0,13,common.shape)
            counts=base[None]+rng.poisson(mu-common)
            sensor=np.clip(np.rint(counts*142/11000),0,255).astype(np.uint8)
            for w,(x,y) in zip(dc.WINDOWS,orig):
                for n in (1,2):
                    roi=sensor[n-1,y:y+256,x:x+256].copy()
                    yield dict(seed=seed,group=group,bg=dc.FIELDS[j],window=w,n=n,
                         truth=(xy[:n]-[x,y]).tolist(),pixels=hashlib.sha256(roi.tobytes()).hexdigest()),roi

def run(path):
    check_code()
    tr.initialize()
    with gzip.open(path,'xt') as f:
        for seed in SEEDS:
            for r,im in frames(seed):
                r['pred']=infer(tr.NET,im)
                print(json.dumps(r,allow_nan=False,separators=(',',':')),file=f)
            if (seed-SEEDS.start+1)%9==0:print(seed,flush=True)

if __name__=='__main__':run(Path(sys.argv[1]))
