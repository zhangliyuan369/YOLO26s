"""Local one-vs-two model-order control. Run from training, with single-thread BLAS."""
from pathlib import Path
import json, sys, hashlib, gzip
import numpy as np
from scipy.ndimage import gaussian_filter
import cv2
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from confirmation_run import check_code, disk_camera as dc, tangent_run as tr
from tangent_fit import infer

# B and C are archived. New training geometries and pure-phase transfer are disjoint.
SETS={'fit':943000,'cal':931000,'C':931072,'P':944000}
HOG=[cv2.HOGDescriptor((128,128),(16,16),(s,s),(8,8),9) for s in (4,8)]

def frames(seed,phase):
    bg=dc.backgrounds(seed)
    for i,(state,gap) in enumerate(dc.CASES):
        xy,origins,p=dc.geometry(seed,state,gap)
        if phase and len(xy):
            t=(np.arange(dc.SIDE*2)+.5)/2
            field=np.ones((len(t),len(t)),complex)
            for j,(x,y) in zip(state,xy,strict=True):
                mag=.55*(p['ratio'] if j=='W' else 1)
                contrast=np.expm1(2j*np.arcsin(mag/2))
                assert abs(abs(1+contrast)-1)<1e-12 and abs(abs(contrast)-mag)<1e-12
                field+=contrast*dc.disk(t-x,t-y,p['radius'][int(j=='W')],p['k'])
            light=(abs(field)**2).reshape(dc.SIDE,2,dc.SIDE,2).mean((1,3))
        else:
            light=dc.signal(seed,state,gap)
        light=gaussian_filter(light,.60)
        for j,(background,name) in enumerate(zip(bg,dc.FIELDS)):
            rng=np.random.default_rng([seed,i,j,122])
            counts=rng.poisson(light*background*11000)+rng.normal(0,13,light.shape)
            sensor=np.clip(np.rint(counts*142/11000),0,255).astype(np.uint8)
            for window,(x,y) in zip(dc.WINDOWS,origins):
                crop=sensor[y:y+256,x:x+256].copy()
                row=dict(seed=seed,state=state,gap=gap,field=name,window=window,
                    file=f'{seed}_{state}_{gap}_{name}_{window}.png',ratio=p['ratio'],
                    xy=(xy-[x,y]).tolist(),pixels=hashlib.sha256(crop.tobytes()).hexdigest())
                yield row,crop

def roi(im, single):
    # Pixel centers at j+0.5. Equal 48x48 field about the fitted single center.
    # No access to the true coordinates, true gap, background or class.
    x,y=np.rint(np.asarray(single[1][0])-24).astype(int)
    z=cv2.copyMakeBorder(im,64,64,64,64,cv2.BORDER_REFLECT_101)
    patch=z[y+64:y+112,x+64:x+112]
    assert patch.shape==(48,48)
    return cv2.resize(patch,(128,128),interpolation=cv2.INTER_LINEAR)

def admitted(pred):
    a,b=pred['single'],pred['double']
    return bool(a and b and (a[0]>.06 or b[0]>.12))

def build(folder,subset):
    cache={}
    if subset in ['cal','C']:
        filename={'C':'confirm','cal':'controls'}[subset]
        with gzip.open(HERE.parent/'results'/(filename+'.jsonl.gz'),'rt') as f:
            cache={r['file']:r for r in map(json.loads,f)}
        assert len(cache)==(576 if subset=='cal' else 2016)
    n=0
    with gzip.open(folder/(subset+'.jsonl.gz'),'xt') as out:
        for seed in range(SETS[subset],SETS[subset]+72):
            ft=[]
            for r,im in frames(seed,subset=='P'):
                if subset=='cal' and len(r['xy'])!=1:continue
                if subset=='fit' and not r['xy']:continue
                if subset in ['C','cal']:
                    other=cache.pop(r['file'])
                    assert all(r[k]==other[k] for k in r),r['file']
                    pred=other['pred']
                else:
                    pred=infer(tr.NET,im)
                if admitted(pred):
                    patch=roi(im,pred['single'])
                    ft.append(np.concatenate([d.compute(patch).ravel() for d in HOG]))
                print(json.dumps(dict(**r,pred=pred),allow_nan=False,separators=(',',':')),file=out)
                n+=1
            np.save(folder/(str(seed)+'.npy'),np.asarray(ft,dtype=np.float32).reshape(-1,38376))
            if (seed-SETS[subset])%9==8:print(subset,seed,n,flush=True)
    assert not cache
    assert n=={'cal':576,'fit':1728,'C':2016,'P':2016}[subset]

if __name__=='__main__':
    check_code()
    tr.initialize()
    path=Path(sys.argv[1])
    path.mkdir(exist_ok=False,parents=True)
    for name in SETS:build(path,name)
