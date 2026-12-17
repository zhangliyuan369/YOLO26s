"""Post-hoc control: separate P calibration and matched-amplitude strong single disks."""
import numpy as np
import csv,gzip,json,sys,hashlib
from pathlib import Path
from scipy.ndimage import gaussian_filter
from simulate import dc, tr, infer, check_code, admitted, HERE
def sample(seed,pair,images=None):
    bg=dc.backgrounds(seed)
    for label in (['C'] if pair else ['C','W']):
        xy,origins,p=dc.geometry(seed,label,0)
        grid=(np.arange(dc.SIDE*2)+.5)/2
        val=.55*(1 if label=='C' else p['ratio'])
        contrast=np.expm1(2j*np.arcsin(val/2))
        h=dc.disk(grid-xy[0,0],grid-xy[0,1],p['radius'][int(label=='W')],p['k'])
        def signal(c):
            z=(abs(1+c*h)**2).reshape(dc.SIDE,2,dc.SIDE,2).mean((1,3))
            return gaussian_filter(z,.60)
        amp,phase=signal(-val),signal(contrast)
        for i,field in enumerate(dc.FIELDS):
            rng=np.random.default_rng([seed,dc.CASES.index((label,0)),i,122])
            mu=phase*bg[i]*11000
            counts=rng.poisson(mu)
            noise=rng.normal(0,13,phase.shape)
            channels=[('P' if pair else 'Pcal',counts)]
            if pair:
                # If the target mean is smaller, binomial thinning retains Poisson marginals.
                # Otherwise add independent Poisson increments. Readout is shared.
                target=amp*bg[i]*11000
                rng2=np.random.default_rng([seed,222,i])
                ac=rng2.binomial(counts,np.minimum(1,target/mu))+rng2.poisson(np.maximum(target-mu,0))
                channels.append(('A',ac))
            for name,n in channels:
                sensor=np.clip(np.rint((n+noise)*142/11000),0,255).astype(np.uint8)
                for window,(x,y) in zip(dc.WINDOWS,origins):
                    im=sensor[y:y+256,x:x+256].copy()
                    pix=hashlib.sha256(im.tobytes()).hexdigest()
                    if images is not None: images[pix]=im
                    if name=='P':
                        orig=lookup[pix]
                        assert orig['state']==label and int(orig['seed'])==seed
                        g,s=orig['gain'],orig['projection']
                    else:
                        z=infer(tr.NET,im)
                        g,s=(z['double'][0]-z['single'][0],z['projected']) if admitted(z) else ('','')
                    yield name,seed,label,field,window,pix,g,s

if __name__=='__main__':
    check_code()
    tr.initialize()
    results=HERE/'results'
    with gzip.open(results/'scores.csv.gz','rt') as f:
        lookup={r['pixels']:r for r in csv.DictReader(f) if r['split']=='P'}
    with gzip.open(results/'phase_check.csv.gz','xt') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['split','seed','state','background','window','pixels','gain','projection'])
        for i in range(72):
            w.writerows(sample(945000+i,False))
            w.writerows(sample(944000+i,True))
            if i%9==8:print(i+1,flush=True)
