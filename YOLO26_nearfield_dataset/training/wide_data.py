"""Dense-v5. Coherent, paired multi-cluster fields with a single propagation per image."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.fft import fft2, ifft2, fftfreq
from scipy.ndimage import gaussian_filter

from mixed_data import transmission
from pair_distance_study import PITCH, WAVELENGTH, camera

SIZE = 768
PAD = 128
SAMPLING = 3
SPLITS = {'cal':range(713000,713008),'eval':range(714000,714024)}
CONDITIONS = ((0,1.),(12,1.),(12,1.35),(20,1.),(20,1.35))


def plan(seed):
    rng = np.random.default_rng(seed)
    z = float(rng.uniform(85,135))
    centers = []
    while len(centers)<3+seed%4:
        xy = rng.uniform(64,SIZE-64,2)
        if all(np.linalg.norm(xy-other)>150 for other in centers):
            centers.append(xy)
    sources = []
    for j,xy in enumerate(centers):
        kind = 'APNBH'[(j+seed)%5]
        state = ('Sw','wSw','www','SwSw')[(seed//4+j)%4]
        a = rng.uniform(0,2*np.pi)
        b = a+rng.uniform(1.24,1.89)
        u = np.array([np.cos(a),np.sin(a)])
        v = rng.uniform(1.02,1.22)*np.array([np.cos(b),np.sin(b)])
        offsets = np.array([[0.,0.],u,v,u+v+rng.uniform(-.08,.08,2)])[:len(state)]
        offsets -= offsets.mean(0)
        for i,(symbol,d) in enumerate(zip(state,offsets,strict=True)):
            amp,p = transmission(seed*10+j,i,kind if symbol=='S' else kind.lower())
            sources.append(dict(cluster=j,family=kind,origin=xy.tolist(),offset=d.tolist(),
                                radius_um=float(rng.uniform(45,75)),angle=float(rng.uniform(0,np.pi)),
                                amp=amp,phase_rad=p))
    return z,sources


def geometry(sources,gap):
    if not gap:
        return []
    out = []
    for s in sources:
        x,y = np.array(s['origin'])+gap*np.array(s['offset'])
        out.append(dict(x=float(x),y=float(y),**{k:v for k,v in s.items() if k not in ('origin','offset')}))
    return out


def propagate(sources,z,aspect,samples=SAMPLING):
    n = (SIZE+2*PAD)*samples
    screen = np.ones((n,n),np.complex64)
    axis = ((np.arange(n)+.5)/samples-PAD)*PITCH
    for s in sources:
        x,y,r = s['x']*PITCH,s['y']*PITCH,s['radius_um']
        ix,iy = np.flatnonzero(abs(axis-x)<3*r),np.flatnonzero(abs(axis-y)<3*r)
        dx,dy = axis[ix]-x,axis[iy,None]-y
        a,b = np.cos(s['angle']),np.sin(s['angle'])
        rho = np.hypot((a*dx+b*dy)/np.sqrt(aspect),(a*dy-b*dx)*np.sqrt(aspect))
        mask = .5*(1-np.tanh((rho-r)/(.1*r)))
        screen[np.ix_(iy,ix)] *= (1-(1-s['amp'])*mask)*np.exp(1j*s['phase_rad']*mask)
    f = fftfreq(n,PITCH/samples)
    phase = np.exp(-1j*np.pi*WAVELENGTH*z*1000*f*f).astype(np.complex64)
    field = fft2(screen,overwrite_x=True)
    field *= phase[:,None]
    field *= phase
    field = ifft2(field,overwrite_x=True)
    pad = PAD*samples
    return (abs(field[pad:-pad,pad:-pad])**2).reshape(SIZE,samples,SIZE,samples).mean((1,3))


def background(seed):
    rng = np.random.default_rng([seed,511])
    bg = np.ones((SIZE,SIZE))
    for scale,contrast in ((31,.05),(4,.017)):
        a = gaussian_filter(rng.standard_normal(bg.shape),scale)
        bg += contrast*(a-a.mean())/a.std()
    return bg,rng.standard_normal(bg.shape)*(1+(seed//4)%2)


def build(folder):
    folder.mkdir(parents=True,exist_ok=False)
    checks = []
    for split,seeds in SPLITS.items():
        (folder/split).mkdir()
        with (folder/(split+'.jsonl')).open('x') as file:
            for seed in seeds:
                z,base = plan(seed)
                bg,noise = background(seed)
                for gap,aspect in CONDITIONS:
                    name = f'{seed}_{gap}_{round(aspect*100)}'
                    sources = geometry(base,gap)
                    signal = propagate(sources,z,aspect) if gap else np.ones_like(bg)
                    if split=='cal' and seed<713002 and gap==12:
                        ref = propagate(sources,z,aspect,4)
                        mask = np.abs(ref-1)>.02
                        err = np.linalg.norm((signal-ref)[mask])/np.linalg.norm((ref-1)[mask])
                        checks.append(dict(scene=name,pixels=int(mask.sum()),relative_l2=float(err)))
                    path = folder/split/(name+'.png')
                    Image.fromarray(camera(signal,bg,noise)).save(path,compress_level=3)
                    row = dict(scene=name,seed=seed,z_mm=z,gap=gap,aspect=aspect,
                               sources=sources,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                    file.write(json.dumps(row,separators=(',',':'))+'\n')
                print(split,seed,flush=True)
    (folder/'sampling.json').write_text(json.dumps(checks,indent=2))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    build(parser.parse_args().out)
