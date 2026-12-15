"""Dense-v10. Each edge/interior pair consists of two windows of ONE camera exposure."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.fft import fft2, ifft2, fftfreq
from scipy.ndimage import gaussian_filter

SEEDS = range(911000, 911040)
GAPS = (6, 8, 10, 12)
SHAPES = ('circle', 'ellipse')
FIELDS = ('smooth', 'texture')
WINDOWS = ('inside', 'edge')
SIDE = 384
PITCH = 16.
WAVELENGTH = .351


def wave(xy, radii, state, theta, z, aspect, samples=3):
    """Padded Fresnel transfer, complex soft apertures, square detector integration."""
    n = (SIDE+128)*samples
    screen = np.ones((n,n), np.complex64)
    axis = ((np.arange(n)+.5)/samples-64)*PITCH
    for (x,y),radius,s,angle in zip(xy,radii,state,theta,strict=True):
        ix = np.flatnonzero(abs(axis-x*PITCH)<3*radius)
        iy = np.flatnonzero(abs(axis-y*PITCH)<3*radius)
        dx,dy = axis[ix]-x*PITCH,axis[iy,None]-y*PITCH
        a,b = np.cos(angle),np.sin(angle)
        rho = np.hypot((a*dx+b*dy)/np.sqrt(aspect),(a*dy-b*dx)*np.sqrt(aspect))
        mask = .5*(1-np.tanh((rho-radius)/(.1*radius)))
        amp,phase = (.45,.35) if s=='C' else (.8,.2)
        screen[np.ix_(iy,ix)] *= (1-(1-amp)*mask)*np.exp(1j*phase*mask)
    phase = np.exp(-1j*np.pi*WAVELENGTH*z*1000*fftfreq(n,PITCH/samples)**2).astype(np.complex64)
    field = ifft2(fft2(screen)*phase[:,None]*phase)
    area = field[64*samples:-64*samples,64*samples:-64*samples]
    return (abs(area)**2).reshape(SIDE,samples,SIDE,samples).mean((1,3))


def design(seed):
    rng = np.random.default_rng(seed)
    axis,sign = seed%2, (1 if seed%4<2 else -1)
    angle = rng.uniform(0,2*np.pi)
    direction = np.array([np.cos(angle),np.sin(angle)])
    mid = rng.uniform(98,158,2)
    depth = rng.uniform(3,6)+6*abs(direction[axis])
    mid[axis] = 128+depth if sign==1 else 256-depth
    origins = np.zeros((2,2),int)
    origins[:,axis] = [0,128] if sign==1 else [128,0]
    return (mid,direction,origins,rng.uniform(34,43,2),rng.uniform(0,np.pi,2),rng.uniform(85,132))


def fields(seed):
    rng = np.random.default_rng([seed,10])
    y,x = np.indices((SIDE,SIDE))
    bg = np.ones_like(x,float)
    for scale,amp in ((31,.05),(4,.017)):
        layer = gaussian_filter(rng.normal(size=x.shape),scale)
        bg += amp*(layer-layer.mean())/layer.std()
    striped = bg.copy()
    for strength in (.042,.035,.025,.025):
        a = rng.uniform(0,np.pi)
        u,v = x*np.cos(a)+y*np.sin(a),y*np.cos(a)-x*np.sin(a)
        striped *= 1+strength*np.cos(rng.uniform(.39,.78)*u+rng.uniform(-.001,.001)*v*v+rng.uniform(0,6.28))
    return (bg,striped),rng.normal(size=x.shape)


def frames(seed):
    mid,direction,origins,radii,theta,z = design(seed)
    backgrounds,noise = fields(seed)
    def expose(shape,state,gap,xy,signal):
        blurred = gaussian_filter(signal,.70)
        for name,bg in zip(FIELDS,backgrounds,strict=True):
            light = blurred*bg
            sigma = np.sqrt(np.maximum(light,0)*25000+144)/25000
            sensor = np.rint(np.clip((light+1.45*sigma*noise)/1.8,0,1)*255).astype(np.uint8)
            for region,(x,y) in zip(WINDOWS,origins,strict=True):
                crop = sensor[y:y+256,x:x+256].copy()
                file = f'{seed}_{shape}_{state}_{gap}_{name}_{region}.png'
                row = dict(seed=seed,shape=shape,state=state,gap=gap,field=name,window=region,
                           origin=[int(x),int(y)],xy=(xy-[x,y]).tolist(),file=file,
                           pixels=hashlib.sha256(crop.tobytes()).hexdigest())
                yield row,crop
    yield from expose('none','empty',0,np.empty((0,2)),np.ones((SIDE,SIDE)))
    for shape,aspect in zip(SHAPES,[1.,1.6],strict=True):
        for state,gap in [('C',0),('W',0)]+[('CW',g) for g in GAPS]:
            ids = [0,1] if gap else [int(state=='W')]
            xy = mid+(np.array(ids)[:,None]-.5)*gap*direction
            img = wave(xy,radii[ids],state,theta[ids],z,aspect)
            yield from expose(shape,state,gap,xy,img)


def validate(row):
    xy = np.asarray(row['xy']).reshape(-1,2)
    if not len(xy):
        return
    margin = np.minimum(xy,256-xy).min()
    if row['window']=='inside':
        assert margin>=80, row
    else:
        assert 2.99<=margin<=12.01, row
        axis = row['seed']%2
        depth = xy[:,axis] if row['seed']%4<2 else 256-xy[:,axis]
        assert depth.max()<=18.01, row


def overlap(inside,a,edge,b):
    u,v = np.array(inside['origin']),np.array(edge['origin'])
    assert np.linalg.norm(u-v)==128 and np.all((u-v)%2==0)
    if inside['xy']:
        np.testing.assert_allclose(np.array(inside['xy'])+u,np.array(edge['xy'])+v,rtol=0,atol=1e-9)
    left,top = np.maximum(u,v)
    right,bottom = np.minimum(u,v)+256
    def crop(im,origin):
        x,y = origin
        return im[top-y:bottom-y,left-x:right-x]
    assert np.array_equal(crop(a,u),crop(b,v))


def save(job):
    folder,seed = job
    rows = []
    inside = None
    for row,crop in frames(seed):
        validate(row)
        if row['window']=='inside':
            inside = row,crop
        else:
            overlap(*inside,row,crop)
        Image.fromarray(crop).save(folder/row['file'], compress_level=3)
        rows.append(row)
    return rows


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('--workers', type=int, default=4)
    args = p.parse_args()
    args.folder.mkdir(parents=True,exist_ok=False)
    with ProcessPoolExecutor(args.workers) as pool, (args.folder/'test.jsonl').open('x') as f:
        for rows in pool.map(save,[(args.folder,s) for s in SEEDS]):
            for r in rows:
                print(json.dumps(r,separators=(',',':')),file=f)
            print(rows[0]['seed'],flush=True)
