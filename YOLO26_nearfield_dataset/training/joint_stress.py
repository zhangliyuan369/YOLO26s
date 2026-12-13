"""Paired circular/elliptical FFT controls, frozen detector and thresholds."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.fft import fft2, ifft2, fftfreq
from threadpoolctl import threadpool_limits
from ultralytics import YOLO

from evaluate_baseline import CLASSES, CONF, save_csv
from joint_data import layout
from joint_fit import proposals
from joint_run import gate
from pair_distance_study import SIZE, PITCH, WAVELENGTH, camera
from dense_score import measure
from weak_head import HERE
from weak_predict import locate
from train_yolo26_baseline import sha256


def render(xy, radii, state, theta, z_mm, aspect, samples=4, *, phase_only=False):
    """Periodic Fresnel transfer on a padded grid. Both shapes have the same area."""
    n = (SIZE+128)*samples
    screen = np.ones((n,n),np.complex64)
    axis = ((np.arange(n)+.5)/samples-64)*PITCH
    for (x,y),r,s,angle in zip(xy,radii,state,theta,strict=True):
        # Soft edges decay exponentially. Only rasterize the local screen.
        ix = np.flatnonzero(abs(axis-x*PITCH) < 3*r)
        iy = np.flatnonzero(abs(axis-y*PITCH) < 3*r)
        dx,dy = axis[ix]-x*PITCH,axis[iy,None]-y*PITCH
        a,b = np.cos(angle),np.sin(angle)
        rho = np.hypot((a*dx+b*dy)/np.sqrt(aspect), (a*dy-b*dx)*np.sqrt(aspect))
        mask = .5*(1-np.tanh((rho-r)/(.1*r)))
        amp,phase = (.45,.35) if s=='C' else (.8,.2)
        if phase_only:
            amp = 1.0
        screen[np.ix_(iy,ix)] *= (1-(1-amp)*mask)*np.exp(1j*phase*mask)
    f = fftfreq(n,PITCH/samples)
    phase = np.exp(-1j*np.pi*WAVELENGTH*z_mm*1000*f*f).astype(np.complex64)
    field = ifft2(fft2(screen)*phase[:,None]*phase)
    mid = field[64*samples:-64*samples,64*samples:-64*samples]
    return (abs(mid)**2).reshape(SIZE,samples,SIZE,samples).mean((1,3))


def stress(weights, out, phase_only=False):
    if out.exists():
        raise FileExistsError(out)
    if sha256(weights)!=json.loads((HERE/'dense_v1/boxes/run.json').read_text())['weights_sha256']:
        raise ValueError('Use the same frozen weights')
    model=YOLO(str(weights))
    if model.names!=dict(enumerate(CLASSES)):
        raise ValueError('Wrong classes')
    lock=json.loads((HERE/'dense_v3/results/lock.json').read_text())
    if sha256(HERE/'joint_fit.py') != lock['inputs']['joint_fit.py']:
        raise ValueError('Changed fit')
    rows=[]
    for seed in range(515000,515012):
        origin, offsets, radii, bg, noise, _ = layout(seed)
        rng = np.random.default_rng([seed,311])
        theta = rng.uniform(0,np.pi,4)
        z = rng.uniform(85,135)
        images, cases = [], []
        for gap in (14,20):
            for state in ('CWC','WCW','CWCW','WCCW'):
                count = len(state)
                xy = origin + offsets[:count]*gap
                for aspect in (1.,1.35):
                    im=render(xy, radii[:count], state, theta[:count], z, aspect, phase_only=phase_only)
                    images.append(camera(im,bg,noise))
                    cases.append((gap,state,aspect,xy))
        results=model.predict([np.repeat(g[:,:,None],3,axis=2) for g in images],
                              imgsz=SIZE,device='cpu',half=False,rect=False,conf=.001,max_det=300,verbose=False)
        for gray,(gap,state,aspect,xy),result in zip(images,cases,results,strict=True):
            boxes=[[ *box,score] for *box,score,cls in result.boxes.data.tolist()
                   if int(cls)==0 and score>=CONF]
            initial=[c[:2] for c in locate(gray,boxes)]
            all_pos=proposals(gray,boxes,initial)
            modes = ('v2','coherent','amplitude','corrected') if phase_only else ('v2','coherent','corrected')
            for mode in modes:
                pts=gate(all_pos,mode,lock['thresholds'].get(mode))
                metrics=measure(xy,[[*p,1] for p in pts])
                metrics.pop('errors')
                if phase_only:
                    metrics.update(boxes=len(boxes), phase_only=True)
                rows.append(dict(seed=seed,z_mm=z,gap=gap,state=state,aspect=aspect,method=mode,
                                 **metrics,truth=json.dumps(xy.tolist()),positions=json.dumps(pts)))
        print(seed,flush=True)
    save_csv(out,rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--phase-only',action='store_true',help='Set both amplitude transmissions to one')
    args=p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    with threadpool_limits(limits=1):
        stress(args.weights,args.out,args.phase_only)
