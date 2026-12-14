"""New equal-energy count experiment. Direct Fresnel quadrature, independent of FFT labels."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from fringe_fit import compete, maps, select
from fringe_modes import modes
from fringe_net import load
from fringe_run import RELEASE, digest, read
from nearfield_data import textures
from pair_distance_study import camera

FRESH = range(875000, 875064)
CUES = ('gain', 'camera2', 'net2', 'net4ratio')
HEADER = ['seed','gap','state','count','x','y','mid_error', *CUES]


def direct(mid, positions, r, angles, ratio, k, weak, sampling=6):
    """Separable midpoint integration of a compact transmission perturbation, in pixels."""
    u = (np.arange(28*sampling)+.5)/sampling - 14
    y, x = np.meshgrid(u,u,indexing='ij')
    screen = np.ones_like(x, dtype=complex)
    for (px,py), theta in zip(positions,angles,strict=True):
        dx, dy = x-px, y-py
        a, b = np.cos(theta), np.sin(theta)
        rho = np.hypot((dx*a+dy*b)/np.sqrt(ratio),(dy*a-dx*b)*np.sqrt(ratio))
        mask = .5*(1-np.tanh((rho-r)/(.1*r)))
        amp, phase = (.80, .20) if weak else (.45, .35)
        screen *= (1-(1-amp)*mask)*np.exp(1j*phase*mask)
    # Two detector sub-samples per dimension. No periodic continuation.
    detector = (np.arange(512)+.5)/2
    def kernel(origin):
        return np.exp(1j*k*(detector[:,None]-origin-u)**2)
    field = 1 + k/(1j*np.pi*sampling**2) * (kernel(mid[1]) @ (screen-1) @ kernel(mid[0]).T)
    return (abs(field)**2).reshape(256,2,256,2).mean((1,3))


def unseen(seed):
    rng = np.random.default_rng(seed)
    mid = rng.uniform(58,198,2)
    r = rng.uniform(2.23,2.64)
    k = rng.uniform(.0175,.0265)
    angle, orient = rng.uniform(0,np.pi,2)
    gap = (6,8,10,12)[seed%4]
    ratio = rng.uniform(1.30,1.80)
    d = gap/2*np.array([np.cos(angle),np.sin(angle)])
    ell = direct(mid, [[0.,0.]], r, [orient], ratio, k, False)-1
    pair = direct(mid, [-d,d], r, [0.,0.], 1., k, True)-1
    ell *= np.linalg.norm(pair)/np.linalg.norm(ell)
    np.testing.assert_allclose(np.linalg.norm(pair),np.linalg.norm(ell),rtol=1e-9)
    fields, noise, _ = textures(seed)
    for name, signal in [('C',ell),('WW',pair)]:
        assert signal.min()>-1
        yield gap,name,mid,camera(1+signal,fields['fixed'][0],noise)


def cues(net, image, costs):
    """Only image and model inputs. Use the same estimated origin for every cue."""
    f, _ = maps(net,image)
    fits = compete(f)
    pred = select(fits,*costs)
    score = {}
    for n in (1,2):
        score[n] = max([row['gain']-n*costs[1]*(row['shape']=='ellipse')
                        for row in fits if len(row['xy'])==n], default=0.)
    # The centroid of fringe power does not require accepting a one- or two-source fit.
    power = f.astype(float)**2
    _, _, _, (x, y) = cv2.minMaxLoc(cv2.GaussianBlur(power,(0,0),8))
    yy, xx = np.mgrid[:256,:256]+.5
    center = np.array([x+.5,y+.5])
    for _ in range(3):
        w = power * ((xx-center[0])**2+(yy-center[1])**2<20**2)
        if w.sum()>0:
            center = np.array([(w*xx).sum(),(w*yy).sum()])/w.sum()
    a2, _ = modes(image/140.-1, center)
    b2, b4 = modes(f,center)
    return [len(pred['xy']), *center, score[2]-score[1], a2, b2, b4/max(b2+b4,1e-12)]


def collect(net, data, out):
    lock = json.loads((RELEASE/'results/lock.json').read_text())
    assert digest(RELEASE/'fringe.npz')==lock['weights']
    assert digest(data/'balanced.jsonl')==lock['data']['balanced']
    records = list(map(json.loads,(data/'balanced.jsonl').read_text().splitlines()))
    def row(seed,gap,state,mid,image):
        count,x,y,*values = cues(net,image,lock['costs']['joint'])
        return [seed,gap,state,count,x,y,float(np.linalg.norm(mid-[x,y])),*values]
    out.mkdir(exist_ok=False,parents=True)
    with (out/'discovery.csv').open('x',newline='') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow(HEADER)
        for r in records:
            w.writerow(row(r['seed'],r['gap'],r['state'],np.mean(r['xy'],axis=0),read(data,r)))
    thresholds = calibrate(out/'discovery.csv')
    stamp = dict(thresholds=thresholds, script=digest(Path(__file__)),
                 discovery=digest(out/'discovery.csv'),base=digest(RELEASE/'results/lock.json'),
                 modes=digest(Path(__file__).with_name('fringe_modes.py')))
    (out/'protocol.json').write_text(json.dumps(stamp,indent=2))
    print('locked', thresholds)
    with (out/'direct.csv').open('x',newline='') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow(HEADER)
        for seed in FRESH:
            for gap,state,mid,image in unseen(seed):
                w.writerow(row(seed,gap,state,mid,image))


def table(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def calibrate(path):
    rows = table(path)
    assert len(rows)==192
    thresholds = {}
    for cue in CUES:
        values = np.array([float(r[cue]) for r in rows])
        ordered = np.unique(values)
        # Maximize accuracy, including direction choice, on discovery only.
        opts = [(int(((s*values > s*t)==np.array([r['state']=='WW' for r in rows])).sum()),s,float(t))
                for t in (ordered[1:]+ordered[:-1])*.5 for s in (1,-1)]
        thresholds[cue] = max(opts)
    return thresholds


def report(out):
    lock = json.loads((out/'protocol.json').read_text())
    assert lock['script']==digest(Path(__file__)) and lock['discovery']==digest(out/'discovery.csv')
    assert lock['base']==digest(RELEASE/'results/lock.json')
    assert lock['modes']==digest(Path(__file__).with_name('fringe_modes.py'))
    assert lock['thresholds']=={k:list(v) for k,v in calibrate(out/'discovery.csv').items()}
    rows = table(out/'direct.csv')
    assert [(int(r['seed']),r['state']) for r in rows]==[(s,k) for s in FRESH for k in ('C','WW')]
    assert all(int(r['gap'])==(6,8,10,12)[int(r['seed'])%4] for r in rows)
    y = np.array([1+int(r['state']=='WW') for r in rows])
    print('midpoint error median/p95', np.percentile([float(r['mid_error']) for r in rows],[50,95]))
    scores = {}
    for cue in ('count', *CUES):
        x = np.array([float(r[cue]) for r in rows])
        if cue!='count':
            _,s,t = lock['thresholds'][cue]
            x = 1+(s*x>s*t)
        ok = (x==y).reshape(-1, 2)
        scores[cue] = ok.mean(1)
        print(cue,'single/pair',ok.sum(0),'total',ok.sum(),'by gap',ok.reshape(16,4,2).sum((0,2)))
    for key in ('count','gain','camera2'):
        delta = scores['net2']-scores[key]
        boot = np.random.default_rng(875).choice(delta,(10000,len(delta))).mean(1)
        print('net2 minus',key,100*delta.mean(),np.percentile(boot*100,[2.5,97.5]))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path)
    p.add_argument('--out',type=Path,default=RELEASE/'transfer')
    args = p.parse_args()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    with threadpool_limits(limits=1):
        if args.data:
            collect(load(RELEASE/'fringe.npz'),args.data,args.out)
        report(args.out)
