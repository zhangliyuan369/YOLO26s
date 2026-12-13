"""Dense-v4 paired transmission controls with disjoint geometry seeds."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from dense_dataset import SAMPLES, scene_id
from dense_detect import detect
from evaluate_baseline import save_csv
from joint_data import layout
from pair_distance_study import PITCH, SIZE, camera, scatter, WAVELENGTH
from train_yolo26_baseline import sha256, write_json

SEEDS = {'cal': range(613000,613012), 'eval': range(614000,614024)}
FAMILIES = 'APNBH'
VERSION = 'dense-v4'


def depths(seed):
    rng = np.random.default_rng([seed, 412])
    return int(rng.integers(84,103)), int(rng.integers(118,139))


def design(seed):
    for noise in (1,3,8):
        yield 0, noise, 'empty'
    for z in depths(seed):
        for family in FAMILIES:
            weak = family.lower()
            for state in (family,weak):
                yield z,0,state
            for gap in (12,20):
                for state in (family+weak,weak+family+weak,weak*3,(family+weak)*2):
                    yield z,gap,state


SPEC = dict(seeds_by_split=SEEDS,version=VERSION,cases=design)


def transmission(seed, i, symbol):
    """Return amplitude transmission and signed phase (radians)."""
    a,p = (.45,.35) if symbol.isupper() else (.80,.20)
    family = symbol.upper()
    if family=='H':
        rng = np.random.default_rng([seed,i,431])
        # One pure phase, one absorber and up to two mixed screens in random order.
        kind = np.random.default_rng([seed,432]).permutation(['P','A','B','B'])[i]
        a = 1-(1-a)*rng.uniform(.65,1.15)
        p = p*rng.uniform(.65,1.15)*rng.choice([-1.,1.])
        family = kind
    return {'A':(a,0.),'P':(1.,p),'N':(1.,-p),'B':(a,p)}[family]


def render(folder, split, seed):
    origin, offsets, radii, bg, noise, scale = layout(seed)
    axis = (np.arange(SIZE*SAMPLES)+.5)/SAMPLES
    radial = np.arange(0, SIZE*PITCH*1.5, 2.)
    # Interpolate the same radial table at every gap; retain the coherent field.
    rows, fields = [], {}
    last = None
    for z, gap, state in design(seed):
        if (z,state[0].upper())!=last:
            fields.clear()
        last = z,state[0].upper()
        n = 0 if state=='empty' else len(state)
        name = scene_id(seed,z,gap,state)
        level = scale if n else gap
        row = dict(scene=name,split=split,seed=seed,z_mm=z,gap_px=gap,state=state,
                   family=state[0].upper() if n else 'empty',noise_scale=level,count=n)
        xy = origin+gap*offsets
        field = np.ones((len(axis),len(axis)),complex)
        for i in range(4):
            values = ('',)*5
            if i<n:
                x,y = xy[i]
                a,p = transmission(seed,i,state[i])
                values = x,y,radii[i],a,p
                key = (i,a,p,gap if i else 0)
                if key not in fields:
                    r = PITCH*np.hypot(axis-x,axis[:,None]-y)
                    lz = WAVELENGTH*z*1000
                    table = scatter(radial,radii[i],a,p,z)*np.exp(-1j*np.pi*radial**2/lz)
                    fields[key] = np.interp(r,radial,table)*np.exp(1j*np.pi*r*r/lz)
                field += fields[key]
            for k,v in zip(('x','y','radius_um','amp','phase_rad'),values,strict=True):
                row[f'{k}{i+1}'] = v
        intensity = (abs(field)**2).reshape(SIZE,SAMPLES,SIZE,SAMPLES).mean((1,3))
        gray = camera(intensity,bg,noise if n else noise*(level/scale))
        path = folder/(name+'.png')
        Image.fromarray(gray).save(path,compress_level=3)
        row['sha256'] = sha256(path)
        rows.append(row)
    return rows


def build(root, workers):
    root.mkdir(parents=True,exist_ok=False)
    for split,seeds in SEEDS.items():
        folder = root/split
        folder.mkdir()
        rows = []
        with ThreadPoolExecutor(workers) as pool:
            for batch in pool.map(lambda seed: render(folder,split,seed),seeds):
                rows.extend(batch)
                print(split,len(rows),flush=True)
        save_csv(root/f'{split}.csv',rows)
    write_json(root/'dataset.json',dict(version=VERSION,samples_per_axis=SAMPLES,
               splits={s:sha256(root/f'{s}.csv') for s in SEEDS}))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data',type=Path)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--weights',type=Path)
    parser.add_argument('--boxes',type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    if args.weights and args.boxes:
        detect(args.data,args.weights,args.boxes,'cpu',**SPEC)
    elif args.weights or args.boxes:
        parser.error('Specify both --weights and --boxes')
    else:
        build(args.data,args.workers)
