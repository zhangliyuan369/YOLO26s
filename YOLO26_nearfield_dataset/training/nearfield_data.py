"""Dense-v6 paired synthetic near-field crops. No facility images or calibrated parameters."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from joint_stress import render
from pair_distance_study import SIZE, camera, noise_draws

SPLITS = {'dev':range(813000,813008),'eval':range(814000,814032)}
GAPS = (6,8,10,12)
BACKGROUNDS = ('smooth','fixed','shift')


def setup(seed):
    rng = np.random.default_rng(seed)
    index = seed%4
    theta = np.pi/2 + index*np.pi/2 + rng.uniform(-.19,.19)
    direction = np.array([np.cos(theta),np.sin(theta)])
    inside = rng.uniform(94,162,2)
    edge = inside.copy()
    margin = rng.uniform(4,9)
    edge[index%2] = margin if index<2 else SIZE-margin
    return (inside, edge, direction, rng.uniform(36,44,2), rng.uniform(-np.pi,np.pi,2),
            float(rng.uniform(85,132)), (1.,1.35)[(seed//4)%2])


def scenes(seed):
    inside,edge,direction,radii,angles,z,aspect = setup(seed)
    yield 'empty',0,'none',[],np.ones((SIZE,SIZE))
    for region,mid in [('interior',inside),('border',edge)]:
        for state,gap in [('C',0),('W',0)]+[('CW',g) for g in GAPS]:
            ids = [0] if state=='C' else [1] if state=='W' else [0,1]
            xy = mid+(np.array(ids)[:,None]-.5)*gap*direction
            intensity = render(xy,radii[ids],state,angles[ids],z,aspect,samples=4)
            yield state,gap,region,xy.tolist(),intensity


def textures(seed):
    rng = np.random.default_rng([seed,610])
    bg,noise = noise_draws(rng)
    ref_noise = rng.standard_normal(bg.shape)
    y,x = np.indices(bg.shape)
    phi = rng.uniform(0,2*np.pi)
    u = x*np.cos(phi)+y*np.sin(phi)
    v = y*np.cos(phi)-x*np.sin(phi)
    ripple = 1+.042*np.cos(u*.39+v**2*.0003)+.025*np.sin(v*.77)
    fixed = bg*ripple
    # Synthetic photometric distractors. These do not represent labeled defects.
    for _ in range(7):
        px,py = rng.uniform(18,238,2)
        fixed *= 1-rng.uniform(.09,.24)*np.exp(-((x-px)**2+(y-py)**2)/(2*rng.uniform(2,5)**2))
    fixed *= 1-.18*np.exp(-.5*((u-np.median(u)-24)/1.3)**2)
    shifted = cv2.warpAffine(fixed,np.float32([[1,0,1.5],[0,1,-1]]),bg.shape,
                             borderMode=cv2.BORDER_REFLECT_101)
    return dict(smooth=(bg,bg),fixed=(fixed,fixed),shift=(fixed,shifted)),noise,ref_noise


def save(folder,name,array):
    path = folder/(name+'.png')
    Image.fromarray(array).save(path,compress_level=3)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(out):
    out.mkdir(parents=True,exist_ok=False)
    for split,seeds in SPLITS.items():
        folder = out/split
        folder.mkdir()
        with (out/(split+'.jsonl')).open('x') as f:
            for seed in seeds:
                fields,noise,ref_noise = textures(seed)
                _,_,_,radii,angle,z,aspect = setup(seed)
                refs = {}
                for bg in BACKGROUNDS:
                    name = f'{seed}_{bg}_ref'
                    refs[bg] = name,save(folder,name,camera(np.ones_like(noise),fields[bg][1],ref_noise))
                for state,gap,region,xy,signal in scenes(seed):
                    for bg in ('smooth','fixed'):
                        name = f'{seed}_{bg}_{region}_{gap}_{state}'
                        sha = save(folder,name,camera(signal,fields[bg][0],noise))
                        # Fixed and shifted-reference conditions share the very same query file.
                        for cond in (('smooth',) if bg=='smooth' else ('fixed','shift')):
                            row = dict(key=f'{name}_{cond}',query=name,ref=refs[cond][0],sha256=sha,
                                       ref_sha256=refs[cond][1],seed=seed,background=cond,region=region,
                                       gap=gap,state=state,xy=xy,z_mm=z,aspect=aspect,
                                       radius_um=radii.tolist(),angle_rad=angle.tolist())
                            f.write(json.dumps(row,separators=(',',':'))+'\n')
                print(split,seed,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    build(parser.parse_args().out)
