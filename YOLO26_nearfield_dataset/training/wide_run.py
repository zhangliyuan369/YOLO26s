"""Time the two proposal methods and two envelope models on the same frames."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image
import torch
from threadpoolctl import threadpool_limits
import ultralytics
from ultralytics import YOLO

from evaluate_baseline import CLASSES
from wide_data import CONDITIONS, SIZE, SPLITS
from wide_fit import optical, regions, resolve

HERE = Path(__file__).resolve().parent
CUT = json.loads((HERE/'dense_v4/results/lock.json').read_text())['thresholds']['rescue']


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def signature(data,weights):
    paths = ['wide_run.py','wide_data.py','wide_fit.py','mixed_fit.py','joint_fit.py',
             'mixed_data.py','pair_distance_study.py','dense_v4/results/lock.json']
    return dict(files={k:digest(HERE/k) for k in paths},
                data={s:digest(data/(s+'.jsonl')) for s in SPLITS},
                weights=digest(weights),threshold=CUT,torch=torch.__version__,
                ultralytics=ultralytics.__version__,opencv=cv2.__version__,numpy=np.__version__,
                threads=1,device='cpu')


def load(weights):
    expected = json.loads((HERE/'dense_v1/boxes/run.json').read_text())['weights_sha256']
    if digest(weights)!=expected:
        raise ValueError('Use the original trained YOLO26s best.pt')
    model = YOLO(str(weights))
    if model.names!=dict(enumerate(CLASSES)):
        raise ValueError('Wrong classes')
    # CPU device selection in Ultralytics 8.4.12 resets the PyTorch thread count.
    model.add_callback('on_predict_start',one_thread)
    return model


def one_thread(_predictor):
    if torch.get_num_threads()!=1:
        torch.set_num_threads(1)


def boxes(gray,model):
    result = model.predict(np.repeat(gray[:,:,None],3,axis=2),imgsz=SIZE,rect=False,
                           device='cpu',half=False,conf=.001,max_det=300,verbose=False)[0]
    return [[*b,s] for *b,s,c in result.boxes.data.tolist() if int(c)==0 and s>=.25]


def benchmark(gray,model,index):
    row = {}
    # Alternate order and reuse each proposal pass for the two matched refinements.
    for mode in (('opt','yolo') if index%2 else ('yolo','opt')):
        t = perf_counter()
        if mode=='opt':
            anchors = optical(gray)
        else:
            row['boxes'] = boxes(gray,model)
            anchors = regions(row['boxes'])
        row[mode] = dict(anchors=anchors,ms=1000*(perf_counter()-t))
        for shape in (('circle','ellipse') if index%4<2 else ('ellipse','circle')):
            start = perf_counter()
            pts = resolve(gray,anchors,shape=='ellipse')
            accepted = [[x,y] for x,y,s in pts if s>=CUT]
            row[mode+'_'+shape] = dict(xy=accepted,fit_ms=1000*(perf_counter()-start))
    if torch.get_num_threads()!=1 or cv2.getNumThreads()!=1:
        raise RuntimeError('Timing requires one CPU thread')
    return row


def run(data,weights,out,split):
    lock = out/'lock.json'
    stamp = signature(data,weights)
    if split=='cal':
        out.mkdir(parents=True,exist_ok=False)
        lock.write_text(json.dumps(stamp,indent=2))
    elif json.loads(lock.read_text())!=stamp or not (out/'cal.jsonl.gz').exists():
        raise ValueError('Missing or different development run')
    rows = list(map(json.loads,(data/(split+'.jsonl')).read_text().splitlines()))
    expected = [f'{s}_{gap}_{round(a*100)}' for s in SPLITS[split] for gap,a in CONDITIONS]
    if [r['scene'] for r in rows]!=expected:
        raise ValueError('Wrong scenes')
    model = load(weights)
    warm = np.asarray(Image.open(data/'cal'/(str(SPLITS['cal'][0])+'_12_100.png')))
    for i in range(2):
        benchmark(warm,model,i)
    with gzip.open(out/(split+'.jsonl.gz'),'xt') as f:
        for i,row in enumerate(rows):
            path = data/split/(row['scene']+'.png')
            if digest(path)!=row['sha256']:
                raise ValueError(path)
            with Image.open(path) as im:
                gray = np.asarray(im)
            if gray.shape!=(SIZE,SIZE) or gray.dtype!=np.uint8:
                raise ValueError('Expected native uint8 frame')
            record = benchmark(gray,model,i)
            f.write(json.dumps(dict(scene=row['scene'],**record),allow_nan=False,separators=(',',':'))+'\n')
            if i==0 or (i+1)%10==0:
                print(split,i+1,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split',choices=list(SPLITS))
    for k in ('data','out','weights'):
        parser.add_argument('--'+k,type=Path,required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        run(args.data,args.weights,args.out,args.split)
