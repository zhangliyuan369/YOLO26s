"""Train on the two former dense-v1 splits only. Dense-v2 remains unseen."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from dense_audit import read
from train_yolo26_baseline import sha256, write_json

HERE = Path(__file__).resolve().parent
SEED = 20261213
EPOCHS = 32


def load(cache, name, root):
    path = root / (name.removeprefix("fit_")+'.csv')
    rows = read(path)
    with np.load(cache/(name+'.npz')) as data:
        if (data['manifest'].item() != sha256(path) or data['scenes'].tolist() != [r['scene'] for r in rows]
                or data['algorithm'].item() != sha256(HERE/'weak_features.py')
                or sum(data['counts']) != len(data['points']) or len(data['counts']) != len(rows)
                or len(data['features']) != len(data['points'])):
            raise ValueError("Feature cache does not match inputs")
        info = json.loads((HERE/'dense_v1/boxes/run.json').read_text())
        if data['detector'].item() != info['weights_sha256']:
            raise ValueError("Expected frozen 50-epoch detector")
        return rows, data['counts'], data['points'], torch.from_numpy(data['features'])


def truth(row):
    return np.array([[float(row[f'x{i+1}']), float(row[f'y{i+1}'])]
                     for i in range(int(row['count']))]).reshape(-1, 2)


def targets(xy, points):
    label = np.zeros((len(points),3), np.float32)
    if len(xy) and len(points):
        delta = xy[None] - points[:, None, :2]
        dist = np.linalg.norm(delta, axis=2)
        valid = dist.min(1) <= 3
        label[valid,0] = 1
        label[valid,1:] = delta[valid, dist.argmin(1)[valid]]
    return label


def head(channels, width=48):
    return nn.Sequential(nn.AvgPool2d(2,2,padding=1,count_include_pad=False),
                         nn.Flatten(),nn.Linear(channels*81,width),nn.SiLU(),
                         nn.Linear(width,24),nn.SiLU(),nn.Linear(24,3))


def symmetry(x, d, k, inverse=False):
    """Same orthogonal map for patch and (dx,dy) in image coordinates."""
    if inverse:
        if k & 2:
            d = d*d.new_tensor([-1,1])
        if k & 4:
            d = d*d.new_tensor([1,-1])
        return d.flip(-1) if k & 1 else d
    if k & 1:
        x, d = x.transpose(-2,-1), d.flip(-1)
    if k & 2:
        x, d = x.flip(-1), d*d.new_tensor([-1,1])
    if k & 4:
        x, d = x.flip(-2), d*d.new_tensor([1,-1])
    return x, d


@torch.inference_mode()
def predict(net, x):
    outputs = []
    for k in range(8):
        patch,_ = symmetry(x, x.new_zeros((1,2)), k)
        y = net(patch)
        offset = symmetry(None, y[:,1:], k, inverse=True)
        outputs.append(torch.cat((y[:, :1].sigmoid(), offset), dim=1))
    return torch.stack(outputs).mean(0).numpy()


def train(cache, out):
    out.mkdir(parents=True,exist_ok=False)
    features, labels = [], []
    for name in ('fit_cal','fit_eval'):
        rows, counts, points, patches = load(cache,name,HERE/'dense_v1/data')
        features.append(patches)
        parts = np.split(points,counts.cumsum()[:-1])
        labels.extend(targets(truth(r), p) for r,p in zip(rows,parts,strict=True))
    data = torch.cat(features)
    y = torch.from_numpy(np.concatenate(labels))
    record = dict(seed=SEED,epochs=EPOCHS,samples=len(y),positive=int(y[:,0].sum()),
                  torch=torch.__version__, numpy=np.__version__, models={})
    for channels, width in ((1,48),(4,48),(1,158)):
        torch.manual_seed(SEED)
        net = head(channels, width)
        optim = torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim,EPOCHS)
        gen = torch.Generator().manual_seed(SEED)
        for epoch in range(EPOCHS):
            for ids in torch.randperm(len(y),generator=gen).split(128):
                k = int(torch.randint(8,(1,),generator=gen))
                x, d = symmetry(data[ids,:channels], y[ids,1:], k)
                pred = net(x)
                ok = y[ids,0].bool()
                loss = F.binary_cross_entropy_with_logits(pred[:,0],y[ids,0])
                if ok.any():
                    loss = loss + 2*F.smooth_l1_loss(pred[ok,1:],d[ok],beta=.25)
                optim.zero_grad()
                loss.backward()
                optim.step()
            scheduler.step()
        path = out/model_file(channels,width)
        np.savez(path, **{key: v.numpy() for key,v in net.state_dict().items()})
        record['models'][path.name] = sha256(path)
        print(channels, sum(p.numel() for p in net.parameters()), flush=True)
    write_json(out/'fit.json', record)


def model_file(channels, width):
    return f'head{channels}.npz' if width == 48 else f'head{channels}_{width}.npz'


def restore(folder, channels, width=48):
    net = head(channels, width)
    with np.load(folder/model_file(channels,width)) as f:
        net.load_state_dict({k:torch.from_numpy(f[k]) for k in f.files})
    return net.eval()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    train(args.cache, args.out)
