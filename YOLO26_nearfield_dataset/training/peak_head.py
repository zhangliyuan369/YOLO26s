"""Controlled pilot of a light peak classifier and offset regressor after frozen YOLO proposals."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from peak_features import DIM
from source_families import STATES
from train_yolo26_baseline import write_json

MODES = ('ordinary', 'shuffled', 'paired')
REPEATS = (101, 202, 303)
EPOCHS = 20
GROUP_BATCH = 8


def head():
    return nn.Sequential(nn.Linear(DIM, 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 3))


def pair_indices():
    # For each mixture, remove source i and compare both anchor responses.
    pairs = []
    for k, state in enumerate(STATES[:4]):
        for i in range(2):
            other = list(state)
            other[i] = '-'
            pairs.append((k, STATES.index(''.join(other)), i, 1-i))
    return tuple(torch.tensor(v, dtype=torch.long) for v in zip(*pairs))


PAIR = pair_indices()


def consistency(output, target, shuffled=False):
    """Coordinate residuals let the shuffled negative control use unrelated geometries."""
    ab, single, gone, kept = PAIR
    prob = output[..., 0].sigmoid()
    error = output[..., 1:] - target[..., 1:]
    neg = prob[:, single, gone]
    reference = error[:, single, kept]
    if shuffled:
        neg = neg.roll(1, dims=0)
        reference = reference.roll(1, dims=0)
    rank = F.relu(.5 - prob[:, ab, gone] + neg).mean()
    drift = F.smooth_l1_loss(error[:, ab, kept], reference)
    return rank + drift


def fit(samples, labels, anchors, mode, repeat, epochs=EPOCHS):
    torch.manual_seed(repeat)
    rng = np.random.default_rng(repeat)
    net = head()
    opt = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=.01)
    losses = []
    if len(anchors) % GROUP_BATCH:
        raise ValueError('Expected full scene-group batches')
    batches = len(anchors)//GROUP_BATCH
    for epoch in range(epochs):
        records = []
        order = np.array_split(rng.permutation(len(samples)), batches)
        group_order = rng.permutation(len(anchors)).reshape(batches, GROUP_BATCH)
        for indices, group in zip(order, group_order, strict=True):
            aligned = anchors[group]
            a = aligned.reshape(-1, DIM+3)
            x = torch.cat([samples[indices], a[:, :DIM]])
            y = torch.cat([labels[indices], a[:, DIM:]])
            pred = net(x)
            positives = y[:, 0].bool()
            cls = F.binary_cross_entropy_with_logits(pred[:, 0], y[:, 0])
            loc = F.smooth_l1_loss(pred[positives, 1:], y[positives, 1:])
            loss = cls + loc
            if mode != 'ordinary':
                view = pred[-len(a):].reshape(*aligned.shape[:3], 3)
                loss = loss + .5*consistency(view, aligned[..., DIM:], mode == 'shuffled')
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            records.append(loss.detach().item())
        losses.append(float(np.mean(records)))
    if not np.isfinite(losses).all():
        raise ValueError('Non-finite training loss')
    return net.eval(), losses


def train(cache, out):
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    with np.load(cache/'train.npz') as data:
        samples, labels, anchors = [torch.from_numpy(data[k]) for k in ('samples','labels','anchors')]
        weights = data['weights'].item()
    record = dict(weights_sha256=weights, epochs=EPOCHS, repeats=REPEATS, modes=MODES,
                  torch=str(torch.__version__), candidates=len(samples), groups=len(anchors),
                  parameters=sum(p.numel() for p in head().parameters()), losses={})
    for repeat in REPEATS:
        for mode in MODES:
            name = f'{mode}_{repeat}'
            net, history = fit(samples, labels, anchors, mode, repeat)
            torch.save(net.state_dict(), out/f'{name}.pt')
            record['losses'][name] = history
            print(name, 'first & final loss', history[0], history[-1], flush=True)
    write_json(out/'training.json', record)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    train(args.cache, args.out)
