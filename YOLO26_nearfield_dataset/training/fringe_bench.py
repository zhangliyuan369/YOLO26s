"""FP32 single-frame wall clock and resident CNN-only latency. No disk I/O in timed loops."""
import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from fringe_fit import compete, maps
from fringe_net import contrast, load
from fringe_run import RELEASE, choose, digest, read
from joint_audit import matched


def stats(values):
    return dict(median_ms=float(np.median(values)), p95_ms=float(np.percentile(values, 95)))


@torch.inference_mode()
def benchmark(folder, device, warmup, reps):
    is_cuda = device.startswith('cuda')
    if is_cuda and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. Use --device cpu for a separate CPU baseline.')
    if is_cuda:
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    lock = json.loads((RELEASE/'results/lock.json').read_text())
    weights = RELEASE/'fringe.npz'
    if digest(weights) != lock['weights'] or digest(folder/'test.jsonl') != lock['data']['test']:
        raise ValueError('Unexpected weights or test manifest')
    for k, v in lock['code'].items():
        if digest(RELEASE.parent/k) != v:
            raise ValueError(k)
    net = load(weights, device)
    rows = list(map(json.loads, (folder/'test.jsonl').read_text().splitlines()))
    images = [read(folder, r) for r in rows]
    tensors = [torch.from_numpy(contrast(a))[None, None].to(device) for a in images]

    def full(image):
        f, _ = maps(net, image)
        return choose({'cnn': compete(f)}, 'joint', lock['costs']['joint'])

    def measure(fn, arg):
        if is_cuda:
            torch.cuda.synchronize(device)
        start = time.perf_counter_ns()
        result = fn(arg)
        if is_cuda:
            torch.cuda.synchronize(device)
        return result, (time.perf_counter_ns()-start)*1e-6

    for i in range(warmup):
        full(images[i % len(images)])
    cnn, total = [], []
    hits = [0, 0, 0]
    for j in range(reps):
        for r, a, x in zip(rows, images, tensors, strict=True):
            _, ms = measure(net, x)
            cnn.append(ms)
            pred, ms = measure(full, a)
            total.append(ms)
            if j == 0:
                hits[len(r['xy'])] += matched(np.array(r['xy']).reshape(-1, 2), pred)[0]['exact1']
    return dict(device=device, gpu=torch.cuda.get_device_name(device) if is_cuda else None,
                torch=torch.__version__, cuda=torch.version.cuda, weights=lock['weights'],
                test=lock['data']['test'], reps=reps, warmup=warmup, batch=1, frames=len(images),
                samples=len(total), cpu_threads=1, precision='float32', exact1_by_count=hits,
                resident_cnn=stats(cnn), image_to_centers=stats(total))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('data', type=Path)
    p.add_argument('--device', choices=['cpu', 'cuda:0'], required=True)
    p.add_argument('--warmup', type=int, default=20)
    p.add_argument('--reps', type=int, default=1)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if min(args.warmup, args.reps) < 1 or args.output.exists():
        p.error('Use positive counts and a new output path')
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    with threadpool_limits(limits=1):
        result = benchmark(args.data, args.device, args.warmup, args.reps)
    with args.output.open('x') as f:
        print(json.dumps(result, indent=2), file=f)
    print(json.dumps(result, indent=2))
