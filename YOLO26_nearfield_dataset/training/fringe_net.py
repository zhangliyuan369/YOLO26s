"""Single-exposure synthetic training. Shared network predicts fringe contrast and center heat."""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.fft import fft2, ifft2, fftfreq
from torch import nn

SIDE = 64
Y, X = np.mgrid[:SIDE, :SIDE] + .5


def network():
    layers = [nn.PixelUnshuffle(2)]
    cin = 4
    for d in (1, 1, 2, 3, 2, 1, 1):
        layers += [nn.Conv2d(cin, 24, 3, padding=d, dilation=d), nn.SiLU()]
        cin = 24
    return nn.Sequential(*layers, nn.Conv2d(24, 8, 3, padding=1), nn.PixelShuffle(2))


def contrast(image):
    a = image.astype(np.float32)
    return (a / np.maximum(cv2.GaussianBlur(a, (0, 0), 6), 20.) - 1) * 20


def training_patch(rng):
    # Fresnel transfer on a padded 2x grid. Randomized amplitude, phase and area.
    n = 256
    axis = (np.arange(n) + .5) / 2 - 32
    screen = np.ones((n, n), np.complex64)
    heat = np.zeros_like(X)
    count = rng.choice([0, 1, 2, 3], p=[.15, .28, .47, .10])
    center = rng.uniform(5, 59, 2)
    angle = rng.uniform(0, 2*np.pi)
    spacing = rng.uniform(5.6, 15)
    for i in range(count):
        theta = angle + 2*np.pi*i/count
        offset = spacing / (2*np.sin(np.pi/count)) if count > 1 else 0.
        x, y = center + offset*np.array([np.cos(theta), np.sin(theta)])
        a = rng.uniform(0, np.pi)
        dx, dy = axis-x, axis[:, None]-y
        aspect = rng.choice([1., rng.uniform(1, 1.55)])
        r = rng.uniform(2.15, 2.85)
        rho = np.hypot((dx*np.cos(a)+dy*np.sin(a))/np.sqrt(aspect),
                       (dy*np.cos(a)-dx*np.sin(a))*np.sqrt(aspect))
        mask = .5*(1-np.tanh((rho-r)/(.1*r)))
        strength = rng.uniform(.18, .62)
        screen *= (1-strength*mask) * np.exp(1j*rng.uniform(.15, .4)*mask)
        if 0 <= x < SIDE and 0 <= y < SIDE:
            heat = np.maximum(heat, np.exp(-((X-x)**2+(Y-y)**2)/4.5))
    k = rng.uniform(.016, .029)
    phase = np.exp(-1j*np.pi**2/k*fftfreq(n, .5)**2).astype(np.complex64)
    wave = ifft2(fft2(screen)*phase[:, None]*phase)[64:-64, 64:-64]
    clean = (abs(wave)**2).reshape(SIDE, 2, SIDE, 2).mean((1, 3))
    bg = np.ones_like(X)
    for scale, amp in [(17, .045), (4, .02)]:
        b = cv2.GaussianBlur(rng.standard_normal(X.shape), (0, 0), scale)
        bg += amp*(b-b.mean())/max(b.std(), 1e-6)
    if rng.random() < .85:
        for _ in range(2):
            t = rng.uniform(0, np.pi)
            u = X*np.cos(t) + Y*np.sin(t)
            v = X*np.sin(t) - Y*np.cos(t)
            bg += rng.uniform(.01, .055)*np.cos(rng.uniform(.29, .91)*u
                                                + rng.uniform(-.0006, .0006)*v**2 + rng.uniform(0, 6.28))
        if rng.random() < .45:
            bg *= 1-rng.uniform(.07, .22)*np.exp(-.5*((u-np.median(u)-rng.uniform(-32, 32))/rng.uniform(1, 3))**2)
        for _ in range(rng.integers(0, 4)):
            px, py = rng.uniform(0, SIDE, 2)
            bg *= 1-rng.uniform(.06, .24)*np.exp(-.5*((X-px)**2+(Y-py)**2)/rng.uniform(2, 6)**2)
    a = rng.uniform(118, 164)*(clean*bg+rng.normal(0, rng.uniform(.004, .011), X.shape))
    image = np.rint(np.clip(a, 0, 255)).astype(np.uint8)
    return np.stack([contrast(image), 20*(clean-1), heat]).astype(np.float32)


def train(out, seed, device):
    if out.exists():
        raise FileExistsError(out)
    torch.manual_seed(seed)
    rng = np.random.default_rng(871000)
    data = torch.from_numpy(np.stack([training_patch(rng) for _ in range(2048)])).to(device)
    net = network().to(device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 2000, eta_min=.00015)
    for step in range(2000):
        batch = data[torch.randint(len(data), (12,), device=device)]
        batch = batch.rot90(step % 4, (2, 3))
        if step % 8 >= 4:
            batch = batch.flip(2)
        pred = net(batch[:, :1].contiguous(memory_format=torch.channels_last))
        h = batch[:, 2]
        fringe = (pred[:, 0]-batch[:, 1]).square().mean()
        center = ((pred[:, 1]-h).square()*(1+10*h)).mean()
        loss = fringe + 6*center
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        schedule.step()
        if step % 100 == 99:
            print(step+1, float(fringe.detach()), float(center.detach()))
    with out.open('xb') as f:
        np.savez_compressed(f, **{k:v.detach().cpu().numpy() for k,v in net.state_dict().items()})


def load(path, device='cpu'):
    net = network()
    with np.load(path, allow_pickle=False) as data:
        net.load_state_dict({k:torch.from_numpy(data[k]) for k in data.files})
    return net.to(device, memory_format=torch.channels_last).eval()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('--seed', type=int, default=871001)
    p.add_argument('--device', default='cpu')
    args = p.parse_args()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    train(args.output, args.seed, args.device)
