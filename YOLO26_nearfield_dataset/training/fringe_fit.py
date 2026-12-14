"""Single-frame competition between one anisotropic envelope and two coherent centers."""
import cv2
import numpy as np
import torch

from fringe_net import contrast
from joint_fit import fit, normalize, remainder
from nearfield_fit import RATES, response, validate
from wide_fit import elliptic_field, refine_shape


@torch.inference_mode()
def maps(net, image):
    validate(image)
    inp = torch.from_numpy(contrast(image))[None, None].to(next(net.parameters()).device)
    fringe, heat = net(inp)[0].cpu().numpy()
    return np.ascontiguousarray(fringe / 20), np.ascontiguousarray(heat)


def remove_lines(image):
    """Classical comparator. Limit peaks in each radial Fourier band of log intensity."""
    validate(image)
    log = np.log(np.maximum(image.astype(float), 20))
    f = np.fft.fft2(cv2.copyMakeBorder(log, 32, 32, 32, 32, cv2.BORDER_REFLECT))
    t = np.fft.fftfreq(len(f))*len(f)
    radius = np.rint(np.hypot(t[None], t[:, None])).astype(int)
    # Median for bins via one stable grouping.
    groups = np.argsort(radius.ravel())
    cuts = np.cumsum(np.bincount(radius.ravel()))[:-1]
    amp = abs(f)
    scale = np.array([np.median(g) if len(g) else 0. for g in np.split(amp.ravel()[groups], cuts)])
    f *= np.minimum(1., 3*scale[radius]/np.maximum(amp, 1e-9))
    return normalize(np.exp(np.fft.ifft2(f).real[32:-32, 32:-32]))


def maxima(heat):
    """Direct CNN comparator with 4 px peak suppression and local subpixel centroid."""
    work = heat.copy()
    peaks = []
    for _ in range(2):
        _, score, _, (x, y) = cv2.minMaxLoc(work)
        if score < .025:
            break
        y0, x0 = max(0, y-2), max(0, x-2)
        w = np.maximum(work[y0:y+3, x0:x+3], 0)**2
        v, u = np.indices(w.shape)
        peaks.append([x0+.5+float((w*u).sum()/w.sum()), y0+.5+float((w*v).sum()/w.sum()), score])
        cv2.circle(work, (x, y), 4, 0, -1)
    return peaks


def maximum(score):
    _, value, _, (x, y) = cv2.minMaxLoc(score)
    return np.array([x+.5, y+.5]) if value > .002 else None


def compete(signal):
    """Return unpenalized evidence for all fits on the same observed support."""
    first = maximum(response(signal, RATES))
    if first is None:
        return []
    p, k = fit(signal, [first])
    residual = response(remainder(signal, p, k), [k])
    x, y = p[0, :2]
    iy, ix = np.ogrid[:256, :256]
    dist2 = (ix+.5-x)**2 + (iy+.5-y)**2
    residual[(dist2 < 4**2) | (dist2 > 19**2)] = 0
    second = maximum(residual)
    proposals = [(p, k)]
    if second is not None:
        proposals.append(fit(signal, [p[0, :2], second], k, steps=18))
    # Freeze support before comparing hypotheses. No count-dependent mask size.
    v, u = np.where((dist2 <= 23**2) & ((ix+iy) % 2 == 1))
    xy = np.column_stack((u, v))+.5
    obs = signal[v, u]
    rows = []
    for params, rate in proposals:
        circ = np.column_stack([params, np.zeros((len(params), 2))])
        for label, q in [('circle', circ), ('ellipse', refine_shape(signal, params, rate))]:
            centers = q[:, :2]
            if (centers < 0).any() or (centers >= 256).any():
                continue
            if len(q) == 2 and np.linalg.norm(centers[0]-centers[1]) < 4.:
                continue
            field, _ = elliptic_field(q, rate, xy)
            model = abs(field)**2-1
            # Improvement over the null. Odd pixels inform scoring but the CNN sees all pixels.
            gain = float(model @ (2*obs-model))
            rows.append(dict(shape=label, xy=centers.tolist(), gain=gain))
    return rows


def select(rows, penalty, extra, family='both'):
    best = dict(shape='empty', xy=[], gain=0.)
    high = 0.
    for row in rows:
        if family not in ('both', row['shape']):
            continue
        n = len(row['xy'])
        score = row['gain'] - n*(penalty + extra*(row['shape']=='ellipse'))
        if score > high:
            high, best = score, row
    return best
