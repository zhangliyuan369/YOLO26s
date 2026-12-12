"""Paired propagation-distance stress test. No training or ground-truth cropping."""
from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.special import j0
from ultralytics import YOLO

from evaluate_baseline import CLASSES, predict_crop, save_csv
from ring_center_study import MODES, center, refine
from train_yolo26_baseline import sha256, write_json

SIZE = 256
PITCH = 16.0  # micrometers
WAVELENGTH = 0.351


def scatter(r, radius, transmission, phase, distance):
    """Radial Fresnel integral for the perturbation of a soft circular transmission screen."""
    lz = WAVELENGTH * distance * 1000  # micrometers squared
    rho = np.linspace(0, 1.8*radius, 193)
    mask = .5 * (1 - np.tanh((rho-radius)/(.1*radius)))
    field = (1 - (1-transmission)*mask) * np.exp(1j*phase*mask)
    f = (field-1) * rho * np.exp(1j*np.pi*rho**2/lz)
    f[[0, -1]] *= .5
    axis = np.arange(0, r.max()+2, 2.0)
    envelope = (j0(2*np.pi/lz * axis[:, None]*rho) @ f) * (2*np.pi/(1j*lz)) * (rho[1]-rho[0])
    return np.interp(r, axis, envelope) * np.exp(1j*np.pi*r*r/lz)


def geometry(seed, spacing):
    rng = np.random.default_rng(seed)
    theta = rng.uniform(0, 2*np.pi)
    offset = spacing/2 * np.array([np.cos(theta), np.sin(theta)])
    xy = rng.uniform(90, 166, 2) + np.array([-offset, offset])
    radii = rng.uniform(45, 75, 2)
    return rng, xy, radii


def perturbation(axis, pos, radius, state, distance):
    r = PITCH * np.hypot(axis - pos[0], axis[:, None] - pos[1])
    amp, phase = {"C": (.45, .35), "W": (.80, .20)}[state]
    return scatter(r, radius, amp, phase, distance)


def scene(seed, spacing, strength, distance, samples=4, single=None, *, omit_cross=False):
    """Reuse geometry, background and noise draws across z. Only the optical field changes."""
    rng, xy, radii = geometry(seed, spacing)
    if single is not None:
        xy, radii, strength = xy[[single]], radii[[single]], strength[single]
    axis = (np.arange(SIZE*samples)+.5) / samples
    field = np.ones((len(axis), len(axis)), dtype=np.complex128)
    parts = []
    for pos, radius, state in zip(xy, radii, strength):
        part = perturbation(axis, pos, radius, state, distance)
        field += part
        if omit_cross:
            parts.append(part)
    signal = abs(field)**2
    if omit_cross and len(parts) == 2:
        # Diagnostic intervention, not a model of incoherent illumination.
        signal -= 2 * np.real(parts[0] * np.conj(parts[1]))
        if np.min(signal) < 0:
            raise ValueError("Ablated intensity would be negative before the camera response")
    intensity = signal.reshape(SIZE, samples, SIZE, samples).mean(axis=(1, 3))
    return camera(intensity, *noise_draws(rng)), xy, radii


def noise_draws(rng):
    background = np.ones((SIZE, SIZE))
    for scale, contrast in ((31, .05), (4, .017)):
        noise = gaussian_filter(rng.standard_normal(background.shape), scale)
        background += contrast * (noise-noise.mean()) / noise.std()
    return background, rng.standard_normal(background.shape)


def camera(intensity, background, noise):
    intensity = intensity * background
    sigma = np.sqrt(np.maximum(0, intensity)*25000 + 12**2) / 25000
    noisy = intensity + sigma * noise
    return np.rint(np.clip(noisy/1.8, 0, 1) * 255).astype(np.uint8)


def score_points(truth, predictions):
    """One-to-one center matches. The two 3-pixel acceptance disks are always disjoint."""
    estimates = np.array([center(p["box"]) for p in predictions]).reshape(-1, 2)
    dist = np.linalg.norm(truth[:, None] - estimates[None], axis=-1)
    best = dist.min(axis=1, initial=np.inf)
    result = {"outputs": len(estimates)}
    for tol in (1, 2, 3):
        tp = int((best <= tol).sum())
        result[f"both_{tol}px"] = int(tp == 2)
        result[f"tp_{tol}px"] = tp
        result[f"fp_{tol}px"] = len(estimates) - tp
    return result


def run(weights, output, device):
    if not weights.is_file():
        raise FileNotFoundError(weights)
    output.mkdir(parents=True, exist_ok=False)
    model = YOLO(str(weights))
    if model.names != dict(enumerate(CLASSES)):
        raise ValueError("Expected the near-field checkpoint")
    rows = []
    design = product((18, 24, 32, 44), ("CC", "CW", "WW"), range(4))
    for index, (spacing, strength, _) in enumerate(design):
        seed = 26121200 + index
        for distance in (80, 100, 120):
            gray, xy, radii = scene(seed, spacing, strength, distance)
            preds = predict_crop(model, np.repeat(gray[..., None], 3, axis=2), device)
            variants = refine(gray.astype(np.float32), preds)
            for mode in MODES:
                rows.append(dict(seed=seed, spacing_px=spacing, strength=strength, z_mm=distance,
                                 r1_um=radii[0], r2_um=radii[1], mode=mode,
                                 **score_points(xy, variants[mode])))
        if (index+1) % 8 == 0:
            print(f"{index+1}/48 scene groups", flush=True)
    save_csv(output / "stress_cases.csv", rows)
    results = {}
    for distance in (80, 100, 120):
        results[distance] = {}
        for mode in MODES:
            subset = [r for r in rows if r["z_mm"] == distance and r["mode"] == mode]
            results[distance][mode] = {k: sum(r[k] for r in subset) for k in list(subset[0])[7:]}
    write_json(output / "stress_results.json", {"weights_sha256": sha256(weights), "groups": 48,
               "images": 144, "results": results})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    run(args.weights, args.output, args.device)
