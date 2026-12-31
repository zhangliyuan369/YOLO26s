from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any
import math
import random

import numpy as np


@dataclass(frozen=True)
class RingScreen:
    id: int
    distance_m: float
    x_m: float
    y_m: float
    radius_m: float
    amplitude: float
    phase_rad: float
    aspect: float
    orientation_rad: float
    irregularity: float


@dataclass(frozen=True)
class DarkSpot:
    id: int
    x_m: float
    y_m: float
    radius_m: float
    amplitude: float
    shape_phase_rad: float
    aspect: float = 0.84


@dataclass(frozen=True)
class Scratch:
    id: int
    x_m: float
    y_m: float
    length_m: float
    sigma_m: float
    orientation_rad: float
    intensity_loss: float


@dataclass
class SceneConfig:
    seed: int = 41
    style: str = "mixed"
    density: str = "D3"
    n: int = 2048
    object_pixel_pitch_m: float = 16e-6
    sensor_pixel_pitch_m: float = 6.5e-6
    samples_per_pixel: int = 2
    guard_sensor_pixels: int = 256
    lambda_m: float = 351e-9
    edge_width_m: float = 16e-6
    beam_half_width_m: float = 11.4e-3
    beam_center_m: tuple[float, float] = (0.0, 0.0)
    broad_texture_sigma_m: float = 0.55e-3
    fine_texture_sigma_m: float = 65e-6
    background_contrast: tuple[float, float] = (0.075, 0.055)
    electrons_at_unit_intensity: float = 24000.0
    read_noise_electrons: float = 8.0
    impulse_probability: float = 0.00008
    display_white: float = 1.8
    ring_support_factor: float = 2.0
    max_ring_support_px: float = 96.0
    min_ring_support_px: float = 8.0
    rings: list[RingScreen] = field(default_factory=list)
    dark_spots: list[DarkSpot] = field(default_factory=list)
    scratches: list[Scratch] = field(default_factory=list)

    @property
    def field_width_m(self) -> float:
        return self.n * self.object_pixel_pitch_m

    @property
    def magnification(self) -> float:
        return self.sensor_pixel_pitch_m / self.object_pixel_pitch_m

    def to_jsonable(self) -> dict[str, Any]:
        value = asdict(self)
        value["beam_center_m"] = list(self.beam_center_m)
        value["background_contrast"] = list(self.background_contrast)
        return value


def _density_parameters(density: str) -> tuple[int, int, int, float]:
    values = {
        "D2": (120, 40, 4, 1.90e-3),
        "D3": (220, 80, 6, 2.35e-3),
        "D4": (320, 120, 8, 2.80e-3),
        "D5": (450, 160, 8, 3.10e-3),
        "D6": (650, 220, 8, 3.40e-3),
        "D7": (900, 300, 8, 3.70e-3),
        "D8": (1100, 400, 8, 4.20e-3),
        "D9": (1500, 500, 8, 4.80e-3),
    }
    if density not in values:
        raise ValueError(f"unknown density {density!r}")
    return values[density]


def _cluster_centers(rng: np.random.Generator, count: int) -> np.ndarray:
    pool_mm = np.array(
        [
            [-9, -9], [-3, -9], [3, -9], [9, -9],
            [-9, -3], [-3, -3], [3, -3], [9, -3],
            [-9, 3], [-3, 3], [3, 3], [9, 3],
            [-9, 9], [-3, 9], [3, 9], [9, 9],
        ],
        dtype=np.float64,
    )
    return pool_mm[rng.choice(len(pool_mm), count, replace=False)] * 1e-3


def _cluster_ids(rng: np.random.Generator, count: int, clusters: int) -> np.ndarray:
    weights = {
        4: np.array([0.55, 0.22, 0.13, 0.10]),
        6: np.array([0.40, 0.28, 0.10, 0.08, 0.07, 0.07]),
        8: np.array([0.36, 0.27, 0.08, 0.07, 0.06, 0.06, 0.05, 0.05]),
    }[clusters]
    counts = np.floor(weights * count).astype(int)
    counts[0] += count - int(counts.sum())
    ids = np.repeat(np.arange(clusters), counts)
    return ids[rng.permutation(count)]


def _place_rings(
    rng: np.random.Generator,
    radii: np.ndarray,
    centers: np.ndarray,
    cluster_radius: float,
) -> np.ndarray:
    ids = _cluster_ids(rng, len(radii), len(centers))
    positions = np.zeros((len(radii), 2), dtype=np.float64)
    for index, radius in enumerate(radii):
        for _ in range(20000):
            theta = rng.uniform(0.0, 2.0 * math.pi)
            distance = cluster_radius * math.sqrt(rng.random())
            candidate = centers[ids[index]] + distance * np.array([math.cos(theta), math.sin(theta)])
            if np.any(np.abs(candidate) > 15.5e-3):
                continue
            if index:
                distances = np.linalg.norm(positions[:index] - candidate, axis=1)
                minimum = 1.8 * (radius + radii[:index]) + 16e-6
                if not np.all(distances > minimum):
                    continue
            positions[index] = candidate
            break
        else:
            raise RuntimeError(f"could not place ring screen {index}")
    return positions


def _place_dark_spots(
    rng: np.random.Generator,
    count: int,
    centers: np.ndarray,
    cluster_radius: float,
) -> np.ndarray:
    ids = _cluster_ids(rng, count, len(centers))
    distances = cluster_radius * 0.9 * np.sqrt(rng.random(count))
    angles = rng.uniform(0.0, 2.0 * math.pi, count)
    offsets = np.column_stack([np.cos(angles), np.sin(angles)]) * distances[:, None]
    return centers[ids] + offsets


def make_scene_config(
    seed: int = 41,
    style: str = "mixed",
    density: str = "D3",
    n: int = 2048,
    samples_per_pixel: int = 2,
    guard_sensor_pixels: int = 256,
) -> SceneConfig:
    """Create a reproducible dense scene configuration.

    The geometry follows the existing MATLAB near-field model. Ring labels are
    derived from the physical screen center and a Fresnel support estimate. The
    support estimate must be calibrated against measured images before a final
    benchmark is published.
    """
    if style not in {"mixed", "crowded", "weak", "clear"}:
        raise ValueError(f"unknown style {style!r}")
    ring_count, dark_count, cluster_count, cluster_radius = _density_parameters(density)
    if style == "clear":
        ring_count = max(28, ring_count // 4)
        dark_count = max(9, dark_count // 4)
    if style in {"weak", "crowded"}:
        dark_count = max(dark_count, round(0.35 * ring_count))
    rng = np.random.default_rng(seed)
    centers = _cluster_centers(rng, cluster_count)
    radii = np.sort(rng.uniform(40e-6, 100e-6, ring_count))[::-1]
    positions = _place_rings(rng, radii, centers, cluster_radius)
    rings: list[RingScreen] = []
    for index in range(ring_count):
        weak = style == "weak" or (style == "mixed" and index % 3 == 2)
        rings.append(
            RingScreen(
                id=index + 1,
                distance_m=0.1,
                x_m=float(positions[index, 0]),
                y_m=float(positions[index, 1]),
                radius_m=float(radii[index]),
                amplitude=float(rng.uniform(0.84, 0.96) if weak else rng.uniform(0.35, 0.93)),
                phase_rad=float(rng.uniform(0.06, 0.22) if weak else rng.uniform(0.08, 0.68)),
                aspect=float(rng.uniform(0.88, 1.12)),
                orientation_rad=float(rng.uniform(0.0, 2.0 * math.pi)),
                irregularity=float(rng.uniform(0.0, 0.05)),
            )
        )
    dark_positions = _place_dark_spots(rng, dark_count, centers, cluster_radius)
    dark_spots: list[DarkSpot] = []
    for index in range(dark_count):
        dark_spots.append(
            DarkSpot(
                id=index + 1,
                x_m=float(dark_positions[index, 0]),
                y_m=float(dark_positions[index, 1]),
                radius_m=float(rng.uniform(55e-6, 225e-6)),
                amplitude=float(rng.uniform(0.25, 0.95)),
                shape_phase_rad=float(rng.uniform(0.0, 2.0 * math.pi)),
                aspect=float(rng.uniform(0.60, 1.0)),
            )
        )
    scratches = [
        Scratch(
            id=index + 1,
            x_m=float(rng.uniform(-7e-3, 7e-3)),
            y_m=float(rng.uniform(-7e-3, 7e-3)),
            length_m=float(rng.uniform(0.4e-3, 1.0e-3)),
            sigma_m=float(rng.uniform(18e-6, 30e-6)),
            orientation_rad=float(rng.uniform(0.0, math.pi)),
            intensity_loss=float(rng.uniform(0.12, 0.28)),
        )
        for index in range(2)
    ]
    beam_half_width = 15e-3 if density in {"D8", "D9"} else 11.4e-3
    return SceneConfig(
        seed=seed,
        style=style,
        density=density,
        n=n,
        samples_per_pixel=samples_per_pixel,
        guard_sensor_pixels=guard_sensor_pixels,
        beam_half_width_m=beam_half_width,
        beam_center_m=(float(rng.uniform(-0.15e-3, 0.15e-3)), float(rng.uniform(-0.15e-3, 0.15e-3))),
        rings=rings,
        dark_spots=dark_spots,
        scratches=scratches,
    )
