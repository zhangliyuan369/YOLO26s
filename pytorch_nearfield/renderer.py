from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
import torch.nn.functional as F

from .config import SceneConfig


@dataclass
class RenderResult:
    camera_image: torch.Tensor
    physical_intensity: torch.Tensor
    ring_intensity: torch.Tensor
    background: torch.Tensor
    direct_intensity_transmission: torch.Tensor
    boxes_xyxy: torch.Tensor
    classes: torch.Tensor
    checks: dict[str, Any]

    def yolo_labels(self) -> torch.Tensor:
        """Return N x 5 labels with class, cx, cy, width and height in [0, 1]."""
        if self.boxes_xyxy.numel() == 0:
            return torch.empty((0, 5), dtype=torch.float32, device=self.boxes_xyxy.device)
        n = self.camera_image.shape[-1]
        boxes = self.boxes_xyxy.float().clone()
        boxes[:, 0::2].clamp_(0, n)
        boxes[:, 1::2].clamp_(0, n)
        xy = (boxes[:, :2] + boxes[:, 2:]) / (2.0 * n)
        wh = (boxes[:, 2:] - boxes[:, :2]) / n
        return torch.cat([self.classes[:, None].float(), xy, wh], dim=1)


def _fresnel_propagate_tf(field: torch.Tensor, wavelength: float, dx: float, distance: float) -> torch.Tensor:
    if distance == 0:
        return field
    n = field.shape[-1]
    frequencies = torch.fft.fftfreq(n, d=dx, device=field.device, dtype=torch.float32)
    fy, fx = torch.meshgrid(frequencies, frequencies, indexing="ij")
    transfer = torch.exp(-1j * math.pi * wavelength * distance * (fx.square() + fy.square()))
    return torch.fft.ifft2(torch.fft.fft2(field) * transfer)


def _coordinate_grid(n: int, dx: float, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    axis = (torch.arange(n, device=device, dtype=torch.float32) - n / 2 + 0.5) * dx
    return torch.meshgrid(axis, axis, indexing="ij")


def _apply_ring_screens(field: torch.Tensor, axis: torch.Tensor, cfg: SceneConfig) -> None:
    for screen in sorted(cfg.rings, key=lambda item: item.distance_m, reverse=True):
        half_width = 1.3 * screen.radius_m + 8.0 * cfg.edge_width_m
        cols = torch.where(torch.abs(axis - screen.x_m) <= half_width)[0]
        rows = torch.where(torch.abs(axis - screen.y_m) <= half_width)[0]
        if cols.numel() == 0 or rows.numel() == 0:
            continue
        x = axis[cols] - screen.x_m
        y = axis[rows] - screen.y_m
        xx, yy = torch.meshgrid(x, y, indexing="xy")
        cosine = math.cos(screen.orientation_rad)
        sine = math.sin(screen.orientation_rad)
        u = xx * cosine + yy * sine
        v = -xx * sine + yy * cosine
        angle = torch.atan2(v, u)
        radius = screen.radius_m * (1.0 + screen.irregularity * torch.sin(3.0 * angle))
        mask = 0.5 * (1.0 - torch.tanh((torch.sqrt(u.square() + (v / screen.aspect).square()) - radius) / cfg.edge_width_m))
        transmission = (1.0 - (1.0 - screen.amplitude) * mask) * torch.exp(1j * screen.phase_rad * mask)
        field[rows[:, None], cols[None, :]] *= transmission


def _smooth_random_texture(n: int, low_resolution: int, device: torch.device) -> torch.Tensor:
    low = torch.randn((1, 1, low_resolution, low_resolution), device=device, dtype=torch.float32)
    result = F.interpolate(low, size=(n, n), mode="bicubic", align_corners=True)[0, 0]
    result = (result - result.mean()) / result.std().clamp_min(1e-8)
    return result


def _make_background(axis: torch.Tensor, cfg: SceneConfig) -> torch.Tensor:
    n = axis.numel()
    broad = _smooth_random_texture(n, 33, axis.device)
    fine = _smooth_random_texture(n, 129, axis.device)
    texture = 1.0 + cfg.background_contrast[0] * broad + cfg.background_contrast[1] * fine
    x, y = torch.meshgrid(axis, axis, indexing="xy")
    illumination = torch.exp(-(((x - cfg.beam_center_m[0]) / cfg.beam_half_width_m).abs().pow(16)
                               + ((y - cfg.beam_center_m[1]) / cfg.beam_half_width_m).abs().pow(16)))
    return illumination * texture.clamp_min(0.35)


def _direct_transmission(axis: torch.Tensor, cfg: SceneConfig) -> torch.Tensor:
    x, y = torch.meshgrid(axis, axis, indexing="xy")
    transmission = torch.ones_like(x)
    for spot in cfg.dark_spots:
        half_width = 1.5 * spot.radius_m + 8.0 * cfg.edge_width_m
        region = (x - spot.x_m).abs() <= half_width
        region &= (y - spot.y_m).abs() <= half_width
        theta = torch.atan2(y - spot.y_m, x - spot.x_m)
        edge = spot.radius_m * (1.0 + 0.18 * torch.sin(3.0 * theta + spot.shape_phase_rad)
                                + 0.10 * torch.cos(5.0 * theta - spot.shape_phase_rad))
        mask = 0.5 * (1.0 - torch.tanh((torch.sqrt((x - spot.x_m).square()
            + ((y - spot.y_m) / spot.aspect).square()) - edge) / cfg.edge_width_m))
        transmission = torch.where(region, transmission * (1.0 - (1.0 - spot.amplitude) * mask), transmission)
    for scratch in cfg.scratches:
        u = (x - scratch.x_m) * math.cos(scratch.orientation_rad) + (y - scratch.y_m) * math.sin(scratch.orientation_rad)
        v = -(x - scratch.x_m) * math.sin(scratch.orientation_rad) + (y - scratch.y_m) * math.cos(scratch.orientation_rad)
        curved = v - 20e-6 * torch.sin(u / 0.13e-3)
        scratch_mask = torch.exp(-0.5 * (curved / scratch.sigma_m).square()) \
            * 0.5 * (1.0 - torch.tanh((u.abs() - scratch.length_m / 2.0) / 32e-6))
        transmission *= torch.sqrt((1.0 - scratch.intensity_loss * scratch_mask).clamp_min(0.0))
    return transmission


def _integrate_pixels(fine: torch.Tensor, samples_per_pixel: int, n: int) -> torch.Tensor:
    s = samples_per_pixel
    return fine.reshape(n, s, n, s).mean(dim=(1, 3))


def _make_boxes(cfg: SceneConfig, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    boxes: list[list[float]] = []
    classes: list[int] = []
    pitch = cfg.object_pixel_pitch_m
    n = cfg.n
    for screen in cfg.rings:
        fresnel_radius = math.sqrt(cfg.lambda_m * max(screen.distance_m, 1e-9)) / pitch
        support = min(cfg.max_ring_support_px, max(cfg.min_ring_support_px, cfg.ring_support_factor * fresnel_radius))
        cx = n / 2.0 + screen.x_m / pitch
        cy = n / 2.0 + screen.y_m / pitch
        boxes.append([cx - support, cy - support, cx + support, cy + support])
        classes.append(0)
    for spot in cfg.dark_spots:
        radius = max(2.0, 1.4 * spot.radius_m / pitch)
        cx = n / 2.0 + spot.x_m / pitch
        cy = n / 2.0 + spot.y_m / pitch
        boxes.append([cx - radius, cy - radius, cx + radius, cy + radius])
        classes.append(1)
    return torch.tensor(boxes, dtype=torch.float32, device=device), torch.tensor(classes, dtype=torch.int64, device=device)


def render_scene(cfg: SceneConfig, device: str | torch.device = "cuda") -> RenderResult:
    """Render one scene on CUDA when available, with CPU fallback.

    The propagation uses a scalar paraxial Fresnel transfer function. The
    returned labels describe physical screen support estimates. Calibrate the
    ring support factor against real images before reporting detector metrics.
    """
    if isinstance(device, str):
        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"
        device = torch.device(device)
    torch.manual_seed(cfg.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(cfg.seed)
    samples = cfg.samples_per_pixel
    dx = cfg.object_pixel_pitch_m / samples
    fine_n = cfg.n * samples
    guard = cfg.guard_sensor_pixels * samples
    padded_n = fine_n + 2 * guard
    axis = (torch.arange(padded_n, device=device, dtype=torch.float32) - padded_n / 2 + 0.5) * dx
    planes = sorted({screen.distance_m for screen in cfg.rings}, reverse=True)
    step_limit = padded_n * dx * dx / cfg.lambda_m
    steps = [-planes[i + 1] + planes[i] if i + 1 < len(planes) else planes[i] for i in range(len(planes))]
    if any(step > step_limit for step in steps):
        raise ValueError(f"Fresnel transfer step exceeds conservative limit {step_limit:.6g} m")
    field = torch.ones((padded_n, padded_n), dtype=torch.complex64, device=device)
    energy_error: list[float] = []
    for plane, step in zip(planes, steps):
        plane_cfg = SceneConfig(**{**cfg.__dict__, "rings": [screen for screen in cfg.rings if screen.distance_m == plane]})
        before = field.abs().square().sum()
        _apply_ring_screens(field, axis, plane_cfg)
        field = _fresnel_propagate_tf(field, cfg.lambda_m, dx, step)
        after = field.abs().square().sum()
        energy_error.append(float((after / before - 1.0).abs().detach().cpu()))
    crop = slice(guard, guard + fine_n)
    ring_fine = field[crop, crop].abs().square()
    fine_axis = axis[crop]
    background = _make_background(fine_axis, cfg)
    direct = _direct_transmission(fine_axis, cfg)
    intensity_fine = ring_fine * background * direct.square()
    physical = _integrate_pixels(intensity_fine, samples, cfg.n)
    ring_image = _integrate_pixels(ring_fine, samples, cfg.n)
    background_image = _integrate_pixels(background, samples, cfg.n)
    direct_image = _integrate_pixels(direct.square(), samples, cfg.n)
    shot_sigma = torch.sqrt(physical.clamp_min(0.0) * cfg.electrons_at_unit_intensity)
    camera = physical + (shot_sigma * torch.randn_like(physical)
                         + cfg.read_noise_electrons * torch.randn_like(physical)) / cfg.electrons_at_unit_intensity
    saturation_fraction = float((camera >= cfg.display_white).float().mean().detach().cpu())
    camera = (camera / cfg.display_white).clamp(0.0, 1.0)
    impulses = torch.rand_like(camera)
    camera = torch.where(impulses < cfg.impulse_probability / 2.0, torch.zeros_like(camera), camera)
    camera = torch.where(impulses > 1.0 - cfg.impulse_probability / 2.0, torch.ones_like(camera), camera)
    boxes, classes = _make_boxes(cfg, device)
    checks = {
        "device": str(device),
        "grid_size": padded_n,
        "fine_pitch_m": dx,
        "padded_field_width_m": padded_n * dx,
        "field_width_m": cfg.field_width_m,
        "conservative_tf_step_limit_m": step_limit,
        "propagation_steps_m": steps,
        "max_propagation_relative_energy_error": max(energy_error, default=0.0),
        "saturation_fraction_before_impulses": saturation_fraction,
        "pixel_area_integration_applied": True,
        "global_psf_applied": False,
        "annotation_policy": "physical_screen_support_estimate",
        "ring_overlap_metric": "compute_from_boxes_or_masks_in_evaluation",
    }
    return RenderResult(
        camera_image=camera.float(),
        physical_intensity=physical.float(),
        ring_intensity=ring_image.float(),
        background=background_image.float(),
        direct_intensity_transmission=direct_image.float(),
        boxes_xyxy=boxes,
        classes=classes,
        checks=checks,
    )
