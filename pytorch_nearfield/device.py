from __future__ import annotations

import torch


def resolve_device(requested: str = "cuda", *, require_cuda: bool = False) -> torch.device:
    """Resolve the requested device without silently hiding a missing CUDA runtime."""
    requested = (requested or "cuda").strip().lower()
    wants_cuda = requested == "cuda" or requested.startswith("cuda:")
    if wants_cuda and not torch.cuda.is_available():
        if require_cuda:
            raise RuntimeError(
                "CUDA is required but torch.cuda.is_available() is False. "
                "Install a CUDA-enabled PyTorch build, verify the NVIDIA driver, "
                "then rerun with --device cuda."
            )
        return torch.device("cpu")
    if wants_cuda:
        device = torch.device(requested)
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise RuntimeError(
                f"Requested {requested}, but only {torch.cuda.device_count()} CUDA device(s) are available."
            )
        return device
    if require_cuda:
        raise RuntimeError("--require-cuda was supplied, but the requested device is not CUDA.")
    return torch.device(requested)
