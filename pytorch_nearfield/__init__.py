"""PyTorch CUDA near-field simulator for weak-defect laser images."""

from .config import SceneConfig, make_scene_config

__all__ = ["SceneConfig", "make_scene_config", "RenderResult", "render_scene"]


def __getattr__(name):
    if name in {"RenderResult", "render_scene"}:
        from .renderer import RenderResult, render_scene
        return {"RenderResult": RenderResult, "render_scene": render_scene}[name]
    raise AttributeError(name)
