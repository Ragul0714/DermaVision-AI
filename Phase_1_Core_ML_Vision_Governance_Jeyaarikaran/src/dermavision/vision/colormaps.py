"""
DermaVision AI — Scientific Heatmap Colormap Engine.

Supports JET, Inferno, Viridis, and Turbo perceptually-mapped 256-entry LUTs
implemented purely in NumPy without matplotlib/OpenCV dependencies.
Preserves genuine activation inside and outside lesion borders (never clips to mask).
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

SUPPORTED_COLORMAPS = ("jet", "inferno", "viridis", "turbo")

# Keyframe RGB control points (normalized [0, 1] -> R, G, B in [0, 1])
_CONTROL_POINTS: Dict[str, List[Tuple[float, float, float, float]]] = {
    "inferno": [
        (0.00, 0.001, 0.000, 0.014),
        (0.20, 0.173, 0.067, 0.373),
        (0.45, 0.549, 0.161, 0.506),
        (0.70, 0.867, 0.318, 0.227),
        (0.88, 0.988, 0.643, 0.043),
        (1.00, 0.988, 0.996, 0.643),
    ],
    "viridis": [
        (0.00, 0.267, 0.005, 0.329),
        (0.25, 0.231, 0.322, 0.545),
        (0.50, 0.129, 0.569, 0.549),
        (0.75, 0.369, 0.788, 0.384),
        (1.00, 0.992, 0.906, 0.145),
    ],
    "turbo": [
        (0.00, 0.189, 0.072, 0.232),
        (0.18, 0.276, 0.443, 0.914),
        (0.36, 0.106, 0.780, 0.686),
        (0.54, 0.478, 0.945, 0.314),
        (0.72, 0.925, 0.761, 0.169),
        (0.86, 0.961, 0.408, 0.094),
        (1.00, 0.478, 0.016, 0.012),
    ],
}


def _build_lut(name: str) -> np.ndarray:
    pts = _CONTROL_POINTS[name]
    ts = np.array([p[0] for p in pts], dtype=np.float32)
    rs = np.array([p[1] for p in pts], dtype=np.float32)
    gs = np.array([p[2] for p in pts], dtype=np.float32)
    bs = np.array([p[3] for p in pts], dtype=np.float32)
    grid = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    lut = np.stack(
        [np.interp(grid, ts, rs), np.interp(grid, ts, gs), np.interp(grid, ts, bs)],
        axis=-1,
    )
    return np.clip(lut * 255.0, 0, 255).astype(np.uint8)


_LUTS: Dict[str, np.ndarray] = {name: _build_lut(name) for name in ("inferno", "viridis", "turbo")}


def validate_colormap(colormap: str) -> str:
    key = (colormap or "jet").strip().lower()
    if key not in SUPPORTED_COLORMAPS:
        raise ValueError(
            f"Unsupported colormap '{colormap}'. Supported palettes: {', '.join(SUPPORTED_COLORMAPS)}."
        )
    return key


def apply_colormap(cam_f32: np.ndarray, colormap: str = "jet") -> np.ndarray:
    """Maps a 2D [0, 1] float32 activation map to an (H, W, 3) uint8 RGB image."""
    cmap = validate_colormap(colormap)
    cam = np.clip(np.asarray(cam_f32, dtype=np.float32), 0.0, 1.0)
    if cmap == "jet":
        r = np.clip(1.5 - np.abs(cam * 4.0 - 3.0), 0.0, 1.0)
        g = np.clip(1.5 - np.abs(cam * 4.0 - 2.0), 0.0, 1.0)
        b = np.clip(1.5 - np.abs(cam * 4.0 - 1.0), 0.0, 1.0)
        return np.clip(np.stack([r, g, b], axis=-1) * 255.0, 0, 255).astype(np.uint8)
    idx = np.clip(np.round(cam * 255.0), 0, 255).astype(np.int32)
    return _LUTS[cmap][idx]


def render_transparent_overlay(
    cam_f32: np.ndarray,
    colormap: str = "jet",
    threshold: float = 0.15,
    max_alpha: int = 235,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """
    Renders an activation-weighted RGBA overlay where values below `threshold`
    (and any unseen regions where `valid_mask == False`) are 100% transparent.
    """
    rgb = apply_colormap(cam_f32, colormap=colormap)
    cam = np.clip(np.asarray(cam_f32, dtype=np.float32), 0.0, 1.0)
    th = max(0.0, min(0.95, float(threshold)))
    denom = max(1e-6, 1.0 - th)
    alpha_norm = np.where(cam >= th, np.clip((cam - th) / denom, 0.0, 1.0), 0.0)
    if valid_mask is not None and valid_mask.shape == cam.shape:
        alpha_norm = np.where(valid_mask, alpha_norm, 0.0)
    alpha_u8 = np.clip(alpha_norm * float(max_alpha), 0, int(max_alpha)).astype(np.uint8)
    return np.concatenate([rgb, alpha_u8[..., None]], axis=-1)


def blend_overlay(
    img_rgb_f32: np.ndarray,
    cam_f32: np.ndarray,
    colormap: str = "jet",
    threshold: float = 0.15,
    opacity: float = 0.65,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Blends colormap RGB smoothly onto original float32 [0,1] RGB image."""
    rgb_cmap = apply_colormap(cam_f32, colormap=colormap).astype(np.float32) / 255.0
    cam = np.clip(np.asarray(cam_f32, dtype=np.float32), 0.0, 1.0)
    th = max(0.0, min(0.95, float(threshold)))
    denom = max(1e-6, 1.0 - th)
    alpha_norm = np.where(cam >= th, np.clip((cam - th) / denom, 0.0, 1.0), 0.0)
    if valid_mask is not None and valid_mask.shape == cam.shape:
        alpha_norm = np.where(valid_mask, alpha_norm, 0.0)
    w = (alpha_norm * max(0.0, min(1.0, float(opacity))))[..., None]
    return np.clip((img_rgb_f32 * (1.0 - w) + rgb_cmap * w) * 255.0, 0, 255).astype(np.uint8)
