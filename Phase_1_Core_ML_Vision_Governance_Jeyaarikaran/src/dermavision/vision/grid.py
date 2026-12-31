"""
DermaVision AI — Spatial Activation Grid Analysis (4x4, 8x8, 16x16).

Computes region-wise activation statistics on original-image pixel coordinates
and renders transparent grid overlays highlighting dominant activation cells.
"""

from __future__ import annotations

import base64
import io
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image, ImageDraw

from dermavision.vision.colormaps import apply_colormap

SUPPORTED_GRID_SIZES = (4, 8, 16)


def _encode_png_uri(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode('utf-8')}"


def compute_spatial_grid(
    cam_f32: np.ndarray,
    grid_size: int = 8,
    lesion_mask: Optional[np.ndarray] = None,
    colormap: str = "jet",
) -> Dict[str, Any]:
    """
    Divides `(orig_h, orig_w)` into exact non-overlapping `grid_size x grid_size` regions,
    computes mean/max activation, share %, lesion overlap %, ranks dominant regions,
    and renders a transparent RGBA overlay matched to `(orig_w, orig_h)`.
    """
    g = int(grid_size)
    if g not in SUPPORTED_GRID_SIZES:
        raise ValueError(f"Unsupported grid_size '{grid_size}'. Allowed: {SUPPORTED_GRID_SIZES}.")

    cam = np.clip(np.asarray(cam_f32, dtype=np.float32), 0.0, 1.0)
    h, w = cam.shape
    total_mass = float(cam.sum())
    has_lesion = lesion_mask is not None and lesion_mask.shape == cam.shape and bool(np.any(lesion_mask))

    y_edges = np.linspace(0, h, g + 1, dtype=int)
    x_edges = np.linspace(0, w, g + 1, dtype=int)

    cells: List[Dict[str, Any]] = []
    for r in range(g):
        y0, y1 = int(y_edges[r]), int(y_edges[r + 1])
        for c in range(g):
            x0, x1 = int(x_edges[c]), int(x_edges[c + 1])
            patch = cam[y0:max(y0 + 1, y1), x0:max(x0 + 1, x1)]
            mean_act = float(patch.mean())
            max_act = float(patch.max())
            patch_sum = float(patch.sum())
            share_pct = round((patch_sum / total_mass) * 100.0, 2) if total_mass > 1e-8 else 0.0

            inside_pct: Optional[float] = None
            if has_lesion and lesion_mask is not None:
                l_patch = lesion_mask[y0:max(y0 + 1, y1), x0:max(x0 + 1, x1)]
                inside_pct = round(float(np.mean(l_patch)) * 100.0, 1)

            cells.append({
                "cell_id": f"R{r + 1}C{c + 1}",
                "row": r,
                "col": c,
                "bbox_px": [x0, y0, max(x0 + 1, x1), max(y0 + 1, y1)],
                "bbox_norm": [
                    round(x0 / float(max(1, w)), 4),
                    round(y0 / float(max(1, h)), 4),
                    round(max(x0 + 1, x1) / float(max(1, w)), 4),
                    round(max(y0 + 1, y1) / float(max(1, h)), 4),
                ],
                "mean_activation": round(mean_act, 4),
                "max_activation": round(max_act, 4),
                "share_pct": share_pct,
                "inside_lesion_pct": inside_pct,
            })

    ranked = sorted(cells, key=lambda item: (item["mean_activation"], item["max_activation"]), reverse=True)
    dominant_regions = ranked[:5]
    top_ids = {item["cell_id"] for item in ranked[:3] if item["mean_activation"] > 0.05}

    # Build crisp transparent RGBA grid overlay
    overlay_img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay_img, "RGBA")
    means_arr = np.array([[c["mean_activation"] for c in cells]], dtype=np.float32)
    lut_colors = apply_colormap(means_arr, colormap=colormap)[0]

    for idx, cell in enumerate(cells):
        x0, y0, x1, y1 = cell["bbox_px"]
        m_act = cell["mean_activation"]
        rgb = tuple(int(v) for v in lut_colors[idx])
        fill_alpha = int(min(130, max(0, round(m_act * 135)))) if m_act >= 0.08 else 0
        if fill_alpha > 0:
            draw.rectangle([x0, y0, x1 - 1, y1 - 1], fill=(rgb[0], rgb[1], rgb[2], fill_alpha))
        is_dom = cell["cell_id"] in top_ids
        outline_col = (250, 204, 21, 225) if is_dom else (255, 255, 255, 75)
        draw.rectangle([x0, y0, x1 - 1, y1 - 1], outline=outline_col, width=2 if is_dom else 1)

    return {
        "grid_size": g,
        "image_dimensions": [int(w), int(h)],
        "cells": cells,
        "dominant_regions": dominant_regions,
        "overlay_base64": _encode_png_uri(overlay_img),
    }
