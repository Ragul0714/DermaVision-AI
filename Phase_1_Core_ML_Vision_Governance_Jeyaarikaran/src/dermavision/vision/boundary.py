"""
DermaVision AI — Independent Lesion Boundary, Segmentation, Artifact & Edge Analysis.

Implemented strictly with PyTorch, NumPy, Pillow, and Python stdlib (no cv2/scipy).
Operates completely independently of the CNN classifier so estimated anatomical lesion
borders are never conflated with Grad-CAM neural activation contours.
"""

from __future__ import annotations

import base64
import io
import math
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter

from dermavision.inference.geometry import normalize_point


def _encode_png_uri(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode('utf-8')}"


def _morph_dilate_2d(arr: np.ndarray, k: int) -> np.ndarray:
    t = torch.from_numpy(arr.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    out = F.max_pool2d(t, kernel_size=k, stride=1, padding=k // 2)
    return out.squeeze(0).squeeze(0).numpy()


def _morph_erode_2d(arr: np.ndarray, k: int) -> np.ndarray:
    return -_morph_dilate_2d(-arr.astype(np.float32), k)


def _morph_close_2d(arr: np.ndarray, k: int) -> np.ndarray:
    return _morph_erode_2d(_morph_dilate_2d(arr, k), k)


def _morph_open_2d(arr: np.ndarray, k: int) -> np.ndarray:
    return _morph_dilate_2d(_morph_erode_2d(arr, k), k)


def _rgb_to_lab(rgb_f32: np.ndarray) -> np.ndarray:
    """Vectorized sRGB [0,1] -> CIE-Lab (D65) conversion."""
    srgb = np.clip(rgb_f32, 0.0, 1.0)
    lin = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    r, g, b = lin[:, :, 0], lin[:, :, 1], lin[:, :, 2]

    x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    y = (0.2126729 * r + 0.7151522 * g + 0.0721750 * b) / 1.00000
    z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883

    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0
    fx = np.where(x > eps, np.cbrt(x), (kappa * x + 16.0) / 116.0)
    fy = np.where(y > eps, np.cbrt(y), (kappa * y + 16.0) / 116.0)
    fz = np.where(z > eps, np.cbrt(z), (kappa * z + 16.0) / 116.0)

    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b_ch = 200.0 * (fy - fz)
    return np.stack([L, a, b_ch], axis=-1).astype(np.float32)


def _otsu_threshold(values: np.ndarray, nbins: int = 256) -> float:
    """Computes normalized [0, 1] Otsu threshold without external dependencies."""
    if values.size == 0:
        return 0.5
    v_min = float(values.min())
    v_max = float(values.max())
    if v_max - v_min <= 1e-6:
        return 0.5
    hist, bin_edges = np.histogram(values, bins=nbins, range=(0.0, 1.0))
    hist = hist.astype(np.float64)
    total = float(hist.sum())
    if total <= 0.0:
        return 0.5
    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    w1 = np.cumsum(hist)
    w2 = total - w1
    sum_total = float(np.sum(hist * centers))
    sum1 = np.cumsum(hist * centers)

    valid = (w1 > 0) & (w2 > 0)
    if not np.any(valid):
        return 0.5
    m1 = sum1[valid] / w1[valid]
    m2 = (sum_total - sum1[valid]) / w2[valid]
    between_var = w1[valid] * w2[valid] * ((m1 - m2) ** 2)
    best_idx = int(np.argmax(between_var))
    return float(centers[valid][best_idx])


def detect_artifacts(rgb_f32: np.ndarray) -> Dict[str, Any]:
    """
    Detects dark dermoscope vignettes, dark hair strands (morphological black-hat),
    and specular glare/reflections, returning artifact ratios and an inpainted RGB copy
    for cleaner boundary/edge analysis.
    """
    h, w, _ = rgb_f32.shape
    gray = (0.299 * rgb_f32[:, :, 0] + 0.587 * rgb_f32[:, :, 1] + 0.114 * rgb_f32[:, :, 2]).astype(np.float32)

    # Outer border ring (12%) + dark corner vignette detection
    bh = max(1, int(round(h * 0.12)))
    bw = max(1, int(round(w * 0.12)))
    border_ring = np.ones((h, w), dtype=bool)
    border_ring[bh:max(bh, h - bh), bw:max(bw, w - bw)] = False
    vignette_mask = (gray < 0.08) & border_ring
    # Expand connected dark corners slightly inward via dilation intersect dark pixels
    if np.any(vignette_mask):
        vig_dil = _morph_dilate_2d(vignette_mask.astype(np.float32), 7) > 0.5
        vignette_mask = vig_dil & (gray < 0.10)

    # Specular reflection / flash glare (high brightness + low saturation)
    max_c = np.max(rgb_f32, axis=-1)
    min_c = np.min(rgb_f32, axis=-1)
    sat = (max_c - min_c) / np.maximum(max_c, 1e-6)
    reflection_mask = (max_c > 0.90) & (sat < 0.15) & (~vignette_mask)

    # Hair detection via morphological closing residual (black-hat)
    min_dim = min(h, w)
    k_hair = max(5, min(13, int(round(min_dim / 50.0)) * 2 + 1))
    closed_gray = _morph_close_2d(gray, k_hair)
    blackhat = closed_gray - gray
    hair_mask = (blackhat > 0.065) & (~vignette_mask)

    # Clean working RGB copy by filling hair & glare with local morphological closing
    clean_mask = hair_mask | reflection_mask
    clean_rgb = rgb_f32.copy()
    if np.any(clean_mask):
        for ch in range(3):
            filled = _morph_dilate_2d(rgb_f32[:, :, ch], 5)
            clean_rgb[:, :, ch] = np.where(clean_mask, filled, rgb_f32[:, :, ch])

    return {
        "vignette_mask": vignette_mask,
        "hair_mask": hair_mask,
        "reflection_mask": reflection_mask,
        "vignette_ratio": round(float(np.mean(vignette_mask)), 4),
        "hair_ratio": round(float(np.mean(hair_mask)), 4),
        "reflection_ratio": round(float(np.mean(reflection_mask)), 4),
        "clean_rgb_f32": np.clip(clean_rgb, 0.0, 1.0).astype(np.float32),
    }


def compute_sobel_and_canny(
    gray_f32: np.ndarray,
    vignette_mask: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Computes Gaussian smoothing, exact 3x3 Sobel gradients, 4-direction NMS,
    and adaptive hysteresis Canny edges using PyTorch conv2d + NumPy.
    """
    h, w = gray_f32.shape
    t = torch.from_numpy(gray_f32.astype(np.float32)).unsqueeze(0).unsqueeze(0)

    # 5x5 Gaussian smoothing kernel (sigma ~ 1.2)
    g1d = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0], dtype=torch.float32)
    g2d = (g1d[:, None] * g1d[None, :]) / 256.0
    g_kernel = g2d.unsqueeze(0).unsqueeze(0)
    smooth = F.conv2d(F.pad(t, (2, 2, 2, 2), mode="reflect"), g_kernel)

    # 3x3 Sobel kernels
    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32).view(1, 1, 3, 3)
    ky = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], dtype=torch.float32).view(1, 1, 3, 3)
    padded = F.pad(smooth, (1, 1, 1, 1), mode="reflect")
    gx = F.conv2d(padded, kx).squeeze(0).squeeze(0).numpy()
    gy = F.conv2d(padded, ky).squeeze(0).squeeze(0).numpy()

    mag = np.sqrt(gx * gx + gy * gy).astype(np.float32)
    if vignette_mask is not None and vignette_mask.shape == mag.shape:
        # Suppress artificial vignette border cliff
        vig_band = _morph_dilate_2d(vignette_mask.astype(np.float32), 5) > 0.5
        mag = np.where(vig_band, 0.0, mag)

    max_mag = float(mag.max())
    sobel_norm = (mag / max_mag).astype(np.float32) if max_mag > 1e-8 else np.zeros_like(mag, dtype=np.float32)

    # Non-Maximum Suppression across 4 quantized orientations
    angle = np.rad2deg(np.arctan2(gy, gx)) % 180.0
    nms = np.zeros_like(sobel_norm, dtype=np.float32)
    if h >= 3 and w >= 3 and max_mag > 1e-8:
        center = sobel_norm[1:-1, 1:-1]
        ang = angle[1:-1, 1:-1]

        dir0 = (ang < 22.5) | (ang >= 157.5)
        dir45 = (ang >= 22.5) & (ang < 67.5)
        dir90 = (ang >= 67.5) & (ang < 112.5)
        dir135 = (ang >= 112.5) & (ang < 157.5)

        p0 = np.maximum(sobel_norm[1:-1, :-2], sobel_norm[1:-1, 2:])
        p45 = np.maximum(sobel_norm[:-2, 2:], sobel_norm[2:, :-2])
        p90 = np.maximum(sobel_norm[:-2, 1:-1], sobel_norm[2:, 1:-1])
        p135 = np.maximum(sobel_norm[:-2, :-2], sobel_norm[2:, 2:])

        keep = (
            (dir0 & (center >= p0))
            | (dir45 & (center >= p45))
            | (dir90 & (center >= p90))
            | (dir135 & (center >= p135))
        )
        nms[1:-1, 1:-1] = np.where(keep, center, 0.0)

    nz = nms[nms > 0.01]
    if nz.size > 0:
        high_th = float(max(0.08, min(0.65, np.quantile(nz, 0.85))))
    else:
        high_th = 0.20
    low_th = float(0.40 * high_th)

    strong = nms >= high_th
    weak = (nms >= low_th) & (~strong)
    eligible = strong | weak

    # Fast 8-connected hysteresis tracking via 3x3 max_pool2d dilation
    edges = strong.copy()
    if np.any(edges) and np.any(weak):
        for _ in range(28):
            dil = _morph_dilate_2d(edges.astype(np.float32), 3) > 0.5
            nxt = (dil & eligible) | edges
            if np.array_equal(nxt, edges):
                break
            edges = nxt

    # Render RGBA Sobel & Canny visualizations
    sobel_rgba = np.zeros((h, w, 4), dtype=np.uint8)
    sobel_rgba[:, :, 0] = 245
    sobel_rgba[:, :, 1] = np.clip(180 + (1.0 - sobel_norm) * 60, 0, 255).astype(np.uint8)
    sobel_rgba[:, :, 2] = 40
    sobel_rgba[:, :, 3] = np.where(sobel_norm >= 0.08, np.clip(sobel_norm * 255.0, 0, 245), 0).astype(np.uint8)

    canny_rgba = np.zeros((h, w, 4), dtype=np.uint8)
    if min(h, w) >= 480 and np.any(edges):
        # Slightly thicken 1px Canny edges at high res so they stay legible in browser
        edges_vis = _morph_dilate_2d(edges.astype(np.float32), 3) > 0.5
    else:
        edges_vis = edges
    canny_rgba[edges_vis] = [244, 114, 182, 235]  # Distinct magenta-pink edges

    return {
        "sobel_mag": sobel_norm,
        "canny_edges": edges,
        "high_threshold": round(high_th, 4),
        "low_threshold": round(low_th, 4),
        "edge_density_pct": round(float(np.mean(edges) * 100.0), 3),
        "sobel_edges_base64": _encode_png_uri(Image.fromarray(sobel_rgba, mode="RGBA")),
        "canny_edges_base64": _encode_png_uri(Image.fromarray(canny_rgba, mode="RGBA")),
    }


def _select_primary_lesion_component(
    binary_mask: np.ndarray,
    fg_score: np.ndarray,
) -> Tuple[np.ndarray, int]:
    """
    Selects the dominant central-weighted connected foreground component via BFS
    (downscaling large frames temporarily to <= 320px for speed, then mapping back cleanly).
    """
    h, w = binary_mask.shape
    scale = 1.0
    max_dim = max(h, w)
    if max_dim > 320:
        scale = 320.0 / float(max_dim)
        sw = max(16, int(round(w * scale)))
        sh = max(16, int(round(h * scale)))
        work_mask = (
            np.asarray(
                Image.fromarray((binary_mask > 0).astype(np.uint8) * 255).resize((sw, sh), Image.Resampling.NEAREST)
            )
            > 127
        )
        work_score = np.asarray(
            Image.fromarray(fg_score.astype(np.float32), mode="F").resize((sw, sh), Image.Resampling.BILINEAR),
            dtype=np.float32,
        )
    else:
        sh, sw = h, w
        work_mask = binary_mask > 0
        work_score = fg_score

    visited = np.zeros((sh, sw), dtype=bool)
    best_score = -1.0
    best_pixels: List[Tuple[int, int]] = []
    min_area = max(12, int(0.003 * sh * sw))
    cy_mid, cx_mid = 0.5 * sh, 0.5 * sw

    ys, xs = np.nonzero(work_mask)
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if visited[y0, x0]:
            continue
        q: deque[Tuple[int, int]] = deque([(y0, x0)])
        visited[y0, x0] = True
        comp: List[Tuple[int, int]] = []
        while q:
            cy, cx = q.popleft()
            comp.append((cy, cx))
            for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                if 0 <= ny < sh and 0 <= nx < sw and not visited[ny, nx] and work_mask[ny, nx]:
                    visited[ny, nx] = True
                    q.append((ny, nx))
        if len(comp) < min_area:
            continue
        c_arr = np.asarray(comp, dtype=np.float32)
        mean_y = float(np.mean(c_arr[:, 0]))
        mean_x = float(np.mean(c_arr[:, 1]))
        dist_norm = math.sqrt(((mean_y - cy_mid) / max(1.0, sh)) ** 2 + ((mean_x - cx_mid) / max(1.0, sw)) ** 2)
        center_bonus = max(0.25, 1.0 - dist_norm)
        mean_fg = float(np.mean(work_score[c_arr[:, 0].astype(int), c_arr[:, 1].astype(int)]))
        score = len(comp) * center_bonus * (0.5 + mean_fg)
        if score > best_score:
            best_score = score
            best_pixels = comp

    if not best_pixels:
        return np.zeros((h, w), dtype=bool), 0

    sel_small = np.zeros((sh, sw), dtype=np.uint8)
    for py, px in best_pixels:
        sel_small[py, px] = 255

    if (sh, sw) != (h, w):
        sel_up = (
            np.asarray(Image.fromarray(sel_small).resize((w, h), Image.Resampling.NEAREST)) > 127
        )
        # Keep only native foreground pixels overlapping selected component (clean exact border)
        refined = (binary_mask > 0) & (_morph_dilate_2d(sel_up.astype(np.float32), 5) > 0.5)
        if np.any(refined):
            return refined, int(np.sum(refined))
        return sel_up, int(np.sum(sel_up))
    return sel_small > 127, int(np.sum(sel_small > 127))


def segment_lesion_classical(image_pil: Image.Image) -> Dict[str, Any]:
    """
    Performs unsupervised dermoscopic lesion segmentation + contour/shape extraction
    using CIE-Lab color distance, Otsu thresholding, morphological opening/closing,
    Canny/Sobel edges, and explicit segmentation uncertainty estimation.
    """
    rgb_img = image_pil.convert("RGB")
    orig_w, orig_h = rgb_img.size
    rgb_f32 = np.asarray(rgb_img, dtype=np.float32) / 255.0

    artifacts = detect_artifacts(rgb_f32)
    clean_rgb = artifacts["clean_rgb_f32"]
    vignette_mask = artifacts["vignette_mask"]
    clean_gray = (0.299 * clean_rgb[:, :, 0] + 0.587 * clean_rgb[:, :, 1] + 0.114 * clean_rgb[:, :, 2]).astype(np.float32)

    edges_info = compute_sobel_and_canny(clean_gray, vignette_mask=vignette_mask)

    # CIE-Lab color distance against outer non-vignette background skin median
    lab = _rgb_to_lab(clean_rgb)
    bh = max(1, int(round(orig_h * 0.12)))
    bw = max(1, int(round(orig_w * 0.12)))
    ring = np.ones((orig_h, orig_w), dtype=bool)
    ring[bh:max(bh, orig_h - bh), bw:max(bw, orig_w - bw)] = False
    bg_candidates = ring & (~vignette_mask)
    if int(np.sum(bg_candidates)) >= 50:
        bg_lab = np.median(lab[bg_candidates], axis=0)
        bg_source_ok = True
    else:
        valid_any = ~vignette_mask
        bg_lab = np.median(lab[valid_any], axis=0) if np.any(valid_any) else np.median(lab.reshape(-1, 3), axis=0)
        bg_source_ok = False

    diff_lab = lab - bg_lab[None, None, :]
    delta_e = np.sqrt(np.sum(diff_lab * diff_lab, axis=-1)).astype(np.float32)
    # Mild darkness cue helps capture deep pigmented lesions
    dark_cue = np.maximum(0.0, float(bg_lab[0]) - lab[:, :, 0]) * 0.5
    raw_fg = np.where(vignette_mask, 0.0, delta_e + dark_cue)

    valid_vals = raw_fg[~vignette_mask]
    p99 = float(np.quantile(valid_vals, 0.99)) if valid_vals.size > 0 else 0.0
    contrast_span = float(p99)
    if p99 > 1e-5:
        fg_norm = np.clip(raw_fg / p99, 0.0, 1.0).astype(np.float32)
    else:
        fg_norm = np.zeros_like(raw_fg, dtype=np.float32)

    # Smooth fg_norm slightly before Otsu to suppress sensor grain
    fg_smooth = _morph_close_2d(_morph_open_2d(fg_norm, 3), 3)
    otsu_t = _otsu_threshold(fg_smooth[~vignette_mask]) if valid_vals.size > 0 else 0.5
    raw_bin = (fg_smooth >= otsu_t) & (~vignette_mask)

    k_morph = max(3, min(11, int(round(min(orig_w, orig_h) / 90.0)) * 2 + 1))
    opened = _morph_open_2d(raw_bin.astype(np.float32), k_morph) > 0.5
    closed = _morph_close_2d(opened.astype(np.float32), k_morph) > 0.5

    lesion_mask, area_px = _select_primary_lesion_component(closed, fg_smooth)
    total_px = max(1, orig_w * orig_h)
    area_pct = round(float(area_px) / float(total_px) * 100.0, 2)

    # Extract 1px morphological boundary and geometry metrics
    uncertainty_reasons: List[str] = []
    if not bg_source_ok:
        uncertainty_reasons.append("Insufficient non-vignette border skin reference pixels.")
    if artifacts["hair_ratio"] > 0.12:
        uncertainty_reasons.append(f"Dense hair artifact load ({artifacts['hair_ratio']*100:.1f}% of frame).")
    if artifacts["reflection_ratio"] > 0.08:
        uncertainty_reasons.append(f"Strong specular glare/gel reflection ({artifacts['reflection_ratio']*100:.1f}% of frame).")
    if contrast_span < 12.0:
        uncertainty_reasons.append(f"Low CIE-Lab color separation against surrounding skin (span={contrast_span:.1f}).")

    mask_rgba = np.zeros((orig_h, orig_w, 4), dtype=np.uint8)
    boundary_rgba = np.zeros((orig_h, orig_w, 4), dtype=np.uint8)

    if area_px == 0:
        uncertainty_reasons.append("No coherent connected lesion foreground component detected.")
        return {
            "status": "UNAVAILABLE",
            "layer_kind": "ESTIMATED_LESION_BOUNDARY",
            "segmentation_method": "classical_cielab_otsu_morphology",
            "uncertainty_score": 1.0,
            "uncertainty_level": "HIGH",
            "uncertainty_reasons": uncertainty_reasons,
            "area_px": 0,
            "area_pct": 0.0,
            "perimeter_px": None,
            "circularity": None,
            "asymmetry_index": None,
            "centroid_px": None,
            "centroid_norm": None,
            "edge_density_pct": edges_info["edge_density_pct"],
            "sobel_high_threshold": edges_info["high_threshold"],
            "artifacts": {
                "hair_ratio": artifacts["hair_ratio"],
                "reflection_ratio": artifacts["reflection_ratio"],
                "vignette_ratio": artifacts["vignette_ratio"],
            },
            "dice": None,
            "iou": None,
            "mask_validation_status": "NO_ANNOTATED_MASKS_ON_DISK",
            "mask": lesion_mask,
            "mask_base64": _encode_png_uri(Image.fromarray(mask_rgba, mode="RGBA")),
            "boundary_base64": _encode_png_uri(Image.fromarray(boundary_rgba, mode="RGBA")),
            "sobel_edges_base64": edges_info["sobel_edges_base64"],
            "canny_edges_base64": edges_info["canny_edges_base64"],
        }

    # Outer 1-pixel boundary via morphological erosion diff
    eroded_1 = _morph_erode_2d(lesion_mask.astype(np.float32), 3) > 0.5
    perimeter_mask = lesion_mask & (~eroded_1)
    perimeter_px = int(np.sum(perimeter_mask))

    # Thicken display boundary proportionally to resolution (3..9)
    k_stroke = max(3, min(9, int(round(min(orig_w, orig_h) / 140.0)) * 2 + 1))
    boundary_vis = _morph_dilate_2d(perimeter_mask.astype(np.float32), k_stroke) > 0.5

    mask_rgba[lesion_mask] = [16, 185, 129, 95]  # Emerald translucent lesion mask
    boundary_rgba[boundary_vis] = [16, 235, 145, 240]  # Crisp emerald boundary

    yy, xx = np.nonzero(lesion_mask)
    cy = float(np.mean(yy))
    cx = float(np.mean(xx))
    centroid_px = {"x": int(round(cx)), "y": int(round(cy))}
    centroid_norm = normalize_point(cx, cy, orig_w, orig_h)

    circularity = round(
        max(0.0, min(1.0, (4.0 * math.pi * float(area_px)) / float(max(1, perimeter_px) ** 2))),
        4,
    )

    # Geometric symmetry index around bounding box / centroid via 180-deg reflection
    y_min, y_max = int(yy.min()), int(yy.max())
    x_min, x_max = int(xx.min()), int(xx.max())
    crop_mask = lesion_mask[y_min:y_max + 1, x_min:x_max + 1]
    rot180 = np.rot90(crop_mask, 2)
    union_area = float(np.sum(crop_mask | rot180))
    xor_area = float(np.sum(crop_mask ^ rot180))
    asymmetry_index = round(xor_area / max(1.0, union_area), 4)

    # Uncertainty scoring components
    bg_non_vig = (~lesion_mask) & (~vignette_mask)
    fg_de_mean = float(np.mean(delta_e[lesion_mask]))
    bg_de_mean = float(np.mean(delta_e[bg_non_vig])) if np.any(bg_non_vig) else fg_de_mean
    de_margin = fg_de_mean - bg_de_mean

    boundary_grad = float(np.mean(edges_info["sobel_mag"][boundary_vis])) if np.any(boundary_vis) else 0.0
    frame_edge_mask = np.zeros((orig_h, orig_w), dtype=bool)
    frame_edge_mask[0:2, :] = True
    frame_edge_mask[-2:, :] = True
    frame_edge_mask[:, 0:2] = True
    frame_edge_mask[:, -2:] = True
    border_touch_pct = float(np.sum(lesion_mask & frame_edge_mask)) / float(max(1, perimeter_px))

    if area_pct < 0.8:
        uncertainty_reasons.append(f"Very small estimated lesion area ({area_pct:.2f}% of frame).")
    elif area_pct > 82.0:
        uncertainty_reasons.append(f"Estimated mask covers {area_pct:.1f}% of frame (possible skin-background merge).")
    if border_touch_pct > 0.30:
        uncertainty_reasons.append(f"Lesion intersects image frame edge ({border_touch_pct*100:.0f}% of perimeter).")
    if boundary_grad < 0.09:
        uncertainty_reasons.append(f"Weak gradient strength along estimated contour ({boundary_grad:.3f}).")
    if de_margin < 7.0:
        uncertainty_reasons.append(f"Low color contrast between lesion and skin (deltaE margin={de_margin:.1f}).")

    # Aggregate bounded uncertainty score [0, 1]
    u_score = 0.0
    if de_margin < 15.0:
        u_score += min(0.35, max(0.0, (15.0 - de_margin) / 15.0 * 0.35))
    if boundary_grad < 0.20:
        u_score += min(0.25, max(0.0, (0.20 - boundary_grad) / 0.20 * 0.25))
    if border_touch_pct > 0.15:
        u_score += min(0.25, border_touch_pct * 0.40)
    if area_pct < 0.8 or area_pct > 82.0:
        u_score += 0.25
    if artifacts["hair_ratio"] > 0.10 or artifacts["reflection_ratio"] > 0.06:
        u_score += 0.15
    u_score = round(max(0.0, min(1.0, u_score)), 4)

    if u_score >= 0.65:
        u_level = "HIGH"
        seg_status = "UNCERTAIN"
    elif u_score >= 0.35:
        u_level = "MODERATE"
        seg_status = "UNCERTAIN"
    else:
        u_level = "LOW"
        seg_status = "OK"

    return {
        "status": seg_status,
        "layer_kind": "ESTIMATED_LESION_BOUNDARY",
        "segmentation_method": "classical_cielab_otsu_morphology",
        "uncertainty_score": u_score,
        "uncertainty_level": u_level,
        "uncertainty_reasons": uncertainty_reasons,
        "area_px": int(area_px),
        "area_pct": area_pct,
        "perimeter_px": int(perimeter_px),
        "circularity": circularity,
        "asymmetry_index": asymmetry_index,
        "centroid_px": centroid_px,
        "centroid_norm": centroid_norm,
        "boundary_gradient_strength": round(boundary_grad, 4),
        "color_contrast_delta_e_margin": round(de_margin, 2),
        "edge_density_pct": edges_info["edge_density_pct"],
        "sobel_high_threshold": edges_info["high_threshold"],
        "artifacts": {
            "hair_ratio": artifacts["hair_ratio"],
            "reflection_ratio": artifacts["reflection_ratio"],
            "vignette_ratio": artifacts["vignette_ratio"],
        },
        "dice": None,
        "iou": None,
        "mask_validation_status": "NO_ANNOTATED_MASKS_ON_DISK",
        "mask": lesion_mask,
        "mask_base64": _encode_png_uri(Image.fromarray(mask_rgba, mode="RGBA")),
        "boundary_base64": _encode_png_uri(Image.fromarray(boundary_rgba, mode="RGBA")),
        "sobel_edges_base64": edges_info["sobel_edges_base64"],
        "canny_edges_base64": edges_info["canny_edges_base64"],
    }
