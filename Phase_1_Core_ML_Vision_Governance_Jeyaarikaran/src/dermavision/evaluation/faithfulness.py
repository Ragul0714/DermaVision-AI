"""
DermaVision AI — On-Demand XAI Faithfulness & Sanity Verification.

Implements:
1. Deletion and Insertion perturbation curves + random-baseline matched control
2. Parameter-randomization sanity check on a deep-copied model (never mutating live weights)
"""

from __future__ import annotations

import copy
from typing import Any, Dict, Iterable, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _trapezoid_auc(xs: List[float], ys: List[float]) -> float:
    if len(xs) < 2:
        return float(ys[0]) if ys else 0.0
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(ys, xs))
    return float(np.trapz(ys, xs))


def _gaussian_blur_tensor(x: torch.Tensor) -> torch.Tensor:
    """Applies mild spatial smoothing to create an uninformative perturbation baseline."""
    c = x.shape[1]
    k1d = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0], dtype=x.dtype, device=x.device)
    k2d = ((k1d[:, None] * k1d[None, :]) / 256.0).view(1, 1, 5, 5).repeat(c, 1, 1, 1)
    blurred = F.conv2d(F.pad(x, (2, 2, 2, 2), mode="reflect"), k2d, groups=c)
    # Mix with per-channel image mean to neutralize lesion color signal cleanly
    mean_img = x.mean(dim=(2, 3), keepdim=True).expand_as(x)
    return 0.5 * blurred + 0.5 * mean_img


def compute_deletion_insertion_faithfulness(
    model: nn.Module,
    img_tensor: torch.Tensor,
    cam_224_f32: np.ndarray,
    target_class_idx: int,
    device: str = "cpu",
    temperature: float = 1.0,
    steps: Iterable[float] = (0.0, 0.1, 0.15, 0.25, 0.35, 0.50),
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Evaluates causal faithfulness via progressive Deletion (removing highest-CAM pixels)
    and Insertion (revealing highest-CAM pixels from baseline) plus a matched random control.
    """
    model.eval()
    x = img_tensor.to(device)
    if x.dim() == 3:
        x = x.unsqueeze(0)
    _, _, h, w = x.shape
    total_px = h * w

    cam = np.asarray(cam_224_f32, dtype=np.float32)
    if cam.shape != (h, w):
        t_cam = torch.from_numpy(cam).unsqueeze(0).unsqueeze(0)
        cam = F.interpolate(t_cam, size=(h, w), mode="bilinear", align_corners=False).squeeze().numpy()

    flat_order = np.argsort(-cam.ravel())
    rng = np.random.default_rng(seed)
    random_order = rng.permutation(total_px)

    baseline = _gaussian_blur_tensor(x)
    safe_temp = float(temperature) if float(temperature) > 1e-6 else 1.0

    step_list = sorted(set(float(s) for s in steps))
    del_probs: List[float] = []
    ins_probs: List[float] = []
    rand_del_probs: List[float] = []

    with torch.inference_mode():
        for frac in step_list:
            k = int(round(max(0.0, min(1.0, frac)) * total_px))
            mask_flat = np.zeros(total_px, dtype=np.float32)
            if k > 0:
                mask_flat[flat_order[:k]] = 1.0
            m_t = torch.from_numpy(mask_flat.reshape(1, 1, h, w)).to(device=device, dtype=x.dtype)

            # Deletion: replace top-k salient pixels with baseline
            x_del = x * (1.0 - m_t) + baseline * m_t
            p_del = float(torch.softmax(model(x_del) / safe_temp, dim=1)[0, target_class_idx].item())
            del_probs.append(round(p_del, 5))

            # Insertion: start from baseline and insert top-k salient pixels
            x_ins = baseline * (1.0 - m_t) + x * m_t
            p_ins = float(torch.softmax(model(x_ins) / safe_temp, dim=1)[0, target_class_idx].item())
            ins_probs.append(round(p_ins, 5))

            # Random control deletion
            rand_flat = np.zeros(total_px, dtype=np.float32)
            if k > 0:
                rand_flat[random_order[:k]] = 1.0
            r_t = torch.from_numpy(rand_flat.reshape(1, 1, h, w)).to(device=device, dtype=x.dtype)
            x_rand = x * (1.0 - r_t) + baseline * r_t
            p_rand = float(torch.softmax(model(x_rand) / safe_temp, dim=1)[0, target_class_idx].item())
            rand_del_probs.append(round(p_rand, 5))

    base_prob = del_probs[0] if step_list[0] == 0.0 else del_probs[0]
    idx_15 = step_list.index(0.15) if 0.15 in step_list else min(1, len(step_list) - 1)
    top15_drop = round(float(base_prob - del_probs[idx_15]), 4)
    rand15_drop = round(float(base_prob - rand_del_probs[idx_15]), 4)

    span = max(1e-6, step_list[-1] - step_list[0])
    del_auc = round(_trapezoid_auc(step_list, del_probs) / span, 4)
    ins_auc = round(_trapezoid_auc(step_list, ins_probs) / span, 4)

    return {
        "status": "COMPUTED",
        "steps": step_list,
        "baseline_probability": round(float(base_prob), 4),
        "deletion_curve": del_probs,
        "insertion_curve": ins_probs,
        "random_deletion_curve": rand_del_probs,
        "deletion_auc": del_auc,
        "insertion_auc": ins_auc,
        "top15_prob_drop": top15_drop,
        "random_top15_prob_drop": rand15_drop,
        "faithfulness_delta_vs_random": round(top15_drop - rand15_drop, 4),
    }


def compute_parameter_randomization_sanity(
    model: nn.Module,
    img_tensor: torch.Tensor,
    target_class_idx: int,
    method: str = "gradcam",
    device: str = "cpu",
    seed: int = 123,
) -> Dict[str, Any]:
    """
    Runs Adebayo et al. parameter randomization sanity test on an isolated deep copy
    of the model (randomizing classifier weights) to confirm attribution sensitivity.
    """
    from dermavision.models.gradcam import GradCAM

    orig_cam = GradCAM(model=model, device=device).generate_heatmap(img_tensor, target_class_idx, method=method)

    model_copy = copy.deepcopy(model).to(device)
    torch.manual_seed(seed)
    classifier = getattr(model_copy, "classifier", None)
    if classifier is not None:
        for mod in classifier.modules():
            if hasattr(mod, "reset_parameters"):
                mod.reset_parameters()

    rand_cam = GradCAM(model=model_copy, device=device).generate_heatmap(img_tensor, target_class_idx, method=method)
    a = orig_cam.ravel().astype(np.float64)
    b = rand_cam.ravel().astype(np.float64)
    l1_diff = round(float(np.mean(np.abs(a - b))), 4)
    a_std = float(np.std(a))
    b_std = float(np.std(b))
    if a_std > 1e-8 and b_std > 1e-8:
        corr = float(np.corrcoef(a, b)[0, 1])
    else:
        corr = 0.0

    return {
        "status": "PASSED" if l1_diff > 0.01 else "SENSITIVITY_LOW",
        "method": method,
        "l1_difference": l1_diff,
        "pearson_correlation": round(corr, 4),
        "meaningfully_changed": bool(l1_diff > 0.01 or abs(corr) < 0.90),
    }
