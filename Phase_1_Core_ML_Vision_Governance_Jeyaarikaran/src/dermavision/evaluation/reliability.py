"""
DermaVision AI — Domain Heuristics, External Calibration Sidecar & 6-State OOD Reliability Gate.

Implements:
- Unvalidated heuristic domain classification: DERMOSCOPIC, CLINICAL, UNSUPPORTED, UNKNOWN
- External SHA-256-tied post-hoc temperature scaling (never mutating best_model.pt)
- Quantitative uncertainty/OOD signals: MSP, Top-2 Margin, Entropy, Energy Score
- Strict ordered 6-state reliability evaluation:
    1. ANALYSIS_FAILED
    2. INSUFFICIENT_IMAGE_QUALITY
    3. UNSUPPORTED_IMAGE
    4. OUT_OF_DISTRIBUTION
    5. LOW_CONFIDENCE
    6. PREDICTION_AVAILABLE
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

CANONICAL_CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
DOMAIN_STATES = ("DERMOSCOPIC", "CLINICAL", "UNSUPPORTED", "UNKNOWN")
RELIABILITY_STATES = (
    "ANALYSIS_FAILED",
    "INSUFFICIENT_IMAGE_QUALITY",
    "UNSUPPORTED_IMAGE",
    "OUT_OF_DISTRIBUTION",
    "LOW_CONFIDENCE",
    "PREDICTION_AVAILABLE",
)

DEFAULT_CALIBRATION_PATH = Path("artifacts/v17_advanced/calibration_temperature.json")
DEFAULT_OOD_THRESHOLDS_PATH = Path("artifacts/v17_advanced/ood_thresholds.json")


def _default_thresholds() -> Dict[str, Any]:
    return {
        "thresholds_source": "BUILTIN_CONSERVATIVE_FALLBACK",
        "fitted_on": None,
        "checkpoint_sha256": None,
        "energy_max_ood": -2.0,
        "entropy_max_confidence": 1.60,
        "margin_min_confidence": 0.15,
        "msp_min_confidence": 0.45,
        "quality_min_dim": 64,
        "quality_min_sharpness": 0.4,
        "quality_min_contrast": 0.4,
    }


def load_external_calibration(
    checkpoint_sha256_full: Optional[str],
    calibration_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Loads external temperature scaling tied strictly to `checkpoint_sha256_full`.
    Never modifies the checkpoint; returns T=1.0 when absent or mismatched.
    """
    path = Path(calibration_path) if calibration_path else (Path(__file__).resolve().parents[3] / DEFAULT_CALIBRATION_PATH)
    if not checkpoint_sha256_full or not path.exists() or not path.is_file():
        return {
            "temperature": 1.0,
            "calibration_status": "UNCALIBRATED",
            "calibration_source": None,
        }
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        stored_sha = str(data.get("checkpoint_sha256", "")).strip().lower()
        t_val = float(data.get("temperature", 1.0))
        if stored_sha == checkpoint_sha256_full.strip().lower() and math.isfinite(t_val) and 0.05 <= t_val <= 50.0:
            return {
                "temperature": t_val,
                "calibration_status": "POST_HOC_TEMPERATURE_SCALED",
                "calibration_source": str(data.get("fitted_on", "external_validation_sidecar")),
                "val_ece_before": data.get("ece_before"),
                "val_ece_after": data.get("ece_after"),
            }
    except Exception:
        pass
    return {
        "temperature": 1.0,
        "calibration_status": "UNCALIBRATED",
        "calibration_source": None,
    }


def load_ood_thresholds(
    checkpoint_sha256_full: Optional[str] = None,
    thresholds_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Loads held-out validation OOD/abstention thresholds if tied to checkpoint or compatible."""
    path = Path(thresholds_path) if thresholds_path else (Path(__file__).resolve().parents[3] / DEFAULT_OOD_THRESHOLDS_PATH)
    if not path.exists() or not path.is_file():
        return _default_thresholds()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        stored_sha = str(data.get("checkpoint_sha256", "")).strip().lower()
        if checkpoint_sha256_full and stored_sha and stored_sha != checkpoint_sha256_full.strip().lower():
            return _default_thresholds()
        defaults = _default_thresholds()
        for k in ("energy_max_ood", "entropy_max_confidence", "margin_min_confidence", "msp_min_confidence", "quality_min_dim", "quality_min_sharpness", "quality_min_contrast"):
            if k in data and data[k] is not None:
                defaults[k] = float(data[k]) if "dim" not in k else int(data[k])
        defaults["thresholds_source"] = str(data.get("thresholds_source", "HELD_OUT_VALIDATION_QUANTILES"))
        defaults["fitted_on"] = data.get("fitted_on")
        defaults["checkpoint_sha256"] = data.get("checkpoint_sha256")
        return defaults
    except Exception:
        return _default_thresholds()


def classify_image_domain(
    image_pil: Image.Image,
    vignette_ratio: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Rule-based heuristic image domain classifier returning:
    DERMOSCOPIC | CLINICAL | UNSUPPORTED | UNKNOWN.
    Explicitly marked `domain_rules_validated=False` without external dataset validation.
    """
    rgb = np.asarray(image_pil.convert("RGB").resize((128, 128), Image.Resampling.BILINEAR), dtype=np.float32)
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    gray = 0.299 * r + 0.587 * g + 0.114 * b

    # Extreme blank/solid/clip check
    std_luma = float(np.std(gray))
    if std_luma < 4.5:
        return {
            "image_domain": "UNSUPPORTED",
            "domain_rules_validated": False,
            "reason": f"Near-uniform intensity image (std={std_luma:.2f}) unsuitable for skin lesion analysis.",
            "signals": {"luma_std": round(std_luma, 2)},
        }

    # Digital graphic / screenshot check (high concentration of exact clipped grays or neon primaries)
    cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b
    skin_ycbcr = (cb >= 75.0) & (cb <= 135.0) & (cr >= 130.0) & (cr <= 185.0) & (gray >= 25.0)
    # Also allow deeply pigmented lesions (warm dark brown/crimson)
    pigment_mask = (r >= b * 0.95) & (r >= g * 0.90) & (gray >= 15.0) & (gray <= 235.0)
    skin_or_lesion = skin_ycbcr | pigment_mask
    skin_share = float(np.mean(skin_or_lesion))

    # Neon/blue/green artificial pixel check
    max_c = np.max(rgb, axis=-1)
    min_c = np.min(rgb, axis=-1)
    sat = (max_c - min_c) / np.maximum(max_c, 1.0)
    neon_artificial = ((b > r + 35.0) | (g > r + 35.0)) & (sat > 0.35)
    neon_share = float(np.mean(neon_artificial))

    # Sharp graphic axis-aligned step transitions (UI bars / text / checkerboards)
    dy = np.abs(np.diff(gray, axis=0))
    dx = np.abs(np.diff(gray, axis=1))
    sharp_steps = float(np.mean((dy > 80.0))) + float(np.mean((dx > 80.0)))

    if skin_share < 0.18 or neon_share > 0.15 or sharp_steps > 0.12:
        return {
            "image_domain": "UNSUPPORTED",
            "domain_rules_validated": False,
            "reason": (
                f"Low skin/pigment chromatic match (skin_share={skin_share:.2f}, "
                f"artificial_color={neon_share:.2f}, graphic_edges={sharp_steps:.3f})."
            ),
            "signals": {
                "skin_share": round(skin_share, 4),
                "neon_share": round(neon_share, 4),
                "sharp_steps": round(sharp_steps, 4),
            },
        }

    # Estimate border vignette if not passed from boundary module
    if vignette_ratio is None:
        ring = np.ones((128, 128), dtype=bool)
        ring[14:114, 14:114] = False
        vig_ratio = float(np.mean(gray[ring] < 22.0))
    else:
        vig_ratio = float(vignette_ratio)

    # Smoothness & border homogeneity check: dermoscopy fills frame tightly with skin/lesion
    if vig_ratio >= 0.02 or (skin_share >= 0.65 and sharp_steps < 0.02):
        domain = "DERMOSCOPIC"
        reason = "Close-up skin/lesion chromatic distribution consistent with dermoscopic framing (unvalidated heuristic)."
    elif skin_share >= 0.35:
        domain = "CLINICAL"
        reason = "Mixed skin and non-dermoscopic background cues suggestive of clinical/macro framing (unvalidated domain)."
    else:
        domain = "UNKNOWN"
        reason = "Ambiguous imaging domain cues; heuristic rules are unvalidated without external datasets."

    return {
        "image_domain": domain,
        "domain_rules_validated": False,
        "reason": reason,
        "signals": {
            "skin_share": round(skin_share, 4),
            "vignette_ratio": round(vig_ratio, 4),
            "sharp_steps": round(sharp_steps, 4),
        },
    }


def compute_reliability_signals(logits_np: np.ndarray, temperature: float = 1.0) -> Dict[str, Any]:
    """Computes raw/calibrated softmax, MSP, top-2 margin, Shannon entropy, and energy score."""
    logits = np.asarray(logits_np, dtype=np.float64).ravel()
    if logits.size != 7 or not np.isfinite(logits).all():
        return {"finite": False}

    t = float(temperature) if (math.isfinite(float(temperature)) and float(temperature) > 1e-6) else 1.0

    def _softmax(vec: np.ndarray) -> np.ndarray:
        shifted = vec - np.max(vec)
        ex = np.exp(shifted)
        return ex / np.sum(ex)

    raw_probs = _softmax(logits)
    scaled_logits = logits / t
    cal_probs = _softmax(scaled_logits)

    sorted_p = np.sort(cal_probs)[::-1]
    msp = float(sorted_p[0])
    margin = float(sorted_p[0] - sorted_p[1]) if sorted_p.size > 1 else 1.0
    clipped = np.clip(cal_probs, 1e-12, 1.0)
    entropy = max(0.0, float(-np.sum(clipped * np.log2(clipped))))

    # Energy score: E(x) = -T * log(sum_c exp(logit_c / T))
    max_s = float(np.max(scaled_logits))
    lse = max_s + math.log(float(np.sum(np.exp(scaled_logits - max_s))))
    energy = float(-t * lse)

    return {
        "finite": True,
        "temperature": t,
        "raw_probabilities": {CANONICAL_CLASSES[i]: round(float(raw_probs[i]), 4) for i in range(7)},
        "probabilities": {CANONICAL_CLASSES[i]: round(float(cal_probs[i]), 4) for i in range(7)},
        "max_softmax_prob": round(msp, 4),
        "top2_margin": round(margin, 4),
        "entropy_bits": round(entropy, 4),
        "energy_score": round(energy, 4),
    }


def evaluate_reliability_state(
    signals: Dict[str, Any],
    quality_metrics: Dict[str, Any],
    domain_info: Dict[str, Any],
    thresholds: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Evaluates the strict ordered 6-state reliability classification:
      1. ANALYSIS_FAILED
      2. INSUFFICIENT_IMAGE_QUALITY
      3. UNSUPPORTED_IMAGE
      4. OUT_OF_DISTRIBUTION
      5. LOW_CONFIDENCE
      6. PREDICTION_AVAILABLE
    """
    th = thresholds or _default_thresholds()
    reasons: List[str] = []

    if not signals.get("finite", False):
        return {
            "reliability_status": "ANALYSIS_FAILED",
            "abstained": True,
            "reasons": ["Non-finite model logits or probabilities encountered."],
            "thresholds_source": th.get("thresholds_source"),
        }

    w = int(quality_metrics.get("width", 0))
    h = int(quality_metrics.get("height", 0))
    sharp = float(quality_metrics.get("sharpness_score", 0.0))
    contrast = float(quality_metrics.get("contrast_score", 0.0))
    min_dim = int(th.get("quality_min_dim", 64))
    min_sharp = float(th.get("quality_min_sharpness", 0.4))
    min_contrast = float(th.get("quality_min_contrast", 0.4))

    if min(w, h) < min_dim or sharp < min_sharp or contrast < min_contrast:
        if min(w, h) < min_dim:
            reasons.append(f"Image resolution {w}x{h} below minimum {min_dim}px requirement.")
        if sharp < min_sharp:
            reasons.append(f"Extreme blur / low edge sharpness ({sharp:.2f} < {min_sharp}).")
        if contrast < min_contrast:
            reasons.append(f"Extreme flat exposure / contrast ({contrast:.2f} < {min_contrast}).")
        return {
            "reliability_status": "INSUFFICIENT_IMAGE_QUALITY",
            "abstained": True,
            "reasons": reasons,
            "thresholds_source": th.get("thresholds_source"),
        }

    img_domain = str(domain_info.get("image_domain", "UNKNOWN")).upper()
    if img_domain == "UNSUPPORTED":
        reasons.append(str(domain_info.get("reason") or "Image classified as non-skin / unsupported domain."))
        return {
            "reliability_status": "UNSUPPORTED_IMAGE",
            "abstained": True,
            "reasons": reasons,
            "thresholds_source": th.get("thresholds_source"),
        }

    energy = float(signals["energy_score"])
    entropy = float(signals["entropy_bits"])
    margin = float(signals["top2_margin"])
    msp = float(signals["max_softmax_prob"])

    energy_max = float(th.get("energy_max_ood", -2.0))
    ent_max = float(th.get("entropy_max_confidence", 1.60))
    margin_min = float(th.get("margin_min_confidence", 0.15))
    msp_min = float(th.get("msp_min_confidence", 0.45))

    if energy > energy_max or img_domain == "CLINICAL":
        if energy > energy_max:
            reasons.append(f"OOD energy score elevated ({energy:.2f} > held-out threshold {energy_max:.2f}).")
        if img_domain == "CLINICAL":
            reasons.append("Clinical/macro framing detected (unvalidated non-dermoscopic domain).")
        return {
            "reliability_status": "OUT_OF_DISTRIBUTION",
            "abstained": True,
            "reasons": reasons,
            "thresholds_source": th.get("thresholds_source"),
        }

    if entropy > ent_max or margin < margin_min or msp < msp_min:
        if entropy > ent_max:
            reasons.append(f"Predictive entropy elevated ({entropy:.2f} > {ent_max:.2f} bits).")
        if margin < margin_min:
            reasons.append(f"Top-two probability margin small ({margin*100:.1f}% < {margin_min*100:.1f}%).")
        if msp < msp_min:
            reasons.append(f"Max calibrated probability low ({msp*100:.1f}% < {msp_min*100:.1f}%).")
        return {
            "reliability_status": "LOW_CONFIDENCE",
            "abstained": True,
            "reasons": reasons,
            "thresholds_source": th.get("thresholds_source"),
        }

    return {
        "reliability_status": "PREDICTION_AVAILABLE",
        "abstained": False,
        "reasons": [],
        "thresholds_source": th.get("thresholds_source"),
    }
