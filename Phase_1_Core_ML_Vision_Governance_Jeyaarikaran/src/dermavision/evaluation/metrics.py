"""
DermaVision AI — Comprehensive Evaluation Metrics Suite.
Computes 15 clinical and research metrics:
- Overall & Balanced Accuracy
- Macro Precision, Recall, F1, Weighted F1
- Per-Class Precision, Recall, F1, Support
- One-vs-Rest ROC-AUC (per-class & macro)
- Top-2 Accuracy
- Expected Calibration Error (ECE)
"""

from __future__ import annotations

import math
from typing import Dict, Any, List, Optional
from pathlib import Path
import numpy as np

try:
    import torch
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

from dermavision.logging_config import logger
from dermavision.evaluation.calibration import compute_ece
from dermavision.evaluation.confusion_matrix import generate_evaluation_artifacts

CANONICAL_CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]


def compute_ovr_roc_auc(y_true_binary: np.ndarray, y_score: np.ndarray) -> Optional[float]:
    """
    Computes binary ROC-AUC using the tie-adjusted Mann-Whitney U rank statistic.
    Returns None when either positive or negative class has zero support.
    """
    y_bin = np.asarray(y_true_binary)
    scores = np.asarray(y_score, dtype=np.float64)
    pos_mask = (y_bin == 1)
    neg_mask = (y_bin == 0)
    n_pos = int(np.sum(pos_mask))
    n_neg = int(np.sum(neg_mask))

    if n_pos == 0 or n_neg == 0:
        return None

    # Average mid-ranks (1-based) so tied scores receive identical ranks
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    n = len(scores)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        ranks[order[i:j]] = avg_rank
        i = j

    rank_sum_pos = float(np.sum(ranks[pos_mask]))
    u_stat = rank_sum_pos - (n_pos * (n_pos + 1)) / 2.0
    auc = u_stat / (n_pos * n_neg)
    return round(float(auc), 4)


def compute_full_evaluation_metrics(
    y_true: List[int],
    y_pred: List[int],
    y_probs: np.ndarray,
    canonical_classes: List[str] = CANONICAL_CLASSES
) -> Dict[str, Any]:
    """
    Computes all 15 clinical evaluation metrics.
    """
    y_t = np.array(y_true)
    y_p = np.array(y_pred)
    num_classes = len(canonical_classes)
    total_samples = len(y_t)

    # 1. Overall Accuracy
    overall_acc = float(np.mean(y_t == y_p)) if total_samples > 0 else 0.0

    # 2. Top-2 Accuracy
    if total_samples > 0 and y_probs.ndim == 2 and y_probs.shape[1] > 0:
        top_k = min(2, y_probs.shape[1])
        top2_preds = np.argsort(y_probs, axis=1)[:, -top_k:]
        top2_correct = sum(y_t[i] in top2_preds[i] for i in range(total_samples))
        top2_acc = float(top2_correct / total_samples)
    else:
        top2_acc = 0.0

    # 3. Per-class metrics
    per_class = {}
    precisions = []
    recalls = []
    f1s = []
    supports = []
    auc_scores: List[float] = []

    for c in range(num_classes):
        c_name = canonical_classes[c]
        tp = int(np.sum((y_p == c) & (y_t == c)))
        fp = int(np.sum((y_p == c) & (y_t != c)))
        fn = int(np.sum((y_p != c) & (y_t == c)))
        support = int(np.sum(y_t == c))

        prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = float(2 * (prec * rec) / (prec + rec)) if (prec + rec) > 0 else 0.0

        # One-vs-Rest ROC-AUC
        if total_samples > 0 and y_probs.ndim == 2 and c < y_probs.shape[1]:
            binary_true = (y_t == c).astype(int)
            class_probs = y_probs[:, c]
            auc = compute_ovr_roc_auc(binary_true, class_probs)
        else:
            auc = None

        per_class[c_name] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": support,
            "roc_auc": round(auc, 4) if auc is not None else None
        }
        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)
        supports.append(support)
        if auc is not None:
            auc_scores.append(auc)

    balanced_acc = float(np.mean(recalls)) if recalls else 0.0
    macro_precision = float(np.mean(precisions)) if precisions else 0.0
    macro_recall = float(np.mean(recalls)) if recalls else 0.0
    macro_f1 = float(np.mean(f1s)) if f1s else 0.0
    macro_roc_auc: Optional[float] = round(float(np.mean(auc_scores)), 4) if auc_scores else None

    # Weighted F1
    total_support = sum(supports)
    weighted_f1 = float(sum(f * s for f, s in zip(f1s, supports)) / max(total_support, 1))

    # Expected Calibration Error (ECE)
    ece, bin_details = compute_ece(y_probs, y_t, num_bins=10)

    return {
        "overall_accuracy": round(overall_acc, 4),
        "balanced_accuracy": round(balanced_acc, 4),
        "top2_accuracy": round(top2_acc, 4),
        "macro_precision": round(macro_precision, 4),
        "macro_recall": round(macro_recall, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "macro_roc_auc": macro_roc_auc,
        "expected_calibration_error": ece,
        "calibration_bins": bin_details,
        "per_class": per_class
    }


def evaluate_model_on_dataset(
    model: Any,
    data_loader: Any,
    output_dir: Path,
    temperature: float = 1.0,
    device: str = "cpu"
) -> Dict[str, Any]:
    """
    Evaluates model across data_loader, applies temperature scaling,
    computes full metrics suite, and writes evaluation artifacts.
    """
    if not TORCH_AVAILABLE:
        raise RuntimeError("PyTorch is required for evaluation.")

    model.to(device)
    model.eval()

    all_logits = []
    all_targets = []
    all_image_ids = []

    with torch.inference_mode():
        for batch in data_loader:
            if isinstance(batch, (list, tuple)):
                images, targets = batch[0], batch[1]
                meta = batch[2] if len(batch) > 2 else {}
            else:
                images, targets = batch["image"], batch["label"]
                meta = batch.get("metadata", {})

            images = images.to(device)
            logits = model(images)

            all_logits.append(logits.cpu())
            all_targets.extend(targets.numpy().tolist() if hasattr(targets, "numpy") else list(targets))

            if isinstance(meta, dict) and "image_id" in meta:
                all_image_ids.extend(meta["image_id"])
            elif isinstance(meta, list):
                all_image_ids.extend([m.get("image_id", "img") for m in meta])
            else:
                all_image_ids.extend([f"sample_{len(all_image_ids)+i}" for i in range(len(targets))])

    if not all_logits:
        raise ValueError("Evaluation data_loader produced 0 samples; cannot compute evaluation metrics.")

    safe_temp = float(temperature) if (temperature is not None and math.isfinite(float(temperature)) and float(temperature) > 1e-4) else 1.0
    logits_tensor = torch.cat(all_logits, dim=0)
    scaled_logits = logits_tensor / safe_temp
    probs_tensor = F.softmax(scaled_logits, dim=1)

    y_probs = probs_tensor.numpy()
    y_preds = np.argmax(y_probs, axis=1).tolist()
    y_true = all_targets

    metrics = compute_full_evaluation_metrics(y_true, y_preds, y_probs)
    metrics["temperature"] = round(safe_temp, 4)

    # Generate artifacts
    generate_evaluation_artifacts(
        y_true=y_true,
        y_pred=y_preds,
        y_probs=y_probs,
        image_ids=all_image_ids,
        metrics=metrics,
        output_dir=output_dir
    )

    return metrics

