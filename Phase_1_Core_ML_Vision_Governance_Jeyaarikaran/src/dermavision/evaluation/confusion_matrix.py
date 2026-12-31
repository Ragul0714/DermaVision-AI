"""
DermaVision AI — Confusion Matrix & Error Analysis Artifact Generator.
Produces structured 7x7 confusion matrices, textual classification reports,
and error_analysis.csv for clinical review.
"""

from pathlib import Path
from typing import List, Dict, Any
import json
import numpy as np
import pandas as pd
from dermavision.logging_config import logger

CANONICAL_CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]

def generate_evaluation_artifacts(
    y_true: List[int],
    y_pred: List[int],
    y_probs: np.ndarray,
    image_ids: List[str],
    metrics: Dict[str, Any],
    output_dir: Path,
    canonical_classes: List[str] = CANONICAL_CLASSES
) -> Dict[str, Path]:
    """
    Generates and saves:
    1. confusion_matrix.json
    2. classification_report.txt
    3. error_analysis.csv
    4. metrics.json
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    y_t = np.array(y_true)
    y_p = np.array(y_pred)
    num_classes = len(canonical_classes)

    # 1. 7x7 Confusion Matrix
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(y_t, y_p):
        cm[t, p] += 1

    cm_data = {
        "classes": canonical_classes,
        "matrix": cm.tolist()
    }
    cm_path = out / "confusion_matrix.json"
    with open(cm_path, "w", encoding="utf-8") as f:
        json.dump(cm_data, f, indent=2)

    def _fmt(val: Any) -> str:
        return f"{float(val):.4f}" if isinstance(val, (int, float)) and not isinstance(val, bool) else "N/A"

    # 2. Classification Report Text
    report_lines = [
        "=" * 78,
        "DERMAVISION AI — RESEARCH EVALUATION & AUDIT REPORT",
        "=" * 78,
        f"Overall Accuracy:  {_fmt(metrics.get('overall_accuracy'))}",
        f"Balanced Accuracy: {_fmt(metrics.get('balanced_accuracy'))}",
        f"Macro F1-Score:    {_fmt(metrics.get('macro_f1'))}",
        f"Macro Precision:   {_fmt(metrics.get('macro_precision'))}",
        f"Macro Recall:      {_fmt(metrics.get('macro_recall'))}",
        "-" * 78,
        f"{'Class':<8} {'Precision':<12} {'Recall':<12} {'F1-Score':<12} {'Support':<10}",
        "-" * 78
    ]

    per_class = metrics.get("per_class", {})
    for c in canonical_classes:
        stats = per_class.get(c, {})
        prec = _fmt(stats.get("precision"))
        rec = _fmt(stats.get("recall"))
        f1 = _fmt(stats.get("f1"))
        supp = int(stats.get("support", 0) or 0)
        report_lines.append(f"{c:<8} {prec:<12} {rec:<12} {f1:<12} {supp:<10d}")

    report_lines.append("=" * 78)
    report_text = "\n".join(report_lines)
    report_path = out / "classification_report.txt"
    report_path.write_text(report_text, encoding="utf-8")

    # 3. Error Analysis CSV
    error_rows = []
    for idx, (img_id, t, p) in enumerate(zip(image_ids, y_t, y_p)):
        if t != p:
            true_name = canonical_classes[t]
            pred_name = canonical_classes[p]
            pred_conf = float(y_probs[idx, p])
            true_conf = float(y_probs[idx, t])
            error_rows.append({
                "image_id": img_id,
                "ground_truth": true_name,
                "predicted": pred_name,
                "confidence": round(pred_conf, 4),
                "ground_truth_prob": round(true_conf, 4),
                "margin": round(pred_conf - true_conf, 4)
            })

    error_columns = ["image_id", "ground_truth", "predicted", "confidence", "ground_truth_prob", "margin"]
    error_df = pd.DataFrame(error_rows, columns=error_columns)
    error_path = out / "error_analysis.csv"
    error_df.to_csv(error_path, index=False)

    # 4. Save full metrics JSON
    metrics_path = out / "metrics.json"
    full_export = dict(metrics)
    full_export["confusion_matrix"] = cm_data
    full_export["total_test_samples"] = len(y_t)
    full_export["total_errors"] = len(error_rows)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(full_export, f, indent=2)

    logger.info(f"[Artifacts] Evaluation artifacts successfully written to: {out}")
    return {
        "confusion_matrix": cm_path,
        "classification_report": report_path,
        "error_analysis": error_path,
        "metrics": metrics_path
    }

