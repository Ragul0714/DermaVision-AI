"""Capture Phase 1 before/after internal test-set predictions and 7-class logits.

Usage:
    .venv/Scripts/python.exe scripts/phase1_snapshot_test_predictions.py --mode before
    .venv/Scripts/python.exe scripts/phase1_snapshot_test_predictions.py --mode after
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from dermavision.inference.predictor import CANONICAL_CLASSES, DermaVisionPredictor  # noqa: E402

DEFAULT_TEST_CSV = REPO_ROOT / "data" / "manifests" / "unified_test.csv"
DEFAULT_CHECKPOINT = REPO_ROOT / "artifacts" / "checkpoints" / "best_model.pt"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "artifacts" / "v17_advanced" / "phase1"


def _read_exif_orientation(img: Image.Image) -> int:
    try:
        exif = img.getexif()
        if exif:
            val = exif.get(274, 1)
            if isinstance(val, int) and 1 <= val <= 8:
                return val
    except Exception:
        pass
    return 1


def _extract_logits_list(raw_logits: Any) -> List[float]:
    if isinstance(raw_logits, dict):
        return [float(raw_logits[c]) for c in CANONICAL_CLASSES]
    if isinstance(raw_logits, (list, tuple)):
        return [float(x) for x in raw_logits]
    raise TypeError(f"Unsupported raw_logits container type: {type(raw_logits).__name__}")


def _extract_probs_dict(probs: Any) -> Dict[str, float]:
    if isinstance(probs, dict):
        return {c: float(probs[c]) for c in CANONICAL_CLASSES}
    if isinstance(probs, (list, tuple)) and len(probs) == len(CANONICAL_CLASSES):
        return {c: float(probs[i]) for i, c in enumerate(CANONICAL_CLASSES)}
    raise TypeError(f"Unsupported probabilities container type: {type(probs).__name__}")


def run_snapshot(
    test_csv: Path,
    checkpoint_path: Path,
    output_path: Path,
    mode: str,
) -> Dict[str, Any]:
    if not test_csv.is_file():
        raise FileNotFoundError(f"Test manifest not found: {test_csv}")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    predictor = DermaVisionPredictor(checkpoint_path=str(checkpoint_path), device=device)

    with test_csv.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))

    records: List[Dict[str, Any]] = []
    missing_rows: List[str] = []
    start_t = time.time()

    for idx, row in enumerate(rows):
        image_id = str(row.get("image_id", f"row_{idx}"))
        raw_path = Path(str(row.get("image_path", "")))
        img_path = raw_path if raw_path.is_absolute() else (REPO_ROOT / raw_path)
        if not img_path.is_file():
            missing_rows.append(image_id)
            continue

        with Image.open(img_path) as img:
            exif_ori = _read_exif_orientation(img)
            orig_w, orig_h = img.size
            orig_mode = str(img.mode)
            if mode == "after" and hasattr(predictor, "predict_preprocessed"):
                from dermavision.inference.geometry import load_and_preprocess_image

                preprocessed = load_and_preprocess_image(img_path)
                pred_res = predictor.predict_preprocessed(preprocessed)
            else:
                img.load()
                pred_res = predictor.predict(img)

        probs = _extract_probs_dict(pred_res["probabilities"])
        logits = _extract_logits_list(pred_res["raw_logits"])
        records.append(
            {
                "image_id": image_id,
                "lesion_id": str(row.get("lesion_id", "")),
                "dx": str(row.get("dx", "")).lower().strip(),
                "dataset_source": str(row.get("dataset_source", "")),
                "exif_orientation": exif_ori,
                "original_size": [int(orig_w), int(orig_h)],
                "color_mode": orig_mode,
                "predicted_class": str(pred_res["predicted_code"]).lower().strip(),
                "confidence": float(pred_res["confidence"]),
                "probabilities": probs,
                "logits": logits,
                "logits_by_class": {c: logits[i] for i, c in enumerate(CANONICAL_CLASSES)},
            }
        )

    elapsed_s = round(time.time() - start_t, 3)
    payload: Dict[str, Any] = {
        "schema_version": "phase1_test_snapshot_v1",
        "mode": mode,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "test_csv": str(test_csv.relative_to(REPO_ROOT)),
        "checkpoint": str(checkpoint_path.relative_to(REPO_ROOT)),
        "checkpoint_sha256": str(getattr(predictor, "checkpoint_sha256", "")),
        "device": device,
        "canonical_classes": list(CANONICAL_CLASSES),
        "total_manifest_rows": len(rows),
        "processed_count": len(records),
        "missing_count": len(missing_rows),
        "missing_image_ids": missing_rows,
        "elapsed_seconds": elapsed_s,
        "records": records,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def compare_snapshots(before_path: Path, after_path: Path, diff_path: Path) -> Dict[str, Any]:
    before_data = json.loads(before_path.read_text(encoding="utf-8"))
    after_data = json.loads(after_path.read_text(encoding="utf-8"))

    before_map = {r["image_id"]: r for r in before_data.get("records", [])}
    after_map = {r["image_id"]: r for r in after_data.get("records", [])}

    common_ids = [img_id for img_id in before_map if img_id in after_map]
    missing_in_after = [img_id for img_id in before_map if img_id not in after_map]
    added_in_after = [img_id for img_id in after_map if img_id not in before_map]

    changed_images: List[Dict[str, Any]] = []
    max_logit_diff = 0.0
    max_prob_diff = 0.0
    unrotated_max_logit_diff = 0.0
    unrotated_max_prob_diff = 0.0
    unrotated_count = 0
    rotated_count = 0

    for img_id in common_ids:
        b = before_map[img_id]
        a = after_map[img_id]
        logit_diff = max(abs(float(x) - float(y)) for x, y in zip(b["logits"], a["logits"]))
        prob_diff = max(
            abs(float(b["probabilities"][c]) - float(a["probabilities"][c]))
            for c in CANONICAL_CLASSES
        )
        max_logit_diff = max(max_logit_diff, logit_diff)
        max_prob_diff = max(max_prob_diff, prob_diff)

        is_unrotated = int(b.get("exif_orientation", 1)) == 1
        if is_unrotated:
            unrotated_count += 1
            unrotated_max_logit_diff = max(unrotated_max_logit_diff, logit_diff)
            unrotated_max_prob_diff = max(unrotated_max_prob_diff, prob_diff)
        else:
            rotated_count += 1

        class_changed = b["predicted_class"] != a["predicted_class"]
        if class_changed or logit_diff > 1e-4 or prob_diff > 1e-5:
            reasons: List[str] = []
            if not is_unrotated:
                reasons.append(f"EXIF orientation tag={b.get('exif_orientation')}")
            if b.get("color_mode") != "RGB":
                reasons.append(f"Original color mode={b.get('color_mode')}")
            if not reasons:
                reasons.append("Numerical floating-point / preprocessing delta")
            changed_images.append(
                {
                    "image_id": img_id,
                    "exif_orientation": b.get("exif_orientation", 1),
                    "color_mode": b.get("color_mode", "RGB"),
                    "before_predicted_class": b["predicted_class"],
                    "after_predicted_class": a["predicted_class"],
                    "class_changed": class_changed,
                    "max_logit_abs_diff": round(logit_diff, 8),
                    "max_prob_abs_diff": round(prob_diff, 8),
                    "reason": "; ".join(reasons),
                }
            )

    diff_summary: Dict[str, Any] = {
        "schema_version": "phase1_pre_vs_post_diff_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "before_snapshot": str(before_path.relative_to(REPO_ROOT)),
        "after_snapshot": str(after_path.relative_to(REPO_ROOT)),
        "before_count": len(before_map),
        "after_count": len(after_map),
        "common_count": len(common_ids),
        "missing_in_after": missing_in_after,
        "added_in_after": added_in_after,
        "unrotated_count": unrotated_count,
        "rotated_count": rotated_count,
        "max_logit_abs_diff": max_logit_diff,
        "max_prob_abs_diff": max_prob_diff,
        "unrotated_max_logit_abs_diff": unrotated_max_logit_diff,
        "unrotated_max_prob_abs_diff": unrotated_max_prob_diff,
        "changed_count": len(changed_images),
        "changed_images": changed_images,
    }
    diff_path.write_text(json.dumps(diff_summary, indent=2), encoding="utf-8")
    return diff_summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Capture Phase 1 test predictions before/after changes.")
    parser.add_argument("--mode", choices=["before", "after"], required=True)
    parser.add_argument("--test-csv", type=Path, default=DEFAULT_TEST_CSV)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    out_name = "pre_change_test_predictions.json" if args.mode == "before" else "post_change_test_predictions.json"
    out_path = args.output_dir / out_name
    payload = run_snapshot(
        test_csv=args.test_csv,
        checkpoint_path=args.checkpoint,
        output_path=out_path,
        mode=args.mode,
    )
    print(
        f"[Phase1Snapshot:{args.mode}] processed={payload['processed_count']}/{payload['total_manifest_rows']} "
        f"missing={payload['missing_count']} device={payload['device']} elapsed={payload['elapsed_seconds']}s -> {out_path}"
    )

    if args.mode == "after":
        before_path = args.output_dir / "pre_change_test_predictions.json"
        if not before_path.is_file():
            print(f"[ERROR] Missing baseline snapshot for comparison: {before_path}", file=sys.stderr)
            return 2
        diff_path = args.output_dir / "pre_vs_post_diff.json"
        diff = compare_snapshots(before_path=before_path, after_path=out_path, diff_path=diff_path)
        print(
            f"[Phase1Diff] common={diff['common_count']} unrotated={diff['unrotated_count']} rotated={diff['rotated_count']} "
            f"changed={diff['changed_count']} unrotated_max_prob_diff={diff['unrotated_max_prob_abs_diff']:.8f} -> {diff_path}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
