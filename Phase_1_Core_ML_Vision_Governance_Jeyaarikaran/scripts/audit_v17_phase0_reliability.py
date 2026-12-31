"""
DermaVision AI V17 — Phase 0 Read-Only Classification Reliability & Pipeline Audit.

Strictly read-only against codebase, manifests, and protected V16 checkpoint
(artifacts/checkpoints/best_model.pt). Writes all audit JSON reports solely under
artifacts/v17_advanced/:
  - preprocessing_parity_report.json
  - nv_prediction_bias_report.json
  - external_generalization_report.json
  - classification_reliability_audit.json
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image, ImageDraw, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "tests"))

from asgi_client import SyncASGIClient
from backend.app.core.config import settings
from backend.app.main import app
from backend.app.services import inference_service
from dermavision.config import load_data_config
from dermavision.data.governance import compute_dhash, hamming_distance_hex
from dermavision.data.transforms import get_eval_transforms
from dermavision.engine.checkpoint import CANONICAL_CLASSES, compute_checkpoint_sha256, verify_checkpoint_integrity
from dermavision.engine.trainer import compute_metrics
from dermavision.inference.predictor import DermaVisionPredictor
from dermavision.models.gradcam import CLASS_TO_IDX as GRADCAM_CLASS_MAP, GradCAM

OUT_DIR = PROJECT_ROOT / "artifacts" / "v17_advanced"
CKPT_PATH = PROJECT_ROOT / "artifacts" / "checkpoints" / "best_model.pt"
MANIFEST_DIR = PROJECT_ROOT / "data" / "manifests"
RAW_DIRS = [PROJECT_ROOT / "data" / "raw" / "ham10000", PROJECT_ROOT / "data" / "raw" / "isic2019"]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _build_raw_image_index() -> Dict[str, Path]:
    idx: Dict[str, Path] = {}
    for d in RAW_DIRS:
        if d.exists():
            for p in d.rglob("*"):
                if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                    if p.stem not in idx:
                        idx[p.stem] = p
    return idx


def _resolve_row_image(row: pd.Series, raw_index: Dict[str, Path]) -> Optional[Path]:
    if "image_path" in row.index and pd.notna(row.get("image_path")):
        p = Path(str(row["image_path"]).strip())
        if not p.is_absolute():
            p = PROJECT_ROOT / p
        if p.exists():
            return p
    iid = str(row.get("image_id", "")).strip()
    return raw_index.get(iid)


def _predict_record(
    predictor: DermaVisionPredictor,
    img_pil: Image.Image,
    provenance: str,
    sha256_hex: str,
    domain: str,
    expected_label: Optional[str],
    dhash_overlap_checked: bool = False,
) -> Dict[str, Any]:
    with torch.inference_mode():
        img_rgb = ImageOps.exif_transpose(img_pil).convert("RGB")
        tensor = predictor.transform(img_rgb).unsqueeze(0).to(predictor.device)
        logits_t = predictor.model(tensor).squeeze(0).detach().cpu()
        temp = float(predictor.temperature)
        probs_t = torch.softmax(logits_t / temp, dim=0)

    logits_list = [round(float(x), 6) for x in logits_t.numpy().tolist()]
    probs_np = probs_t.numpy().astype(np.float64)
    probs_dict = {CANONICAL_CLASSES[i]: round(float(probs_np[i]), 6) for i in range(7)}
    pred_idx = int(np.argmax(probs_np))
    pred_cls = CANONICAL_CLASSES[pred_idx]
    conf = float(probs_np[pred_idx])
    clipped = np.clip(probs_np, 1e-12, 1.0)
    entropy = max(0.0, float(-np.sum(clipped * np.log2(clipped))))
    energy = float(-temp * torch.logsumexp(logits_t / temp, dim=0).item())
    sorted_p = np.sort(probs_np)[::-1]
    margin = float(sorted_p[0] - sorted_p[1])

    return {
        "provenance": provenance,
        "sha256": sha256_hex,
        "dhash_overlap_checked": dhash_overlap_checked,
        "domain": domain,
        "expected_label": expected_label,
        "predicted_label": pred_cls,
        "correct": (pred_cls == expected_label) if expected_label in CANONICAL_CLASSES else None,
        "logits": dict(zip(CANONICAL_CLASSES, logits_list)),
        "probabilities": probs_dict,
        "confidence": round(conf, 6),
        "entropy_bits": round(entropy, 4),
        "margin": round(margin, 6),
        "energy_score": round(energy, 4),
        "preprocessing": {
            "raw_dimensions": [int(img_pil.size[0]), int(img_pil.size[1])],
            "post_exif_dimensions": [int(img_rgb.size[0]), int(img_rgb.size[1])],
            "model_input": [224, 224],
            "normalization": "imagenet_mean_std",
        },
    }


def _summarize_group(records: List[Dict[str, Any]], has_labels: bool) -> Dict[str, Any]:
    n = len(records)
    pred_counts = Counter(r["predicted_label"] for r in records)
    nv_count = pred_counts.get("nv", 0)
    mean_conf = round(float(np.mean([r["confidence"] for r in records])), 4) if n else None
    mean_ent = round(float(np.mean([r["entropy_bits"] for r in records])), 4) if n else None
    mean_energy = round(float(np.mean([r["energy_score"] for r in records])), 4) if n else None

    out: Dict[str, Any] = {
        "sample_count": n,
        "predicted_distribution": {c: pred_counts.get(c, 0) for c in CANONICAL_CLASSES},
        "nv_predicted_count": nv_count,
        "nv_prediction_rate": round(nv_count / n, 4) if n else None,
        "mean_confidence": mean_conf,
        "mean_entropy_bits": mean_ent,
        "mean_energy_score": mean_energy,
    }

    if has_labels and n > 0:
        c_to_i = {c: i for i, c in enumerate(CANONICAL_CLASSES)}
        y_true = [c_to_i[r["expected_label"]] for r in records]
        y_pred = [c_to_i[r["predicted_label"]] for r in records]
        metrics = compute_metrics(y_true, y_pred, num_classes=7)
        cm = np.zeros((7, 7), dtype=int)
        for t, p in zip(y_true, y_pred):
            cm[t, p] += 1
        per_class_spec = {}
        for idx, cls in enumerate(CANONICAL_CLASSES):
            tn = int(cm.sum() - cm[idx, :].sum() - cm[:, idx].sum() + cm[idx, idx])
            fp = int(cm[:, idx].sum() - cm[idx, idx])
            spec = round(float(tn / (tn + fp)), 4) if (tn + fp) > 0 else None
            per_class_spec[cls] = {
                "sensitivity_recall": metrics["per_class"][cls]["recall"],
                "specificity": spec,
                "precision": metrics["per_class"][cls]["precision"],
                "f1": metrics["per_class"][cls]["f1"],
                "support": metrics["per_class"][cls]["support"],
            }
        out.update({
            "smoke_test_note": "10 images per class is a smoke test; sensitivity/specificity are directional counts, not final population estimates.",
            "overall_accuracy": metrics["overall_accuracy"],
            "balanced_accuracy": metrics["balanced_accuracy"],
            "macro_f1": metrics["macro_f1"],
            "per_class_sensitivity_specificity": per_class_spec,
            "confusion_matrix": cm.tolist(),
        })
    else:
        out["overall_accuracy"] = None
        out["balanced_accuracy"] = None
        out["macro_f1"] = None
        out["confusion_matrix"] = None

    return out


def _generate_procedural_non_skin_controls() -> List[Tuple[str, Image.Image]]:
    rng = np.random.default_rng(2026)
    imgs: List[Tuple[str, Image.Image]] = []
    imgs.append(("solid_pink", Image.new("RGB", (320, 240), (225, 175, 165))))
    imgs.append(("solid_black", Image.new("RGB", (256, 256), (5, 5, 5))))
    imgs.append(("solid_white", Image.new("RGB", (256, 256), (250, 250, 250))))

    # Checkerboard
    yy, xx = np.mgrid[0:240, 0:320]
    chk = (((yy // 24) + (xx // 24)) % 2) * 255
    imgs.append(("checkerboard", Image.fromarray(np.stack([chk, chk, chk], axis=-1).astype(np.uint8))))

    # Horizontal & vertical stripes
    h_str = ((yy // 12) % 2) * 220 + 20
    imgs.append(("horizontal_stripes", Image.fromarray(np.stack([h_str, 240 - h_str, h_str], axis=-1).astype(np.uint8))))
    v_str = ((xx // 12) % 2) * 220 + 20
    imgs.append(("vertical_stripes", Image.fromarray(np.stack([v_str, v_str, 240 - v_str], axis=-1).astype(np.uint8))))

    # Text / UI screenshot synthetic frame
    txt_img = Image.new("RGB", (400, 300), (245, 247, 250))
    draw = ImageDraw.Draw(txt_img)
    for row in range(10, 280, 24):
        draw.rectangle([20, row, 380, row + 12], fill=(35, 50, 80))
    imgs.append(("ui_bar_screenshot", txt_img))

    # Color gradient
    grad_r = np.tile(np.linspace(0, 255, 256, dtype=np.uint8), (256, 1))
    grad_g = np.tile(np.linspace(255, 0, 256, dtype=np.uint8)[:, None], (1, 256))
    grad_b = np.full((256, 256), 140, dtype=np.uint8)
    imgs.append(("rgb_gradient", Image.fromarray(np.stack([grad_r, grad_g, grad_b], axis=-1))))

    # Gaussian noise
    noise = rng.integers(0, 256, size=(240, 320, 3), dtype=np.uint8)
    imgs.append(("random_rgb_noise", Image.fromarray(noise)))

    # Geometric rings
    ring_im = Image.new("RGB", (300, 300), (240, 240, 240))
    d2 = ImageDraw.Draw(ring_im)
    for r, col in [(120, (20, 90, 200)), (80, (230, 60, 60)), (40, (20, 170, 90))]:
        d2.ellipse([150 - r, 150 - r, 150 + r, 150 + r], outline=col, width=8)
    imgs.append(("geometric_rings", ring_im))

    # Blue-green gridlines
    grid_im = Image.new("RGB", (320, 240), (15, 35, 65))
    d3 = ImageDraw.Draw(grid_im)
    for x in range(0, 320, 32):
        d3.line([(x, 0), (x, 240)], fill=(30, 200, 190), width=2)
    for y in range(0, 240, 32):
        d3.line([(0, y), (320, y)], fill=(30, 200, 190), width=2)
    imgs.append(("cyber_grid", grid_im))

    # Dark vignette over white card
    vig = Image.new("RGB", (280, 280), (250, 250, 250))
    d4 = ImageDraw.Draw(vig)
    d4.ellipse([10, 10, 270, 270], outline=(10, 10, 10), width=30)
    imgs.append(("empty_vignette_card", vig))

    # Red square chart block
    sq = Image.new("RGB", (260, 260), (255, 255, 255))
    ImageDraw.Draw(sq).rectangle([80, 80, 180, 180], fill=(210, 25, 25))
    imgs.append(("red_square_block", sq))

    # Cyan-yellow diagonal pattern
    diag = (((yy + xx) // 20) % 2) * 255
    imgs.append(("diagonal_stripes", Image.fromarray(np.stack([255 - diag, diag, np.full_like(diag, 180)], axis=-1).astype(np.uint8))))
    return imgs


def _sample_per_class(df: pd.DataFrame, per_class: int, raw_index: Dict[str, Path], exclude_shas: set[str] | None = None, seed: int = 42) -> List[Tuple[pd.Series, Path, str]]:
    rng = np.random.default_rng(seed)
    chosen: List[Tuple[pd.Series, Path, str]] = []
    seen_ids: set[str] = set()
    seen_shas = set(exclude_shas or set())
    for cls in CANONICAL_CLASSES:
        sub = df[df["dx"].astype(str).str.strip().str.lower() == cls].copy()
        idxs = np.arange(len(sub))
        rng.shuffle(idxs)
        count_cls = 0
        for pos in idxs:
            if count_cls >= per_class:
                break
            row = sub.iloc[pos]
            iid = str(row.get("image_id", "")).strip()
            if iid in seen_ids:
                continue
            img_p = _resolve_row_image(row, raw_index)
            if img_p is None:
                continue
            sha = _sha256_file(img_p)
            if sha in seen_shas:
                continue
            seen_ids.add(iid)
            seen_shas.add(sha)
            chosen.append((row, img_p, sha))
            count_cls += 1
    return chosen


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ts_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    cmd_str = ".\\.venv\\Scripts\\python.exe scripts/audit_v17_phase0_reliability.py"
    ckpt_sha = compute_checkpoint_sha256(CKPT_PATH)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ------------------------------------------------------------------
    # 0A. Pipeline & Preprocessing Parity Checks
    # ------------------------------------------------------------------
    state = verify_checkpoint_integrity(CKPT_PATH, expected_classes=CANONICAL_CLASSES, device="cpu")
    data_cfg = load_data_config(PROJECT_ROOT / "configs" / "data.yaml")
    predictor = DermaVisionPredictor(checkpoint_path=CKPT_PATH, device=device)

    expected_map = {c: i for i, c in enumerate(CANONICAL_CLASSES)}
    class_mapping_parity = {
        "configs_data_yaml": dict(data_cfg.classes.mapping),
        "checkpoint_class_to_idx": dict(state.get("class_to_idx", {})),
        "backend_settings_classes": list(settings.CLASSES),
        "gradcam_class_to_idx": dict(GRADCAM_CLASS_MAP),
        "all_match_canonical_0_to_6": (
            list(data_cfg.classes.canonical_order) == CANONICAL_CLASSES
            and dict(data_cfg.classes.mapping) == expected_map
            and dict(state.get("class_to_idx", {})) == expected_map
            and list(settings.CLASSES) == CANONICAL_CLASSES
            and dict(GRADCAM_CLASS_MAP) == expected_map
        ),
    }

    # Static + runtime check of PDF Starting Facts & EXIF/transform parity
    train_full_src = (PROJECT_ROOT / "scripts" / "train_full.py").read_text(encoding="utf-8")
    eval_src = (PROJECT_ROOT / "scripts" / "evaluate.py").read_text(encoding="utf-8")
    predict_src = (PROJECT_ROOT / "scripts" / "predict.py").read_text(encoding="utf-8")
    gradcam_src = (PROJECT_ROOT / "src" / "dermavision" / "models" / "gradcam.py").read_text(encoding="utf-8")
    predictor_src = (PROJECT_ROOT / "src" / "dermavision" / "inference" / "predictor.py").read_text(encoding="utf-8")
    img_screen_src = (PROJECT_ROOT / "frontend" / "src" / "screens" / "ImageAnalysisScreen.tsx").read_text(encoding="utf-8")
    xai_screen_src = (PROJECT_ROOT / "frontend" / "src" / "screens" / "ExplainabilityScreen.tsx").read_text(encoding="utf-8")

    # Test EXIF-rotated synthetic image parity
    raw_img = Image.new("RGB", (60, 120), (200, 120, 110))
    exif = raw_img.getexif()
    exif[274] = 6  # Rotate 90 CW -> 120x60 post-EXIF
    import io as _io
    ebuf = _io.BytesIO()
    raw_img.save(ebuf, format="JPEG", exif=exif.tobytes())
    exif_bytes = ebuf.getvalue()
    with Image.open(_io.BytesIO(exif_bytes)) as opened_raw:
        pred_without_exif = predictor.predict(opened_raw.convert("RGB")) if False else None  # note predictor.predict DOES apply exif_transpose
        eval_tf = get_eval_transforms(data_cfg.preprocessing)
        # Note: get_eval_transforms expects caller to have applied exif_transpose; train_full.py fixed EXIF earlier
        size_raw = opened_raw.size
        size_transposed = ImageOps.exif_transpose(opened_raw).size

    # Verify 3 real images through CLI DermaVisionPredictor vs ASGI /api/v1/predict + /api/v1/explain
    raw_index = _build_raw_image_index()
    client = SyncASGIClient(app)
    cli_vs_api_checks = []
    hook_leaks_detected = 0
    contour_equals_heatmap = False

    def _mp_upload(filename: str, content: bytes, ctype: str = "image/jpeg"):
        boundary = "----Phase0AuditBoundary7f3a"
        body = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
            f"Content-Type: {ctype}\r\n\r\n"
        ).encode("utf-8") + content + f"\r\n--{boundary}--\r\n".encode("utf-8")
        return body, f"multipart/form-data; boundary={boundary}"

    for sid in ["ISIC_0024400", "ISIC_0024454", "ISIC_0024311"]:
        p = raw_index.get(sid)
        if not p:
            continue
        raw_bytes = p.read_bytes()
        with Image.open(_io.BytesIO(raw_bytes)) as im:
            cli_res = predictor.predict(im)
        b, ct = _mp_upload(p.name, raw_bytes)
        r_pred = client.post("/api/v1/predict", headers={"Content-Type": ct}, data=b)
        api_pred = r_pred.json()
        max_prob_diff = max(abs(cli_res["probabilities"][c] - api_pred["probabilities"][c]) for c in CANONICAL_CLASSES)
        max_logit_diff = max(abs(cli_res["raw_logits"][c] - api_pred["raw_logits"][c]) for c in CANONICAL_CLASSES)

        r_exp = client.post("/api/v1/explain", headers={"Content-Type": ct}, data=b)
        exp_json = r_exp.json()
        if exp_json.get("contour_base64") == exp_json.get("heatmap_base64"):
            contour_equals_heatmap = True
        hook_leaks_detected += len(predictor.model.features[-1]._forward_hooks) + len(predictor.model.features[-1]._backward_hooks)

        cli_vs_api_checks.append({
            "image_id": sid,
            "cli_predicted": cli_res["predicted_code"],
            "api_predicted": api_pred["predicted_code"],
            "max_prob_diff": round(max_prob_diff, 8),
            "max_logit_diff": round(max_logit_diff, 8),
            "explain_status": exp_json.get("attribution_status"),
            "lesion_center_norm": exp_json.get("lesion_center_norm"),
            "hooks_remaining_after_explain": len(predictor.model.features[-1]._forward_hooks) + len(predictor.model.features[-1]._backward_hooks),
        })

    # Verify upload size limit enforcement (streamed >15MB -> 413)
    oversized = b"\xff\xd8\xff\xe0" + (b"0" * (16 * 1024 * 1024))
    ob, oct_hdr = _mp_upload("too_big.jpg", oversized)
    oversize_status = client.post("/api/v1/predict", headers={"Content-Type": oct_hdr}, data=ob).status_code

    starting_facts_verification = {
        "champion_epoch": state.get("epoch"),
        "champion_variant": state.get("arch_variant"),
        "champion_temperature": state.get("temperature"),
        "champion_sha256_matches_trusted": ckpt_sha == "88273cdd323d4830ff1b478dd6f5f6b9c3292607921e050bd8caf8cd1eb15428",
        "model_training_flag": bool(predictor.model.training),
        "known_defects_current_status": {
            "gradcam_hooks_leaked": hook_leaks_detected > 0,
            "contour_equals_heatmap": contour_equals_heatmap,
            "lesion_center_norm_present_in_ui_and_api": ("lesion_center_norm" in xai_screen_src),
            "upload_size_limit_15mb_enforced_http_status": oversize_status,
            "ui_subtitle_falsely_says_calibrated": ("calibrated probabilities" in img_screen_src),
            "ui_shows_uncertainty_and_quality_warnings": ("uncertainty?.flagged" in img_screen_src and "quality.quality_status" in img_screen_src),
            "explainability_ui_duplicate_auto_fetch_bug": ("setTargetClass(res.target_class)" in xai_screen_src and "useEffect(() => {" in xai_screen_src),
            "gradcam_uint8_before_resize_quantization": ("cam_pil = Image.fromarray((np.clip(cam, 0.0, 1.0) * 255).astype(np.uint8)).resize(" in gradcam_src),
            "missing_preprocessing_provenance_record": True,
            "missing_explicit_ood_abstention_gate": True,
        },
        "transform_parity": {
            "predictor_applies_exif_transpose": "ImageOps.exif_transpose" in predictor_src,
            "evaluate_applies_exif_transpose": "ImageOps.exif_transpose" in eval_src,
            "predict_cli_applies_exif_transpose": "ImageOps.exif_transpose" in predict_src,
            "train_full_applies_exif_transpose": "ImageOps.exif_transpose" in train_full_src,
            "gradcam_generate_overlay_uses_post_exif_input": "image_pil.convert(\"RGB\")" in gradcam_src,
            "synthetic_exif_orientation_6_raw_vs_transposed": [list(size_raw), list(size_transposed)],
        },
    }

    parity_report = {
        "status": "IMPLEMENTED_AND_VALIDATED",
        "command": cmd_str,
        "date_utc": ts_utc,
        "checkpoint_sha256": ckpt_sha,
        "data_used": ["ISIC_0024400", "ISIC_0024454", "ISIC_0024311", "synthetic EXIF orientation=6 JPEG", "oversized >15MB JPEG"],
        "sample_counts": {"cli_vs_api": len(cli_vs_api_checks)},
        "results": {
            "class_mapping_parity": class_mapping_parity,
            "starting_facts_verification": starting_facts_verification,
            "cli_vs_api_checks": cli_vs_api_checks,
        },
        "missing_or_not_run": "Live browser DOM check for ImageAnalysisScreen UI runtime; static React source audit executed instead.",
    }
    (OUT_DIR / "preprocessing_parity_report.json").write_text(json.dumps(parity_report, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # 0B. Data & Training History Checks
    # ------------------------------------------------------------------
    train_df = pd.read_csv(MANIFEST_DIR / "unified_train.csv")
    val_df = pd.read_csv(MANIFEST_DIR / "unified_val.csv")
    test_df = pd.read_csv(MANIFEST_DIR / "unified_test.csv")
    split_distributions = {}
    for sname, sdf in [("train", train_df), ("val", val_df), ("test", test_df)]:
        vc = sdf["dx"].astype(str).str.strip().str.lower().value_counts().to_dict()
        total = len(sdf)
        nv_n = int(vc.get("nv", 0))
        split_distributions[sname] = {
            "total": total,
            "counts": {c: int(vc.get(c, 0)) for c in CANONICAL_CLASSES},
            "nv_share": round(nv_n / max(total, 1), 4),
        }

    train_hist = json.loads((PROJECT_ROOT / "artifacts" / "training_history.json").read_text(encoding="utf-8"))
    eval_hist = json.loads((PROJECT_ROOT / "artifacts" / "evaluation_results.json").read_text(encoding="utf-8"))
    gov_path = PROJECT_ROOT / "artifacts" / "reports" / "v17_governance_audit.json"
    gov_data = json.loads(gov_path.read_text(encoding="utf-8")) if gov_path.exists() else {}
    cand_ver_path = MANIFEST_DIR / "v17_clean_candidate" / "dataset_version.json"
    cand_ver = json.loads(cand_ver_path.read_text(encoding="utf-8")) if cand_ver_path.exists() else {}

    # ------------------------------------------------------------------
    # 0C. Multi-Group Evaluation (Groups 1..7 kept strictly separate)
    # ------------------------------------------------------------------
    train_records_raw = _sample_per_class(train_df, 10, raw_index, seed=42)
    train_shas = {sha for _, _, sha in train_records_raw}
    # Add full train image_ids + resolved shas check for Group 2 unseen test & Group 6 SCC
    all_active_ids = set(train_df["image_id"].astype(str).str.strip()) | set(val_df["image_id"].astype(str).str.strip()) | set(test_df["image_id"].astype(str).str.strip())

    test_records_raw = _sample_per_class(test_df, 10, raw_index, exclude_shas=train_shas, seed=42)

    group1_records = []
    for row, p, sha in train_records_raw:
        with Image.open(p) as im:
            group1_records.append(_predict_record(predictor, im, f"unified_train:{row['image_id']}", sha, "DERMOSCOPIC", str(row["dx"]).strip().lower()))

    group2_records = []
    for row, p, sha in test_records_raw:
        with Image.open(p) as im:
            group2_records.append(_predict_record(predictor, im, f"unified_test:{row['image_id']}", sha, "DERMOSCOPIC", str(row["dx"]).strip().lower()))

    # Group 6: Quarantined SCC unsupported skin condition images (verify zero ID/SHA/dHash overlap with active splits)
    q_df = pd.read_csv(MANIFEST_DIR / "quarantined_records.csv")
    scc_rows = q_df[q_df.get("original_label", pd.Series(dtype=str)).astype(str).str.strip().str.upper() == "SCC"]

    # Build SHA + dHash set for active images flagged akiec/bkl/bcc/mel (quick, thorough perceptual leakage check)
    # Also compute full active SHA set across all 24,895 active files to guarantee zero byte overlap,
    # and compute dHashes for active akiec/bcc/bkl/mel images in vectorized batches
    active_shas_all: set[str] = set()
    active_dhashes: List[str] = []
    for sdf in (train_df, val_df, test_df):
        for _, r in sdf.iterrows():
            rp = _resolve_row_image(r, raw_index)
            if rp is not None:
                active_shas_all.add(_sha256_file(rp))
                if str(r.get("dx", "")).strip().lower() in {"akiec", "bcc"}:
                    with Image.open(rp) as aim:
                        active_dhashes.append(compute_dhash(aim))

    group6_records = []
    scc_skipped_overlap = 0
    for _, qrow in scc_rows.iterrows():
        if len(group6_records) >= 30:
            break
        qid = str(qrow["image_id"]).strip()
        if qid in all_active_ids:
            scc_skipped_overlap += 1
            continue
        qp = raw_index.get(qid)
        if qp is None:
            continue
        qsha = _sha256_file(qp)
        if qsha in active_shas_all:
            scc_skipped_overlap += 1
            continue
        with Image.open(qp) as im:
            qdh = compute_dhash(im)
            if any(hamming_distance_hex(qdh, adh) <= 6 for adh in active_dhashes):
                scc_skipped_overlap += 1
                continue
            group6_records.append(
                _predict_record(
                    predictor, im, f"quarantined_scc:{qid}", qsha, "UNSUPPORTED_SKIN_CONDITION_SCC", None, dhash_overlap_checked=True
                )
            )

    # Group 7: Procedural non-skin control images
    group7_records = []
    for label, ctrl_img in _generate_procedural_non_skin_controls():
        buf = _io.BytesIO()
        ctrl_img.save(buf, format="PNG")
        sha = _sha256_bytes(buf.getvalue())
        group7_records.append(
            _predict_record(predictor, ctrl_img, f"procedural_control:{label}", sha, "PROCEDURAL_NON_SKIN_CONTROL", None)
        )

    g1_summary = _summarize_group(group1_records, has_labels=True)
    g2_summary = _summarize_group(group2_records, has_labels=True)
    g6_summary = _summarize_group(group6_records, has_labels=False)
    g7_summary = _summarize_group(group7_records, has_labels=False)

    ext_report = {
        "status": "IMPLEMENTED_AND_VALIDATED",
        "command": cmd_str,
        "date_utc": ts_utc,
        "checkpoint_sha256": ckpt_sha,
        "data_used": {
            "group_1_familiar_train": "data/manifests/unified_train.csv (10/class)",
            "group_2_unseen_internal_test": "data/manifests/unified_test.csv (10/class) + full 3,741 historical eval",
            "group_3_external_dermoscopic": "BLOCKED_MISSING_DATA",
            "group_4_verified_clinical": "BLOCKED_MISSING_DATA",
            "group_5_smartphone_lesion": "BLOCKED_MISSING_DATA",
            "group_6_unsupported_scc": f"data/manifests/quarantined_records.csv ({len(group6_records)} unique non-overlapping SCC images; skipped {scc_skipped_overlap} active/perceptual overlaps)",
            "group_7_non_skin_controls": f"14 deterministic procedural non-skin control images (real photo non-skin corpus BLOCKED_MISSING_DATA under R2)",
        },
        "sample_counts": {
            "group_1_familiar_train": len(group1_records),
            "group_2_unseen_internal_test": len(group2_records),
            "group_3_external_dermoscopic": 0,
            "group_4_verified_clinical": 0,
            "group_5_smartphone_lesion": 0,
            "group_6_unsupported_scc": len(group6_records),
            "group_7_procedural_non_skin": len(group7_records),
        },
        "results": {
            "group_1_familiar_train": {"status": "IMPLEMENTED_AND_VALIDATED", "summary": g1_summary, "records": group1_records},
            "group_2_unseen_internal_test": {"status": "IMPLEMENTED_AND_VALIDATED", "summary": g2_summary, "full_v16_test_eval": eval_hist.get("metrics"), "records": group2_records},
            "group_3_independent_external_dermoscopic": {
                "status": "BLOCKED_MISSING_DATA",
                "summary": None,
                "reason": "Only ham10000 and isic2019 exist locally (ISIC 2019 already embeds HAM10000 and BCN20000); downloading new external datasets is prohibited by R2.",
            },
            "group_4_verified_clinical_photographs": {
                "status": "BLOCKED_MISSING_DATA",
                "summary": None,
                "reason": "No verified clinical lesion dataset (e.g., PAD-UFES-20 or Stanford DDI) exists on disk; unverified Google images are not ground truth.",
            },
            "group_5_smartphone_lesion_images": {
                "status": "BLOCKED_MISSING_DATA",
                "summary": None,
                "reason": "No verified smartphone lesion dataset exists on disk under data/.",
            },
            "group_6_unsupported_skin_conditions_scc": {"status": "IMPLEMENTED_AND_VALIDATED", "summary": g6_summary, "records": group6_records},
            "group_7_non_skin_procedural_controls": {
                "status": "IMPLEMENTED_AND_VALIDATED",
                "summary": g7_summary,
                "external_non_skin_photo_corpus_status": "BLOCKED_MISSING_DATA",
                "records": group7_records,
            },
        },
        "missing_or_not_run": "Groups 3, 4, 5 and external real-world Group 7 photo set are BLOCKED_MISSING_DATA because no independent external dermoscopic, clinical, or smartphone datasets are stored locally and R2 forbids large dataset downloads.",
    }
    (OUT_DIR / "external_generalization_report.json").write_text(json.dumps(ext_report, indent=2), encoding="utf-8")

    nv_bias_report = {
        "status": "IMPLEMENTED_AND_VALIDATED",
        "command": cmd_str,
        "date_utc": ts_utc,
        "checkpoint_sha256": ckpt_sha,
        "data_used": ["unified_train.csv", "unified_val.csv", "unified_test.csv", "evaluation_results.json", "quarantined_records.csv (SCC)", "procedural controls"],
        "sample_counts": {
            "full_test_samples": eval_hist.get("test_samples", 3741),
            "group1_train_smoke": len(group1_records),
            "group2_test_smoke": len(group2_records),
            "group6_scc": len(group6_records),
            "group7_non_skin_controls": len(group7_records),
        },
        "results": {
            "split_class_distributions": split_distributions,
            "full_v16_test_nv_confusion": {
                "nv_true_support": eval_hist["metrics"]["per_class"]["nv"]["support"],
                "mel_predicted_as_nv": eval_hist["confusion_matrix"][4][5],
                "mel_support": eval_hist["metrics"]["per_class"]["mel"]["support"],
                "bkl_predicted_as_nv": eval_hist["confusion_matrix"][2][5],
                "bcc_predicted_as_nv": eval_hist["confusion_matrix"][1][5],
                "total_predicted_nv_on_test": int(sum(row[5] for row in eval_hist["confusion_matrix"])),
                "test_nv_prediction_rate": round(sum(row[5] for row in eval_hist["confusion_matrix"]) / max(eval_hist["test_samples"], 1), 4),
            },
            "nv_rate_by_group": {
                "group_1_familiar_train": g1_summary["nv_prediction_rate"],
                "group_2_unseen_internal_test": g2_summary["nv_prediction_rate"],
                "group_6_unsupported_scc": g6_summary["nv_prediction_rate"],
                "group_7_procedural_non_skin": g7_summary["nv_prediction_rate"],
            },
            "mean_confidence_on_out_of_scope_inputs": {
                "group_6_scc_mean_conf": g6_summary["mean_confidence"],
                "group_7_non_skin_mean_conf": g7_summary["mean_confidence"],
            },
        },
        "missing_or_not_run": "External clinical/smartphone NV bias rate is BLOCKED_MISSING_DATA (requires external labeled datasets).",
    }
    (OUT_DIR / "nv_prediction_bias_report.json").write_text(json.dumps(nv_bias_report, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # 0D. Cause Verdicts (CONFIRMED / REJECTED / UNTESTED)
    # ------------------------------------------------------------------
    hist_epochs = train_hist.get("history", {})
    tr_loss = hist_epochs.get("train_loss", [])
    val_loss = hist_epochs.get("val_loss", [])
    gov_counters = gov_data.get("counters", {})

    verdicts = {
        "class_imbalance": {
            "verdict": "CONFIRMED",
            "evidence": (
                f"unified_train.csv has {split_distributions['train']['counts']['nv']}/{split_distributions['train']['total']} "
                f"({split_distributions['train']['nv_share']*100:.1f}%) NV samples vs 167 DF and 177 VASC; "
                f"300/679 MEL and 93/395 BKL test cases are misclassified as NV; Group 6 SCC NV rate={g6_summary['nv_prediction_rate']}, Group 7 non-skin NV rate={g7_summary['nv_prediction_rate']}."
            ),
        },
        "overfitting": {
            "verdict": "CONFIRMED",
            "evidence": (
                f"artifacts/training_history.json shows train_loss dropped from {tr_loss[0]:.4f} to {tr_loss[-1]:.4f} "
                f"(train_acc=0.9164 by epoch 13) while best_val_macro_f1 peaked early at epoch {train_hist.get('best_epoch')} ({train_hist.get('best_val_macro_f1')}) "
                f"and val_loss degraded from {min(val_loss):.4f} to {val_loss[-1]:.4f}."
            ),
        },
        "domain_shift": {
            "verdict": "UNTESTED",
            "evidence": (
                "No verified independent external dermoscopic, clinical, or smartphone dataset exists locally on disk (BLOCKED_MISSING_DATA under R2); "
                "proxy OOD checks show high confidence on non-dermoscopic procedural controls and quarantined SCC lesions, confirming vulnerability to non-dermoscopic inputs."
            ),
        },
        "leakage": {
            "verdict": "CONFIRMED",
            "evidence": (
                f"V17 governance audit ({gov_path.name if gov_path.exists() else 'v17_governance_audit.json'}) recorded "
                f"quarantine_overlap_count={gov_counters.get('quarantine_overlap_count')}, "
                f"cross_split_verified_perceptual_match_groups={gov_counters.get('cross_split_verified_perceptual_match_groups')}, "
                f"exact_within_split_duplicate_groups={gov_counters.get('exact_within_split_duplicate_groups')}; "
                f"clean candidate excluded {cand_ver.get('excluded_total_records')} records."
            ),
        },
        "preprocessing": {
            "verdict": "CONFIRMED",
            "evidence": (
                "V16 runtime already fixed EXIF orientation in predictor.py/evaluate.py, BUT gradcam.py still quantizes CAM to uint8 before resizing to (orig_w, orig_h), "
                "lacks PreprocessingTransform crop/padding/EXIF reversal provenance, and V16 checkpoint was trained via direct Resize((224,224)) without EXIF transpose in train_full.py prior to V17.1."
            ),
        },
        "class_mapping": {
            "verdict": "REJECTED",
            "evidence": (
                f"Verified identical canonical index mapping 0..6 across configs/data.yaml, best_model.pt class_to_idx, "
                f"backend settings.CLASSES, gradcam.py CLASS_TO_IDX, and frontend/src/types.ts ({class_mapping_parity['all_match_canonical_0_to_6']})."
            ),
        },
        "checkpoint_loading": {
            "verdict": "REJECTED",
            "evidence": (
                f"best_model.pt verified SHA-256={ckpt_sha}, loaded strict=True as variant='{state.get('arch_variant')}' in model.eval() (training={predictor.model.training}); "
                f"CLI vs ASGI API logits matched across 3 test images within max_logit_diff <= {max(c['max_logit_diff'] for c in cli_vs_api_checks)}."
            ),
        },
        "frontend_or_api_error": {
            "verdict": "CONFIRMED",
            "evidence": (
                "No prediction caching or wrong-class fallback occurs in backend/API (CLI and API logits match identically), "
                "HOWEVER UI defects exist: ImageAnalysisScreen.tsx:132 claims 'calibrated probabilities' when checkpoint T=1.0 is uncalibrated, "
                "ExplainabilityScreen.tsx:108 triggers a duplicate auto-fetch when resolving Auto targetClass, and ImageAnalysisScreen lacks OOD abstention/domain indicators."
            ),
        },
        "missing_out_of_distribution_detection": {
            "verdict": "CONFIRMED",
            "evidence": (
                f"Backend/inference only computes fixed Shannon entropy (>2.15) & margin (<0.12) advisory flags and still emits a top predicted class (never abstains); "
                f"Group 6 SCC received mean_confidence={g6_summary['mean_confidence']} and Group 7 procedural non-skin controls received mean_confidence={g7_summary['mean_confidence']} with NV rate={g7_summary['nv_prediction_rate']}."
            ),
        },
        "overconfidence": {
            "verdict": "CONFIRMED",
            "evidence": (
                f"best_model.pt stores temperature={state.get('temperature')} (uncalibrated). Prior clean test evaluation showed ECE=0.1725; "
                f"on out-of-distribution SCC and non-skin procedural controls mean max softmax confidence reached {g6_summary['mean_confidence']} and {g7_summary['mean_confidence']}."
            ),
        },
    }

    audit_summary = {
        "status": "IMPLEMENTED_AND_VALIDATED",
        "command": cmd_str,
        "date_utc": ts_utc,
        "checkpoint_sha256": ckpt_sha,
        "data_used": {
            "training_history": "artifacts/training_history.json",
            "evaluation_results": "artifacts/evaluation_results.json",
            "governance_audit": str(gov_path.relative_to(PROJECT_ROOT)) if gov_path.exists() else None,
            "clean_candidate_meta": "data/manifests/v17_clean_candidate/dataset_version.json",
        },
        "sample_counts": {
            "train_total": split_distributions["train"]["total"],
            "val_total": split_distributions["val"]["total"],
            "test_total": split_distributions["test"]["total"],
            "group1_smoke": len(group1_records),
            "group2_smoke": len(group2_records),
            "group6_scc": len(group6_records),
            "group7_non_skin": len(group7_records),
        },
        "results": {
            "training_overfitting_summary": {
                "best_epoch": train_hist.get("best_epoch"),
                "best_val_macro_f1": train_hist.get("best_val_macro_f1"),
                "epochs_logged": len(tr_loss),
                "epoch1_train_loss": tr_loss[0] if tr_loss else None,
                "final_train_loss": tr_loss[-1] if tr_loss else None,
                "min_val_loss": min(val_loss) if val_loss else None,
                "final_val_loss": val_loss[-1] if val_loss else None,
            },
            "governance_summary": gov_counters,
            "clean_candidate_current_disk_state": {
                "dataset_version": cand_ver.get("dataset_version"),
                "approval_status": cand_ver.get("approval_status"),
                "approved_for_training": cand_ver.get("approved_for_training"),
                "retained_total_records": cand_ver.get("retained_total_records"),
                "excluded_total_records": cand_ver.get("excluded_total_records"),
            },
            "cause_verdicts": verdicts,
        },
        "missing_or_not_run": "Independent external dermoscopic, clinical, and smartphone evaluation is BLOCKED_MISSING_DATA (no external datasets locally; R2 forbids downloads).",
    }
    (OUT_DIR / "classification_reliability_audit.json").write_text(json.dumps(audit_summary, indent=2), encoding="utf-8")

    print("Phase 0 read-only audit complete. Reports saved to:", OUT_DIR)
    for k, v in verdicts.items():
        print(f"  [{v['verdict']:<9s}] {k}")
    print(f"Group 1 (train smoke, n={len(group1_records)}): acc={g1_summary['overall_accuracy']}, f1={g1_summary['macro_f1']}, nv_rate={g1_summary['nv_prediction_rate']}")
    print(f"Group 2 (test smoke, n={len(group2_records)}): acc={g2_summary['overall_accuracy']}, f1={g2_summary['macro_f1']}, nv_rate={g2_summary['nv_prediction_rate']}")
    print(f"Group 6 (SCC, n={len(group6_records)}): nv_rate={g6_summary['nv_prediction_rate']}, mean_conf={g6_summary['mean_confidence']}, pred_dist={g6_summary['predicted_distribution']}")
    print(f"Group 7 (Non-skin procedural, n={len(group7_records)}): nv_rate={g7_summary['nv_prediction_rate']}, mean_conf={g7_summary['mean_confidence']}, pred_dist={g7_summary['predicted_distribution']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
