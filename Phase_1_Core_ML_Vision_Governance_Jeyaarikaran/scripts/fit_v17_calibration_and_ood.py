"""
DermaVision AI — Phase 5 Validation-Only Post-Hoc Calibration & OOD Threshold Fitting.

Strictly read-only against V16 checkpoint (`artifacts/checkpoints/best_model.pt`).
Fits TemperatureScaler and rejection thresholds ONLY on `data/manifests/unified_val.csv`
(3,731 images), writes sidecar artifacts strictly under `artifacts/v17_advanced/`,
and evaluates calibration + abstention metrics on `unified_test.csv`, quarantined `SCC`,
and procedural non-skin controls.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from dermavision.data.transforms import get_eval_transforms
from dermavision.config import load_data_config
from dermavision.engine.checkpoint import CANONICAL_CLASSES, compute_checkpoint_sha256, verify_checkpoint_integrity
from dermavision.evaluation.calibration import TemperatureScaler, compute_ece
from dermavision.evaluation.reliability import (
    classify_image_domain,
    compute_reliability_signals,
    evaluate_reliability_state,
)
from dermavision.models import create_model
from scripts.audit_v17_phase0_reliability import _generate_procedural_non_skin_controls

OUT_DIR = PROJECT_ROOT / "artifacts" / "v17_advanced"
CKPT_PATH = PROJECT_ROOT / "artifacts" / "checkpoints" / "best_model.pt"
MANIFEST_DIR = PROJECT_ROOT / "data" / "manifests"
RAW_DIRS = [PROJECT_ROOT / "data" / "raw" / "ham10000", PROJECT_ROOT / "data" / "raw" / "isic2019"]


def _build_index() -> Dict[str, Path]:
    idx: Dict[str, Path] = {}
    for d in RAW_DIRS:
        if d.exists():
            for p in d.rglob("*"):
                if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                    if p.stem not in idx:
                        idx[p.stem] = p
    return idx


class _ManifestEvalDS(Dataset):
    def __init__(self, csv_path: Path, transform: Any, raw_index: Dict[str, Path]):
        df = pd.read_csv(csv_path)
        self.transform = transform
        self.class_map = {c: i for i, c in enumerate(CANONICAL_CLASSES)}
        self.samples: List[Tuple[Path, int, str]] = []
        for _, row in df.iterrows():
            dx = str(row["dx"]).strip().lower()
            if dx not in self.class_map:
                continue
            p: Optional[Path] = None
            if "image_path" in row.index and pd.notna(row.get("image_path")):
                cand = Path(str(row["image_path"]).strip())
                if not cand.is_absolute():
                    cand = PROJECT_ROOT / cand
                if cand.exists():
                    p = cand
            if p is None:
                p = raw_index.get(str(row.get("image_id", "")).strip())
            if p is not None:
                self.samples.append((p, self.class_map[dx], str(row.get("image_id", ""))))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        p, y, _ = self.samples[idx]
        with Image.open(p) as raw_im:
            im = ImageOps.exif_transpose(raw_im).convert("RGB")
        return self.transform(im), y


def _collect_logits(model: nn.Module, loader: DataLoader, device: str) -> Tuple[torch.Tensor, torch.Tensor]:
    logits_all: List[torch.Tensor] = []
    labels_all: List[torch.Tensor] = []
    model.eval()
    with torch.inference_mode():
        for xb, yb in loader:
            out = model(xb.to(device))
            logits_all.append(out.detach().cpu())
            labels_all.append(yb.detach().cpu())
    return torch.cat(logits_all, dim=0), torch.cat(labels_all, dim=0)


def _eval_image_quality_summary(img_pil: Image.Image) -> Dict[str, Any]:
    w, h = img_pil.size
    arr = np.asarray(img_pil.convert("RGB"), dtype=np.float32)
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    dy = np.diff(gray, axis=0)
    dx = np.diff(gray, axis=1)
    sharp = round(min(10.0, (float(np.var(dy)) + float(np.var(dx))) / 20.0), 2)
    contrast = round(min(10.0, float(np.std(gray)) / 12.0), 2)
    return {"width": int(w), "height": int(h), "sharpness_score": sharp, "contrast_score": contrast}


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ts_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    cmd_str = ".\\.venv\\Scripts\\python.exe scripts/fit_v17_calibration_and_ood.py"
    ckpt_sha = compute_checkpoint_sha256(CKPT_PATH)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    state = verify_checkpoint_integrity(CKPT_PATH, expected_classes=CANONICAL_CLASSES, device="cpu")
    model = create_model(
        architecture="efficientnet_b0",
        variant=str(state.get("arch_variant", "baseline")),
        num_classes=7,
        pretrained=False,
    )
    model.load_state_dict(state["model_state_dict"], strict=True)
    model.to(device)
    model.eval()

    data_cfg = load_data_config(PROJECT_ROOT / "configs" / "data.yaml")
    eval_tf = get_eval_transforms(data_cfg.preprocessing)
    raw_index = _build_index()

    val_ds = _ManifestEvalDS(MANIFEST_DIR / "unified_val.csv", eval_tf, raw_index)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)
    val_logits, val_labels = _collect_logits(model, val_loader, device)

    # Fit TemperatureScaler strictly on unified_val.csv with NLL grid guard
    nll_fn = nn.CrossEntropyLoss()
    pre_nll = float(nll_fn(val_logits, val_labels).item())
    pre_probs = torch.softmax(val_logits, dim=1).numpy()
    labels_np = val_labels.numpy()
    pre_ece, _ = compute_ece(pre_probs, labels_np)

    scaler = TemperatureScaler(init_temperature=1.0)
    lbfgs_t = scaler.fit(val_logits, val_labels)
    candidates = [1.0]
    if np.isfinite(lbfgs_t) and 0.05 <= lbfgs_t <= 50.0:
        candidates.append(float(lbfgs_t))
    candidates.extend(float(t) for t in np.exp(np.linspace(np.log(0.2), np.log(8.0), 160)))

    best_t = 1.0
    best_nll = pre_nll
    for ct in candidates:
        cnll = float(nll_fn(val_logits / ct, val_labels).item())
        if np.isfinite(cnll) and cnll < best_nll - 1e-7:
            best_nll = cnll
            best_t = ct

    post_probs = torch.softmax(val_logits / best_t, dim=1).numpy()
    post_ece, _ = compute_ece(post_probs, labels_np)

    cal_doc = {
        "status": "IMPLEMENTED_AND_VALIDATED",
        "checkpoint_sha256": ckpt_sha,
        "checkpoint_path": "artifacts/checkpoints/best_model.pt",
        "fitted_on": "data/manifests/unified_val.csv",
        "val_samples": int(len(val_ds)),
        "temperature": round(float(best_t), 6),
        "nll_before": round(pre_nll, 6),
        "nll_after": round(best_nll, 6),
        "ece_before": pre_ece,
        "ece_after": post_ece,
        "date_utc": ts_utc,
        "command": cmd_str,
    }
    (OUT_DIR / "calibration_temperature.json").write_text(json.dumps(cal_doc, indent=2), encoding="utf-8")

    # Fit OOD & confidence thresholds strictly from calibrated unified_val.csv distribution
    val_energies: List[float] = []
    val_entropies_correct: List[float] = []
    val_entropies_wrong: List[float] = []
    val_margins_wrong: List[float] = []
    val_msps_correct: List[float] = []
    val_msps_wrong: List[float] = []

    val_logits_np = val_logits.numpy()
    for i in range(len(val_ds)):
        sig = compute_reliability_signals(val_logits_np[i], temperature=best_t)
        pred_cls = max(sig["probabilities"].items(), key=lambda kv: kv[1])[0]
        true_cls = CANONICAL_CLASSES[int(labels_np[i])]
        val_energies.append(sig["energy_score"])
        if pred_cls == true_cls:
            val_entropies_correct.append(sig["entropy_bits"])
            val_msps_correct.append(sig["max_softmax_prob"])
        else:
            val_entropies_wrong.append(sig["entropy_bits"])
            val_margins_wrong.append(sig["top2_margin"])
            val_msps_wrong.append(sig["max_softmax_prob"])

    # In-distribution upper tail of energy (95th percentile of unified_val) + median wrong-prediction uncertainty
    energy_95 = round(float(np.quantile(val_energies, 0.95)), 4)
    ent_th = round(float(np.quantile(val_entropies_correct, 0.90)), 4) if val_entropies_correct else 1.50
    margin_th = round(float(np.median(val_margins_wrong)), 4) if val_margins_wrong else 0.15
    msp_th = round(float(np.median(val_msps_wrong)), 4) if val_msps_wrong else 0.50

    ood_th_doc = {
        "status": "IMPLEMENTED_AND_VALIDATED",
        "thresholds_source": "HELD_OUT_VALIDATION_QUANTILES",
        "fitted_on": "data/manifests/unified_val.csv",
        "val_samples": int(len(val_ds)),
        "checkpoint_sha256": ckpt_sha,
        "temperature": round(float(best_t), 6),
        "derivation": {
            "energy_max_ood": "95th percentile of in-distribution unified_val energy scores",
            "entropy_max_confidence": "90th percentile of correct unified_val prediction entropies",
            "margin_min_confidence": "median top-2 margin of misclassified unified_val predictions",
            "msp_min_confidence": "median max calibrated softmax of misclassified unified_val predictions",
        },
        "energy_max_ood": energy_95,
        "entropy_max_confidence": ent_th,
        "margin_min_confidence": margin_th,
        "msp_min_confidence": msp_th,
        "quality_min_dim": 64,
        "quality_min_sharpness": 0.4,
        "quality_min_contrast": 0.4,
        "date_utc": ts_utc,
        "command": cmd_str,
    }
    (OUT_DIR / "ood_thresholds.json").write_text(json.dumps(ood_th_doc, indent=2), encoding="utf-8")

    # Evaluate on held-out unified_test.csv (in-distribution)
    test_ds = _ManifestEvalDS(MANIFEST_DIR / "unified_test.csv", eval_tf, raw_index)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)
    test_logits, test_labels = _collect_logits(model, test_loader, device)
    test_labels_np = test_labels.numpy()

    test_pre_ece, _ = compute_ece(torch.softmax(test_logits, dim=1).numpy(), test_labels_np)
    test_post_ece, _ = compute_ece(torch.softmax(test_logits / best_t, dim=1).numpy(), test_labels_np)

    test_abstained = 0
    test_correct_all = 0
    test_correct_accepted = 0
    test_accepted = 0
    test_logits_np = test_logits.numpy()
    for i in range(len(test_ds)):
        sig = compute_reliability_signals(test_logits_np[i], temperature=best_t)
        rel = evaluate_reliability_state(
            sig,
            {"width": 224, "height": 224, "sharpness_score": 5.0, "contrast_score": 5.0},
            {"image_domain": "DERMOSCOPIC"},
            thresholds=ood_th_doc,
        )
        pred_idx = int(np.argmax([sig["probabilities"][c] for c in CANONICAL_CLASSES]))
        is_corr = pred_idx == int(test_labels_np[i])
        test_correct_all += int(is_corr)
        if rel["abstained"]:
            test_abstained += 1
        else:
            test_accepted += 1
            test_correct_accepted += int(is_corr)

    # Evaluate OOD rejection on non-overlapping quarantined SCC (<= 30) and procedural non-skin controls (14)
    q_df = pd.read_csv(MANIFEST_DIR / "quarantined_records.csv")
    scc_rows = q_df[q_df.get("original_label", pd.Series(dtype=str)).astype(str).str.strip().str.upper() == "SCC"]
    active_ids = set(pd.read_csv(MANIFEST_DIR / "unified_train.csv")["image_id"].astype(str)) | set(
        pd.read_csv(MANIFEST_DIR / "unified_val.csv")["image_id"].astype(str)
    ) | set(pd.read_csv(MANIFEST_DIR / "unified_test.csv")["image_id"].astype(str))

    scc_tested = 0
    scc_abstained = 0
    for _, r in scc_rows.iterrows():
        if scc_tested >= 30:
            break
        iid = str(r["image_id"]).strip()
        if iid in active_ids or iid not in raw_index:
            continue
        with Image.open(raw_index[iid]) as im:
            im_rgb = ImageOps.exif_transpose(im).convert("RGB")
            xt = eval_tf(im_rgb).unsqueeze(0).to(device)
            with torch.inference_mode():
                lgt = model(xt).squeeze(0).detach().cpu().numpy()
            sig = compute_reliability_signals(lgt, temperature=best_t)
            qual = _eval_image_quality_summary(im_rgb)
            dom = classify_image_domain(im_rgb)
            rel = evaluate_reliability_state(sig, qual, dom, thresholds=ood_th_doc)
            scc_tested += 1
            if rel["abstained"]:
                scc_abstained += 1

    ctrl_imgs = _generate_procedural_non_skin_controls()
    ctrl_abstained = 0
    ctrl_states: Dict[str, int] = {}
    for _, c_im in ctrl_imgs:
        xt = eval_tf(c_im).unsqueeze(0).to(device)
        with torch.inference_mode():
            lgt = model(xt).squeeze(0).detach().cpu().numpy()
        sig = compute_reliability_signals(lgt, temperature=best_t)
        qual = _eval_image_quality_summary(c_im)
        dom = classify_image_domain(c_im)
        rel = evaluate_reliability_state(sig, qual, dom, thresholds=ood_th_doc)
        st = rel["reliability_status"]
        ctrl_states[st] = ctrl_states.get(st, 0) + 1
        if rel["abstained"]:
            ctrl_abstained += 1

    ood_report = {
        "status": "IMPLEMENTED_AND_VALIDATED",
        "command": cmd_str,
        "date_utc": ts_utc,
        "checkpoint_sha256": ckpt_sha,
        "data_used": {
            "calibration_and_threshold_fit": "data/manifests/unified_val.csv",
            "in_distribution_test": "data/manifests/unified_test.csv",
            "unsupported_scc": "data/manifests/quarantined_records.csv (SCC, non-overlapping)",
            "non_skin_controls": "14 procedural non-skin control images",
        },
        "sample_counts": {
            "val_fit": len(val_ds),
            "test_eval": len(test_ds),
            "scc_eval": scc_tested,
            "procedural_non_skin_eval": len(ctrl_imgs),
        },
        "results": {
            "calibration": cal_doc,
            "thresholds": ood_th_doc,
            "test_set_calibration_and_abstention": {
                "ece_before": test_pre_ece,
                "ece_after": test_post_ece,
                "overall_accuracy_no_abstention": round(test_correct_all / max(1, len(test_ds)), 4),
                "selective_accuracy_on_accepted": round(test_correct_accepted / max(1, test_accepted), 4),
                "accepted_count": test_accepted,
                "abstained_count": test_abstained,
                "abstention_rate": round(test_abstained / max(1, len(test_ds)), 4),
            },
            "out_of_distribution_rejection": {
                "scc_tested": scc_tested,
                "scc_abstained_count": scc_abstained,
                "scc_abstention_rate": round(scc_abstained / max(1, scc_tested), 4),
                "procedural_non_skin_tested": len(ctrl_imgs),
                "procedural_non_skin_abstained": ctrl_abstained,
                "procedural_non_skin_rejection_rate": round(ctrl_abstained / max(1, len(ctrl_imgs)), 4),
                "procedural_non_skin_state_breakdown": ctrl_states,
            },
        },
        "missing_or_not_run": "External clinical/smartphone OOD validation (PAD-UFES-20, Stanford DDI) is BLOCKED_MISSING_DATA.",
    }
    (OUT_DIR / "ood_validation_report.json").write_text(json.dumps(ood_report, indent=2), encoding="utf-8")

    print("Fitted T:", best_t, "| val ECE:", pre_ece, "->", post_ece, "| test ECE:", test_pre_ece, "->", test_post_ece)
    print("Thresholds:", energy_95, ent_th, margin_th, msp_th)
    print("Test selective acc:", ood_report["results"]["test_set_calibration_and_abstention"])
    print("OOD rejection:", ood_report["results"]["out_of_distribution_rejection"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
