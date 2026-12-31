"""
DermaVision AI — Single Zero-Quote Master Runner for V18 Training, Evaluation,
IEEE Research Paper Generation, and Final Baseline/Test Verification.

Usage (Windows PowerShell):
    .\\.venv\\Scripts\\python.exe -u scripts/run_all_v18.py
    .\\.venv\\Scripts\\python.exe -u scripts/run_all_v18.py --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOG_PATH = PROJECT_ROOT / "artifacts" / "training_runs" / "v18_live_training.log"
RESULTS_JSON = PROJECT_ROOT / "artifacts" / "final_submission_package" / "04_Experimental_Results" / "evaluation_metrics_complete.json"
PAPER_DIR = PROJECT_ROOT / "artifacts" / "final_submission_package" / "02_Enhanced_IEEE_Paper"


def run_dry_check() -> int:
    print("=================================================================")
    print("  DermaVision AI - V18 Master Runner Dry-Run Verification")
    print("=================================================================")
    import torch

    print(f"Project Root : {PROJECT_ROOT}")
    print(f"Python       : {sys.executable}")
    print(f"PyTorch      : {torch.__version__} | CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU Device   : {torch.cuda.get_device_name(0)}")

    scripts = [
        "scripts/train_v18_ablation_and_hybrid.py",
        "scripts/evaluate_v18_and_generate_deliverables.py",
        "scripts/build_final_ieee_paper_and_package.py",
        "scripts/v17_verify_baseline.py",
    ]
    missing = [s for s in scripts if not (PROJECT_ROOT / s).is_file()]
    if missing:
        print(f"[ERROR] Missing required script(s): {missing}")
        return 1
    print(f"Scripts      : {len(scripts)}/{len(scripts)} present")

    tr_dir = PROJECT_ROOT / "artifacts" / "training_runs"
    for exp_id in [
        "v18_clean_baseline_erm",
        "v18_cbam_clean",
        "v18_hybrid_cnn_transformer_clean",
    ]:
        ckpt = tr_dir / exp_id / "checkpoints" / "best_model.pt"
        hist = tr_dir / exp_id / "training_history.json"
        if ckpt.is_file() and hist.is_file():
            h = json.loads(hist.read_text(encoding="utf-8"))
            done = (h.get("completed") is True or exp_id == "v18_clean_baseline_erm")
            status = "COMPLETED (will reuse)" if done else "PARTIAL (will resume)"
            acc = h.get("best_val_overall_acc")
            print(f"Model Check  : {exp_id:34s} -> {status} | val_acc={acc}")
        else:
            print(f"Model Check  : {exp_id:34s} -> PENDING (will train)")

    print("\nDry-run PASSED. Run without --dry-run to execute all 4 stages.")
    return 0


def run_stage(label: str, cmd: List[str], env: dict[str, str]) -> None:
    header = f"\n================ {label} ================\n"
    print(header, end="", flush=True)
    t0 = time.time()
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_PATH, "a", encoding="utf-8", errors="replace") as lf:
        lf.write(header)
        lf.flush()
        proc = subprocess.Popen(
            cmd,
            cwd=str(PROJECT_ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
            lf.write(line)
            lf.flush()
        rc = proc.wait()
    elapsed = time.time() - t0
    if rc != 0:
        raise RuntimeError(f"{label} failed with exit code {rc} after {elapsed:.1f}s")
    print(f"==> {label} COMPLETED in {elapsed:.1f}s\n", flush=True)


def print_final_summary() -> None:
    if not RESULTS_JSON.is_file():
        print(f"[WARNING] Missing results JSON: {RESULTS_JSON}")
        return
    meta = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    print("========================================================================================================")
    print("  FINAL HELD-OUT TEST SUMMARY (v17_clean_candidate/unified_test.csv, N = 3,652, ZERO LEAKAGE)")
    print("========================================================================================================")
    print(f"{'Model':36s} | {'Acc':>7s} | {'BalAcc':>7s} | {'MacroF1':>7s} | {'WtdF1':>7s} | {'MacroAUC':>8s} | {'MelRec':>7s} | {'ECE':>6s}")
    print("-" * 104)
    ordered_keys = [
        ("v16_baseline_clean_test", "V16 Baseline (Reproduced)"),
        ("v18_clean_baseline_erm", "V18 Clean Baseline (D4+Mixup+EMA)"),
        ("v18_cbam_clean", "V18 EfficientNet-B0 + CBAM"),
        ("v18_hybrid_single", "V18 Hybrid CNN-Transformer (1-View)"),
        ("v18_hybrid_tta4", "V18 Hybrid CNN-Transformer (4-View)"),
        ("v18_validation_selected_ensemble", "V18 Hybrid+CBAM Ensemble (Val-Sel)"),
    ]
    for key, label in ordered_keys:
        m = meta["models"].get(key)
        if not m:
            continue
        mel_rec = m.get("per_class", {}).get("mel", {}).get("recall")
        mel_str = f"{mel_rec * 100.0:6.2f}%" if mel_rec is not None else "   N/A "
        auc = m.get("macro_roc_auc")
        auc_str = f"{auc:8.4f}" if auc is not None else "     N/A"
        ece = m.get("ece_calibrated")
        ece_str = f"{ece:6.4f}" if ece is not None else "   N/A"
        print(
            f"{label:36s} | "
            f"{m['overall_accuracy_pct']:6.2f}% | "
            f"{m['balanced_accuracy_pct']:6.2f}% | "
            f"{m['macro_f1']:7.4f} | "
            f"{m['weighted_f1']:7.4f} | "
            f"{auc_str} | "
            f"{mel_str} | "
            f"{ece_str}"
        )

    rel = meta.get("reliability_and_ood", {})
    op = rel.get("gate_operating_point", {})
    print("-" * 104)
    if op:
        print(
            f"6-State Reliability Gate Accepted    : {op.get('accepted_accuracy_pct', 0.0):.2f}% accuracy "
            f"@ {op.get('coverage_pct', 0.0):.2f}% coverage "
            f"({op.get('accepted_samples', 0)}/{op.get('total_test_samples', 0)} accepted)"
        )
    print(f"Procedural Non-Skin Controls Rejected: {rel.get('non_skin_controls_rejected', 'N/A')}")
    print(f"Squamous Cell Carcinoma Deferred     : {rel.get('squamous_cell_carcinoma_deferred', 'N/A')}")
    print("\nFINAL DELIVERABLE PATHS:")
    for fname in [
        "Final_IEEE_Research_Paper.pdf",
        "Final_IEEE_Research_Paper.docx",
        "Revised_Paper_With_Tracked_Changes.docx",
        "DermaVision_AI_Enhanced_Overleaf.zip",
    ]:
        fpath = PAPER_DIR / fname
        status = "OK" if fpath.is_file() else "MISSING"
        print(f"  [{status}] {fpath}")
    print("========================================================================================================\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="DermaVision AI V18 end-to-end master runner.")
    parser.add_argument("--dry-run", action="store_true", help="Verify environment, scripts, and checkpoints without running training.")
    args = parser.parse_args()

    if args.dry_run:
        return run_dry_check()

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"

    eval_cmd = [sys.executable, "-u", "scripts/evaluate_v18_and_generate_deliverables.py"]
    if (PROJECT_ROOT / "artifacts" / "final_submission_package" / "04_Experimental_Results" / "raw_test_predictions.npz").is_file():
        eval_cmd.append("--plots-only")
    stages = [
        ("[1/4] V18 TRAINING (REUSES BASELINE & CBAM, TRAINS HYBRID)", [sys.executable, "-u", "scripts/train_v18_ablation_and_hybrid.py"]),
        ("[2/4] PHASE 5 HELD-OUT TEST EVALUATION & 10 CHARTS", eval_cmd),
        ("[3/4] BUILD FINAL IEEE PAPER (PDF/DOCX/TRACKED/OVERLEAF) & PACKAGE", [sys.executable, "-u", "scripts/build_final_ieee_paper_and_package.py"]),
        ("[4/4] VERIFY 18/18 V16 BASELINE HASHES, PYTEST & FRONTEND BUILD", [sys.executable, "scripts/v17_verify_baseline.py", "--run-checks"]),
    ]

    t_all = time.time()
    for label, cmd in stages:
        run_stage(label, cmd, env)

    print_final_summary()
    print(f"ALL 4 STAGES COMPLETED SUCCESSFULLY in {(time.time() - t_all) / 60.0:.1f} min.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
