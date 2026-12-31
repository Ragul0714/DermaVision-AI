"""
DermaVision AI — Model Evaluation Script.
==========================================
Evaluates the active checkpoint on the unified test split and produces:
  • Per-class precision, recall, F1, support
  • Confusion matrix (text + saved CSV)
  • Overall accuracy, balanced accuracy, macro F1
  • BCC-specific analysis (the original misclassification concern)

Usage:
  cd "c:\\IMPLEMENTAION LEVEL OF WORK\\Dermavision AI"
  .\\.venv\\Scripts\\python.exe scripts/evaluate.py
  .\\.venv\\Scripts\\python.exe scripts/evaluate.py --checkpoint artifacts/checkpoints/best_model.pt
"""

import sys
import os

# Configure Windows DLL directories and OpenMP before any C-extensions load
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
if sys.platform == "win32":
    import ctypes as _ctypes
    _torch_lib_dir = os.path.join(sys.prefix, "Lib", "site-packages", "torch", "lib")
    for p in [
        os.path.join(getattr(sys, "base_exec_prefix", sys.prefix), "Library", "bin"),
        _torch_lib_dir,
    ]:
        if os.path.exists(p):
            try:
                os.add_dll_directory(p)
            except Exception:
                pass
    if os.path.isdir(_torch_lib_dir):
        try:
            _k32 = _ctypes.WinDLL("kernel32", use_last_error=True)
            _k32.LoadLibraryExW.restype = _ctypes.c_void_p
            for _dll_name in sorted(os.listdir(_torch_lib_dir)):
                if _dll_name.lower().endswith(".dll"):
                    _k32.LoadLibraryExW(os.path.join(_torch_lib_dir, _dll_name), None, 0x00000008)
        except Exception:
            pass

import torch  # Import torch FIRST on Windows to avoid DLL initialization conflicts
import json
import math
import time
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Any
from collections import defaultdict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, Dataset
from PIL import Image, ImageOps

from dermavision.config import load_data_config
from dermavision.data.transforms import get_eval_transforms
from dermavision.models import create_model
from dermavision.engine.trainer import compute_metrics, CANONICAL_CLASSES
from dermavision.engine.checkpoint import CheckpointIntegrityError, verify_checkpoint_integrity
from dermavision.evaluation.calibration import compute_ece
from dermavision.logging_config import logger

CLASS_NAMES = {
    "akiec": "Actinic Keratoses",
    "bcc": "Basal Cell Carcinoma",
    "bkl": "Benign Keratosis",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic Nevi",
    "vasc": "Vascular Lesions",
}


class EvalDataset(Dataset):
    """Minimal dataset for evaluation from a unified manifest CSV."""

    def __init__(self, csv_path: Path, class_map: Dict[str, int], transform,
                 fallback_dirs: List[Path]):
        self.transform = transform
        self.class_map = class_map
        self.samples: List[Tuple[Path, int, str]] = []

        # Build fallback index
        fallback_index: Dict[str, Path] = {}
        for d in fallback_dirs:
            if d.exists():
                for p in d.rglob("*"):
                    if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                        fallback_index[p.stem] = p.resolve()

        df = pd.read_csv(csv_path)
        if "has_image_file" in df.columns:
            df = df[df["has_image_file"] == True].copy()  # noqa

        for _, row in df.iterrows():
            dx = str(row["dx"]).strip()
            if dx not in self.class_map:
                continue

            img_path = None
            if "image_path" in row.index and pd.notna(row["image_path"]):
                candidate = PROJECT_ROOT / str(row["image_path"]).strip()
                if candidate.exists():
                    img_path = candidate
            if img_path is None:
                img_id = str(row.get("image_id", "")).strip()
                img_path = fallback_index.get(img_id)

            if img_path and img_path.exists():
                self.samples.append((img_path, self.class_map[dx], str(row.get("image_id", ""))))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label, img_id = self.samples[idx]
        with Image.open(path) as raw_img:
            image = ImageOps.exif_transpose(raw_img).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    """Compute confusion matrix."""
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t][p] += 1
    return cm


def print_confusion_matrix(cm: np.ndarray, classes: List[str]):
    """Pretty-print confusion matrix."""
    header = "True\\Pred " + " ".join(f"{c:>7s}" for c in classes)
    print(header)
    print("-" * len(header))
    for i, cls in enumerate(classes):
        row = f"{cls:>9s} " + " ".join(f"{cm[i][j]:7d}" for j in range(len(classes)))
        print(row)


def main():
    parser = argparse.ArgumentParser(description="Evaluate DermaVision AI checkpoint.")
    parser.add_argument("--checkpoint", type=str,
                        default=str(PROJECT_ROOT / "artifacts" / "checkpoints" / "best_model.pt"),
                        help="Path to checkpoint")
    parser.add_argument("--test-csv", type=str, default=None,
                        help="Path to test manifest CSV (default: data/manifests/unified_test.csv)")
    parser.add_argument("--manifest-dir", type=str, default=None,
                        help="Manifest directory for Gate 1 verification (defaults to test CSV parent or data/manifests)")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Isolated output directory for evaluation_results.json and confusion_matrix.csv "
             "(defaults to artifacts/evaluations/eval_<timestamp> to protect V16 baseline files)",
    )
    parser.add_argument(
        "--allow-baseline-overwrite",
        action="store_true",
        help="Explicitly allow overwriting protected V16 artifacts/evaluation_results.json and confusion_matrix.csv",
    )
    args = parser.parse_args()

    print("=" * 72)
    print("  DermaVision AI — Model Evaluation")
    print("  Educational and research use only. Not a medical device.")
    print("=" * 72)

    # ------------------------------------------------------------------
    # 1. Verify and load checkpoint
    # ------------------------------------------------------------------
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        print(f"[ERROR] Checkpoint not found: {ckpt_path}")
        sys.exit(1)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n[Checkpoint] Verifying integrity and loading from {ckpt_path}")
    try:
        ckpt = verify_checkpoint_integrity(
            ckpt_path,
            expected_classes=CANONICAL_CLASSES,
            device=device,
        )
    except CheckpointIntegrityError as exc:
        print(f"[FATAL CHECKPOINT ERROR] {exc}")
        sys.exit(1)

    variant = ckpt.get("arch_variant", "baseline")
    epoch = ckpt.get("epoch", "?")
    raw_temp = ckpt.get("temperature", 1.0)
    try:
        temp_val = float(raw_temp) if raw_temp is not None else 1.0
    except (TypeError, ValueError):
        temp_val = 1.0
    temperature = temp_val if (math.isfinite(temp_val) and temp_val > 1e-6) else 1.0
    regime = (ckpt.get("config") or {}).get("training_regime", "unknown")

    print(f"  Variant: {variant}")
    print(f"  Epoch: {epoch}")
    print(f"  Temperature: {temperature}")
    print(f"  Training regime: {regime}")

    # ------------------------------------------------------------------
    # 2. Create model and load weights
    # ------------------------------------------------------------------
    data_config = load_data_config(PROJECT_ROOT / "configs" / "data.yaml")
    class_map = data_config.classes.mapping
    idx_to_class = {v: k for k, v in class_map.items()}

    model = create_model(
        architecture="efficientnet_b0",
        variant=variant,
        num_classes=7,
        pretrained=False,
    )
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(device)
    model.eval()
    print(f"\n[Model] Loaded with strict=True on device: {device}")

    # ------------------------------------------------------------------
    # 3. Load canonical test dataset (unified_test.csv)
    # ------------------------------------------------------------------
    from dermavision.data.integrity import IntegrityGatekeeper, LegacyManifestRejectedError, MissingCanonicalManifestError

    if args.manifest_dir:
        manifest_dir = Path(args.manifest_dir)
        if not manifest_dir.is_absolute():
            manifest_dir = PROJECT_ROOT / manifest_dir
    elif args.test_csv:
        cand_dir = Path(args.test_csv)
        if not cand_dir.is_absolute():
            cand_dir = PROJECT_ROOT / cand_dir
        manifest_dir = cand_dir.parent
    else:
        manifest_dir = PROJECT_ROOT / "data" / "manifests"
    gatekeeper = IntegrityGatekeeper(manifest_dir=manifest_dir)

    try:
        manifest_paths = gatekeeper.verify_canonical_manifests(target_manifest=args.test_csv)
        test_csv = Path(args.test_csv) if args.test_csv else manifest_paths["test"]
    except (LegacyManifestRejectedError, MissingCanonicalManifestError) as e:
        print(f"\n[FATAL MANIFEST ERROR] Evaluation aborted:")
        print(f"  {e}")
        print("Independent testing must evaluate exclusively on canonical unified_test.csv.")
        sys.exit(1)

    fallback_dirs = [
        PROJECT_ROOT / "data" / "raw" / "ham10000",
        PROJECT_ROOT / "data" / "raw" / "isic2019",
    ]

    eval_transform = get_eval_transforms(data_config.preprocessing)
    test_dataset = EvalDataset(test_csv, class_map, eval_transform, fallback_dirs)
    print(f"\n[Test Set] {len(test_dataset)} samples from {test_csv.name}")

    if len(test_dataset) == 0:
        print("[ERROR] Test dataset has 0 usable samples.")
        sys.exit(1)

    test_loader = DataLoader(
        test_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=(device == "cuda"),
    )

    # ------------------------------------------------------------------
    # 4. Run inference
    # ------------------------------------------------------------------
    print("\n[Evaluation] Running inference...")
    all_targets = []
    all_preds = []
    all_probs = []

    with torch.no_grad():
        for images, targets in test_loader:
            images = images.to(device)
            outputs = model(images)

            # Apply temperature scaling
            if temperature != 1.0:
                outputs = outputs / temperature

            probs = torch.softmax(outputs, dim=1)
            preds = outputs.argmax(dim=1)

            all_targets.extend(targets.numpy().tolist())
            all_preds.extend(preds.cpu().numpy().tolist())
            all_probs.extend(probs.cpu().numpy().tolist())

    y_true = np.array(all_targets)
    y_pred = np.array(all_preds)

    # ------------------------------------------------------------------
    # 5. Compute metrics & calibration ECE
    # ------------------------------------------------------------------
    metrics = compute_metrics(all_targets, all_preds, num_classes=7)
    ece, calibration_bins = compute_ece(np.array(all_probs), y_true)

    print("\n" + "=" * 72)
    print("  EVALUATION RESULTS")
    print("=" * 72)
    print(f"  Overall Accuracy:  {metrics['overall_accuracy']:.4f}")
    print(f"  Balanced Accuracy: {metrics['balanced_accuracy']:.4f}")
    print(f"  Macro Precision:   {metrics['macro_precision']:.4f}")
    print(f"  Macro Recall:      {metrics['macro_recall']:.4f}")
    print(f"  Macro F1:          {metrics['macro_f1']:.4f}")
    print(f"  ECE (10-bin):      {ece if ece is not None else 'N/A'}")

    # ------------------------------------------------------------------
    # 6. Per-class table
    # ------------------------------------------------------------------
    print("\n  Per-Class Performance:")
    print(f"  {'Class':>8s}  {'Disease':<25s}  {'Prec':>6s}  {'Recall':>6s}  {'F1':>6s}  {'Support':>7s}")
    print("  " + "-" * 68)
    for cls in CANONICAL_CLASSES:
        pc = metrics["per_class"][cls]
        print(
            f"  {cls:>8s}  {CLASS_NAMES.get(cls, cls):<25s}  "
            f"{pc['precision']:6.4f}  {pc['recall']:6.4f}  {pc['f1']:6.4f}  {pc['support']:7d}"
        )

    # ------------------------------------------------------------------
    # 7. Confusion matrix
    # ------------------------------------------------------------------
    cm = confusion_matrix(y_true, y_pred, 7)
    print("\n  Confusion Matrix:")
    print_confusion_matrix(cm, CANONICAL_CLASSES)

    # ------------------------------------------------------------------
    # 8. BCC-specific analysis (the original concern)
    # ------------------------------------------------------------------
    bcc_idx = class_map["bcc"]
    bcc_mask = (y_true == bcc_idx)
    bcc_total = bcc_mask.sum()
    if bcc_total > 0:
        bcc_correct = (y_pred[bcc_mask] == bcc_idx).sum()
        bcc_recall = bcc_correct / bcc_total
        bcc_as_bkl = (y_pred[bcc_mask] == class_map["bkl"]).sum()

        print(f"\n  🔍 BCC-Specific Analysis (original concern: BCC→BKL misclassification):")
        print(f"     BCC total test samples:        {bcc_total}")
        print(f"     BCC correctly predicted:        {bcc_correct} ({bcc_recall * 100:.1f}%)")
        print(f"     BCC misclassified as BKL:       {bcc_as_bkl} ({bcc_as_bkl / bcc_total * 100:.1f}%)")
        print(f"     BCC misclassified as other:")
        for j, cls in enumerate(CANONICAL_CLASSES):
            if j != bcc_idx:
                count = (y_pred[bcc_mask] == j).sum()
                if count > 0:
                    print(f"       → {cls}: {count} ({count / bcc_total * 100:.1f}%)")

    # ------------------------------------------------------------------
    # 9. Save results
    # ------------------------------------------------------------------
    results = {
        "checkpoint": str(ckpt_path),
        "variant": variant,
        "training_regime": regime,
        "epoch": epoch,
        "temperature": temperature,
        "device": device,
        "test_samples": len(test_dataset),
        "metrics": metrics,
        "ece": ece,
        "calibration_bins": calibration_bins,
        "confusion_matrix": cm.tolist(),
        "disclaimer": "Educational and research use only. Not a medical device.",
    }

    protected_artifacts_dir = (PROJECT_ROOT / "artifacts").resolve()
    if args.output_dir:
        out_dir = Path(args.output_dir)
        if not out_dir.is_absolute():
            out_dir = (PROJECT_ROOT / out_dir).resolve()
    else:
        run_stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
        out_dir = (PROJECT_ROOT / "artifacts" / "evaluations" / f"eval_{run_stamp}").resolve()

    if out_dir == protected_artifacts_dir and not args.allow_baseline_overwrite:
        print(
            "[ERROR] Refusing to overwrite protected V16 artifacts/evaluation_results.json and "
            "artifacts/confusion_matrix.csv. Specify an isolated --output-dir or pass --allow-baseline-overwrite."
        )
        sys.exit(1)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "evaluation_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[Saved] Evaluation results → {out_path}")

    # Also save confusion matrix as CSV
    cm_df = pd.DataFrame(cm, index=CANONICAL_CLASSES, columns=CANONICAL_CLASSES)
    cm_path = out_dir / "confusion_matrix.csv"
    cm_df.to_csv(cm_path)
    print(f"[Saved] Confusion matrix → {cm_path}")

    print("\n" + "=" * 72)
    print("  ⚠ Educational and research use only. Not a medical device.")
    print("=" * 72)


if __name__ == "__main__":
    main()

