"""
DermaVision AI — Full Fine-Tuning Training Script.
====================================================
Trains the ENTIRE model (backbone + attention + classifier) on the unified
multi-dataset manifests (HAM10000 + ISIC 2019) using the production Trainer
engine.  This is the ONLY script that should produce the active checkpoint
for inference.

Key differences from train_classifier_head.py:
  • Backbone is NOT frozen — all parameters have requires_grad=True.
  • Uses the full unified manifests, not a 220-sample subset.
  • Differential learning rates: backbone gets a lower LR than head/attention.
  • Class weights computed from true training split counts (no hardcoded values).
  • Temperature saved as 1.0 (calibration is a separate post-hoc step).
  • training_regime metadata = "full_finetune".

Usage:
  cd "c:\\IMPLEMENTAION LEVEL OF WORK\\Dermavision AI"
  .\\.venv\\Scripts\\python.exe scripts/train_full.py
  .\\.venv\\Scripts\\python.exe scripts/train_full.py --epochs 30 --batch-size 32 --variant baseline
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
import torch.nn as nn
import math
import time
import json
import tempfile
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional

# ---------------------------------------------------------------------------
# Ensure the project root is on sys.path so `import dermavision` works.
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms as T
from PIL import Image, ImageOps

from dermavision.config import load_data_config, DataConfig, PreprocessingSection
from dermavision.models import create_model
from dermavision.data.transforms import get_train_transforms, get_eval_transforms
from dermavision.engine.trainer import Trainer, compute_class_weights, CANONICAL_CLASSES
from dermavision.engine.checkpoint import (
    ChampionOverwriteError,
    CheckpointManager,
    DEFAULT_PROTECTED_CHAMPION_PATH,
    DEFAULT_PROTECTED_LAST_PATH,
    compute_checkpoint_sha256,
    verify_checkpoint_integrity,
)
from dermavision.evaluation.calibration import TemperatureScaler, compute_ece
from dermavision.engine.callbacks import EarlyStopping
from dermavision.reproducibility import seed_everything
from dermavision.logging_config import logger


# ============================================================================
# Dataset that loads directly from the unified manifest's `image_path` column
# ============================================================================
class UnifiedManifestDataset(Dataset):
    """
    PyTorch Dataset backed by the unified CSV manifests produced by
    `dermavision.cli prepare-multidataset`.

    Each row has columns:
        image_id, lesion_id, dx, dataset_source, age, sex, localization,
        has_image_file, image_path, split

    This dataset:
      1. Filters rows where has_image_file == True.
      2. Resolves `image_path` relative to PROJECT_ROOT.
      3. Returns (image_tensor, label_int) tuples.
    """

    def __init__(
        self,
        csv_path: Path,
        class_map: Dict[str, int],
        transform: Any = None,
        fallback_image_dirs: List[Path] | None = None,
    ):
        self.transform = transform
        self.class_map = class_map

        df = pd.read_csv(csv_path)
        logger.info(f"[UnifiedManifestDataset] Loaded {len(df)} rows from {csv_path.name}")

        # Keep only rows that have an image file on disk
        if "has_image_file" in df.columns:
            df = df[df["has_image_file"] == True].copy()  # noqa: E712

        # Build fallback image index if image_path column is missing or unreliable
        self._fallback_index: Dict[str, Path] = {}
        if fallback_image_dirs:
            for d in fallback_image_dirs:
                d = Path(d)
                if d.exists():
                    for p in d.rglob("*"):
                        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                            self._fallback_index[p.stem] = p.resolve()
            logger.info(f"[UnifiedManifestDataset] Fallback index: {len(self._fallback_index)} images")

        # Resolve each row to (absolute_path, class_index)
        self.samples: List[Tuple[Path, int]] = []
        skipped = 0
        for _, row in df.iterrows():
            dx = str(row["dx"]).strip()
            if dx not in self.class_map:
                skipped += 1
                continue

            img_path = self._resolve_image(row)
            if img_path is None or not img_path.exists():
                skipped += 1
                continue

            self.samples.append((img_path, self.class_map[dx]))

        logger.info(
            f"[UnifiedManifestDataset] {len(self.samples)} usable samples, "
            f"{skipped} skipped (missing file or unknown class)"
        )

    def _resolve_image(self, row: pd.Series) -> Path | None:
        """Try image_path column first, then fallback index."""
        # 1. Try the image_path column (relative to project root)
        if "image_path" in row.index and pd.notna(row["image_path"]):
            candidate = PROJECT_ROOT / str(row["image_path"]).strip()
            if candidate.exists():
                return candidate

        # 2. Fallback: look up by image_id in the pre-built index
        img_id = str(row.get("image_id", "")).strip()
        if img_id and img_id in self._fallback_index:
            return self._fallback_index[img_id]

        return None

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]
        with Image.open(img_path) as raw_img:
            image = ImageOps.exif_transpose(raw_img).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label


# ============================================================================
# Helpers
# ============================================================================

def compute_tuned_class_weights(
    class_counts: Dict[str, int],
    weight_power: float = 0.75,
    mel_boost: float = 1.25,
    canonical_order: List[str] = CANONICAL_CLASSES,
) -> torch.Tensor:
    """
    Computes tempered inverse-frequency class weights with optional clinical-priority
    sensitivity adjustment for Melanoma (`mel`), normalized to mean 1.0.
    """
    power = max(0.0, min(1.5, float(weight_power)))
    boost = max(0.5, min(3.0, float(mel_boost)))
    counts = [max(int(class_counts.get(c, 1)), 1) for c in canonical_order]
    total_samples = sum(counts)
    num_classes = len(canonical_order)

    weights = [(total_samples / (num_classes * cnt)) ** power for cnt in counts]
    if "mel" in canonical_order:
        weights[canonical_order.index("mel")] *= boost

    mean_w = sum(weights) / max(num_classes, 1)
    norm_weights = [w / max(mean_w, 1e-8) for w in weights]

    logger.info(f"[ClassWeights] Tuned weights (power={power:.2f}, mel_boost={boost:.2f}):")
    for cls, w, cnt in zip(canonical_order, norm_weights, counts):
        logger.info(f"  - {cls:6s}: count={cnt:5d}, weight={w:.4f}")
    return torch.tensor(norm_weights, dtype=torch.float32)


def calibrate_isolated_checkpoint(
    checkpoint_path: Path,
    model: nn.Module,
    val_loader: DataLoader,
    device: str,
    max_batches: Optional[int] = None,
    init_temperature: float = 1.0,
) -> Dict[str, Any]:
    """
    Fits post-hoc TemperatureScaler on validation logits for an isolated run checkpoint
    and atomically updates its stored `temperature` and calibration metrics.
    """
    resolved = Path(checkpoint_path).resolve()
    for protected in (DEFAULT_PROTECTED_CHAMPION_PATH.resolve(), DEFAULT_PROTECTED_LAST_PATH.resolve()):
        if resolved == protected and protected.exists():
            raise ChampionOverwriteError(
                f"Refusing to calibrate/overwrite protected V16 checkpoint '{resolved.name}'."
            )

    state = verify_checkpoint_integrity(resolved, expected_classes=CANONICAL_CLASSES, device=device)
    model.load_state_dict(state["model_state_dict"], strict=True)
    model.to(device)
    model.eval()

    logits_list: List[torch.Tensor] = []
    labels_list: List[torch.Tensor] = []
    with torch.no_grad():
        for step, batch in enumerate(val_loader):
            if max_batches is not None and step >= max_batches:
                break
            images, targets = batch[0].to(device), batch[1].to(device)
            outputs = model(images)
            logits_list.append(outputs.detach().cpu())
            labels_list.append(targets.detach().cpu())

    if not logits_list:
        return {"temperature": 1.0, "val_samples": 0, "status": "SKIPPED_EMPTY_VAL"}

    val_logits = torch.cat(logits_list, dim=0)
    val_labels = torch.cat(labels_list, dim=0)

    nll_fn = nn.CrossEntropyLoss()
    pre_nll = float(nll_fn(val_logits, val_labels).item())
    pre_probs = torch.softmax(val_logits, dim=1).numpy()
    labels_np = val_labels.numpy()
    pre_ece, _ = compute_ece(pre_probs, labels_np)

    scaler = TemperatureScaler(init_temperature=init_temperature)
    lbfgs_t = scaler.fit(val_logits, val_labels)
    candidates: List[float] = [1.0]
    if math.isfinite(lbfgs_t) and 0.05 <= lbfgs_t <= 50.0:
        candidates.append(float(lbfgs_t))
    candidates.extend(float(t) for t in np.exp(np.linspace(np.log(0.2), np.log(8.0), 120)))

    opt_t = 1.0
    best_nll = pre_nll
    for cand_t in candidates:
        cand_nll = float(nll_fn(val_logits / cand_t, val_labels).item())
        if math.isfinite(cand_nll) and cand_nll < best_nll - 1e-7:
            best_nll = cand_nll
            opt_t = cand_t

    scaled_logits = val_logits / opt_t
    post_nll = float(nll_fn(scaled_logits, val_labels).item())
    post_probs = torch.softmax(scaled_logits, dim=1).numpy()
    post_ece, _ = compute_ece(post_probs, labels_np)

    cal_summary: Dict[str, Any] = {
        "method": "temperature_scaling",
        "temperature": round(float(opt_t), 6),
        "val_samples": int(val_labels.numel()),
        "nll_before": round(pre_nll, 6),
        "nll_after": round(post_nll, 6),
        "ece_before": pre_ece,
        "ece_after": post_ece,
    }
    state.pop("_verified_sha256", None)
    state["temperature"] = float(opt_t)
    state["calibration"] = cal_summary

    fd, tmp_path = tempfile.mkstemp(dir=str(resolved.parent), suffix=".tmp")
    os.close(fd)
    try:
        torch.save(state, tmp_path)
        os.replace(tmp_path, str(resolved))
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise

    return cal_summary

def count_per_class(dataset: UnifiedManifestDataset) -> Dict[str, int]:
    """Counts samples per canonical class in the dataset."""
    counts = {c: 0 for c in CANONICAL_CLASSES}
    idx_to_class = {i: c for c, i in dataset.class_map.items()}
    for _, label in dataset.samples:
        cls_name = idx_to_class.get(label, None)
        if cls_name:
            counts[cls_name] += 1
    return counts


def build_param_groups(model: nn.Module, backbone_lr: float, head_lr: float) -> list:
    """
    Creates differential learning-rate parameter groups:
      • backbone (features) → backbone_lr
      • everything else (cbam, transformer, classifier) → head_lr
    """
    backbone_params = []
    head_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        # EfficientNet backbone params live under "features" or "backbone"
        if name.startswith("features.") or name.startswith("backbone."):
            backbone_params.append(param)
        else:
            head_params.append(param)

    logger.info(
        f"[ParamGroups] backbone: {len(backbone_params)} tensors (lr={backbone_lr}), "
        f"head/attention: {len(head_params)} tensors (lr={head_lr})"
    )

    return [
        {"params": backbone_params, "lr": backbone_lr},
        {"params": head_params, "lr": head_lr},
    ]


# ============================================================================
# Main entry point
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="DermaVision AI — Full Fine-Tuning on Unified Multi-Dataset"
    )
    parser.add_argument("--epochs", type=int, default=30, help="Max training epochs (default: 30)")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size (default: 32)")
    parser.add_argument("--backbone-lr", type=float, default=1e-4, help="Backbone learning rate")
    parser.add_argument("--head-lr", type=float, default=5e-4, help="Head/attention learning rate")
    parser.add_argument("--weight-decay", type=float, default=1e-2, help="AdamW weight decay")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader workers (0 for Windows)")
    parser.add_argument("--variant", type=str, default=None,
                        help="Model variant (default: read from configs/model.yaml)")
    parser.add_argument("--patience", type=int, default=7, help="Early stopping patience")
    parser.add_argument("--loss", type=str, default="cross_entropy",
                        choices=["cross_entropy", "focal"],
                        help="Loss function")
    parser.add_argument("--label-smoothing", type=float, default=0.05,
                        help="Label smoothing factor for CrossEntropyLoss (default: 0.05)")
    parser.add_argument("--weight-power", type=float, default=0.75,
                        help="Exponent for inverse class-frequency weighting in [0.0, 1.5] (default: 0.75)")
    parser.add_argument("--mel-boost", type=float, default=1.25,
                        help="Additional training loss multiplier for Melanoma (mel) recall (default: 1.25)")
    parser.add_argument("--dropout", type=float, default=None,
                        help="Override classifier dropout rate from configs/model.yaml")
    parser.add_argument("--balanced-sampler", action="store_true",
                        help="Use WeightedRandomSampler to oversample minority classes cleanly")
    parser.add_argument("--skip-calibration", action="store_true",
                        help="Skip post-hoc validation TemperatureScaler calibration")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to checkpoint to resume from")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--experiment-id", type=str, default=None,
                        help="Isolated run identifier (default: v17_run_<UTC_timestamp>)")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Isolated output directory (default: artifacts/training_runs/<experiment-id>)")
    parser.add_argument("--max-batches", type=int, default=None,
                        help="Optional batch limit per epoch for fast smoke testing")
    parser.add_argument("--manifest-dir", type=str, default=None,
                        help="Dataset manifest directory (default: data/manifests)")
    parser.add_argument("--governance-report", type=str, default=None,
                        help="Authoritative governance audit JSON matching the target manifest directory")
    args = parser.parse_args()

    # ------------------------------------------------------------------
    # 0. Reproducibility & Isolated Output Run Directory
    # ------------------------------------------------------------------
    seed_everything(args.seed)

    experiment_id = args.experiment_id or f"v17_run_{time.strftime('%Y%m%d_%H%M%S', time.gmtime())}"
    run_dir = Path(args.output_dir) if args.output_dir else (PROJECT_ROOT / "artifacts" / "training_runs" / experiment_id)
    if not run_dir.is_absolute():
        run_dir = PROJECT_ROOT / run_dir
    run_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("  DermaVision AI — Full Fine-Tuning Pipeline")
    print("  Educational and research use only. Not a medical device.")
    print("=" * 72)

    # ------------------------------------------------------------------
    # 1. Load configs
    # ------------------------------------------------------------------
    data_config: DataConfig = load_data_config(PROJECT_ROOT / "configs" / "data.yaml")
    class_map = data_config.classes.mapping
    preprocessing = data_config.preprocessing

    # Read model config for variant
    import yaml
    model_yaml = PROJECT_ROOT / "configs" / "model.yaml"
    with open(model_yaml, "r") as f:
        model_cfg = yaml.safe_load(f)
    variant = args.variant or model_cfg["model"]["variant"]
    architecture = model_cfg["model"]["architecture"]

    print(f"\n[Config] Architecture: {architecture}, Variant: {variant}")
    print(f"[Config] Image size: {preprocessing.image_size}, Epochs: {args.epochs}")
    print(f"[Config] Backbone LR: {args.backbone_lr}, Head LR: {args.head_lr}")

    # ------------------------------------------------------------------
    # 2. Strict Pre-Flight Data Integrity Gatekeeper (V16 Rules)
    # ------------------------------------------------------------------
    from dermavision.data.integrity import (
        IntegrityGatekeeper,
        IntegrityError,
        generate_auditable_dataset_summary
    )
    from dermavision.data.governance import (
        check_training_governance_gate,
        GovernanceGateError,
    )

    manifest_dir = Path(args.manifest_dir) if args.manifest_dir else (PROJECT_ROOT / "data" / "manifests")
    if not manifest_dir.is_absolute():
        manifest_dir = PROJECT_ROOT / manifest_dir
    gov_report_path = Path(args.governance_report) if args.governance_report else None
    if gov_report_path is not None and not gov_report_path.is_absolute():
        gov_report_path = PROJECT_ROOT / gov_report_path

    gatekeeper = IntegrityGatekeeper(
        manifest_dir=manifest_dir,
        project_root=PROJECT_ROOT,
        canonical_classes=data_config.classes.canonical_order,
        class_mapping=data_config.classes.mapping
    )

    print("\n[Pre-Flight] Running comprehensive dataset integrity gatekeeper...")
    try:
        gate_summary = gatekeeper.run_preflight_checks(
            config_order=data_config.classes.canonical_order,
            config_mapping=data_config.classes.mapping,
            max_image_check=None
        )
        print("  ✓ Gate 1: Canonical manifests (unified_train.csv, unified_val.csv, unified_test.csv) verified.")
        print("  ✓ Gate 2: 7-class taxonomy strictly contiguous (0..6).")
        print("  ✓ Gate 3: Zero unsupported classes (no SCC/UNK in active partitions).")
        print("  ✓ Gate 4: Sample image paths verified on disk.")
        print("  ✓ Gate 5: Zero unresolved cross-split exact duplicates.")
        print("  ✓ Gate 6: Zero lesion-level leakage detected across splits.")
    except IntegrityError as e:
        print(f"\n[FATAL INTEGRITY VIOLATION] Training halted by Gatekeeper:")
        print(f"  {e}")
        print("\nResolve this issue before training. Training cannot proceed with compromised data.")
        sys.exit(1)

    try:
        gate7 = check_training_governance_gate(
            PROJECT_ROOT, manifest_dir=manifest_dir, audit_report_path=gov_report_path
        )
        print(
            f"  ✓ Gate 7: V17.0.3 governance audit verified "
            f"(dataset='{gate7.get('dataset_version')}', report='{Path(gate7['audit_report']).name}')."
        )
    except GovernanceGateError as e:
        print(f"\n[FATAL GOVERNANCE GATE VIOLATION] Dependent training halted:")
        print(f"  {e}")
        print("\nResolve unresolved quarantine/leakage risks or obtain explicit dataset approval before training.")
        sys.exit(1)

    # Generate or refresh the auditable dataset summary inside the isolated run directory
    report_dir = run_dir / "dataset_summary"
    auditable_summary = generate_auditable_dataset_summary(manifest_dir, report_dir)

    train_csv = manifest_dir / "unified_train.csv"
    val_csv = manifest_dir / "unified_val.csv"

    # Fallback image directories for resolving image_id -> path
    fallback_dirs = [
        PROJECT_ROOT / "data" / "raw" / "ham10000",
        PROJECT_ROOT / "data" / "raw" / "isic2019",
    ]

    train_transform = get_train_transforms(preprocessing)
    eval_transform = get_eval_transforms(preprocessing)

    print("\n[Dataset] Loading canonical training manifest (unified_train.csv)...")
    train_dataset = UnifiedManifestDataset(
        csv_path=train_csv,
        class_map=class_map,
        transform=train_transform,
        fallback_image_dirs=fallback_dirs,
    )

    print("[Dataset] Loading canonical validation manifest (unified_val.csv)...")
    val_dataset = UnifiedManifestDataset(
        csv_path=val_csv,
        class_map=class_map,
        transform=eval_transform,
        fallback_image_dirs=fallback_dirs,
    )

    if len(train_dataset) == 0:
        print("[ERROR] Training dataset has 0 usable samples. Check image paths.")
        sys.exit(1)

    # ------------------------------------------------------------------
    # 3. Class distribution & weights
    # ------------------------------------------------------------------
    train_counts = count_per_class(train_dataset)
    print("\n[Class Distribution] Training set:")
    for cls in CANONICAL_CLASSES:
        print(f"  {cls:>6s}: {train_counts[cls]:,}")

    class_weights = compute_tuned_class_weights(
        train_counts,
        weight_power=args.weight_power,
        mel_boost=args.mel_boost,
    )

    train_sampler = None
    train_shuffle = True
    if args.balanced_sampler:
        sampler_cls_weights = compute_tuned_class_weights(
            train_counts,
            weight_power=min(args.weight_power, 0.5),
            mel_boost=args.mel_boost,
        )
        sample_weights = torch.tensor(
            [float(sampler_cls_weights[label]) for _, label in train_dataset.samples],
            dtype=torch.double,
        )
        gen = torch.Generator()
        gen.manual_seed(args.seed)
        train_sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(train_dataset),
            replacement=True,
            generator=gen,
        )
        train_shuffle = False
        # Dampen loss weights when sampler already rebalances mini-batches
        class_weights = torch.sqrt(class_weights)
        class_weights = class_weights / class_weights.mean().clamp_min(1e-8)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=train_shuffle,
        sampler=train_sampler,
        num_workers=args.num_workers,
        persistent_workers=(args.num_workers > 0),
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        persistent_workers=(args.num_workers > 0),
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )

    # ------------------------------------------------------------------
    # 4. Model
    # ------------------------------------------------------------------
    dropout_rate = float(args.dropout) if args.dropout is not None else float(model_cfg["model"].get("dropout_rate", 0.2))
    print(f"\n[Model] Creating {architecture} (variant='{variant}', pretrained=True, dropout={dropout_rate})...")
    model = create_model(
        architecture=architecture,
        variant=variant,
        num_classes=7,
        pretrained=True,
        dropout_rate=dropout_rate,
    )

    # Ensure all parameters are trainable (full fine-tuning)
    for param in model.parameters():
        param.requires_grad = True

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Model] Total params: {total_params:,}, Trainable: {trainable_params:,}")

    # ------------------------------------------------------------------
    # 5. Optimizer & Scheduler
    # ------------------------------------------------------------------
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Device] Training on: {device}")
    model = model.to(device)

    param_groups = build_param_groups(model, args.backbone_lr, args.head_lr)
    optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6
    )

    # ------------------------------------------------------------------
    # 6. Loss function
    # ------------------------------------------------------------------
    class_weights_device = class_weights.to(device)
    label_smoothing = max(0.0, min(0.3, float(args.label_smoothing)))
    if args.loss == "focal":
        from dermavision.engine.trainer import FocalLoss
        criterion = FocalLoss(alpha=class_weights_device, gamma=2.0)
        print("[Loss] FocalLoss (gamma=2.0, class-weighted)")
    else:
        criterion = nn.CrossEntropyLoss(weight=class_weights_device, label_smoothing=label_smoothing)
        print(f"[Loss] CrossEntropyLoss (class-weighted, label_smoothing={label_smoothing:.3f})")

    # ------------------------------------------------------------------
    # 7. Checkpoint (Isolated per run; protects V16 champion) & Early Stopping
    # ------------------------------------------------------------------
    ckpt_dir = run_dir / "checkpoints"
    checkpoint_manager = CheckpointManager(ckpt_dir, allow_champion_overwrite=False)

    early_stopping = EarlyStopping(
        monitor="val_macro_f1",
        patience=args.patience,
        min_delta=0.001,
        mode="max",
    )

    # ------------------------------------------------------------------
    # 8. Preprocessing config for checkpoint metadata
    # ------------------------------------------------------------------
    preprocessing_config = {
        "input_size": list(preprocessing.image_size),
        "mean": list(preprocessing.mean),
        "std": list(preprocessing.std),
    }

    config_metadata = {
        "experiment_id": experiment_id,
        "training_regime": "full_finetune",
        "architecture": architecture,
        "variant": variant,
        "backbone_lr": args.backbone_lr,
        "head_lr": args.head_lr,
        "weight_decay": args.weight_decay,
        "loss_function": args.loss,
        "label_smoothing": label_smoothing,
        "weight_power": args.weight_power,
        "mel_boost": args.mel_boost,
        "balanced_sampler": bool(args.balanced_sampler),
        "dropout_rate": dropout_rate,
        "batch_size": args.batch_size,
        "max_epochs": args.epochs,
        "max_batches": args.max_batches,
        "train_samples": len(train_dataset),
        "val_samples": len(val_dataset),
        "train_class_counts": train_counts,
        "manifest_hashes": gate_summary.get("manifest_hashes", {}),
        "preflight_gate_status": gate_summary.get("status"),
        "seed": args.seed,
        "disclaimer": "Educational and research use only. Not a medical device.",
    }

    # ------------------------------------------------------------------
    # 9. Resume from checkpoint (optional, preserves best_val_macro_f1)
    # ------------------------------------------------------------------
    start_epoch = 1
    initial_best_val_f1 = 0.0
    resumed_scaler_state = None
    if args.resume:
        resume_path = Path(args.resume)
        if not resume_path.exists():
            print(f"[ERROR] Resume checkpoint not found: {resume_path}. Aborting.")
            sys.exit(1)
        print(f"\n[Resume] Loading checkpoint from {resume_path}...")
        state = checkpoint_manager.load(
            resume_path, model, optimizer, scheduler, device=device
        )
        start_epoch = int(state.get("epoch", 0)) + 1
        initial_best_val_f1 = float(state.get("best_val_macro_f1", 0.0))
        resumed_scaler_state = state.get("scaler_state_dict")
        es_state = state.get("early_stopping_state")
        if isinstance(es_state, dict):
            early_stopping.best_score = es_state.get("best_score", initial_best_val_f1)
            early_stopping.wait_count = int(es_state.get("wait_count", 0))
            early_stopping.best_epoch = int(es_state.get("best_epoch", state.get("epoch", 0)))
        print(f"[Resume] Resuming from epoch {start_epoch} (best_val_f1={initial_best_val_f1:.4f})")

    # ------------------------------------------------------------------
    # 10. Train!
    # ------------------------------------------------------------------
    print("\n" + "=" * 72)
    print(f"  Starting isolated full fine-tuning ({experiment_id}): {args.epochs} epochs, "
          f"{len(train_dataset):,} train / {len(val_dataset):,} val samples")
    print(f"  Run directory: {run_dir}")
    print("=" * 72 + "\n")

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        checkpoint_manager=checkpoint_manager,
        early_stopping=early_stopping,
        device=device,
        use_amp=True,
        clip_grad_norm=1.0,
        max_epochs=args.epochs,
        arch_variant=variant,
        preprocessing_config=preprocessing_config,
        config=config_metadata,
    )
    if resumed_scaler_state and trainer.use_amp:
        trainer.scaler.load_state_dict(resumed_scaler_state)

    t_start = time.time()
    history = trainer.fit(
        start_epoch=start_epoch,
        initial_best_val_f1=initial_best_val_f1,
        max_batches=args.max_batches,
    )
    elapsed = time.time() - t_start

    # ------------------------------------------------------------------
    # 11. Summary & Run-Isolated Artifacts
    # ------------------------------------------------------------------
    best_f1 = max([initial_best_val_f1] + history.get("val_macro_f1", [0.0]))
    best_epoch = (
        history["val_macro_f1"].index(max(history["val_macro_f1"])) + start_epoch
        if history.get("val_macro_f1")
        else 0
    )

    best_ckpt_path = ckpt_dir / "best_model.pt"
    calibration_summary: Optional[Dict[str, Any]] = None
    if best_ckpt_path.exists() and not args.skip_calibration:
        print("\n[Calibration] Fitting post-hoc TemperatureScaler on validation logits...")
        calibration_summary = calibrate_isolated_checkpoint(
            checkpoint_path=best_ckpt_path,
            model=model,
            val_loader=val_loader,
            device=device,
            max_batches=args.max_batches,
        )
        print(
            f"[Calibration] Fitted T={calibration_summary.get('temperature', 1.0):.4f} | "
            f"NLL {calibration_summary.get('nll_before')} -> {calibration_summary.get('nll_after')} | "
            f"ECE {calibration_summary.get('ece_before')} -> {calibration_summary.get('ece_after')}"
        )

    best_ckpt_sha256 = compute_checkpoint_sha256(best_ckpt_path) if best_ckpt_path.exists() else None

    print("\n" + "=" * 72)
    print("  Training Complete — Summary")
    print("=" * 72)
    print(f"  Experiment ID:     {experiment_id}")
    print(f"  Total time:        {elapsed / 60:.1f} minutes")
    print(f"  Best Val Macro-F1: {best_f1:.4f} (epoch {best_epoch})")
    print(f"  Training regime:   full_finetune")
    print(f"  Variant:           {variant}")
    print(f"  Train samples:     {len(train_dataset):,}")
    print(f"  Val samples:       {len(val_dataset):,}")
    print(f"  Run Checkpoint:    {best_ckpt_path}")
    print(f"  V16 Champion:      PRESERVED (unmodified)")
    print(f"\n  ⚠ Educational and research use only. Not a medical device.")
    print("=" * 72)

    try:
        best_ckpt_rel = str(best_ckpt_path.resolve().relative_to(PROJECT_ROOT.resolve())).replace("\\", "/")
    except ValueError:
        best_ckpt_rel = str(best_ckpt_path.resolve()).replace("\\", "/")

    # Save training history to isolated run directory (never overwrite V16 root history)
    history_path = run_dir / "training_history.json"
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump({
            "experiment_id": experiment_id,
            "training_regime": "full_finetune",
            "variant": variant,
            "epochs_completed": len(history.get("train_loss", [])),
            "best_val_macro_f1": best_f1,
            "best_epoch": best_epoch,
            "total_time_seconds": elapsed,
            "train_samples": len(train_dataset),
            "val_samples": len(val_dataset),
            "train_class_counts": train_counts,
            "best_checkpoint_path": best_ckpt_rel,
            "best_checkpoint_sha256": best_ckpt_sha256,
            "temperature": calibration_summary.get("temperature", 1.0) if calibration_summary else 1.0,
            "calibration": calibration_summary,
            "manifest_hashes": gate_summary.get("manifest_hashes", {}),
            "history": history,
        }, f, indent=2, default=str)
    print(f"\n[Saved] Training history → {history_path}")


if __name__ == "__main__":
    main()

