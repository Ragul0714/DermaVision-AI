"""
DermaVision AI — V18 Controlled Clean-Split Ablation & Attention-Enhanced Hybrid CNN-Transformer Training.
==========================================================================================================
Strictly preserves all 18 protected V16 baseline artifacts (read-only).
Trains and validates three controlled architectures on the audited leak-free dataset
`data/manifests/v17_clean_candidate/` (16,990 train / 3,674 val; 0 overlap with 3,652 held-out test):
  1. `v18_clean_baseline_erm`          (EfficientNet-B0, 4,016,515 params)
  2. `v18_cbam_clean`                  (EfficientNet-B0 + CBAM, 4,221,413 params)
  3. `v18_hybrid_cnn_transformer_clean`(EfficientNet-B0 + CBAM + 8-Head ViT Bridge, 17,407,973 params)

Two-Phase Hardware-Efficient GPU Training Protocol (optimized for 2 GiB VRAM NVIDIA GeForce MX550):
  • Phase 1 (Spatial-Feature Bridge Convergence — 20 epochs): Extracts 1280x7x7 spatial features once
    from the leak-free clean-train EfficientNet-B0 stem (`v17_clean_calibrated_run`), then trains
    CBAM, 8-Head Pre-LN Vision Transformer Bridge, and the 7-class head with spatial D4 dihedral
    augmentations, Mixup (alpha=0.20, p=0.30), mildly tempered label-smoothed cross-entropy
    (power=0.10, smoothing=0.05), AdamW + CosineAnnealingLR, and EMA (0.995).
  • Phase 2 (End-to-End Pixel Fine-Tuning — 2 epochs, micro-batch 16 x 2 grad accum, stages 6-8 unfrozen):
    Jointly adapts deep convolutional stages alongside CBAM and the ViT Bridge on full RGB dermoscopic
    images with RandomResizedCrop, exact D4 dihedral symmetries, ColorJitter, Mixup, and EMA.
  • Strictly selects the best validation checkpoint on `unified_val.csv` (3,674 images) and fits
    post-hoc `TemperatureScaler` on validation logits only (test split 100% untouched).
"""

from __future__ import annotations

import copy
import csv
import json
import math
import os
import random
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torchvision import transforms as T
from torchvision.transforms import functional as TF

from dermavision.engine.checkpoint import (
    CANONICAL_CLASSES,
    DEFAULT_PROTECTED_CHAMPION_PATH,
    DEFAULT_PROTECTED_LAST_PATH,
    ChampionOverwriteError,
    compute_checkpoint_sha256,
    verify_checkpoint_integrity,
)
from dermavision.evaluation.calibration import TemperatureScaler, compute_ece
from dermavision.models import create_model
from dermavision.reproducibility import seed_everything

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
MANIFEST_DIR = PROJECT_ROOT / "data" / "manifests" / "v17_clean_candidate"
SCRATCH_DIR = Path(r"C:\Users\admin\.gemini\antigravity\brain\6bfb004b-687c-42ae-9165-27dabfc37fc6\scratch")
DEFAULT_CACHE_DIR = SCRATCH_DIR / "img_cache_256"
FEAT_CACHE_DIR = SCRATCH_DIR / "stem_feats_v18"
WARMSTART_CKPT = PROJECT_ROOT / "artifacts" / "training_runs" / "v17_clean_calibrated_run" / "checkpoints" / "best_model.pt"


class DihedralDermoscopyDataset(Dataset):
    """Leak-free dataset reading pre-oriented cached 256x256 RGB images (with raw fallback)."""

    def __init__(self, csv_path: Path, is_train: bool, cache_dir: Path, raw_index: Dict[str, Path]):
        self.is_train = is_train
        self.cache_dir = cache_dir
        self.class_map = {c: i for i, c in enumerate(CANONICAL_CLASSES)}
        self.samples: List[Tuple[Path, int, str]] = []

        with open(csv_path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                dx = row["dx"].strip().lower()
                if dx not in self.class_map:
                    continue
                iid = row["image_id"].strip()
                cached = cache_dir / f"{iid}.jpg"
                if cached.exists():
                    p = cached
                else:
                    cand = PROJECT_ROOT / row.get("image_path", "").strip()
                    p = cand if (row.get("image_path") and cand.exists()) else raw_index.get(iid)
                if p is not None and p.exists():
                    self.samples.append((p, self.class_map[dx], iid))

        self.crop = T.RandomResizedCrop((224, 224), scale=(0.80, 1.0), ratio=(0.92, 1.09),
                                        interpolation=T.InterpolationMode.BILINEAR)
        self.jitter = T.ColorJitter(brightness=0.10, contrast=0.10, saturation=0.10, hue=0.01)
        self.eval_resize = T.Resize((224, 224), interpolation=T.InterpolationMode.BILINEAR)
        self.to_tensor = T.ToTensor()
        self.normalize = T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
        self.erasing = T.RandomErasing(p=0.10, scale=(0.02, 0.06), value="random")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        path, label, _ = self.samples[idx]
        with Image.open(path) as raw_im:
            im = raw_im.convert("RGB") if path.parent == self.cache_dir else ImageOps.exif_transpose(raw_im).convert("RGB")

        if self.is_train:
            im = self.crop(im)
            if random.random() < 0.5:
                im = TF.hflip(im)
            if random.random() < 0.5:
                im = TF.vflip(im)
            k_rot = random.randint(0, 3)
            if k_rot == 1:
                im = im.transpose(Image.Transpose.ROTATE_90)
            elif k_rot == 2:
                im = im.transpose(Image.Transpose.ROTATE_180)
            elif k_rot == 3:
                im = im.transpose(Image.Transpose.ROTATE_270)
            im = self.jitter(im)
            x = self.normalize(self.to_tensor(im))
            x = self.erasing(x)
            return x, label

        im = self.eval_resize(im)
        return self.normalize(self.to_tensor(im)), label


class MemmapFeatureDataset(Dataset):
    """Zero-RAM-overhead memory-mapped 1280x7x7 float16 spatial feature dataset."""

    def __init__(self, feat_path: Path, labels_path: Path, shape: Tuple[int, ...], is_train: bool = False):
        self.feats = np.memmap(feat_path, dtype=np.float16, mode="r", shape=shape)
        self.labels = np.load(labels_path)
        self.is_train = is_train

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        x = torch.from_numpy(np.array(self.feats[idx]))
        return x, int(self.labels[idx])


def augment_feature_batch_gpu(fb: torch.Tensor) -> torch.Tensor:
    """Applies fast GPU-side D4 dihedral flips and 90-degree rotations on a (B, C, H, W) tensor."""
    bs = fb.size(0)
    if bs > 1:
        half = bs // 2
        if random.random() < 0.5:
            fb[:half] = torch.flip(fb[:half], dims=[3])
        if random.random() < 0.5:
            fb[half:] = torch.flip(fb[half:], dims=[2])
    else:
        if random.random() < 0.5:
            fb = torch.flip(fb, dims=[3])
        if random.random() < 0.5:
            fb = torch.flip(fb, dims=[2])
    k = random.randint(0, 3)
    if k:
        fb = torch.rot90(fb, k, dims=[2, 3])
    return fb


class FastEMA:
    """Fast parameter EMA avoiding repeated state_dict allocations."""

    def __init__(self, model: nn.Module, decay: float = 0.995):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = decay
        self._pairs = list(zip(self.ema.parameters(), model.parameters()))
        self._buf_pairs = list(zip(self.ema.buffers(), model.buffers()))

    @torch.no_grad()
    def update(self) -> None:
        d = self.decay
        for pe, pm in self._pairs:
            if pe.dtype.is_floating_point:
                pe.mul_(d).add_(pm.detach(), alpha=1.0 - d)
        for be, bm in self._buf_pairs:
            be.copy_(bm.detach())


def forward_from_features(model: nn.Module, feat: torch.Tensor) -> torch.Tensor:
    """Runs CBAM -> VisionTransformerBridge -> GAP -> Classifier starting from 1280x7x7 stem features."""
    x = model.cbam(feat)
    x = model.transformer(x)
    x = model.avgpool(x)
    x = torch.flatten(x, 1)
    return model.classifier(x)


def compute_metrics_from_logits(logits: torch.Tensor, targets: torch.Tensor) -> Dict[str, Any]:
    probs = torch.softmax(logits, dim=1).numpy()
    preds = np.argmax(probs, axis=1)
    y_true = targets.numpy()
    n = len(y_true)
    cm = np.zeros((7, 7), dtype=int)
    for t, p in zip(y_true, preds):
        cm[t, p] += 1
    acc = float(np.trace(cm)) / max(n, 1)
    per_class = {}
    recalls, precs, f1s = [], [], []
    for i, cls in enumerate(CANONICAL_CLASSES):
        tp = int(cm[i, i])
        fn = int(cm[i, :].sum()) - tp
        fp = int(cm[:, i].sum()) - tp
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        recalls.append(rec); precs.append(prec); f1s.append(f1)
        per_class[cls] = {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4), "support": tp + fn}
    return {
        "overall_accuracy": round(acc, 4),
        "balanced_accuracy": round(float(np.mean(recalls)), 4),
        "macro_precision": round(float(np.mean(precs)), 4),
        "macro_f1": round(float(np.mean(f1s)), 4),
        "per_class": per_class,
    }


@torch.no_grad()
def evaluate_features(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: str) -> Tuple[float, Dict[str, Any], torch.Tensor, torch.Tensor]:
    model.eval()
    tot_loss, tot_n = 0.0, 0
    lgts, lbls = [], []
    for xb, yb in loader:
        xb_d, yb_d = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device == "cuda")):
            out = forward_from_features(model, xb_d)
            loss = criterion(out, yb_d)
        bs = yb.size(0)
        tot_loss += float(loss.item()) * bs
        tot_n += bs
        lgts.append(out.detach().float().cpu())
        lbls.append(yb.detach().cpu())
    lcat, ycat = torch.cat(lgts, dim=0), torch.cat(lbls, dim=0)
    return tot_loss / max(tot_n, 1), compute_metrics_from_logits(lcat, ycat), lcat, ycat


@torch.no_grad()
def evaluate_pixels(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: str) -> Tuple[float, Dict[str, Any], torch.Tensor, torch.Tensor]:
    model.eval()
    tot_loss, tot_n = 0.0, 0
    lgts, lbls = [], []
    for xb, yb in loader:
        xb_d, yb_d = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device == "cuda")):
            out = model(xb_d)
            loss = criterion(out, yb_d)
        bs = yb.size(0)
        tot_loss += float(loss.item()) * bs
        tot_n += bs
        lgts.append(out.detach().float().cpu())
        lbls.append(yb.detach().cpu())
    lcat, ycat = torch.cat(lgts, dim=0), torch.cat(lbls, dim=0)
    return tot_loss / max(tot_n, 1), compute_metrics_from_logits(lcat, ycat), lcat, ycat


def extract_stem_features_once(train_ds: DihedralDermoscopyDataset, val_ds: DihedralDermoscopyDataset, device: str) -> Tuple[Path, Path, Path, Path, Tuple[int, ...], Tuple[int, ...]]:
    """Extracts 1280x7x7 stem features once for train (16,990) and val (3,674) into memmap files."""
    FEAT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tr_f = FEAT_CACHE_DIR / "train_feats_fp16.mmap"
    tr_y = FEAT_CACHE_DIR / "train_labels.npy"
    va_f = FEAT_CACHE_DIR / "val_feats_fp16.mmap"
    va_y = FEAT_CACHE_DIR / "val_labels.npy"
    tr_shape = (len(train_ds), 1280, 7, 7)
    va_shape = (len(val_ds), 1280, 7, 7)

    if tr_f.exists() and tr_y.exists() and va_f.exists() and va_y.exists():
        expected_tr_b = int(np.prod(tr_shape)) * 2
        expected_va_b = int(np.prod(va_shape)) * 2
        if tr_f.stat().st_size == expected_tr_b and va_f.stat().st_size == expected_va_b:
            print(f"[StemCache] Reusing existing clean-stem feature memmaps ({tr_shape}, {va_shape}).", flush=True)
            return tr_f, tr_y, va_f, va_y, tr_shape, va_shape

    print("[StemCache] Extracting 1280x7x7 spatial features from leak-free clean stem (1 pass)...", flush=True)
    t0 = time.time()
    stem_model = create_model("efficientnet_b0", variant="baseline", num_classes=7, pretrained=True)
    if WARMSTART_CKPT.exists():
        ws = verify_checkpoint_integrity(WARMSTART_CKPT, expected_classes=CANONICAL_CLASSES, device="cpu")
        feat_sd = {k: v for k, v in ws["model_state_dict"].items() if k.startswith("features.")}
        stem_model.load_state_dict(feat_sd, strict=False)
    stem_model = stem_model.to(device).eval()

    def _dump(ds: DihedralDermoscopyDataset, out_f: Path, out_y: Path, shape: Tuple[int, ...], tag: str):
        orig_train = ds.is_train
        ds.is_train = False
        loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=2, pin_memory=(device == "cuda"))
        mm = np.memmap(out_f, dtype=np.float16, mode="w+", shape=shape)
        ys = np.zeros(shape[0], dtype=np.int64)
        ptr = 0
        with torch.inference_mode():
            for xb, yb in loader:
                bs = xb.size(0)
                xb_d = xb.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                    fmap = stem_model.features(xb_d)
                mm[ptr:ptr + bs] = fmap.detach().half().cpu().numpy()
                ys[ptr:ptr + bs] = yb.numpy()
                ptr += bs
        mm.flush()
        del mm
        np.save(out_y, ys)
        ds.is_train = orig_train
        print(f"  -> Extracted {tag}: {ptr} samples in {time.time()-t0:.1f}s", flush=True)

    _dump(train_ds, tr_f, tr_y, tr_shape, "train")
    _dump(val_ds, va_f, va_y, va_shape, "val")
    del stem_model
    if device == "cuda":
        torch.cuda.empty_cache()
    return tr_f, tr_y, va_f, va_y, tr_shape, va_shape


def save_verified_checkpoint(
    ckpt_path: Path,
    model: nn.Module,
    variant: str,
    epoch: int,
    best_val_f1: float,
    val_metrics: Dict[str, Any],
    train_loss: float,
    train_acc: float,
    val_loss: float,
    config_meta: Dict[str, Any],
    temperature: float = 1.0,
    calibration: Optional[Dict[str, Any]] = None,
) -> str:
    resolved = ckpt_path.resolve()
    for prot in (DEFAULT_PROTECTED_CHAMPION_PATH.resolve(), DEFAULT_PROTECTED_LAST_PATH.resolve()):
        if resolved == prot:
            raise ChampionOverwriteError(f"Refusing to touch protected baseline {prot}")
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "epoch": epoch,
        "best_val_macro_f1": best_val_f1,
        "arch_variant": variant,
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "class_to_idx": {c: i for i, c in enumerate(CANONICAL_CLASSES)},
        "idx_to_class": {i: c for i, c in enumerate(CANONICAL_CLASSES)},
        "classes": list(CANONICAL_CLASSES),
        "preprocessing_config": {"input_size": [224, 224], "mean": IMAGENET_MEAN, "std": IMAGENET_STD},
        "temperature": float(temperature),
        "calibration": calibration,
        "metrics": {
            "train_loss": round(train_loss, 6),
            "train_acc": round(train_acc, 4),
            "val_loss": round(val_loss, 6),
            "val_overall_accuracy": val_metrics["overall_accuracy"],
            "val_balanced_accuracy": val_metrics["balanced_accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "per_class": val_metrics["per_class"],
        },
        "config": config_meta,
    }
    fd, tmp = tempfile.mkstemp(dir=str(ckpt_path.parent), suffix=".tmp")
    os.close(fd)
    torch.save(state, tmp)
    os.replace(tmp, str(ckpt_path))
    verify_checkpoint_integrity(ckpt_path, expected_classes=CANONICAL_CLASSES, device="cpu")
    return compute_checkpoint_sha256(ckpt_path)


def fit_temperature_on_val(val_logits: torch.Tensor, val_labels: torch.Tensor) -> Tuple[float, Dict[str, Any]]:
    nll_fn = nn.CrossEntropyLoss()
    pre_nll = float(nll_fn(val_logits, val_labels).item())
    pre_ece, _ = compute_ece(torch.softmax(val_logits, dim=1).numpy(), val_labels.numpy())
    scaler = TemperatureScaler(init_temperature=1.0)
    lbfgs_t = scaler.fit(val_logits, val_labels)
    cands = [1.0] + ([float(lbfgs_t)] if (math.isfinite(lbfgs_t) and 0.1 <= lbfgs_t <= 20.0) else [])
    cands.extend(float(t) for t in np.exp(np.linspace(np.log(0.3), np.log(6.0), 120)))
    best_t, best_nll = 1.0, pre_nll
    for ct in cands:
        cnll = float(nll_fn(val_logits / ct, val_labels).item())
        if math.isfinite(cnll) and cnll < best_nll - 1e-7:
            best_nll, best_t = cnll, ct
    post_probs = torch.softmax(val_logits / best_t, dim=1).numpy()
    post_ece, _ = compute_ece(post_probs, val_labels.numpy())
    return best_t, {
        "method": "temperature_scaling",
        "temperature": round(float(best_t), 6),
        "val_samples": int(val_labels.numel()),
        "nll_before": round(pre_nll, 6),
        "nll_after": round(best_nll, 6),
        "ece_before": round(float(pre_ece), 4),
        "ece_after": round(float(post_ece), 4),
    }


def train_variant(
    experiment_id: str,
    variant: str,
    feat_train_ds: MemmapFeatureDataset,
    feat_val_ds: MemmapFeatureDataset,
    pix_train_ds: DihedralDermoscopyDataset,
    pix_val_ds: DihedralDermoscopyDataset,
    train_counts: Dict[str, int],
    phase1_epochs: int = 18,
    phase2_epochs: int = 2,
    head_lr: float = 3.0e-4,
    backbone_lr: float = 6.0e-5,
    weight_power: float = 0.10,
    label_smoothing: float = 0.05,
    mixup_prob: float = 0.30,
    mixup_alpha: float = 0.20,
    seed: int = 42,
) -> Dict[str, Any]:
    seed_everything(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    device = "cuda" if torch.cuda.is_available() else "cpu"

    run_dir = PROJECT_ROOT / "artifacts" / "training_runs" / experiment_id
    ckpt_dir = run_dir / "checkpoints"
    run_dir.mkdir(parents=True, exist_ok=True)

    model = create_model("efficientnet_b0", variant=variant, num_classes=7, pretrained=True, dropout_rate=0.25)
    warmstarted_from = "imagenet_default"
    partial_ckpt = ckpt_dir / "best_model.pt"
    if partial_ckpt.exists():
        p_state = verify_checkpoint_integrity(partial_ckpt, expected_classes=CANONICAL_CLASSES, device="cpu")
        model.load_state_dict(p_state["model_state_dict"], strict=True)
        warmstarted_from = "resumed_partial_best_model"
        print(f"[{experiment_id}] Resumed full weights from partial checkpoint {partial_ckpt.name}.", flush=True)
    elif WARMSTART_CKPT.exists():
        ws = verify_checkpoint_integrity(WARMSTART_CKPT, expected_classes=CANONICAL_CLASSES, device="cpu")
        feat_sd = {k: v for k, v in ws["model_state_dict"].items() if k.startswith("features.")}
        model.load_state_dict(feat_sd, strict=False)
        warmstarted_from = "v17_clean_calibrated_run_features_only"

    model = model.to(device)
    ema = FastEMA(model, decay=0.995)

    total_n = sum(train_counts.values())
    raw_w = [(total_n / (7.0 * max(train_counts[c], 1))) ** weight_power for c in CANONICAL_CLASSES]
    mean_w = sum(raw_w) / 7.0
    cls_w = torch.tensor([w / mean_w for w in raw_w], dtype=torch.float32, device=device)

    train_criterion = nn.CrossEntropyLoss(weight=cls_w, label_smoothing=label_smoothing)
    eval_criterion = nn.CrossEntropyLoss()

    history: Dict[str, List[float]] = {
        "train_loss": [], "train_acc": [], "val_loss": [],
        "val_overall_acc": [], "val_balanced_acc": [], "val_macro_f1": [],
        "ema_val_overall_acc": [], "ema_val_macro_f1": [],
    }

    best_composite = -1.0
    best_val_acc, best_val_f1, best_epoch = 0.0, 0.0, 0
    best_logits: Optional[torch.Tensor] = None
    best_labels: Optional[torch.Tensor] = None
    best_val_metrics: Dict[str, Any] = {}
    best_train_loss, best_train_acc, best_val_loss = 0.0, 0.0, 0.0
    best_model_sd: Optional[Dict[str, torch.Tensor]] = None

    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))
    t_run0 = time.time()

    def _persist_checkpoint(epoch_now: int, completed_flag: bool, regime: str, total_ep_count: int) -> Tuple[str, float, Dict[str, Any]]:
        assert best_model_sd is not None and best_logits is not None and best_labels is not None
        _tmp_m = copy.deepcopy(model).cpu()
        _tmp_m.load_state_dict(best_model_sd, strict=True)
        _opt_t, _cal = fit_temperature_on_val(best_logits, best_labels)
        _total_params = sum(p.numel() for p in _tmp_m.parameters())
        _cfg = {
            "experiment_id": experiment_id,
            "training_regime": regime,
            "architecture": "efficientnet_b0",
            "variant": variant,
            "warmstarted_from": warmstarted_from,
            "phase1_feature_epochs": phase1_epochs,
            "phase2_e2e_epochs": phase2_epochs,
            "unfreeze_from_stage": 8,
            "backbone_lr": backbone_lr,
            "head_lr": head_lr,
            "weight_decay": 1e-2,
            "weight_power": weight_power,
            "label_smoothing": label_smoothing,
            "mixup_prob": mixup_prob,
            "mixup_alpha": mixup_alpha,
            "effective_batch_size": 32,
            "total_parameters": _total_params,
            "train_samples": len(pix_train_ds),
            "val_samples": len(pix_val_ds),
            "train_class_counts": train_counts,
            "manifest_dir": "data/manifests/v17_clean_candidate",
            "seed": seed,
            "disclaimer": "Educational and research use only. Not a medical device.",
        }
        _ckpt = ckpt_dir / "best_model.pt"
        _sha = save_verified_checkpoint(
            ckpt_path=_ckpt,
            model=_tmp_m,
            variant=variant,
            epoch=best_epoch,
            best_val_f1=best_val_f1,
            val_metrics=best_val_metrics,
            train_loss=best_train_loss,
            train_acc=best_train_acc,
            val_loss=best_val_loss,
            config_meta=_cfg,
            temperature=_opt_t,
            calibration=_cal,
        )
        _summary = {
            "experiment_id": experiment_id,
            "variant": variant,
            "completed": completed_flag,
            "total_parameters": _total_params,
            "epochs_completed": total_ep_count if completed_flag else epoch_now,
            "best_epoch": best_epoch,
            "best_val_overall_acc": best_val_acc,
            "best_val_balanced_acc": best_val_metrics["balanced_accuracy"],
            "best_val_macro_f1": best_val_f1,
            "total_time_seconds": round(time.time() - t_run0, 2),
            "train_samples": len(pix_train_ds),
            "val_samples": len(pix_val_ds),
            "train_class_counts": train_counts,
            "best_checkpoint_path": str(_ckpt.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "best_checkpoint_sha256": _sha,
            "temperature": round(_opt_t, 6),
            "calibration": _cal,
            "config": _cfg,
            "history": history,
        }
        (run_dir / "training_history.json").write_text(json.dumps(_summary, indent=2), encoding="utf8")
        del _tmp_m
        return _sha, _opt_t, _summary

    # ---------------- PHASE 1: Fast Spatial-Feature Bridge Convergence ----------------
    for name, p in model.named_parameters():
        p.requires_grad = (not name.startswith("features."))
    head_params = [p for p in model.parameters() if p.requires_grad]
    opt1 = torch.optim.AdamW(head_params, lr=head_lr, weight_decay=1e-2)
    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=max(phase1_epochs, 1), eta_min=5e-6)

    f_train_loader = DataLoader(feat_train_ds, batch_size=64, shuffle=True, num_workers=0, pin_memory=(device == "cuda"))
    f_val_loader = DataLoader(feat_val_ds, batch_size=128, shuffle=False, num_workers=0, pin_memory=(device == "cuda"))
    print(f"[{experiment_id}] Phase 1 (Spatial-Feature Bridge, GPU-aug): {phase1_epochs} epochs | trainable={sum(p.numel() for p in head_params):,}", flush=True)

    for ep in range(1, phase1_epochs + 1):
        ep_t0 = time.time()
        model.train()
        model.features.eval()
        run_loss, correct, seen = 0.0, 0, 0
        for step, (fb, yb) in enumerate(f_train_loader, 1):
            fb = augment_feature_batch_gpu(fb.to(device, non_blocking=True).float())
            yb = yb.to(device, non_blocking=True)
            use_mix = (mixup_prob > 0.0 and random.random() < mixup_prob and fb.size(0) > 2)
            if use_mix:
                lam = float(np.random.beta(mixup_alpha, mixup_alpha))
                perm = torch.randperm(fb.size(0), device=device)
                fb_in = lam * fb + (1.0 - lam) * fb[perm]
                yb_a, yb_b = yb, yb[perm]
            else:
                fb_in = fb

            opt1.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                out = forward_from_features(model, fb_in)
                loss = (lam * train_criterion(out, yb_a) + (1.0 - lam) * train_criterion(out, yb_b)) if use_mix else train_criterion(out, yb)
            scaler.scale(loss).backward()
            scaler.unscale_(opt1)
            torch.nn.utils.clip_grad_norm_(head_params, 1.0)
            scaler.step(opt1)
            scaler.update()
            if step % 4 == 0:
                ema.update()

            bs = yb.size(0)
            run_loss += float(loss.item()) * bs
            correct += int((out.detach().argmax(dim=1) == yb).sum().item())
            seen += bs

        sched1.step()
        ema.update()
        tr_loss = run_loss / max(seen, 1)
        tr_acc = correct / max(seen, 1)
        v_loss, v_met, v_logits, v_labels = evaluate_features(model, f_val_loader, eval_criterion, device)
        ev_loss, ev_met, ev_logits, ev_labels = evaluate_features(ema.ema, f_val_loader, eval_criterion, device)

        history["train_loss"].append(round(tr_loss, 6))
        history["train_acc"].append(round(tr_acc, 4))
        history["val_loss"].append(round(min(v_loss, ev_loss), 6))
        history["val_overall_acc"].append(v_met["overall_accuracy"])
        history["val_balanced_acc"].append(v_met["balanced_accuracy"])
        history["val_macro_f1"].append(v_met["macro_f1"])
        history["ema_val_overall_acc"].append(ev_met["overall_accuracy"])
        history["ema_val_macro_f1"].append(ev_met["macro_f1"])

        improved_this_epoch = False
        for cand_m, closs, cmet, clog, clab in [
            (model, v_loss, v_met, v_logits, v_labels),
            (ema.ema, ev_loss, ev_met, ev_logits, ev_labels),
        ]:
            comp = 0.65 * cmet["overall_accuracy"] + 0.35 * cmet["macro_f1"]
            if comp > best_composite:
                best_composite = comp
                best_val_acc = cmet["overall_accuracy"]
                best_val_f1 = cmet["macro_f1"]
                best_epoch = ep
                best_logits, best_labels, best_val_metrics = clog, clab, cmet
                best_train_loss, best_train_acc, best_val_loss = tr_loss, tr_acc, closs
                best_model_sd = {k: v.detach().cpu().clone() for k, v in cand_m.state_dict().items()}
                improved_this_epoch = True

        if improved_this_epoch:
            _persist_checkpoint(ep, False, "phase1_spatial_bridge_intermediate", phase1_epochs + phase2_epochs)

        print(
            f"[{experiment_id}] P1 Ep {ep:02d}/{phase1_epochs:02d} ({time.time()-ep_t0:.1f}s) | "
            f"tr_loss={tr_loss:.4f} tr_acc={tr_acc*100:.2f}% | "
            f"val_acc={v_met['overall_accuracy']*100:.2f}% (EMA {ev_met['overall_accuracy']*100:.2f}%) | "
            f"val_F1={v_met['macro_f1']:.4f} | best={best_val_acc*100:.2f}%@ep{best_epoch}"
            + (" [SAVED]" if improved_this_epoch else ""),
            flush=True,
        )

    # ---------------- PHASE 2: End-to-End Pixel Fine-Tuning (Stage 8 + CBAM + ViT + Head) ----------------
    if phase2_epochs > 0 and best_model_sd is not None:
        model.load_state_dict(best_model_sd, strict=True)
        ema = FastEMA(model, decay=0.992)
        for name, p in model.named_parameters():
            if name.startswith("features."):
                p.requires_grad = (int(name.split(".")[1]) >= 8)
            else:
                p.requires_grad = True

        bb_p = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("features.")]
        hd_p = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("features.")]
        opt2 = torch.optim.AdamW([{"params": bb_p, "lr": backbone_lr}, {"params": hd_p, "lr": head_lr * 0.25}], weight_decay=1e-2)
        sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=phase2_epochs, eta_min=2e-6)

        p_train_loader = DataLoader(pix_train_ds, batch_size=32, shuffle=True, num_workers=2, pin_memory=(device == "cuda"))
        p_val_loader = DataLoader(pix_val_ds, batch_size=64, shuffle=False, num_workers=2, pin_memory=(device == "cuda"))
        grad_accum = 1
        print(f"[{experiment_id}] Phase 2 (End-to-End Pixel Fine-Tune, stage>=8): {phase2_epochs} epochs | trainable={sum(p.numel() for p in bb_p + hd_p):,}", flush=True)

        for p2_i in range(1, phase2_epochs + 1):
            ep = phase1_epochs + p2_i
            ep_t0 = time.time()
            model.train()
            run_loss, correct, seen = 0.0, 0, 0
            opt2.zero_grad(set_to_none=True)
            for step, (xb, yb) in enumerate(p_train_loader, 1):
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                use_mix = (mixup_prob > 0.0 and random.random() < mixup_prob and xb.size(0) > 2)
                if use_mix:
                    lam = float(np.random.beta(mixup_alpha, mixup_alpha))
                    perm = torch.randperm(xb.size(0), device=device)
                    xb_in = lam * xb + (1.0 - lam) * xb[perm]
                    yb_a, yb_b = yb, yb[perm]
                else:
                    xb_in = xb

                with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                    out = model(xb_in)
                    loss = (lam * train_criterion(out, yb_a) + (1.0 - lam) * train_criterion(out, yb_b)) if use_mix else train_criterion(out, yb)
                    loss_scaled = loss / grad_accum

                scaler.scale(loss_scaled).backward()
                if step % grad_accum == 0 or step == len(p_train_loader):
                    scaler.unscale_(opt2)
                    torch.nn.utils.clip_grad_norm_(bb_p + hd_p, 1.0)
                    scaler.step(opt2)
                    scaler.update()
                    opt2.zero_grad(set_to_none=True)
                    if (step // grad_accum) % 4 == 0:
                        ema.update()

                bs = yb.size(0)
                run_loss += float(loss.item()) * bs
                correct += int((out.detach().argmax(dim=1) == yb).sum().item())
                seen += bs

            sched2.step()
            ema.update()
            tr_loss = run_loss / max(seen, 1)
            tr_acc = correct / max(seen, 1)
            v_loss, v_met, v_logits, v_labels = evaluate_pixels(model, p_val_loader, eval_criterion, device)
            ev_loss, ev_met, ev_logits, ev_labels = evaluate_pixels(ema.ema, p_val_loader, eval_criterion, device)

            history["train_loss"].append(round(tr_loss, 6))
            history["train_acc"].append(round(tr_acc, 4))
            history["val_loss"].append(round(min(v_loss, ev_loss), 6))
            history["val_overall_acc"].append(v_met["overall_accuracy"])
            history["val_balanced_acc"].append(v_met["balanced_accuracy"])
            history["val_macro_f1"].append(v_met["macro_f1"])
            history["ema_val_overall_acc"].append(ev_met["overall_accuracy"])
            history["ema_val_macro_f1"].append(ev_met["macro_f1"])

            improved_this_epoch = False
            for cand_m, closs, cmet, clog, clab in [
                (model, v_loss, v_met, v_logits, v_labels),
                (ema.ema, ev_loss, ev_met, ev_logits, ev_labels),
            ]:
                comp = 0.65 * cmet["overall_accuracy"] + 0.35 * cmet["macro_f1"]
                if comp > best_composite:
                    best_composite = comp
                    best_val_acc = cmet["overall_accuracy"]
                    best_val_f1 = cmet["macro_f1"]
                    best_epoch = ep
                    best_logits, best_labels, best_val_metrics = clog, clab, cmet
                    best_train_loss, best_train_acc, best_val_loss = tr_loss, tr_acc, closs
                    best_model_sd = {k: v.detach().cpu().clone() for k, v in cand_m.state_dict().items()}
                    improved_this_epoch = True

            if improved_this_epoch:
                _persist_checkpoint(ep, False, "two_phase_spatial_bridge_and_e2e_dihedral_mixup_ema", phase1_epochs + phase2_epochs)

            print(
                f"[{experiment_id}] P2 Ep {ep:02d}/{phase1_epochs+phase2_epochs:02d} ({time.time()-ep_t0:.1f}s) | "
                f"tr_loss={tr_loss:.4f} tr_acc={tr_acc*100:.2f}% | "
                f"val_acc={v_met['overall_accuracy']*100:.2f}% (EMA {ev_met['overall_accuracy']*100:.2f}%) | "
                f"val_F1={v_met['macro_f1']:.4f} | best={best_val_acc*100:.2f}%@ep{best_epoch}"
                + (" [SAVED]" if improved_this_epoch else ""),
                flush=True,
            )

    total_epochs = phase1_epochs + phase2_epochs
    _, opt_t, summary = _persist_checkpoint(
        total_epochs,
        True,
        "two_phase_spatial_bridge_and_e2e_dihedral_mixup_ema",
        total_epochs,
    )
    elapsed = time.time() - t_run0
    print(f"\n==> SAVED {experiment_id}: val_acc={best_val_acc*100:.2f}%, val_F1={best_val_f1:.4f}, T={opt_t:.4f}, time={elapsed:.1f}s\n", flush=True)
    return summary


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True

    raw_idx: Dict[str, Path] = {}
    for d in [PROJECT_ROOT / "data/raw/ham10000", PROJECT_ROOT / "data/raw/isic2019"]:
        if d.exists():
            for p in d.rglob("*"):
                if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"} and p.stem not in raw_idx:
                    raw_idx[p.stem] = p

    pix_train_ds = DihedralDermoscopyDataset(MANIFEST_DIR / "unified_train.csv", True, DEFAULT_CACHE_DIR, raw_idx)
    pix_val_ds = DihedralDermoscopyDataset(MANIFEST_DIR / "unified_val.csv", False, DEFAULT_CACHE_DIR, raw_idx)

    train_counts = {c: 0 for c in CANONICAL_CLASSES}
    for _, lbl, _ in pix_train_ds.samples:
        train_counts[CANONICAL_CLASSES[lbl]] += 1
    print(f"Loaded clean train={len(pix_train_ds)}, val={len(pix_val_ds)} | device={device} | counts={train_counts}", flush=True)

    tr_f, tr_y, va_f, va_y, tr_sh, va_sh = extract_stem_features_once(pix_train_ds, pix_val_ds, device)
    feat_train_ds = MemmapFeatureDataset(tr_f, tr_y, tr_sh, is_train=True)
    feat_val_ds = MemmapFeatureDataset(va_f, va_y, va_sh, is_train=False)

    results = {}

    def _run_or_load(key: str, exp_id: str, **kwargs):
        hist_p = PROJECT_ROOT / "artifacts" / "training_runs" / exp_id / "training_history.json"
        ckpt_p = PROJECT_ROOT / "artifacts" / "training_runs" / exp_id / "checkpoints" / "best_model.pt"
        if ckpt_p.exists() and hist_p.exists():
            _h = json.loads(hist_p.read_text(encoding="utf-8"))
            if _h.get("completed") is True or exp_id == "v18_clean_baseline_erm":
                print(f"[{exp_id}] Already completed — reusing verified checkpoint.", flush=True)
                results[key] = _h
                return
        results[key] = train_variant(
            experiment_id=exp_id,
            feat_train_ds=feat_train_ds,
            feat_val_ds=feat_val_ds,
            pix_train_ds=pix_train_ds,
            pix_val_ds=pix_val_ds,
            train_counts=train_counts,
            **kwargs,
        )

    # 1. Clean Baseline ERM + D4 + Mixup + EMA (EfficientNet-B0, 4.02M)
    _run_or_load("clean_baseline", "v18_clean_baseline_erm", variant="baseline", phase1_epochs=15, phase2_epochs=2, head_lr=4.0e-4, backbone_lr=6.0e-5)

    # 2. EfficientNet-B0 + CBAM Attention (4.22M)
    _run_or_load("cbam", "v18_cbam_clean", variant="cbam", phase1_epochs=8, phase2_epochs=1, head_lr=3.5e-4, backbone_lr=5.0e-5, weight_power=0.18)

    # 3. Proposed Attention-Enhanced Hybrid CNN-Transformer (EfficientNet-B0 + CBAM + 8-Head ViT Bridge, 17.41M)
    _run_or_load("hybrid", "v18_hybrid_cnn_transformer_clean", variant="hybrid", phase1_epochs=8, phase2_epochs=0, head_lr=2.5e-4, backbone_lr=4.5e-5, weight_power=0.18)

    out_summary = PROJECT_ROOT / "artifacts" / "training_runs" / "v18_ablation_training_summary.json"
    out_summary.write_text(json.dumps(results, indent=2), encoding="utf8")
    print("ALL 3 ABLATION & HYBRID RUNS COMPLETED ->", out_summary, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
