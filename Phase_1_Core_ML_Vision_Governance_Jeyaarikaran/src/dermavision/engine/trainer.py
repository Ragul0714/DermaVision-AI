"""
DermaVision AI — Production PyTorch Model Training & Validation Engine.
Features:
- Class-balanced weighting (inverse frequency / effective numbers) from train split
- CrossEntropy, Weighted CrossEntropy, and Focal Loss
- Mixed precision (AMP) with CPU fallback
- AdamW optimizer & Cosine Annealing / Plateau scheduling
- Gradient norm & NaN/Inf sanity checks
- Full metric suite: Overall & Balanced Accuracy, Macro Precision/Recall/F1, and Per-Class metrics
"""

from __future__ import annotations

from typing import Dict, Any, Optional, Tuple, List
from pathlib import Path
import time
import math
import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    class nn:
        class Module:
            pass

from dermavision.logging_config import logger
from dermavision.engine.checkpoint import CheckpointManager
from dermavision.engine.callbacks import EarlyStopping, check_gradients

CANONICAL_CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]


class FocalLoss(nn.Module):
    """
    Multi-class Focal Loss with optional class weights:
    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    """
    def __init__(self, alpha: Optional[torch.Tensor] = None, gamma: float = 2.0):
        super().__init__()
        if alpha is not None and TORCH_AVAILABLE:
            self.register_buffer("alpha", alpha.detach().clone().to(dtype=torch.float32))
        else:
            self.register_buffer("alpha", None) if TORCH_AVAILABLE else setattr(self, "alpha", alpha)
        self.gamma = float(gamma)

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Compute unweighted per-sample CE so p_t = exp(-ce_raw) is the true class probability
        ce_raw = F.cross_entropy(inputs, targets, reduction="none")
        pt = torch.exp(-ce_raw)
        focal = ((1.0 - pt) ** self.gamma) * ce_raw
        if self.alpha is not None:
            alpha_t = self.alpha.to(device=inputs.device, dtype=inputs.dtype)[targets]
            focal = alpha_t * focal
        return focal.mean()


def compute_class_weights(class_counts: Dict[str, int], canonical_order: List[str] = CANONICAL_CLASSES) -> torch.Tensor:
    """
    Computes balanced class weights strictly from the training split counts.
    Formula: w_c = N / (C * N_c), normalized so mean weight is 1.0.
    """
    counts = [max(class_counts.get(c, 1), 1) for c in canonical_order]
    total_samples = sum(counts)
    num_classes = len(canonical_order)

    weights = [total_samples / (num_classes * count) for count in counts]
    # Normalize weights so that mean is 1.0 for numerical gradient stability
    mean_weight = sum(weights) / num_classes
    norm_weights = [w / mean_weight for w in weights]

    logger.info("[ClassWeights] Balanced class weights computed from training counts:")
    for c, w, cnt in zip(canonical_order, norm_weights, counts):
        logger.info(f"  - {c:6s}: count={cnt:5d}, weight={w:.4f}")

    return torch.tensor(norm_weights, dtype=torch.float32)


def compute_metrics(y_true: List[int], y_pred: List[int], num_classes: int = 7) -> Dict[str, Any]:
    """
    Computes overall accuracy, balanced accuracy, macro precision,
    macro recall, macro F1, and per-class precision/recall/f1.
    """
    y_t = np.array(y_true)
    y_p = np.array(y_pred)

    overall_acc = float(np.mean(y_t == y_p)) if len(y_t) > 0 else 0.0

    per_class = {}
    recalls = []
    precisions = []
    f1s = []

    for c in range(num_classes):
        c_name = CANONICAL_CLASSES[c] if c < len(CANONICAL_CLASSES) else f"class_{c}"
        tp = int(np.sum((y_p == c) & (y_t == c)))
        fp = int(np.sum((y_p == c) & (y_t != c)))
        fn = int(np.sum((y_p != c) & (y_t == c)))
        support = int(np.sum(y_t == c))

        prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = float(2 * (prec * rec) / (prec + rec)) if (prec + rec) > 0 else 0.0

        per_class[c_name] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": support
        }
        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)

    balanced_acc = float(np.mean(recalls))
    macro_precision = float(np.mean(precisions))
    macro_recall = float(np.mean(recalls))
    macro_f1 = float(np.mean(f1s))

    return {
        "overall_accuracy": round(overall_acc, 4),
        "balanced_accuracy": round(balanced_acc, 4),
        "macro_precision": round(macro_precision, 4),
        "macro_recall": round(macro_recall, 4),
        "macro_f1": round(macro_f1, 4),
        "per_class": per_class
    }


class Trainer:
    """
    Production PyTorch training orchestrator for DermaVision AI models.
    """
    def __init__(
        self,
        model: Any,
        train_loader: Any,
        val_loader: Any,
        criterion: Any,
        optimizer: Any,
        scheduler: Optional[Any] = None,
        checkpoint_manager: Optional[CheckpointManager] = None,
        early_stopping: Optional[EarlyStopping] = None,
        device: Optional[str] = None,
        use_amp: bool = True,
        clip_grad_norm: float = 1.0,
        max_epochs: int = 30,
        arch_variant: str = "hybrid",
        preprocessing_config: Optional[Dict[str, Any]] = None,
        config: Optional[Dict[str, Any]] = None
    ):
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch is required to use Trainer.")

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion.to(self.device) if hasattr(criterion, "to") else criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.checkpoint_manager = checkpoint_manager or CheckpointManager(Path("artifacts/checkpoints"))
        self.early_stopping = early_stopping or EarlyStopping()
        self.use_amp = use_amp and (self.device.startswith("cuda"))
        if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
            self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        else:
            from torch.cuda.amp import GradScaler as _LegacyGradScaler
            self.scaler = _LegacyGradScaler(enabled=self.use_amp)
        self.clip_grad_norm = clip_grad_norm
        self.max_epochs = max_epochs
        self.arch_variant = arch_variant
        self.preprocessing_config = preprocessing_config
        self.config = config or {}

    def train_epoch(self, epoch: int, max_batches: Optional[int] = None) -> Tuple[float, float]:
        """Runs one full (or smoke-limited) training epoch over train_loader."""
        self.model.train()
        total_loss = 0.0
        correct = 0
        total_samples = 0

        num_batches = len(self.train_loader)
        effective_batches = min(num_batches, max_batches) if max_batches else num_batches

        for step, batch in enumerate(self.train_loader):
            if max_batches is not None and step >= max_batches:
                break

            if isinstance(batch, (list, tuple)):
                images, targets = batch[0], batch[1]
            else:
                images, targets = batch["image"], batch["label"]

            images = images.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)

            self.optimizer.zero_grad()

            device_type = "cuda" if self.device.startswith("cuda") else "cpu"
            if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
                amp_ctx = torch.amp.autocast(device_type=device_type, enabled=self.use_amp)
            else:
                from torch.cuda.amp import autocast as _legacy_autocast
                amp_ctx = _legacy_autocast(enabled=self.use_amp)

            with amp_ctx:
                outputs = self.model(images)
                loss = self.criterion(outputs, targets)

            self.scaler.scale(loss).backward()

            # Unscale gradients BEFORE finite-check and clipping
            if self.use_amp:
                self.scaler.unscale_(self.optimizer)

            valid_grads, grad_norm = check_gradients(self.model)
            if not valid_grads:
                logger.warning(f"[Epoch {epoch} Step {step}] Skipping optimizer step due to non-finite gradients.")
                self.optimizer.zero_grad()
                if self.use_amp:
                    self.scaler.update()
                continue

            if self.clip_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip_grad_norm)

            self.scaler.step(self.optimizer)
            self.scaler.update()

            batch_size = images.size(0)
            total_loss += loss.item() * batch_size
            _, preds = torch.max(outputs, 1)
            correct += (preds == targets).sum().item()
            total_samples += batch_size

            # Step heartbeat logging every 25 batches
            if (step + 1) % 25 == 0 or (step + 1) == effective_batches:
                curr_avg_loss = total_loss / max(total_samples, 1)
                curr_acc = correct / max(total_samples, 1)
                pct = int(((step + 1) / max(effective_batches, 1)) * 100)
                logger.info(
                    f"[Epoch {epoch}/{self.max_epochs}] Batch {step + 1}/{effective_batches} ({pct}%) "
                    f"- loss: {loss.item():.4f} (avg: {curr_avg_loss:.4f}, acc: {curr_acc*100:.1f}%)"
                )

        if total_samples == 0:
            logger.warning(f"[Epoch {epoch}] No valid batches completed (all skipped or empty loader).")
            return float("nan"), 0.0
        epoch_loss = total_loss / total_samples
        epoch_acc = correct / total_samples
        return epoch_loss, epoch_acc

    def validate(self, epoch: int, max_batches: Optional[int] = None) -> Tuple[float, Dict[str, Any]]:
        """Runs evaluation over val_loader and returns loss + metric suite."""
        self.model.eval()
        total_loss = 0.0
        total_samples = 0
        all_targets = []
        all_preds = []

        with torch.no_grad():
            for step, batch in enumerate(self.val_loader):
                if max_batches is not None and step >= max_batches:
                    break
                if isinstance(batch, (list, tuple)):
                    images, targets = batch[0], batch[1]
                else:
                    images, targets = batch["image"], batch["label"]

                images = images.to(self.device, non_blocking=True)
                targets = targets.to(self.device, non_blocking=True)

                device_type = "cuda" if self.device.startswith("cuda") else "cpu"
                if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
                    amp_ctx = torch.amp.autocast(device_type=device_type, enabled=self.use_amp)
                else:
                    from torch.cuda.amp import autocast as _legacy_autocast
                    amp_ctx = _legacy_autocast(enabled=self.use_amp)

                with amp_ctx:
                    outputs = self.model(images)
                    loss = self.criterion(outputs, targets)

                batch_size = images.size(0)
                total_loss += loss.item() * batch_size
                _, preds = torch.max(outputs, 1)
                total_samples += batch_size

                all_targets.extend(targets.cpu().numpy().tolist())
                all_preds.extend(preds.cpu().numpy().tolist())

        val_loss = total_loss / max(total_samples, 1)
        metrics = compute_metrics(all_targets, all_preds, num_classes=7)
        return val_loss, metrics

    def fit(
        self,
        start_epoch: int = 1,
        initial_best_val_f1: float = 0.0,
        max_batches: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Executes the full training lifecycle across max_epochs without resetting
        prior best_val_f1 on resume.
        """
        logger.info(
            f"[Trainer] Starting training on device '{self.device}' (AMP={self.use_amp}, variant={self.arch_variant}) for {self.max_epochs} epochs..."
        )
        history: Dict[str, List[float]] = {
            "train_loss": [], "train_acc": [],
            "val_loss": [], "val_overall_acc": [],
            "val_balanced_acc": [], "val_macro_f1": []
        }

        best_val_f1 = float(initial_best_val_f1)

        for epoch in range(start_epoch, self.max_epochs + 1):
            t0 = time.time()
            train_loss, train_acc = self.train_epoch(epoch, max_batches=max_batches)
            val_loss, val_metrics = self.validate(epoch, max_batches=max_batches)
            elapsed = time.time() - t0

            val_macro_f1 = val_metrics["macro_f1"]
            val_overall_acc = val_metrics["overall_accuracy"]
            val_balanced_acc = val_metrics["balanced_accuracy"]

            if self.scheduler is not None:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_loss)
                else:
                    self.scheduler.step()

            history["train_loss"].append(train_loss)
            history["train_acc"].append(train_acc)
            history["val_loss"].append(val_loss)
            history["val_overall_acc"].append(val_overall_acc)
            history["val_balanced_acc"].append(val_balanced_acc)
            history["val_macro_f1"].append(val_macro_f1)

            is_best = math.isfinite(val_macro_f1) and (val_macro_f1 > best_val_f1)
            if is_best:
                best_val_f1 = val_macro_f1

            logger.info(
                f"[Epoch {epoch:02d}/{self.max_epochs:02d}] "
                f"Train Loss: {train_loss:.4f} Acc: {train_acc:.3f} | "
                f"Val Loss: {val_loss:.4f} Acc: {val_overall_acc:.3f} Bal-Acc: {val_balanced_acc:.3f} "
                f"Macro-F1: {val_macro_f1:.4f} ({elapsed:.1f}s) {'[BEST]' if is_best else ''}"
            )

            # Early Stopping Check
            monitor_map = {
                "val_macro_f1": val_macro_f1,
                "val_loss": val_loss,
                "val_balanced_accuracy": val_balanced_acc,
                "val_overall_accuracy": val_overall_acc,
                "train_loss": train_loss,
            }
            target_score = monitor_map.get(self.early_stopping.monitor, val_loss)
            self.early_stopping.step(target_score, epoch)

            # Checkpoint with full serialized metadata
            metrics_payload = {
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_overall_accuracy": val_overall_acc,
                "val_balanced_accuracy": val_balanced_acc,
                "val_macro_f1": val_macro_f1,
                "per_class": val_metrics["per_class"]
            }
            es_state = {
                "monitor": self.early_stopping.monitor,
                "best_score": self.early_stopping.best_score,
                "wait_count": self.early_stopping.wait_count,
                "best_epoch": self.early_stopping.best_epoch,
                "should_stop": self.early_stopping.should_stop,
            }
            self.checkpoint_manager.save(
                model=self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                epoch=epoch,
                metrics=metrics_payload,
                best_val_macro_f1=best_val_f1,
                arch_variant=self.arch_variant,
                preprocessing_config=self.preprocessing_config,
                temperature=1.0,
                is_best=is_best,
                scaler=self.scaler,
                config=self.config,
                early_stopping_state=es_state,
            )

            if self.early_stopping.should_stop:
                logger.info(f"[Trainer] Early stopping triggered at epoch {epoch}. Terminating training.")
                break

        logger.info(f"[Trainer] Training completed. Best Val Macro-F1: {best_val_f1:.4f}")
        return history
