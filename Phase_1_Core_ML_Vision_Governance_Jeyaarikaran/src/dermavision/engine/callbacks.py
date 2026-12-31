"""
DermaVision AI — Training Callbacks & Gradient Sanity Monitor.
Provides EarlyStopping, metric tracking, and gradient NaN/Inf validation.
"""

import math
from typing import Optional, Tuple, Any
from dermavision.logging_config import logger

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


class EarlyStopping:
    """
    Early stopping monitor to halt training when a target metric stops improving.
    Defaults to maximizing val_macro_f1.
    """
    def __init__(
        self,
        monitor: str = "val_macro_f1",
        patience: int = 7,
        min_delta: float = 0.001,
        mode: str = "max"
    ):
        self.monitor = monitor
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode.lower()
        if self.mode not in ("min", "max"):
            raise ValueError(f"Unsupported mode: '{mode}'. Must be 'min' or 'max'.")

        self.best_score: Optional[float] = None
        self.wait_count: int = 0
        self.should_stop: bool = False
        self.best_epoch: int = 0

    def step(self, current_score: float, epoch: int) -> bool:
        """
        Evaluates the current score.
        Returns True if the score is a new best, False otherwise.
        """
        if math.isnan(current_score) or math.isinf(current_score):
            self.wait_count += 1
            logger.warning(
                f"[EarlyStopping] Received non-finite score {current_score} for {self.monitor} at epoch {epoch}. "
                f"Patience: {self.wait_count}/{self.patience}."
            )
            if self.wait_count >= self.patience:
                self.should_stop = True
                logger.info(
                    f"[EarlyStopping] Patience exhausted ({self.patience} epochs) on non-finite scores. Requesting training halt."
                )
            return False

        if self.best_score is None:
            self.best_score = current_score
            self.best_epoch = epoch
            self.wait_count = 0
            return True

        if self.mode == "max":
            improved = current_score > (self.best_score + self.min_delta)
        else:
            improved = current_score < (self.best_score - self.min_delta)

        if improved:
            logger.info(
                f"[EarlyStopping] {self.monitor} improved from {self.best_score:.4f} to {current_score:.4f} (epoch {epoch})."
            )
            self.best_score = current_score
            self.best_epoch = epoch
            self.wait_count = 0
            return True
        else:
            self.wait_count += 1
            logger.info(
                f"[EarlyStopping] {self.monitor} did not improve ({current_score:.4f} vs best {self.best_score:.4f}). "
                f"Patience: {self.wait_count}/{self.patience}."
            )
            if self.wait_count >= self.patience:
                self.should_stop = True
                logger.info(
                    f"[EarlyStopping] Patience exhausted ({self.patience} epochs). Requesting training halt."
                )
            return False


def check_gradients(model: Any) -> Tuple[bool, float]:
    """
    Inspects model gradients for NaN or Inf values and calculates total L2 norm.
    Returns:
        (is_valid: bool, total_norm: float)
    """
    if not TORCH_AVAILABLE:
        return True, 0.0

    total_norm = 0.0
    for p in model.parameters():
        if p.grad is not None:
            param_norm = float(p.grad.detach().norm(2).item())
            if math.isnan(param_norm) or math.isinf(param_norm):
                logger.error("[GradientCheck] Gradient contains NaN or Inf! Aborting step.")
                return False, float("nan")
            total_norm = math.hypot(total_norm, param_norm)

    if math.isnan(total_norm) or math.isinf(total_norm):
        logger.error("[GradientCheck] Aggregate gradient norm overflowed! Aborting step.")
        return False, float("nan")

    return True, total_norm
