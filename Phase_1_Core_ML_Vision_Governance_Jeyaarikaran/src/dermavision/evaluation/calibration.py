"""
DermaVision AI — Post-Hoc Model Calibration & Temperature Scaling.
Optimizes temperature parameter T on validation logits to minimize NLL
and Expected Calibration Error (ECE) for reliable clinical decision support.
"""

from __future__ import annotations

import math
from typing import Tuple, List, Dict, Any, Optional
import numpy as np
from dermavision.logging_config import logger

try:
    import torch
    import torch.nn as nn
    from torch import optim
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    class nn:
        class Module:
            pass


def compute_ece(
    probs: np.ndarray,
    labels: np.ndarray,
    num_bins: int = 10
) -> Tuple[Optional[float], List[Dict[str, Any]]]:
    """
    Computes Expected Calibration Error (ECE) across confidence bins:
    ECE = sum_{b=1}^B (|B_b| / N) * |acc(B_b) - conf(B_b)|
    """
    probs_arr = np.asarray(probs)
    labels_arr = np.asarray(labels)
    if probs_arr.ndim != 2 or probs_arr.shape[0] == 0 or labels_arr.shape[0] == 0:
        return None, []

    confidences = np.max(probs_arr, axis=1)
    predictions = np.argmax(probs_arr, axis=1)
    accuracies = (predictions == labels_arr).astype(float)

    bin_boundaries = np.linspace(0.0, 1.0, num_bins + 1)
    ece = 0.0
    bin_details = []

    for i in range(num_bins):
        bin_lower = bin_boundaries[i]
        bin_upper = bin_boundaries[i + 1]

        in_bin = (confidences > bin_lower) & (confidences <= bin_upper) if i > 0 else (confidences >= bin_lower) & (confidences <= bin_upper)
        prop_in_bin = float(np.mean(in_bin))

        if prop_in_bin > 0:
            accuracy_in_bin = float(np.mean(accuracies[in_bin]))
            avg_confidence_in_bin = float(np.mean(confidences[in_bin]))
            abs_diff = abs(avg_confidence_in_bin - accuracy_in_bin)
            ece += abs_diff * prop_in_bin

            bin_details.append({
                "bin_idx": i,
                "range": [round(bin_lower, 2), round(bin_upper, 2)],
                "count": int(np.sum(in_bin)),
                "accuracy": round(accuracy_in_bin, 4),
                "confidence": round(avg_confidence_in_bin, 4),
                "gap": round(abs_diff, 4)
            })

    return round(float(ece), 4), bin_details


if TORCH_AVAILABLE:
    class TemperatureScaler(nn.Module):
        """
        Applies positive temperature scaling: logits / T where T = exp(log_T) in [0.05, 50.0].
        Optimized post-hoc using L-BFGS on validation logits.
        """
        def __init__(self, init_temperature: float = 1.0):
            super().__init__()
            init_t = float(init_temperature) if (math.isfinite(float(init_temperature)) and float(init_temperature) > 0) else 1.0
            init_t = min(max(init_t, 0.05), 50.0)
            self.log_temperature = nn.Parameter(torch.tensor([math.log(init_t)], dtype=torch.float32))

        @property
        def temperature(self) -> torch.Tensor:
            return torch.exp(self.log_temperature).clamp(min=0.05, max=50.0)

        def forward(self, logits: torch.Tensor) -> torch.Tensor:
            return logits / self.temperature.to(device=logits.device, dtype=logits.dtype)

        def fit(self, val_logits: torch.Tensor, val_labels: torch.Tensor, max_iter: int = 50) -> float:
            """
            Fits strictly positive temperature T by minimizing CrossEntropyLoss on validation set.
            """
            if val_logits.numel() == 0 or val_labels.numel() == 0:
                raise ValueError("Validation logits and labels must be non-empty for temperature scaling.")
            self.to(val_logits.device)
            val_labels_dev = val_labels.to(val_logits.device)
            nll_criterion = nn.CrossEntropyLoss()
            optimizer = optim.LBFGS([self.log_temperature], lr=0.05, max_iter=max_iter)

            def eval_closure():
                optimizer.zero_grad()
                loss = nll_criterion(self.forward(val_logits), val_labels_dev)
                loss.backward()
                return loss

            optimizer.step(eval_closure)
            opt_t = float(self.temperature.detach().cpu().item())
            logger.info(f"[Calibration] Optimized temperature T = {opt_t:.4f}")
            return opt_t
else:
    class TemperatureScaler:
        def __init__(self, init_temperature: float = 1.0):
            self.temperature = init_temperature

