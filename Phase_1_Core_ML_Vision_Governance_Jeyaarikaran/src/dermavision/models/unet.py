"""
DermaVision AI — Experimental Lesion U-Net Architecture & Mask Evaluation Metrics.

Architecture definition + Dice/IoU helpers only (untrained; R1 prohibits training).
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class _DoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class LesionUNet(nn.Module):
    """Lightweight PyTorch U-Net for dermoscopic binary lesion segmentation."""

    def __init__(self, in_channels: int = 3, out_channels: int = 1, base_channels: int = 16):
        super().__init__()
        b = int(base_channels)
        self.enc1 = _DoubleConv(in_channels, b)
        self.enc2 = _DoubleConv(b, b * 2)
        self.enc3 = _DoubleConv(b * 2, b * 4)
        self.bottleneck = _DoubleConv(b * 4, b * 8)

        self.up3 = nn.ConvTranspose2d(b * 8, b * 4, kernel_size=2, stride=2)
        self.dec3 = _DoubleConv(b * 8, b * 4)
        self.up2 = nn.ConvTranspose2d(b * 4, b * 2, kernel_size=2, stride=2)
        self.dec2 = _DoubleConv(b * 4, b * 2)
        self.up1 = nn.ConvTranspose2d(b * 2, b, kernel_size=2, stride=2)
        self.dec1 = _DoubleConv(b * 2, b)
        self.head = nn.Conv2d(b, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(F.max_pool2d(e1, 2))
        e3 = self.enc3(F.max_pool2d(e2, 2))
        bn = self.bottleneck(F.max_pool2d(e3, 2))

        d3 = self.up3(bn)
        if d3.shape[2:] != e3.shape[2:]:
            d3 = F.interpolate(d3, size=e3.shape[2:], mode="bilinear", align_corners=False)
        d3 = self.dec3(torch.cat([e3, d3], dim=1))

        d2 = self.up2(d3)
        if d2.shape[2:] != e2.shape[2:]:
            d2 = F.interpolate(d2, size=e2.shape[2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([e2, d2], dim=1))

        d1 = self.up1(d2)
        if d1.shape[2:] != e1.shape[2:]:
            d1 = F.interpolate(d1, size=e1.shape[2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([e1, d1], dim=1))
        return self.head(d1)


def compute_segmentation_dice_iou(pred_mask: np.ndarray, gt_mask: np.ndarray) -> Dict[str, float]:
    """Computes binary Dice similarity coefficient and IoU (Jaccard) against ground truth."""
    p = np.asarray(pred_mask) > 0
    g = np.asarray(gt_mask) > 0
    if p.shape != g.shape:
        raise ValueError(f"Mask shape mismatch: pred {p.shape} vs gt {g.shape}")
    inter = float(np.sum(p & g))
    p_sum = float(np.sum(p))
    g_sum = float(np.sum(g))
    union = float(np.sum(p | g))
    dice = (2.0 * inter / (p_sum + g_sum)) if (p_sum + g_sum) > 0 else 1.0
    iou = (inter / union) if union > 0 else 1.0
    return {
        "dice": round(dice, 4),
        "iou": round(iou, 4),
        "intersection_px": int(inter),
        "union_px": int(union),
    }
