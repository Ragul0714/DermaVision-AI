"""
DermaVision AI — Vision Transformer & Spatial Self-Attention Module.
Implements multi-head self-attention over spatial feature tokens
with hookable attention weights for Attention Rollout explainability.
"""

from __future__ import annotations

import math
from typing import Optional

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

if TORCH_AVAILABLE:
    class TransformerBlock(nn.Module):
        """
        Pre-LN Transformer Encoder block with hookable attention weights.
        """
        def __init__(self, embed_dim: int = 1280, num_heads: int = 8, mlp_ratio: float = 2.0, dropout: float = 0.1):
            super().__init__()
            self.norm1 = nn.LayerNorm(embed_dim)
            self.attn = nn.MultiheadAttention(
                embed_dim=embed_dim,
                num_heads=num_heads,
                dropout=dropout,
                batch_first=True
            )
            self.norm2 = nn.LayerNorm(embed_dim)
            mlp_hidden_dim = int(embed_dim * mlp_ratio)
            self.mlp = nn.Sequential(
                nn.Linear(embed_dim, mlp_hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(mlp_hidden_dim, embed_dim),
                nn.Dropout(dropout)
            )
            self.last_attn_weights: Optional[torch.Tensor] = None

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            norm_x = self.norm1(x)
            attn_out, attn_weights = self.attn(norm_x, norm_x, norm_x, need_weights=True, average_attn_weights=False)
            self.last_attn_weights = attn_weights.detach()  # Shape: (B, num_heads, N, N)
            x = x + attn_out

            x = x + self.mlp(self.norm2(x))
            return x

    class VisionTransformerBridge(nn.Module):
        """
        Spatial Transformer Bridge:
        Maps 2D CNN feature map (B, C, H, W) to spatial tokens,
        processes via Transformer encoder blocks, and restores spatial geometry.
        """
        def __init__(
            self,
            in_channels: int = 1280,
            num_tokens: int = 49,  # 7x7 spatial resolution
            num_heads: int = 8,
            num_layers: int = 1,
            dropout: float = 0.1
        ):
            super().__init__()
            self.in_channels = in_channels
            self.num_tokens = num_tokens

            self.pos_embed = nn.Parameter(torch.zeros(1, num_tokens, in_channels))
            nn.init.trunc_normal_(self.pos_embed, std=0.02)

            self.layers = nn.ModuleList([
                TransformerBlock(embed_dim=in_channels, num_heads=num_heads, dropout=dropout)
                for _ in range(num_layers)
            ])
            self.norm = nn.LayerNorm(in_channels)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            B, C, H, W = x.shape
            tokens = x.flatten(2).transpose(1, 2)

            if tokens.shape[1] == self.pos_embed.shape[1]:
                tokens = tokens + self.pos_embed
            else:
                base_n = self.pos_embed.shape[1]
                base_side = int(round(math.sqrt(base_n)))
                if base_side * base_side == base_n:
                    pos_2d = self.pos_embed.transpose(1, 2).reshape(1, C, base_side, base_side)
                    pos_interp = F.interpolate(pos_2d, size=(H, W), mode="bilinear", align_corners=False)
                    pos_tokens = pos_interp.flatten(2).transpose(1, 2)
                else:
                    pos_1d = self.pos_embed.transpose(1, 2)
                    pos_tokens = F.interpolate(pos_1d, size=tokens.shape[1], mode="linear", align_corners=False).transpose(1, 2)
                tokens = tokens + pos_tokens

            for layer in self.layers:
                tokens = layer(tokens)

            tokens = self.norm(tokens)
            out = tokens.transpose(1, 2).reshape(B, C, H, W)
            return out

        def get_attention_maps(self) -> Optional[torch.Tensor]:
            """Returns the attention map tensor from the final transformer block."""
            if len(self.layers) > 0:
                return self.layers[-1].last_attn_weights
            return None
else:
    class TransformerBlock:
        def __init__(self, *args, **kwargs):
            pass

    class VisionTransformerBridge:
        def __init__(self, *args, **kwargs):
            pass
