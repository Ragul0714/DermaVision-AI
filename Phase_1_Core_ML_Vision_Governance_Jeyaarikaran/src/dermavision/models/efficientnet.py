"""
DermaVision AI — EfficientNet-B0 Model Architecture.
Supports baseline, CBAM attention, Vision Transformer, and 3-way Hybrid.
"""

from typing import Dict, Any, Optional

try:
    import torch
    import torch.nn as nn
    from torchvision import models
    from dermavision.models.cbam import CBAM
    from dermavision.models.transformer import VisionTransformerBridge
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    class nn:
        class Module:
            pass


if TORCH_AVAILABLE:
    class DermaVisionEfficientNet(nn.Module):
        """
        EfficientNet-B0 customized for 7-class dermoscopic lesion classification.
        Integrates optional CBAM spatial/channel attention and Vision Transformer layers.
        """

        def __init__(
            self,
            num_classes: int = 7,
            pretrained: bool = True,
            use_cbam: bool = False,
            use_transformer: bool = False,
            dropout_rate: float = 0.2,
            use_multiscale_cbam: bool = False,
        ):
            super(DermaVisionEfficientNet, self).__init__()
            self.num_classes = num_classes
            self.use_cbam = use_cbam or use_multiscale_cbam
            self.use_transformer = use_transformer
            self.use_multiscale_cbam = bool(use_multiscale_cbam)

            # Load pretrained EfficientNet-B0 (never silently substitute untrained weights)
            weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
            try:
                base_model = models.efficientnet_b0(weights=weights)
            except Exception as exc:
                if pretrained:
                    raise RuntimeError(
                        "Failed to load pretrained EfficientNet-B0 ImageNet weights. "
                        "Refusing to silently fall back to untrained random weights. "
                        "Pass pretrained=False explicitly only for controlled experiments."
                    ) from exc
                raise

            # Feature extractor
            self.features = base_model.features

            # In EfficientNet-B0, output of features is 1280 channels
            out_channels = 1280

            if self.use_multiscale_cbam:
                self.cbam_mid = CBAM(in_planes=112, ratio=16)

            if self.use_cbam:
                self.cbam = CBAM(in_planes=out_channels, ratio=16)
            else:
                self.cbam = nn.Identity()

            if self.use_transformer:
                self.transformer = VisionTransformerBridge(in_channels=out_channels, num_tokens=49, num_heads=8, num_layers=1)
            else:
                self.transformer = nn.Identity()

            self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

            # Classification head
            self.classifier = nn.Sequential(
                nn.Dropout(p=dropout_rate, inplace=True),
                nn.Linear(out_channels, num_classes)
            )

        def _forward_backbone(self, x: torch.Tensor) -> torch.Tensor:
            if getattr(self, "use_multiscale_cbam", False) and hasattr(self, "cbam_mid"):
                for idx, block in enumerate(self.features):
                    x = block(x)
                    if idx == 5:
                        x = self.cbam_mid(x)
                return x
            return self.features(x)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = self._forward_backbone(x)
            x = self.cbam(x)
            x = self.transformer(x)
            x = self.avgpool(x)
            x = torch.flatten(x, 1)
            logits = self.classifier(x)
            return logits

        def extract_features(self, x: torch.Tensor) -> torch.Tensor:
            """Extracts high-level feature activations before classification."""
            x = self._forward_backbone(x)
            x = self.cbam(x)
            x = self.transformer(x)
            x = self.avgpool(x)
            return torch.flatten(x, 1)
else:
    class DermaVisionEfficientNet:
        """Fallback class when PyTorch is not yet installed."""
        def __init__(self, *args, **kwargs):
            self.num_classes = kwargs.get("num_classes", 7)
            self.use_cbam = kwargs.get("use_cbam", False)
            self.use_transformer = kwargs.get("use_transformer", False)

        def __call__(self, *args, **kwargs):
            raise RuntimeError("PyTorch is required to execute DermaVisionEfficientNet.")
