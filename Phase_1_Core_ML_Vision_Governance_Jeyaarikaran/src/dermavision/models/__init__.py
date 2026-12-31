"""
DermaVision AI — Model Architecture Package & Factory.
Supports 4 research variants:
1. baseline: Pretrained EfficientNet-B0
2. cbam: EfficientNet-B0 + CBAM Attention
3. transformer: EfficientNet-B0 + Vision Transformer
4. hybrid: EfficientNet-B0 + CBAM + Vision Transformer
"""

from typing import Dict, Any
from dermavision.logging_config import logger
from dermavision.models.efficientnet import DermaVisionEfficientNet
from dermavision.models.cbam import CBAM
from dermavision.models.transformer import TransformerBlock, VisionTransformerBridge

def count_parameters(model: Any) -> Dict[str, int]:
    """Computes total and trainable parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}

def create_model(
    architecture: str = "efficientnet_b0",
    variant: str = "hybrid",
    num_classes: int = 7,
    pretrained: bool = True,
    dropout_rate: float = 0.2
) -> Any:
    """
    Factory function for instantiating model variants.
    """
    variant_clean = str(variant).strip().lower()
    supported_variants = {"baseline", "cbam", "transformer", "hybrid", "efficientnet_cbam", "cbam_multiscale"}
    if variant_clean not in supported_variants:
        raise ValueError(
            f"Unsupported model variant: '{variant}'. Supported: ['baseline', 'cbam', 'transformer', 'hybrid', 'cbam_multiscale']"
        )
    use_cbam = variant_clean in ("cbam", "hybrid", "efficientnet_cbam", "cbam_multiscale")
    use_transformer = variant_clean in ("transformer", "hybrid")
    use_multiscale_cbam = variant_clean == "cbam_multiscale"

    if architecture == "efficientnet_b0":
        model = DermaVisionEfficientNet(
            num_classes=num_classes,
            pretrained=pretrained,
            use_cbam=use_cbam,
            use_transformer=use_transformer,
            dropout_rate=dropout_rate,
            use_multiscale_cbam=use_multiscale_cbam,
        )
        params = count_parameters(model)
        logger.info(
            f"[ModelFactory] Created {architecture} (variant='{variant_clean}'): "
            f"Total params: {params['total']:,}, Trainable: {params['trainable']:,}"
        )
        return model
    else:
        raise ValueError(f"Unsupported architecture: '{architecture}'. Supported: ['efficientnet_b0']")

__all__ = [
    "DermaVisionEfficientNet",
    "CBAM",
    "TransformerBlock",
    "VisionTransformerBridge",
    "count_parameters",
    "create_model"
]
