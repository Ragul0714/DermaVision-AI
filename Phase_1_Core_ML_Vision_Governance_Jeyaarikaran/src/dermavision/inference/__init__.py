"""DermaVision AI inference package."""

from dermavision.inference.predictor import (
    CANONICAL_CLASSES,
    CLASS_LABELS,
    DermaVisionPredictor,
    ModelNotFoundError,
)

__all__ = [
    "CANONICAL_CLASSES",
    "CLASS_LABELS",
    "DermaVisionPredictor",
    "ModelNotFoundError",
]
