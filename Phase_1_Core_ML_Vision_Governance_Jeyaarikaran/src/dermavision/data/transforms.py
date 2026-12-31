"""
DermaVision AI — Data Transforms & Augmentations.
Supports PyTorch torchvision transforms with graceful fallback to PIL/NumPy.
"""

from typing import Tuple, Any, Callable
from dermavision.config import PreprocessingSection

try:
    import torch
    from torchvision import transforms as T
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


def get_train_transforms(preprocessing: PreprocessingSection) -> Any:
    """
    Constructs data augmentation pipeline for model training:
    - Random Resized Crop for lesion scale & framing robustness
    - Random Horizontal & Vertical Flips (dermoscopic rotational invariance)
    - Full-angle Random Affine (180 deg rotation + slight translation/scale)
    - Color Jitter (simulating illumination variations across dermoscopy clinics)
    - Normalization with ImageNet mean/std
    """
    size = preprocessing.image_size
    mean = preprocessing.mean
    std = preprocessing.std

    if TORCH_AVAILABLE:
        return T.Compose([
            T.RandomResizedCrop(size, scale=(0.75, 1.0), ratio=(0.9, 1.1), interpolation=T.InterpolationMode.BILINEAR),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomVerticalFlip(p=0.5),
            T.RandomAffine(
                degrees=180,
                translate=(0.05, 0.05),
                scale=(0.95, 1.05),
                interpolation=T.InterpolationMode.BILINEAR,
            ),
            T.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.02),
            T.ToTensor(),
            T.Normalize(mean=mean, std=std)
        ])
    else:
        # Fallback dummy callable when running without PyTorch runtime
        return lambda img: img.resize(size)


def get_eval_transforms(preprocessing: PreprocessingSection) -> Any:
    """
    Constructs deterministic pipeline for validation, test, and inference:
    - Resize to target size
    - ToTensor
    - Normalization with ImageNet mean/std
    """
    size = preprocessing.image_size
    mean = preprocessing.mean
    std = preprocessing.std

    if TORCH_AVAILABLE:
        return T.Compose([
            T.Resize(size),
            T.ToTensor(),
            T.Normalize(mean=mean, std=std)
        ])
    else:
        return lambda img: img.resize(size)

