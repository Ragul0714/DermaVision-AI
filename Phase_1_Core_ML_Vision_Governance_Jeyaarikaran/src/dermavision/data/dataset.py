"""
DermaVision AI — PyTorch Dataset for HAM10000 Dermoscopy Classification.
"""

from pathlib import Path
from typing import Dict, Optional, Tuple, Any, List
import pandas as pd
from PIL import Image, ImageOps

try:
    from torch.utils.data import Dataset
except ImportError:
    # Minimal fallback Dataset class when PyTorch is not yet installed in venv
    class Dataset:
        def __len__(self):
            raise NotImplementedError
        def __getitem__(self, idx):
            raise NotImplementedError

from dermavision.config import DataConfig
from dermavision.data.indexing import ImageIndexer


class HAM10000Dataset(Dataset):
    """
    Safe, leakage-resistant PyTorch Dataset for HAM10000 dermoscopic images.
    Loads images directly from paths resolved via ImageIndexer or pre-computed manifest.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        config: DataConfig,
        split: Optional[str] = None,
        transform: Optional[Any] = None,
        image_index: Optional[Dict[str, Path]] = None,
    ):
        """
        Args:
            df: Manifest or metadata DataFrame.
            config: Validated DataConfig.
            split: Filter to 'train', 'val', or 'test'.
            transform: Augmentation or evaluation transform pipeline.
            image_index: Pre-built mapping of image_id -> Path. If None, builds index.
        """
        self.config = config
        self.transform = transform
        self.schema = config.schema_
        self.class_map = config.classes.mapping

        # Filter by split if requested
        if split is not None:
            if "split" not in df.columns:
                raise ValueError("Cannot filter by split: 'split' column not in DataFrame.")
            self.df = df[df["split"] == split].reset_index(drop=True)
        else:
            self.df = df.reset_index(drop=True)

        # Build image index if not supplied
        if image_index is None:
            indexer = ImageIndexer(
                image_dirs=config.dataset.image_dirs,
                supported_formats=config.schema_.supported_formats
            )
            self.image_index = indexer.build_index()
        else:
            self.image_index = image_index

        # Pre-resolve and filter to available images
        img_col = self.schema.image_id_col
        dx_col = self.schema.label_col

        self.samples: List[Tuple[Path, int, str, str]] = []
        for _, row in self.df.iterrows():
            img_id = str(row[img_col]).strip()
            dx_label = str(row[dx_col]).strip()

            if dx_label not in self.class_map:
                continue

            target_idx = self.class_map[dx_label]
            lesion_id = str(row.get(self.schema.lesion_id_col, "UNKNOWN"))

            # 1. Direct path from manifest if present
            img_path = None
            if "image_path" in row and pd.notna(row["image_path"]):
                candidate = Path(str(row["image_path"]).strip())
                if candidate.exists() and candidate.is_file():
                    img_path = candidate

            # 2. Fallback to image_index
            if img_path is None and img_id in self.image_index:
                img_path = self.image_index[img_id]

            if img_path is not None and img_path.exists():
                self.samples.append((img_path, target_idx, img_id, lesion_id))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[Any, int, Dict[str, Any]]:
        img_path, target, img_id, lesion_id = self.samples[idx]

        # Load image via PIL with scoped handle and EXIF orientation normalization
        try:
            with Image.open(img_path) as raw_img:
                image = ImageOps.exif_transpose(raw_img).convert("RGB")
        except Exception as e:
            raise RuntimeError(f"Failed to read image at '{img_path}': {e}") from e

        # Apply transforms
        if self.transform is not None:
            image = self.transform(image)

        metadata = {
            "image_id": img_id,
            "lesion_id": lesion_id,
            "path": str(img_path)
        }

        return image, target, metadata


# Canonical alias for V16 unified dataset
UnifiedDermoscopyDataset = HAM10000Dataset


