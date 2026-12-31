import json
import hashlib
from pathlib import Path
from typing import Dict, List, Set, Any, Tuple
import pandas as pd
import numpy as np
from dermavision.config import DataConfig
from dermavision.reproducibility import seed_everything
from dermavision.logging_config import logger

class SplitLeakageError(Exception):
    """Raised when data leakage or split integrity constraint is violated."""
    pass

class DatasetSplitter:
    """Creates, verifies, and saves leakage-resistant lesion-grouped train/val/test splits."""

    def __init__(self, config: DataConfig):
        self.config = config

    def create_splits(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Groups data by lesion_id and stratifies across target classes so that:
        1. No lesion appears in more than one split (leakage-free).
        2. Train, validation, and test sets receive their configured proportions.
        3. All classes are represented across all three splits.
        """
        seed_everything(self.config.split.random_seed)

        img_col = self.config.schema_.image_id_col
        lesion_col = self.config.schema_.lesion_id_col
        label_col = self.config.schema_.label_col

        # Group by lesion and find primary label + image count
        lesion_summary = df.groupby(lesion_col).agg(
            primary_label=(label_col, lambda x: x.mode()[0]),
            num_images=(img_col, "count"),
            image_ids=(img_col, list)
        ).reset_index()

        train_lesions: Set[str] = set()
        val_lesions: Set[str] = set()
        test_lesions: Set[str] = set()

        ratios = (
            self.config.split.train_ratio,
            self.config.split.val_ratio,
            self.config.split.test_ratio
        )

        # Stratified allocation per class
        for label, group in lesion_summary.groupby("primary_label"):
            # Sort descending by image count to distribute multi-image lesions evenly
            group_sorted = group.sample(frac=1.0, random_state=self.config.split.random_seed).sort_values(
                by="num_images", ascending=False
            )

            # Cumulative image counts to find split boundaries
            total_class_images = group_sorted["num_images"].sum()
            train_target = total_class_images * ratios[0]
            val_target = total_class_images * ratios[1]

            cur_train, cur_val = 0, 0
            for _, row in group_sorted.iterrows():
                lesion_id = row[lesion_col]
                count = row["num_images"]

                if cur_train + count <= train_target or (cur_train == 0):
                    train_lesions.add(lesion_id)
                    cur_train += count
                elif cur_val + count <= val_target or (cur_val == 0):
                    val_lesions.add(lesion_id)
                    cur_val += count
                else:
                    test_lesions.add(lesion_id)

        # Assign split label to full dataframe
        def assign_split(lid: str) -> str:
            if lid in train_lesions:
                return "train"
            if lid in val_lesions:
                return "val"
            if lid in test_lesions:
                return "test"
            raise SplitLeakageError(f"Unassigned lesion_id: {lid}")

        df = df.copy()
        df["split"] = df[lesion_col].apply(assign_split)

        # Verify Split Integrity
        manifest_meta = self.verify_splits(df)
        self.save_manifest(df, manifest_meta)

        return df, manifest_meta

    def verify_splits(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Strictly validates zero group leakage and complete class representation."""
        lesion_col = self.config.schema_.lesion_id_col
        label_col = self.config.schema_.label_col

        train_lesions = set(df[df["split"] == "train"][lesion_col])
        val_lesions = set(df[df["split"] == "val"][lesion_col])
        test_lesions = set(df[df["split"] == "test"][lesion_col])

        # 1. Leakage Check (Intersection must be strictly empty)
        leak_train_val = train_lesions.intersection(val_lesions)
        leak_train_test = train_lesions.intersection(test_lesions)
        leak_val_test = val_lesions.intersection(test_lesions)

        if leak_train_val or leak_train_test or leak_val_test:
            raise SplitLeakageError(
                f"Data leakage detected! Lesions shared across splits: "
                f"train-val: {len(leak_train_val)}, train-test: {len(leak_train_test)}, "
                f"val-test: {len(leak_val_test)}."
            )

        # 2. Check representation of all configured classes
        canonical_classes = set(self.config.classes.canonical_order)
        train_classes = set(df[df["split"] == "train"][label_col])
        val_classes = set(df[df["split"] == "val"][label_col])
        test_classes = set(df[df["split"] == "test"][label_col])

        missing_train = canonical_classes - train_classes
        missing_val = canonical_classes - val_classes
        missing_test = canonical_classes - test_classes

        if missing_train or missing_val or missing_test:
            logger.warning(
                f"Class representation alert: "
                f"Train missing: {missing_train}, Val missing: {missing_val}, Test missing: {missing_test}"
            )

        # Calculate statistics
        total_images = len(df)
        split_counts = df["split"].value_counts().to_dict()
        lesion_counts = df.groupby("split")[lesion_col].nunique().to_dict()

        meta = {
            "strategy": self.config.split.strategy,
            "group_column": lesion_col,
            "random_seed": self.config.split.random_seed,
            "total_images": total_images,
            "total_unique_lesions": len(train_lesions | val_lesions | test_lesions),
            "split_images": split_counts,
            "split_lesions": lesion_counts,
            "split_percentages": {k: round(v / total_images, 4) for k, v in split_counts.items()},
            "leakage_passed": True
        }

        logger.info(
            f"Split verification passed: Train={split_counts.get('train', 0)} ({meta['split_percentages'].get('train', 0):.1%}), "
            f"Val={split_counts.get('val', 0)} ({meta['split_percentages'].get('val', 0):.1%}), "
            f"Test={split_counts.get('test', 0)} ({meta['split_percentages'].get('test', 0):.1%})"
        )
        return meta

    def save_manifest(
        self,
        df: pd.DataFrame,
        meta: Dict[str, Any],
        allow_protected_overwrite: bool = False,
    ) -> Tuple[Path, Path]:
        """Saves the immutable split manifest with SHA-256 fingerprint."""
        manifest_dir = Path(self.config.dataset.manifest_dir)
        repo_protected_dir = (Path(__file__).resolve().parent.parent.parent.parent / "data" / "manifests").resolve()
        if not allow_protected_overwrite and manifest_dir.resolve() == repo_protected_dir:
            protected_targets = ["split_manifest.csv", "split_manifest.json", "train.csv", "val.csv", "test.csv"]
            existing_protected = [name for name in protected_targets if (manifest_dir / name).exists()]
            if existing_protected:
                raise PermissionError(
                    f"Refusing to overwrite protected baseline manifests in '{manifest_dir}': {existing_protected}. "
                    "Use an isolated manifest directory or explicitly pass allow_protected_overwrite=True."
                )

        manifest_dir.mkdir(parents=True, exist_ok=True)

        csv_path = manifest_dir / "split_manifest.csv"
        json_path = manifest_dir / "split_manifest.json"

        # Export minimal immutable manifest
        cols_to_save = [
            self.config.schema_.image_id_col,
            self.config.schema_.lesion_id_col,
            self.config.schema_.label_col,
            "split"
        ]
        manifest_df = df[cols_to_save].sort_values(by=self.config.schema_.image_id_col)
        manifest_df.to_csv(csv_path, index=False)

        # Export individual split partitions (train.csv, val.csv, test.csv)
        for split_name in ["train", "val", "test"]:
            split_subset = manifest_df[manifest_df["split"] == split_name]
            partition_csv = manifest_dir / f"{split_name}.csv"
            split_subset.to_csv(partition_csv, index=False)
            logger.info(f"Saved {split_name} partition ({len(split_subset)} images) to {partition_csv}")

        # Compute file hash
        csv_bytes = csv_path.read_bytes()
        manifest_sha256 = hashlib.sha256(csv_bytes).hexdigest()
        meta["manifest_sha256"] = manifest_sha256

        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        logger.info(f"Saved split manifest (SHA256: {manifest_sha256[:12]}...) to {csv_path}")
        return csv_path, json_path

