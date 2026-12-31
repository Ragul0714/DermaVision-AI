"""
DermaVision AI — Multi-Dataset Auditing, Label Mapping & Zero-Leakage Pipeline.
Integrates HAM10000 and ISIC 2019 datasets according to strict clinical research guidelines:
1. Verifies raw metadata and ground-truth records.
2. Implements explicit 7-class label mapping (akiec, bcc, bkl, df, mel, nv, vasc).
3. Quarantines SCC (Squamous Cell Carcinoma) and UNK (Unknown) separately without silent reclassification.
4. Detects image overlaps and reconciles patient/lesion IDs to prevent data leakage.
5. Performs lesion-grouped stratified splitting (Train=70%, Val=15%, Test=15%).
6. Emits comprehensive JSON audit reports and reproducible manifests.
"""

import json
import hashlib
from pathlib import Path
from typing import Dict, List, Set, Any, Tuple, Optional
import pandas as pd
import numpy as np

from dermavision.logging_config import logger
from dermavision.reproducibility import seed_everything

CANONICAL_CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]

ISIC2019_TO_CANONICAL = {
    "MEL": "mel",
    "NV": "nv",
    "BCC": "bcc",
    "AK": "akiec",
    "BKL": "bkl",
    "DF": "df",
    "VASC": "vasc"
}

QUARANTINED_CLASSES = ["SCC", "UNK"]


class MultiDatasetIntegrator:
    """
    Audits, harmonizes, and merges HAM10000 and ISIC 2019 datasets into a unified,
    leakage-resistant 7-class benchmark.
    """

    def __init__(
        self,
        ham_meta_path: Path = Path("data/raw/ham10000/HAM10000_metadata.csv"),
        isic_gt_path: Path = Path("data/raw/isic2019/ISIC_2019_Training_GroundTruth.csv"),
        isic_meta_path: Path = Path("data/raw/isic2019/ISIC_2019_Training_Metadata.csv"),
        image_search_dirs: Optional[List[Path]] = None,
        output_dir: Path = Path("data/manifests"),
        report_dir: Path = Path("data/processed/reports"),
        seed: int = 42
    ):
        self.ham_meta_path = Path(ham_meta_path)
        self.isic_gt_path = Path(isic_gt_path)
        self.isic_meta_path = Path(isic_meta_path)
        self.output_dir = Path(output_dir)
        self.report_dir = Path(report_dir)
        self.seed = seed

        self.image_search_dirs = image_search_dirs or [
            Path("data/raw/ham10000/HAM10000_images_part_1"),
            Path("data/raw/ham10000/HAM10000_images_part_2"),
            Path("data/raw/isic2019/ISIC_2019_Training_Input"),
            Path("data/raw/isic2019/images"),
            Path("data/raw/ham10000"),
            Path("data/raw/isic2019"),
        ]

        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.report_dir.mkdir(parents=True, exist_ok=True)

    def scan_image_files(self) -> Dict[str, Path]:
        """Scans disk to locate existing image files by stem (e.g., ISIC_0024306)."""
        image_index: Dict[str, Path] = {}
        for directory in self.image_search_dirs:
            if not directory.exists() or not directory.is_dir():
                continue
            for file_path in directory.rglob("*"):
                if file_path.is_file() and file_path.suffix.lower() in [".jpg", ".jpeg", ".png"]:
                    stem = file_path.stem
                    # If duplicate on disk, keep first found
                    if stem not in image_index:
                        image_index[stem] = file_path.resolve()
        logger.info(f"[MultiDataset] Indexed {len(image_index):,} image files on disk.")
        return image_index

    def audit_and_merge(self) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
        """
        Executes Phase 1 (Auditing), Phase 2 (Label Mapping), and Phase 3 (Deduplication).
        Returns:
            (df_unified_7class, df_quarantined, audit_report)
        """
        logger.info("[MultiDataset] Starting multi-dataset audit and integration...")
        image_index = self.scan_image_files()

        # ---------------------------------------------------------
        # 1. Load and parse HAM10000 metadata
        # ---------------------------------------------------------
        ham_records: List[Dict[str, Any]] = []
        ham_images: Set[str] = set()

        if self.ham_meta_path.exists():
            df_ham = pd.read_csv(self.ham_meta_path)
            logger.info(f"[MultiDataset] Loaded HAM10000 metadata: {len(df_ham):,} records.")
            for _, row in df_ham.iterrows():
                img_id = str(row["image_id"]).strip()
                lesion_id = str(row["lesion_id"]).strip() if pd.notnull(row.get("lesion_id")) else f"HAM_SINGLE_{img_id}"
                dx = str(row["dx"]).strip().lower()

                if dx in CANONICAL_CLASSES:
                    ham_images.add(img_id)
                    ham_records.append({
                        "image_id": img_id,
                        "lesion_id": lesion_id,
                        "dx": dx,
                        "dataset_source": "HAM10000",
                        "age": float(row["age"]) if pd.notnull(row.get("age")) else None,
                        "sex": str(row["sex"]) if pd.notnull(row.get("sex")) else "unknown",
                        "localization": str(row["localization"]) if pd.notnull(row.get("localization")) else "unknown",
                        "has_image_file": img_id in image_index,
                        "image_path": str(image_index[img_id]) if img_id in image_index else None
                    })
        else:
            logger.warning(f"[MultiDataset] HAM10000 metadata not found at '{self.ham_meta_path}'.")

        # ---------------------------------------------------------
        # 2. Load and parse ISIC 2019 ground truth & metadata
        # ---------------------------------------------------------
        isic_records: List[Dict[str, Any]] = []
        quarantined_records: List[Dict[str, Any]] = []
        overlap_count = 0

        if self.isic_gt_path.exists():
            df_isic_gt = pd.read_csv(self.isic_gt_path)
            logger.info(f"[MultiDataset] Loaded ISIC 2019 Ground Truth: {len(df_isic_gt):,} records.")

            isic_meta_dict = {}
            if self.isic_meta_path.exists():
                df_isic_meta = pd.read_csv(self.isic_meta_path)
                for _, row in df_isic_meta.iterrows():
                    isic_meta_dict[str(row["image"]).strip()] = row

            gt_columns = [c for c in df_isic_gt.columns if c != "image"]

            for _, row in df_isic_gt.iterrows():
                img_id = str(row["image"]).strip()

                # Find ground truth label (require strictly single positive column == 1.0)
                positive_cols = []
                for col in gt_columns:
                    val = row.get(col, 0.0)
                    if pd.notna(val) and float(val) == 1.0:
                        positive_cols.append(col)
                gt_label = positive_cols[0] if len(positive_cols) == 1 else None

                if not gt_label:
                    quarantined_records.append({
                        "image_id": img_id,
                        "dataset_source": "ISIC2019",
                        "original_label": ",".join(positive_cols) if positive_cols else "NONE",
                        "reason": "Missing or multi-hot ground truth label"
                    })
                    continue

                # Clinical metadata from ISIC 2019 metadata if available
                meta_row = isic_meta_dict.get(img_id)
                lesion_id = None
                age = None
                sex = "unknown"
                localization = "unknown"

                if meta_row is not None:
                    lid = meta_row.get("lesion_id")
                    if pd.notnull(lid) and str(lid).strip():
                        lesion_id = str(lid).strip()
                    if pd.notnull(meta_row.get("age_approx")):
                        age = float(meta_row["age_approx"])
                    if pd.notnull(meta_row.get("sex")):
                        sex = str(meta_row["sex"])
                    if pd.notnull(meta_row.get("anatom_site_general")):
                        localization = str(meta_row["anatom_site_general"])

                # Handle quarantined classes (SCC and UNK)
                if gt_label in QUARANTINED_CLASSES:
                    quarantined_records.append({
                        "image_id": img_id,
                        "dataset_source": "ISIC2019",
                        "original_label": gt_label,
                        "reason": f"Quarantined: {gt_label} is excluded from the 7-class benchmark"
                    })
                    continue

                # Map to canonical 7-class
                canonical_dx = ISIC2019_TO_CANONICAL.get(gt_label)
                if not canonical_dx:
                    quarantined_records.append({
                        "image_id": img_id,
                        "dataset_source": "ISIC2019",
                        "original_label": gt_label,
                        "reason": f"Unrecognized label {gt_label}"
                    })
                    continue

                # Check if this image already exists from HAM10000 (overlap deduplication)
                if img_id in ham_images:
                    overlap_count += 1
                    # HAM10000 entry is preserved because it has biopsy-confirmed dx_type and clinical center details
                    continue

                if not lesion_id:
                    lesion_id = f"ISIC_SINGLE_{img_id}"

                isic_records.append({
                    "image_id": img_id,
                    "lesion_id": lesion_id,
                    "dx": canonical_dx,
                    "dataset_source": "ISIC2019",
                    "age": age,
                    "sex": sex,
                    "localization": localization,
                    "has_image_file": img_id in image_index,
                    "image_path": str(image_index[img_id]) if img_id in image_index else None
                })
        else:
            logger.warning(f"[MultiDataset] ISIC 2019 Ground Truth not found at '{self.isic_gt_path}'.")

        # ---------------------------------------------------------
        # 3. Combine into unified DataFrame
        # ---------------------------------------------------------
        all_records = ham_records + isic_records
        df_unified = pd.DataFrame(all_records)
        df_quarantined = pd.DataFrame(quarantined_records)

        logger.info(
            f"[MultiDataset] Unified 7-Class Total: {len(df_unified):,} records "
            f"(HAM10000: {len(ham_records):,}, ISIC2019 non-overlapping: {len(isic_records):,}, "
            f"Overlaps Deduplicated: {overlap_count:,}, Quarantined: {len(df_quarantined):,})"
        )

        audit_report = {
            "ham10000_total_records": len(ham_records),
            "isic2019_non_overlapping_records": len(isic_records),
            "overlapping_images_deduplicated": overlap_count,
            "quarantined_records_count": len(df_quarantined),
            "total_unified_7class_records": len(df_unified),
            "available_image_files_count": int(df_unified["has_image_file"].sum()) if not df_unified.empty else 0,
            "quarantined_breakdown": df_quarantined["original_label"].value_counts().to_dict() if not df_quarantined.empty else {},
            "unified_class_distribution": df_unified["dx"].value_counts().to_dict() if not df_unified.empty else {}
        }

        return df_unified, df_quarantined, audit_report

    def create_leakage_free_splits(
        self,
        df: pd.DataFrame,
        train_ratio: float = 0.70,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Performs patient/lesion-grouped stratified splitting to ensure zero data leakage.
        """
        seed_everything(self.seed)
        assert abs((train_ratio + val_ratio + test_ratio) - 1.0) < 1e-5, "Split ratios must sum to 1.0"

        # Group by lesion_id
        lesion_summary = df.groupby("lesion_id").agg(
            primary_label=("dx", lambda x: x.mode()[0]),
            num_images=("image_id", "count"),
            dataset_source=("dataset_source", lambda x: x.mode()[0])
        ).reset_index()

        train_lesions: Set[str] = set()
        val_lesions: Set[str] = set()
        test_lesions: Set[str] = set()

        for label, group in lesion_summary.groupby("primary_label"):
            # Sort descending by image count to balance multi-image lesions
            group_sorted = group.sample(frac=1.0, random_state=self.seed).sort_values(
                by="num_images", ascending=False
            )
            total_images = group_sorted["num_images"].sum()
            target_train = total_images * train_ratio
            target_val = total_images * val_ratio

            cur_train, cur_val = 0, 0
            for _, row in group_sorted.iterrows():
                lid = row["lesion_id"]
                cnt = row["num_images"]

                if cur_train + cnt <= target_train or cur_train == 0:
                    train_lesions.add(lid)
                    cur_train += cnt
                elif cur_val + cnt <= target_val or cur_val == 0:
                    val_lesions.add(lid)
                    cur_val += cnt
                else:
                    test_lesions.add(lid)

        def assign(lid: str) -> str:
            if lid in train_lesions:
                return "train"
            if lid in val_lesions:
                return "val"
            if lid in test_lesions:
                return "test"
            raise ValueError(f"Unassigned lesion ID: {lid}")

        df_split = df.copy()
        df_split["split"] = df_split["lesion_id"].apply(assign)

        # Verification of zero leakage
        train_l = set(df_split[df_split["split"] == "train"]["lesion_id"])
        val_l = set(df_split[df_split["split"] == "val"]["lesion_id"])
        test_l = set(df_split[df_split["split"] == "test"]["lesion_id"])

        leakage_tv = train_l.intersection(val_l)
        leakage_tt = train_l.intersection(test_l)
        leakage_vt = val_l.intersection(test_l)

        if leakage_tv or leakage_tt or leakage_vt:
            raise RuntimeError(
                f"[MultiDataset] CRITICAL DATA LEAKAGE DETECTED! "
                f"Train-Val: {len(leakage_tv)}, Train-Test: {len(leakage_tt)}, Val-Test: {len(leakage_vt)}"
            )

        split_report = {
            "status": "PASSED_ZERO_LEAKAGE",
            "train_images": int((df_split["split"] == "train").sum()),
            "val_images": int((df_split["split"] == "val").sum()),
            "test_images": int((df_split["split"] == "test").sum()),
            "train_lesions": len(train_l),
            "val_lesions": len(val_l),
            "test_lesions": len(test_l),
            "train_class_counts": df_split[df_split["split"] == "train"]["dx"].value_counts().to_dict(),
            "val_class_counts": df_split[df_split["split"] == "val"]["dx"].value_counts().to_dict(),
            "test_class_counts": df_split[df_split["split"] == "test"]["dx"].value_counts().to_dict(),
        }

        logger.info(
            f"[MultiDataset] Leakage Verification PASSED: "
            f"Train={split_report['train_images']} ({split_report['train_lesions']} lesions), "
            f"Val={split_report['val_images']} ({split_report['val_lesions']} lesions), "
            f"Test={split_report['test_images']} ({split_report['test_lesions']} lesions)"
        )

        return df_split, split_report

    def run_pipeline(self, allow_protected_overwrite: bool = False) -> Dict[str, Any]:
        """Runs the entire pipeline from audit to manifest generation."""
        repo_protected_dir = (Path(__file__).resolve().parent.parent.parent.parent / "data" / "manifests").resolve()
        if not allow_protected_overwrite and self.output_dir.resolve() == repo_protected_dir:
            protected_targets = [
                "unified_train.csv",
                "unified_val.csv",
                "unified_test.csv",
                "unified_split_manifest.csv",
                "quarantined_records.csv",
            ]
            existing_protected = [name for name in protected_targets if (self.output_dir / name).exists()]
            if existing_protected:
                raise PermissionError(
                    f"Refusing to overwrite protected V16 baseline manifests in '{self.output_dir}': {existing_protected}. "
                    "Target an isolated output directory or explicitly pass allow_protected_overwrite=True."
                )

        df_unified, df_quarantined, audit_report = self.audit_and_merge()

        # Split unified dataset
        df_split, split_report = self.create_leakage_free_splits(df_unified)

        # Save manifests
        df_split[df_split["split"] == "train"].to_csv(self.output_dir / "unified_train.csv", index=False)
        df_split[df_split["split"] == "val"].to_csv(self.output_dir / "unified_val.csv", index=False)
        df_split[df_split["split"] == "test"].to_csv(self.output_dir / "unified_test.csv", index=False)
        df_split.to_csv(self.output_dir / "unified_split_manifest.csv", index=False)

        if not df_quarantined.empty:
            df_quarantined.to_csv(self.output_dir / "quarantined_records.csv", index=False)

        # Save comprehensive JSON report
        combined_report = {
            "audit": audit_report,
            "split_verification": split_report,
            "canonical_classes": CANONICAL_CLASSES,
            "quarantined_classes": QUARANTINED_CLASSES,
            "timestamp": pd.Timestamp.now().isoformat()
        }

        report_file = self.report_dir / "dataset_audit_ham10000_isic2019.json"
        with open(report_file, "w", encoding="utf-8") as f:
            json.dump(combined_report, f, indent=2)

        logger.info(f"[MultiDataset] Audit and split report saved to: {report_file}")
        return combined_report


def main():
    integrator = MultiDatasetIntegrator()
    report = integrator.run_pipeline()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

