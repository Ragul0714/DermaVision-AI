import json
from pathlib import Path
from typing import Dict, List, Set, Any, Optional, Tuple
import pandas as pd
from dermavision.config import DataConfig
from dermavision.data.indexing import ImageIndexer
from dermavision.logging_config import logger

class DatasetValidationError(Exception):
    """Raised when dataset integrity validation fails in strict mode."""
    pass

class DatasetValidator:
    """Validates metadata structure, label integrity, image resolution, and consistency."""

    def __init__(self, config: DataConfig):
        self.config = config
        self.indexer = ImageIndexer(
            image_dirs=config.dataset.image_dirs,
            supported_formats=config.schema_.supported_formats
        )
        self.canonical_classes = set(config.classes.canonical_order)

    def validate(self, strict: bool = False, verify_image_bytes: bool = True) -> Dict[str, Any]:
        """Runs the complete dataset validation suite and returns a detailed audit dictionary."""
        metadata_path = self.config.dataset.raw_dir / self.config.dataset.metadata_filename
        if not metadata_path.exists():
            raise DatasetValidationError(
                f"Metadata file not found at '{metadata_path.resolve()}'. "
                "Ensure the dataset is located in the configured directory."
            )

        # 1. Read metadata
        try:
            df = pd.read_csv(metadata_path)
        except Exception as e:
            raise DatasetValidationError(f"Failed to parse metadata CSV '{metadata_path}': {e}") from e

        report: Dict[str, Any] = {
            "metadata_file": str(metadata_path.resolve()),
            "total_metadata_rows": len(df),
            "errors": [],
            "warnings": [],
            "statistics": {}
        }

        # 2. Check required columns
        req_cols = [
            self.config.schema_.image_id_col,
            self.config.schema_.lesion_id_col,
            self.config.schema_.label_col
        ]
        missing_cols = [c for c in req_cols if c not in df.columns]
        if missing_cols:
            msg = f"Missing required columns in metadata: {missing_cols}. Expected columns: {req_cols}"
            report["errors"].append(msg)
            report["status"] = "FAILED"
            if strict:
                raise DatasetValidationError(msg)
            return report

        # 3. Check for null values in required columns
        null_counts = df[req_cols].isnull().sum().to_dict()
        for col, count in null_counts.items():
            if count > 0:
                report["errors"].append(f"Column '{col}' has {count} missing/null values.")

        # 4. Check for duplicate image_ids in metadata
        img_col = self.config.schema_.image_id_col
        dup_images = df[df.duplicated(subset=[img_col], keep=False)][img_col].tolist()
        if dup_images:
            report["errors"].append(f"Found {len(set(dup_images))} duplicate {img_col} values in metadata.")

        # 5. Check labels against canonical classes
        label_col = self.config.schema_.label_col
        unique_labels = set(df[label_col].dropna().unique())
        invalid_labels = unique_labels - self.canonical_classes
        if invalid_labels:
            report["errors"].append(
                f"Metadata contains unrecognized disease labels: {sorted(list(invalid_labels))}. "
                f"Canonical classes are: {sorted(list(self.canonical_classes))}."
            )

        # 6. Check for conflicting labels for the same lesion_id
        lesion_col = self.config.schema_.lesion_id_col
        lesion_dx_map = df.groupby(lesion_col)[label_col].nunique()
        conflicting_lesions = lesion_dx_map[lesion_dx_map > 1].index.tolist()
        if conflicting_lesions:
            report["warnings"].append(
                f"Found {len(conflicting_lesions)} lesions with conflicting diagnostic labels across images. "
                f"Examples: {conflicting_lesions[:5]}"
            )

        # 7. Scan image directories and match against metadata
        image_map = self.indexer.build_index()
        metadata_image_ids = set(df[img_col].dropna())
        indexed_image_ids = set(image_map.keys())

        missing_images = metadata_image_ids - indexed_image_ids
        unindexed_images = indexed_image_ids - metadata_image_ids

        report["missing_image_files"] = len(missing_images)
        report["unindexed_image_files"] = len(unindexed_images)

        if missing_images:
            report["errors"].append(
                f"{len(missing_images)} images listed in metadata do not exist in the image directories."
            )

        # 8. Check for unreadable/corrupted files if requested
        corrupt_images = []
        if verify_image_bytes and not missing_images:
            for img_id in list(metadata_image_ids)[:500]:  # audit sample or full
                file_path = image_map[img_id]
                valid, err = ImageIndexer.verify_image(file_path)
                if not valid:
                    corrupt_images.append({"image_id": img_id, "file": str(file_path), "error": err})

        report["corrupt_image_files"] = len(corrupt_images)
        if corrupt_images:
            report["errors"].append(f"Detected {len(corrupt_images)} corrupt or unreadable image files.")

        # 9. Compute class and lesion distributions
        class_counts = df[label_col].value_counts().to_dict()
        lesion_counts = df.groupby(label_col)[lesion_col].nunique().to_dict()

        report["statistics"] = {
            "total_images": len(df),
            "total_unique_lesions": df[lesion_col].nunique(),
            "class_distribution_images": class_counts,
            "class_distribution_lesions": lesion_counts,
        }

        # 10. Generate status and write reports
        is_valid = len(report["errors"]) == 0
        report["status"] = "PASSED" if is_valid else "FAILED"

        self._save_reports(report)

        if strict and not is_valid:
            error_details = "\n - ".join(report["errors"])
            raise DatasetValidationError(f"Dataset integrity validation failed with errors:\n - {error_details}")

        return report

    def validate_unified_manifests(self, strict: bool = False, max_image_check: int = 100) -> Dict[str, Any]:
        """
        Validates the canonical unified manifests (unified_train.csv, unified_val.csv, unified_test.csv).
        Enforces 6 pre-flight gates: canonical presence, 7-class taxonomy, zero unsupported classes,
        physical image existence, zero cross-split exact duplicates, and zero lesion leakage.
        """
        from dermavision.data.integrity import IntegrityGatekeeper, IntegrityError
        gatekeeper = IntegrityGatekeeper(
            manifest_dir=self.config.dataset.manifest_dir,
            canonical_classes=self.config.classes.canonical_order,
            class_mapping=self.config.classes.mapping
        )
        try:
            summary = gatekeeper.run_preflight_checks(
                config_order=self.config.classes.canonical_order,
                config_mapping=self.config.classes.mapping,
                max_image_check=max_image_check
            )
            return summary
        except IntegrityError as e:
            if strict:
                raise DatasetValidationError(f"Unified manifest validation failed: {e}") from e
            return {"status": "FAILED", "error": str(e)}

    def _save_reports(self, report: Dict[str, Any]) -> None:
        """Saves JSON and human-readable validation reports."""
        out_dir = self.config.dataset.report_dir
        out_dir.mkdir(parents=True, exist_ok=True)

        # JSON report
        json_path = out_dir / "dataset_validation_report.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

        # Human-readable text report
        txt_path = out_dir / "dataset_validation_report.txt"
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write("=" * 70 + "\n")
            f.write(f" DERMAVISION AI — DATASET VALIDATION REPORT ({report['status']})\n")
            f.write("=" * 70 + "\n\n")
            f.write(f"Metadata File: {report['metadata_file']}\n")
            f.write(f"Total Rows:    {report['total_metadata_rows']}\n")
            f.write(f"Unique Lesions:{report['statistics'].get('total_unique_lesions', 'N/A')}\n\n")

            f.write("--- CLASS DISTRIBUTION (IMAGES vs LESIONS) ---\n")
            img_dist = report["statistics"].get("class_distribution_images", {})
            les_dist = report["statistics"].get("class_distribution_lesions", {})
            for c in sorted(list(self.canonical_classes)):
                f.write(f"  {c:<8}: {img_dist.get(c, 0):>6} images | {les_dist.get(c, 0):>6} lesions\n")

            f.write("\n--- INTEGRITY CHECKS ---\n")
            f.write(f"Missing Image Files: {report.get('missing_image_files', 0)}\n")
            f.write(f"Corrupt Files:       {report.get('corrupt_image_files', 0)}\n")

            if report["errors"]:
                f.write("\n[ERRORS DETECTED]:\n")
                for err in report["errors"]:
                    f.write(f"  [!] {err}\n")

            if report["warnings"]:
                f.write("\n[WARNINGS]:\n")
                for w in report["warnings"]:
                    f.write(f"  [*] {w}\n")

            f.write("\n" + "=" * 70 + "\n")

        logger.info(f"Saved dataset validation reports to '{out_dir}'. Status: {report['status']}")

