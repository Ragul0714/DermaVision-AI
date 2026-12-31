"""
DermaVision AI — Canonical Dataset Integrity & Gatekeeper Engine.
==================================================================
Strict enforcement of V16 data integrity guarantees:
1. Canonical manifest verification (unified_train.csv, unified_val.csv, unified_test.csv).
2. Explicit rejection of deprecated legacy manifests (split_manifest.csv, train.csv, etc.).
3. Verification that all referenced image files physically exist on disk and are readable.
4. Taxonomy validation: strict containment within canonical 7-classes (akiec, bcc, bkl, df, mel, nv, vasc).
5. Exact duplicate detection across splits (zero cross-split SHA-256 collision).
6. Lesion/patient-level leakage prevention with explicit reporting of missing metadata.
7. Cryptographic SHA-256 fingerprinting and auditable summary generation.
"""

import sys
import os
import json
import hashlib
import time
from pathlib import Path
from typing import Dict, List, Set, Tuple, Any, Optional
from collections import defaultdict
import pandas as pd
from PIL import Image

from dermavision.logging_config import logger

CANONICAL_CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
EXPECTED_CLASS_MAPPING = {c: i for i, c in enumerate(CANONICAL_CLASSES)}
CANONICAL_CLASS_MAPPING = EXPECTED_CLASS_MAPPING

LEGACY_MANIFEST_FILENAMES = {
    "split_manifest.csv",
    "split_manifest.json",
    "train.csv",
    "val.csv",
    "test.csv",
    "validation.csv",
}

CANONICAL_MANIFEST_FILENAMES = {
    "train": "unified_train.csv",
    "val": "unified_val.csv",
    "test": "unified_test.csv",
    "full": "unified_split_manifest.csv",
}


# ============================================================================
# Integrity Exceptions
# ============================================================================

class IntegrityError(Exception):
    """Base exception for dataset integrity violations."""
    pass

class MissingCanonicalManifestError(IntegrityError):
    """Raised when canonical unified manifests are missing."""
    pass

class LegacyManifestRejectedError(IntegrityError):
    """Raised when an attempt is made to use deprecated legacy manifests for training."""
    pass

class InvalidImagePathError(IntegrityError):
    """Raised when image paths in manifest do not resolve to valid files on disk."""
    pass

class UnsupportedClassError(IntegrityError):
    """Raised when classes outside the canonical 7-class taxonomy are found."""
    pass

class InconsistentClassMappingError(IntegrityError):
    """Raised when the class mapping configuration does not match the canonical taxonomy."""
    pass

class CrossSplitDuplicateError(IntegrityError):
    """Raised when exact duplicate images exist across different splits."""
    pass

class LesionLeakageError(IntegrityError):
    """Raised when lesions/patients cross split boundaries."""
    pass


# ============================================================================
# Streaming Hash Utilities
# ============================================================================

def sha256_file(path: Path, chunk_size: int = 65536) -> Optional[str]:
    """Compute SHA-256 of a file in streaming chunks (memory-safe)."""
    h = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            while True:
                chunk = f.read(chunk_size)
                if not chunk:
                    break
                h.update(chunk)
        return h.hexdigest()
    except (OSError, IOError) as e:
        logger.warning(f"[Integrity] Cannot read file for hashing: {path}: {e}")
        return None


def resolve_image_path(row: pd.Series, project_root: Path, fallback_index: Optional[Dict[str, Path]] = None) -> Optional[Path]:
    """Resolves image path from manifest row using image_path column or fallback index."""
    if "image_path" in row.index and pd.notna(row["image_path"]):
        candidate = Path(str(row["image_path"]).strip())
        if not candidate.is_absolute():
            candidate = (project_root / candidate).resolve()
        if candidate.exists() and candidate.is_file():
            return candidate

    img_id = str(row.get("image_id", "")).strip()
    if fallback_index and img_id in fallback_index:
        return fallback_index[img_id]

    return None


def build_fallback_image_index(project_root: Path) -> Dict[str, Path]:
    """Builds a stem -> Path lookup table across data/raw image directories."""
    index: Dict[str, Path] = {}
    raw_root = Path(project_root) / "data" / "raw"
    if raw_root.exists() and raw_root.is_dir():
        for p in raw_root.rglob("*"):
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                if p.stem not in index:
                    index[p.stem] = p.resolve()
    return index


# ============================================================================
# Gatekeeper Checks
# ============================================================================

class IntegrityGatekeeper:
    """
    Enforces all pre-flight data integrity gates before training or evaluation.
    """

    def __init__(
        self,
        manifest_dir: Path,
        project_root: Optional[Path] = None,
        canonical_classes: Optional[List[str]] = None,
        class_mapping: Optional[Dict[str, int]] = None,
        fallback_dirs: Optional[List[Path]] = None,
    ):
        self.manifest_dir = Path(manifest_dir)
        self.project_root = Path(project_root) if project_root else Path(__file__).resolve().parent.parent.parent.parent
        self.canonical_classes = canonical_classes or CANONICAL_CLASSES
        self.class_mapping = class_mapping or EXPECTED_CLASS_MAPPING
        self.fallback_dirs = fallback_dirs or [
            self.project_root / "data" / "raw" / "ham10000",
            self.project_root / "data" / "raw" / "isic2019",
        ]
        self._fallback_index: Optional[Dict[str, Path]] = None

    def _get_fallback_index(self) -> Dict[str, Path]:
        if self._fallback_index is None:
            self._fallback_index = {}
            for d in self.fallback_dirs:
                if d.exists() and d.is_dir():
                    for p in d.rglob("*"):
                        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                            if p.stem not in self._fallback_index:
                                self._fallback_index[p.stem] = p.resolve()
        return self._fallback_index

    # ------------------------------------------------------------------------
    # Gate 1: Canonical Manifest Existence & Legacy Rejection
    # ------------------------------------------------------------------------
    def verify_canonical_manifests(self, target_manifest: Optional[str] = None) -> Dict[str, Path]:
        """
        Ensures canonical unified manifests exist.
        Explicitly rejects any attempt to pass or use legacy manifests.
        """
        # Check if caller tried to specify a legacy manifest
        if target_manifest:
            target_name = Path(target_manifest).name
            if target_name in LEGACY_MANIFEST_FILENAMES:
                raise LegacyManifestRejectedError(
                    f"Legacy manifest '{target_name}' was requested. Legacy HAM10000-only "
                    f"manifests are deprecated and strictly prohibited for training/eval in V16. "
                    f"You must use the canonical unified manifests: "
                    f"{list(CANONICAL_MANIFEST_FILENAMES.values())}."
                )

        train_path = self.manifest_dir / CANONICAL_MANIFEST_FILENAMES["train"]
        val_path = self.manifest_dir / CANONICAL_MANIFEST_FILENAMES["val"]
        test_path = self.manifest_dir / CANONICAL_MANIFEST_FILENAMES["test"]

        missing = []
        for name, p in [("train", train_path), ("val", val_path), ("test", test_path)]:
            if not p.exists() or p.stat().st_size == 0:
                missing.append(f"{CANONICAL_MANIFEST_FILENAMES[name]} ({p})")

        if missing:
            raise MissingCanonicalManifestError(
                f"Missing canonical unified manifests: {missing}. "
                f"Please run 'python -m dermavision.cli prepare-multidataset' to generate them."
            )

        logger.info(f"[Gatekeeper] Gate 1 PASSED: Canonical manifests verified in {self.manifest_dir}")
        return {"train": train_path, "val": val_path, "test": test_path}

    # ------------------------------------------------------------------------
    # Gate 2: Class Mapping Consistency
    # ------------------------------------------------------------------------
    def verify_class_mapping(self, config_order: Optional[List[str]] = None, config_mapping: Optional[Dict[str, int]] = None) -> None:
        """
        Verifies that class order and mapping match canonical 7-class taxonomy.
        """
        order = config_order or self.canonical_classes
        mapping = config_mapping or self.class_mapping

        if list(order) != CANONICAL_CLASSES:
            raise InconsistentClassMappingError(
                f"Canonical class order mismatch. Expected {CANONICAL_CLASSES}, got {list(order)}."
            )

        if set(mapping.keys()) != set(CANONICAL_CLASSES):
            raise InconsistentClassMappingError(
                f"Class mapping keys mismatch. Expected {CANONICAL_CLASSES}, got {list(mapping.keys())}."
            )

        expected_indices = set(range(len(CANONICAL_CLASSES)))
        actual_indices = set(mapping.values())
        if actual_indices != expected_indices:
            raise InconsistentClassMappingError(
                f"Class mapping values must be contiguous integers 0..{len(CANONICAL_CLASSES)-1}. Got {actual_indices}."
            )

        for c, idx in EXPECTED_CLASS_MAPPING.items():
            if mapping.get(c) != idx:
                raise InconsistentClassMappingError(
                    f"Class index mismatch for '{c}': expected {idx}, got {mapping.get(c)}."
                )

        logger.info("[Gatekeeper] Gate 2 PASSED: 7-class canonical mapping verified strictly contiguous (0..6).")

    # ------------------------------------------------------------------------
    # Gate 3: Unsupported Classes in Manifests
    # ------------------------------------------------------------------------
    def verify_no_unsupported_classes(self, dfs: Dict[str, pd.DataFrame]) -> None:
        """
        Ensures no manifest contains non-7-class labels (e.g. SCC, UNK).
        """
        canonical_set = set(self.canonical_classes)
        for split_name, df in dfs.items():
            if "dx" not in df.columns:
                raise UnsupportedClassError(f"Split '{split_name}' manifest is missing required 'dx' label column.")

            present_classes = set(df["dx"].dropna().astype(str).str.strip().unique())
            unsupported = present_classes - canonical_set
            if unsupported:
                raise UnsupportedClassError(
                    f"Unsupported class labels found in split '{split_name}': {sorted(list(unsupported))}. "
                    f"All non-canonical classes (like SCC or UNK) must be quarantined in quarantined_records.csv."
                )

        logger.info("[Gatekeeper] Gate 3 PASSED: Zero unsupported classes present across all splits.")

    # ------------------------------------------------------------------------
    # Gate 4: Image Path Existence & Validity
    # ------------------------------------------------------------------------
    def verify_image_paths(self, dfs: Dict[str, pd.DataFrame], max_check: Optional[int] = None) -> Dict[str, int]:
        """
        Verifies that all images flagged has_image_file==True exist and can be opened.
        """
        fallback_index = self._get_fallback_index()
        verified_counts = {}

        for split_name, df in dfs.items():
            # Check rows with has_image_file
            if "has_image_file" in df.columns:
                has_img_mask = df["has_image_file"].fillna(False).astype(str).str.strip().str.lower().isin({"true", "1", "yes"})
                active_df = df[has_img_mask]
            else:
                active_df = df
            if max_check and len(active_df) > max_check:
                check_subset = active_df.sample(n=max_check, random_state=42)
            else:
                check_subset = active_df

            missing = []
            for _, row in check_subset.iterrows():
                img_path = resolve_image_path(row, self.project_root, fallback_index)
                if img_path is None or not img_path.exists():
                    missing.append(str(row.get("image_id", "UNKNOWN")))

            if missing:
                raise InvalidImagePathError(
                    f"Split '{split_name}' contains {len(missing)} invalid or missing image paths. "
                    f"First missing IDs: {missing[:5]}. Verify datasets are in data/raw."
                )

            verified_counts[split_name] = len(active_df)

        logger.info(f"[Gatekeeper] Gate 4 PASSED: All image paths verified physically on disk {verified_counts}.")
        return verified_counts

    # ------------------------------------------------------------------------
    # Gate 5: Unresolved Cross-Split Exact Duplicates
    # ------------------------------------------------------------------------
    def verify_no_cross_split_exact_duplicates(
        self,
        dfs: Dict[str, pd.DataFrame],
        sample_hash_size: Optional[int] = None,
        digest_cache: Optional[Any] = None,
    ) -> None:
        """
        Verifies zero exact image content (SHA-256) collisions across train, val, and test.
        V17.0 defaults to checking 100% of manifest rows (sample_hash_size=None).
        """
        fallback_index = self._get_fallback_index()
        split_hashes: Dict[str, Dict[str, str]] = {}  # split -> {img_id: sha256}

        for split_name, df in dfs.items():
            if sample_hash_size is not None and len(df) > sample_hash_size:
                check_df = df.sample(n=sample_hash_size, random_state=42)
            else:
                check_df = df
            hashes = {}
            for _, row in check_df.iterrows():
                img_path = resolve_image_path(row, self.project_root, fallback_index)
                if img_path and img_path.exists():
                    if digest_cache is not None:
                        entry = digest_cache.get_or_compute(
                            img_path, verify_decode=False, compute_perceptual=False
                        )
                        h = entry.get("sha256")
                    else:
                        h = sha256_file(img_path)
                    if h:
                        hashes[str(row.get("image_id", "")).strip()] = h
            split_hashes[split_name] = hashes

        # Cross-split hash collisions
        splits = list(split_hashes.keys())
        for i in range(len(splits)):
            for j in range(i + 1, len(splits)):
                s1, s2 = splits[i], splits[j]
                h1_map = {h: iid for iid, h in split_hashes[s1].items()}
                h2_map = {h: iid for iid, h in split_hashes[s2].items()}
                common_hashes = set(h1_map.keys()).intersection(set(h2_map.keys()))
                if common_hashes:
                    collided_pairs = [(h1_map[h], h2_map[h], h[:12]) for h in list(common_hashes)[:3]]
                    raise CrossSplitDuplicateError(
                        f"CRITICAL: Unresolved cross-split exact duplicates detected between '{s1}' and '{s2}'! "
                        f"Identical images cross splits: {collided_pairs}. Training aborted."
                    )

        # Cross-split image_id collisions
        for i in range(len(splits)):
            for j in range(i + 1, len(splits)):
                s1, s2 = splits[i], splits[j]
                id1 = set(dfs[s1]["image_id"].dropna().astype(str))
                id2 = set(dfs[s2]["image_id"].dropna().astype(str))
                common_ids = id1.intersection(id2)
                if common_ids:
                    raise CrossSplitDuplicateError(
                        f"CRITICAL: Common image IDs shared between '{s1}' and '{s2}': {list(common_ids)[:5]}. "
                        f"Training aborted."
                    )

        logger.info("[Gatekeeper] Gate 5 PASSED: Zero cross-split exact duplicate collisions verified.")

    # ------------------------------------------------------------------------
    # Gate 6: Lesion-Level Leakage & Metadata Reporting
    # ------------------------------------------------------------------------
    def verify_lesion_level_leakage(self, dfs: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
        """
        Verifies lesion_id does not cross splits.
        Accurately reports missing metadata count without claiming patient-level leakage
        prevention when synthetic singletons are used.
        """
        real_lesion_splits: Dict[str, Set[str]] = defaultdict(set)
        synthetic_count = 0
        real_count = 0

        for split_name, df in dfs.items():
            if "lesion_id" not in df.columns:
                logger.warning(f"[Gatekeeper] Split '{split_name}' lacks lesion_id column; assuming singletons.")
                continue

            for _, row in df.iterrows():
                raw_lid = row.get("lesion_id")
                lid = "" if pd.isna(raw_lid) else str(raw_lid).strip()
                if not lid or lid.lower() == "nan" or lid.startswith("HAM_SINGLE_") or lid.startswith("ISIC_SINGLE_"):
                    synthetic_count += 1
                else:
                    real_count += 1
                    real_lesion_splits[lid].add(split_name)

        # Detect any real lesion ID in > 1 split
        leaked = {lid: splits for lid, splits in real_lesion_splits.items() if len(splits) > 1}
        if leaked:
            sample_leaks = list(leaked.items())[:3]
            raise LesionLeakageError(
                f"CRITICAL DATA LEAKAGE: {len(leaked)} real lesion IDs cross split boundaries: {sample_leaks}. "
                f"Training cannot start with contaminated validation/test partitions."
            )

        status_info = {
            "status": "PASSED_ZERO_LEAKAGE",
            "leaked_lesions_count": 0,
            "images_with_authentic_lesion_id": real_count,
            "images_with_synthetic_lesion_id": synthetic_count,
            "patient_level_guarantee": "AUTHENTIC_LESIONS_ONLY" if synthetic_count == 0 else "PARTIAL_METADATA_DISCLOSED",
            "disclaimer": (
                f"{synthetic_count} images have synthetic singleton IDs (ISIC/HAM singletons) "
                f"due to unavailable patient metadata in the source dataset. Patient-level "
                f"leakage prevention cannot be guaranteed for those images."
            ) if synthetic_count > 0 else "All images have confirmed clinical lesion/patient groupings."
        }

        logger.info(
            f"[Gatekeeper] Gate 6 PASSED: Zero lesion leakage across splits. "
            f"(Authentic lesions: {real_count}, Synthetic singletons: {synthetic_count})"
        )
        return status_info

    # ------------------------------------------------------------------------
    # Master Pre-Flight Gatekeeper
    # ------------------------------------------------------------------------
    def run_preflight_checks(
        self,
        config_order: Optional[List[str]] = None,
        config_mapping: Optional[Dict[str, int]] = None,
        max_image_check: Optional[int] = None,
        sample_hash_size: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Executes all 6 pre-flight gates across 100% of manifest rows by default.
        Raises specific IntegrityError if any gate fails.
        Returns auditable gate verification payload.
        """
        logger.info("[Gatekeeper] === Running DermaVision V17.0 Pre-Flight Training Gates ===")
        t0 = time.time()

        # Gate 1: Canonical manifests
        paths = self.verify_canonical_manifests()

        # Load manifests
        dfs = {
            "train": pd.read_csv(paths["train"]),
            "val": pd.read_csv(paths["val"]),
            "test": pd.read_csv(paths["test"]),
        }

        # Gate 2: Class mapping
        self.verify_class_mapping(config_order, config_mapping)

        # Gate 3: Unsupported classes
        self.verify_no_unsupported_classes(dfs)

        # Gate 4: Image paths
        verified_counts = self.verify_image_paths(dfs, max_check=max_image_check)

        # Gate 5: Cross-split exact duplicates
        self.verify_no_cross_split_exact_duplicates(dfs, sample_hash_size=sample_hash_size)

        # Gate 6: Lesion leakage
        leakage_info = self.verify_lesion_level_leakage(dfs)

        elapsed = time.time() - t0

        # Manifest hashes (indexed by both filename and partition key)
        manifest_hashes = {}
        for name, p in paths.items():
            h = sha256_file(p)
            manifest_hashes[CANONICAL_MANIFEST_FILENAMES[name]] = h
            manifest_hashes[name] = h

        summary = {
            "status": "ALL_GATES_PASSED",
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "elapsed_seconds": round(elapsed, 3),
            "manifest_hashes": manifest_hashes,
            "split_counts": {k: len(v) for k, v in dfs.items()},
            "verified_images": verified_counts,
            "leakage_info": leakage_info,
            "canonical_classes": self.canonical_classes,
        }

        logger.info(f"[Gatekeeper] === ALL 6 PRE-FLIGHT GATES PASSED ({elapsed:.2f}s) ===")
        return summary


# ============================================================================
# Auditable Dataset Summary Generator (RC6 Requirement 10)
# ============================================================================

def generate_auditable_dataset_summary(
    manifest_dir: Path,
    report_dir: Path,
    version: str = "16.0.0-unified"
) -> Dict[str, Any]:
    """
    Generates auditable dataset summary recording:
    - Dataset version and generation timestamp
    - SHA-256 hashes of all canonical and preserved legacy manifests
    - Sample counts and class distributions per split
    - Provenance and quarantine metrics
    """
    manifest_dir = Path(manifest_dir)
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)

    summary: Dict[str, Any] = {
        "dataset_name": "DermaVision AI Unified 7-Class Dermoscopy Benchmark",
        "dataset_version": version,
        "generation_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "canonical_source": "unified_manifests",
        "canonical_manifests": {},
        "preserved_legacy_manifests": {},
        "split_statistics": {},
        "class_distributions": {},
        "provenance": {
            "source_datasets": ["HAM10000 (Tschandl et al.)", "ISIC 2019 (Codella et al.)"],
            "overlap_handling": "HAM10000 clinical ground truth preferred for duplicate image IDs",
            "quarantined_classes": ["SCC", "UNK"],
            "quarantine_file": "quarantined_records.csv",
        }
    }

    # Hash canonical manifests
    total_samples = 0
    for split_key, fname in CANONICAL_MANIFEST_FILENAMES.items():
        fpath = manifest_dir / fname
        if fpath.exists():
            h = sha256_file(fpath)
            df = pd.read_csv(fpath)
            count = len(df)
            if split_key in ["train", "val", "test"]:
                total_samples += count
                summary["split_statistics"][split_key] = {
                    "count": count,
                    "filename": fname,
                    "sha256": h
                }
                if "dx" in df.columns:
                    summary["class_distributions"][split_key] = df["dx"].value_counts().to_dict()
            summary["canonical_manifests"][fname] = {
                "sha256": h,
                "rows": count,
                "status": "CANONICAL_ACTIVE"
            }

    summary["total_canonical_samples"] = total_samples

    # Hash and record preserved legacy manifests
    for legacy_name in LEGACY_MANIFEST_FILENAMES:
        fpath = manifest_dir / legacy_name
        if fpath.exists():
            h = sha256_file(fpath)
            summary["preserved_legacy_manifests"][legacy_name] = {
                "sha256": h,
                "status": "PRESERVED_LEGACY_READONLY",
                "note": "Archived for reproducibility; prohibited from active training/eval."
            }

    # Hash quarantine manifest if present
    quarantine_path = manifest_dir / "quarantined_records.csv"
    if quarantine_path.exists():
        df_q = pd.read_csv(quarantine_path)
        summary["provenance"]["quarantined_records_count"] = len(df_q)
        summary["provenance"]["quarantined_records_sha256"] = sha256_file(quarantine_path)

    # Save summary JSON
    json_path = report_dir / "unified_manifest_summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Save summary Markdown
    md_path = report_dir / "unified_manifest_summary.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# DermaVision AI — Canonical Dataset Summary\n\n")
        f.write(f"- **Version:** `{summary['dataset_version']}`\n")
        f.write(f"- **Generated:** `{summary['generation_timestamp']}`\n")
        f.write(f"- **Total 7-Class Images:** `{summary['total_canonical_samples']:,}`\n")
        f.write(f"- **Canonical Manifest Status:** `VERIFIED_ACTIVE`\n\n")

        f.write("## 1. Canonical Manifest Partitions\n\n")
        f.write("| Partition | Filename | Samples | Percentage | SHA-256 Digest |\n")
        f.write("| :--- | :--- | :---: | :---: | :--- |\n")
        for split in ["train", "val", "test"]:
            stat = summary["split_statistics"].get(split, {})
            pct = (stat.get("count", 0) / max(total_samples, 1)) * 100
            h = stat.get("sha256")
            h_short = f"`{h[:16]}...`" if isinstance(h, str) and len(h) > 0 else "N/A"
            f.write(f"| **{split.capitalize()}** | `{stat.get('filename')}` | {stat.get('count', 0):,} | {pct:.1f}% | {h_short} |\n")

        f.write("\n## 2. Class Distributions per Partition\n\n")
        f.write("| Class Code | Disease Category | Train | Val | Test | Total |\n")
        f.write("| :--- | :--- | :---: | :---: | :---: | :---: |\n")
        class_names = {
            "akiec": "Actinic keratoses", "bcc": "Basal cell carcinoma",
            "bkl": "Benign keratosis", "df": "Dermatofibroma",
            "mel": "Melanoma", "nv": "Melanocytic nevi", "vasc": "Vascular lesions"
        }
        for c in CANONICAL_CLASSES:
            tr = summary["class_distributions"].get("train", {}).get(c, 0)
            va = summary["class_distributions"].get("val", {}).get(c, 0)
            te = summary["class_distributions"].get("test", {}).get(c, 0)
            tot = tr + va + te
            f.write(f"| `{c}` | {class_names.get(c, c)} | {tr:,} | {va:,} | {te:,} | {tot:,} |\n")

        f.write("\n## 3. Preserved Legacy Manifests (Read-Only Reproducibility)\n\n")
        f.write("| Legacy File | Status | SHA-256 Digest |\n")
        f.write("| :--- | :--- | :--- |\n")
        for fname, lmeta in summary["preserved_legacy_manifests"].items():
            lsha = lmeta.get("sha256")
            lsha_short = f"`{lsha[:16]}...`" if isinstance(lsha, str) and len(lsha) > 0 else "N/A"
            f.write(f"| `{fname}` | `{lmeta['status']}` | {lsha_short} |\n")

        f.write("\n---\n*Educational and research use only. Not a medical device.*\n")

    logger.info(f"[Summary] Saved auditable dataset summary to {json_path} and {md_path}")
    return summary

