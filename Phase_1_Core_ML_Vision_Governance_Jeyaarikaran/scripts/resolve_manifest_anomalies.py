"""
DermaVision AI — Manifest Anomaly Reconciliation Engine.
==========================================================
Surgically resolves the exact duplicate and label conflict anomalies
discovered by scripts/detect_duplicates.py:

1. Cross-Split Test Duplicate (Leakage Risk):
   - Image ISIC_0012127_downsampled in test partition is an exact byte duplicate
     (SHA-256: 7675fa6a...) of ISIC_0012970_downsampled in train partition.
   - Action: Quarantine ISIC_0012127_downsampled to preserve 100% held-out test split
     independence without data leakage.

2. Conflicting Ground-Truth Labels (Oncology Safety Risk):
   - Pair 1 (SHA-256: 33d39335...):
     ISIC_0067502 (labeled mel) vs ISIC_0067980 (labeled nv).
   - Pair 2 (SHA-256: d541d12dd...):
     ISIC_0069013 (labeled nv) vs ISIC_0071017 (labeled mel).
   - Action: Quarantine both ambiguous pairs (4 images total) into quarantined_records.csv
     to eliminate contradictory gradient updates and protect oncology diagnostic integrity.

Usage:
  cd "c:\\IMPLEMENTAION LEVEL OF WORK\\Dermavision AI"
  .\\.venv\\Scripts\\python.exe scripts/resolve_manifest_anomalies.py
"""

import sys
import json
import time
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from dermavision.logging_config import logger
from dermavision.data.integrity import generate_auditable_dataset_summary

ANOMALIES_TO_QUARANTINE = [
    {
        "image_id": "ISIC_0012127_downsampled",
        "dataset_source": "ISIC2019",
        "original_label": "nv",
        "split": "test",
        "reason": "Quarantined: Exact byte duplicate (SHA-256: 7675fa6a...) of training sample ISIC_0012970_downsampled; removed from test partition to ensure 100% split independence."
    },
    {
        "image_id": "ISIC_0067502",
        "dataset_source": "ISIC2019",
        "original_label": "mel",
        "split": "train",
        "reason": "Quarantined: Conflicting ground truth label (mel vs nv on SHA-256: 33d39335...); quarantined for oncology safety."
    },
    {
        "image_id": "ISIC_0067980",
        "dataset_source": "ISIC2019",
        "original_label": "nv",
        "split": "train",
        "reason": "Quarantined: Conflicting ground truth label (nv vs mel on SHA-256: 33d39335...); quarantined for oncology safety."
    },
    {
        "image_id": "ISIC_0069013",
        "dataset_source": "ISIC2019",
        "original_label": "nv",
        "split": "train",
        "reason": "Quarantined: Conflicting ground truth label (nv vs mel on SHA-256: d541d12dd...); quarantined for oncology safety."
    },
    {
        "image_id": "ISIC_0071017",
        "dataset_source": "ISIC2019",
        "original_label": "mel",
        "split": "train",
        "reason": "Quarantined: Conflicting ground truth label (mel vs nv on SHA-256: d541d12dd...); quarantined for oncology safety."
    },
]


def reconcile_manifests(
    manifest_dir: Path = PROJECT_ROOT / "data" / "manifests",
    report_dir: Path = PROJECT_ROOT / "data" / "processed" / "reports",
    artifacts_dir: Path = PROJECT_ROOT / "artifacts" / "reports",
    allow_protected_overwrite: bool = False,
) -> dict:
    protected_root = (PROJECT_ROOT / "data" / "manifests").resolve()
    if not allow_protected_overwrite and Path(manifest_dir).resolve() == protected_root:
        raise PermissionError(
            "Refusing to mutate protected V16 baseline manifests in 'data/manifests/'. "
            "Target an isolated manifest directory or explicitly authorize with allow_protected_overwrite=True."
        )
    print("=" * 72)
    print("  DermaVision AI — Manifest Anomaly Reconciliation")
    print("  Educational and research use only. Not a medical device.")
    print("=" * 72)

    train_path = manifest_dir / "unified_train.csv"
    val_path = manifest_dir / "unified_val.csv"
    test_path = manifest_dir / "unified_test.csv"
    full_path = manifest_dir / "unified_split_manifest.csv"
    quarantine_path = manifest_dir / "quarantined_records.csv"

    # 1. Load manifests
    print("\n[1/5] Loading current manifests...")
    df_train = pd.read_csv(train_path)
    df_val = pd.read_csv(val_path)
    df_test = pd.read_csv(test_path)
    df_full = pd.read_csv(full_path) if full_path.exists() else pd.concat([df_train, df_val, df_test], ignore_index=True)
    df_quarantine = pd.read_csv(quarantine_path) if quarantine_path.exists() else pd.DataFrame(columns=["image_id", "dataset_source", "original_label", "reason"])

    initial_counts = {
        "train": len(df_train),
        "val": len(df_val),
        "test": len(df_test),
        "full": len(df_full),
        "quarantined": len(df_quarantine),
    }
    print(f"  Current counts: train={initial_counts['train']:,}, val={initial_counts['val']:,}, "
          f"test={initial_counts['test']:,}, quarantined={initial_counts['quarantined']:,}")

    # 2. Identify records to remove
    ids_to_remove = {item["image_id"] for item in ANOMALIES_TO_QUARANTINE}
    train_ids_to_remove = {item["image_id"] for item in ANOMALIES_TO_QUARANTINE if item["split"] == "train"}
    test_ids_to_remove = {item["image_id"] for item in ANOMALIES_TO_QUARANTINE if item["split"] == "test"}

    print(f"\n[2/5] Filtering {len(ids_to_remove)} anomalies from active partitions:")
    print(f"  - Removing from train: {sorted(list(train_ids_to_remove))}")
    print(f"  - Removing from test:  {sorted(list(test_ids_to_remove))}")

    # 3. Filter DataFrames
    df_train_clean = df_train[~df_train["image_id"].isin(train_ids_to_remove)].copy()
    df_test_clean = df_test[~df_test["image_id"].isin(test_ids_to_remove)].copy()
    df_full_clean = df_full[~df_full["image_id"].isin(ids_to_remove)].copy()

    # 4. Append to quarantined records
    existing_q_ids = set(df_quarantine["image_id"].astype(str))
    new_q_rows = []
    for item in ANOMALIES_TO_QUARANTINE:
        if item["image_id"] not in existing_q_ids:
            new_q_rows.append({
                "image_id": item["image_id"],
                "dataset_source": item["dataset_source"],
                "original_label": item["original_label"],
                "reason": item["reason"],
            })

    if new_q_rows:
        df_new_q = pd.DataFrame(new_q_rows)
        df_quarantine_updated = pd.concat([df_quarantine, df_new_q], ignore_index=True)
    else:
        df_quarantine_updated = df_quarantine

    print(f"\n[3/5] Appended {len(new_q_rows)} new entries to quarantined records...")

    # 5. Save updated manifests
    print("\n[4/5] Saving updated canonical manifests...")
    df_train_clean.to_csv(train_path, index=False)
    df_val.to_csv(val_path, index=False)  # val is unchanged
    df_test_clean.to_csv(test_path, index=False)
    df_full_clean.to_csv(full_path, index=False)
    df_quarantine_updated.to_csv(quarantine_path, index=False)

    final_counts = {
        "train": len(df_train_clean),
        "val": len(df_val),
        "test": len(df_test_clean),
        "full": len(df_full_clean),
        "quarantined": len(df_quarantine_updated),
    }

    print(f"  Updated counts: train={final_counts['train']:,} (-{initial_counts['train'] - final_counts['train']}), "
          f"val={final_counts['val']:,}, "
          f"test={final_counts['test']:,} (-{initial_counts['test'] - final_counts['test']}), "
          f"quarantined={final_counts['quarantined']:,} (+{len(new_q_rows)})")

    # 6. Regenerate auditable summary
    print("\n[5/5] Generating fresh auditable dataset summary...")
    summary = generate_auditable_dataset_summary(manifest_dir, report_dir)

    reconciliation_report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "RECONCILIATION_COMPLETE",
        "initial_counts": initial_counts,
        "final_counts": final_counts,
        "anomalies_quarantined": ANOMALIES_TO_QUARANTINE,
        "canonical_summary": summary,
    }

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    report_file = artifacts_dir / "manifest_reconciliation_report.json"
    with open(report_file, "w", encoding="utf-8") as f:
        json.dump(reconciliation_report, f, indent=2)

    print(f"\n[SUCCESS] Manifest reconciliation complete! Report saved to {report_file}")
    return reconciliation_report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Reconcile manifest anomalies into an isolated or authorized directory.")
    parser.add_argument("--manifest-dir", type=str, default=str(PROJECT_ROOT / "data" / "manifests"))
    parser.add_argument(
        "--allow-protected-overwrite",
        action="store_true",
        help="Explicitly authorize mutating protected V16 baseline manifests under data/manifests/",
    )
    cli_args = parser.parse_args()
    reconcile_manifests(
        manifest_dir=Path(cli_args.manifest_dir),
        allow_protected_overwrite=cli_args.allow_protected_overwrite,
    )

