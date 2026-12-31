r"""
DermaVision AI V17.0.3 — CLI for Multi-Stage Full-Manifest Dataset Governance Audit.

Runs read-only full verification across canonical or versioned candidate manifests:
  - Schema & target index consistency
  - 100% file existence + PIL decode integrity
  - Level A: Streaming SHA-256 exact duplicate audit (cross-split, within-split, conflicts)
  - Level B: Multi-signal perceptual candidate screening (pHash + crop pHash + dHash + crop dHash)
  - Level C: Secondary visual verification (aperture-aware 50% inner & 80% center-crop SSIM/NCC,
             color hist, gradient NCC, variance & low-information guards)
  - Level D: Explicit evidence classification separating confirmed conflicts from unconfirmed candidates
  - Provenance breakdown (AUTHENTIC_LESION_ID, SYNTHETIC_SINGLETON_ID, MISSING_PATIENT_ID)
  - Quarantine overlap audit (PERMITTED, UNRESOLVED, PROHIBITED) -> v17_quarantine_overlap_report.json
  - Optional non-destructive candidate `v17_proposed` export under artifacts/reports/v17_proposed/

Usage:
    .\.venv\Scripts\python.exe scripts/audit_dataset_governance.py
    .\.venv\Scripts\python.exe scripts/audit_dataset_governance.py --export-proposed
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from dermavision.data.governance import (
    DatasetGovernanceAuditor,
    get_canonical_governance_report_path,
    get_canonical_quarantine_report_path,
)


def _archive_existing_report(report_path: Path) -> Path | None:
    """Preserves prior audit JSON in artifacts/reports/history/ before writing a new version."""
    if not report_path.exists() or not report_path.is_file():
        return None
    history_dir = report_path.parent / "history"
    history_dir.mkdir(parents=True, exist_ok=True)
    prev_ver = "prior"
    try:
        prev_data = json.loads(report_path.read_text(encoding="utf-8"))
        prev_ver = str(prev_data.get("audit_version", "prior")).replace(".", "_")
    except Exception:
        pass
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    archived = history_dir / f"{report_path.stem}_{prev_ver}_{stamp}.json"
    counter = 1
    while archived.exists():
        archived = history_dir / f"{report_path.stem}_{prev_ver}_{stamp}_{counter}.json"
        counter += 1
    shutil.copy2(report_path, archived)
    return archived


def main() -> int:
    parser = argparse.ArgumentParser(
        description="DermaVision AI V17.0.3 Aperture-Aware Multi-Stage Dataset Governance Auditor"
    )
    parser.add_argument(
        "--manifest-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "manifests",
        help="Directory containing unified_train.csv, unified_val.csv, unified_test.csv",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=get_canonical_governance_report_path(PROJECT_ROOT),
        help="Canonical path to write full JSON governance audit report.",
    )
    parser.add_argument(
        "--quarantine-report-json",
        type=Path,
        default=get_canonical_quarantine_report_path(PROJECT_ROOT),
        help="Canonical path to write detailed quarantine overlap classification report.",
    )
    parser.add_argument(
        "--max-hamming-phash",
        type=int,
        default=6,
        help="Maximum Hamming distance for full/cropped DCT pHash candidate screening.",
    )
    parser.add_argument(
        "--max-hamming-dhash",
        type=int,
        default=6,
        help="Maximum Hamming distance for dHash/cropped dHash candidate screening.",
    )
    parser.add_argument(
        "--max-secondary-verify-pairs",
        type=int,
        default=25000,
        help="Maximum candidate pairs verified in Level C secondary visual verification.",
    )
    parser.add_argument(
        "--export-proposed",
        action="store_true",
        help="Export non-destructive v17_proposed cleaned candidate manifests under artifacts/reports/v17_proposed.",
    )
    args = parser.parse_args()

    print("=" * 72)
    print("  DermaVision AI V17.0.3 — Multi-Stage Dataset Governance Audit")
    print("  Read-only over manifests. Educational and research use only.")
    print("=" * 72)

    auditor = DatasetGovernanceAuditor(
        project_root=PROJECT_ROOT,
        manifest_dir=args.manifest_dir,
    )

    def _progress(split: str, done: int, total: int) -> None:
        print(f"  [Audit] Scanning {split}: {done:,}/{total:,} records...", flush=True)

    proposed_dir = (
        args.output_json.parent / "v17_proposed" if args.export_proposed else None
    )

    report = auditor.run_audit(
        max_hamming_phash=args.max_hamming_phash,
        max_hamming_dhash=args.max_hamming_dhash,
        max_secondary_verify_pairs=args.max_secondary_verify_pairs,
        export_proposed_dir=proposed_dir,
        progress_callback=_progress,
    )

    # Extract detailed quarantine overlap report into its dedicated canonical artifact
    quarantine_overlap_report = report.pop("quarantine_overlap_report", {})

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    archived_prior = _archive_existing_report(args.output_json)
    if archived_prior:
        report["archived_previous_report"] = str(archived_prior)

    args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    args.quarantine_report_json.parent.mkdir(parents=True, exist_ok=True)
    args.quarantine_report_json.write_text(
        json.dumps(quarantine_overlap_report, indent=2), encoding="utf-8"
    )

    c = report["counters"]
    qa = report["quarantine_audit"]
    pv = report["perceptual_verification"]["status_breakdown"]

    print(f"\n--- Governance Audit Summary ---")
    print(f"  Scan completed:            {report['scan_completed']}")
    print(f"  Integrity gate passed:     {report['integrity_gate_passed']}")
    print(f"  Dependent training ready:  {report['dependent_training_allowed']}")
    if report["gate_failure_reasons"]:
        print(f"  Gate failure reasons:      {'; '.join(report['gate_failure_reasons'])}")
    if report["training_block_reasons"]:
        print(f"  Training block reasons:    {'; '.join(report['training_block_reasons'])}")
    print(f"  Total active records:      {c['total_records']:,} (unique IDs: {c['unique_image_identifiers']:,})")
    print(f"  Missing / Unreadable:      {c['missing_files']} / {c['unreadable_files']}")
    print(f"  Leaked real lesions:       {report['lesion_leakage']['leaked_real_lesions_count']}")
    print(
        f"  Provenance:                authentic={report['provenance_summary']['authentic_lesion_records']:,}, "
        f"synthetic_singletons={c['synthetic_singleton_records']:,}, missing_patient={c['missing_patient_identifiers']:,}"
    )
    print(
        f"  Level A Exact Dups:        cross_split_groups={c['cross_split_exact_duplicate_groups']}, "
        f"within_split_groups={c['within_split_exact_duplicate_groups']}, exact_conflicts={c['confirmed_exact_label_conflict_groups']}"
    )
    print(
        f"  Level B/C Pairs:           generated={c['generated_candidate_pairs']:,}, "
        f"verified={c['verified_candidate_pairs']:,}, budget_excluded={c['budget_excluded_pairs']:,} "
        f"(unique_images={c['unique_records_involved_in_candidate_pairs']:,}, cross_split={c['cross_split_perceptual_candidates']:,})"
    )
    print(
        f"  Level D Confirmed Near:    confirmed_total={c['confirmed_candidate_pairs']}, "
        f"duplicates={c['confirmed_near_duplicates']}, confirmed_conflicts={pv.get('CONFIRMED_LABEL_CONFLICT', 0)}"
    )
    print(
        f"  Level D Review / Reject:   potential_conflicts={c['potential_label_conflicts']:,}, "
        f"unresolved={c['unresolved_candidate_pairs']:,}, rejected={c['rejected_candidate_pairs']:,}"
    )
    print(
        f"  Quarantine Status:         {qa['quarantine_isolation_status']} "
        f"(permitted={qa['permitted_overlap_count']}, unresolved={qa['unresolved_overlap_count']}, "
        f"prohibited={qa['prohibited_overlap_count']})"
    )
    print(f"  Audit JSON saved to:       {args.output_json}")
    print(f"  Quarantine JSON saved to:  {args.quarantine_report_json}")
    if proposed_dir:
        print(f"  Candidate v17_proposed:    {proposed_dir}")
    print("=" * 72)

    return 0 if report["integrity_gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
