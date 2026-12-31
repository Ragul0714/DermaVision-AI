"""
DermaVision AI V17 — Stage A Baseline Verification & Backup Utility.
====================================================================
Performs non-destructive verification of the V16 baseline environment,
Git state, package versions, and cryptographic SHA-256 digests of the
champion checkpoint, training/evaluation artifacts, configs, and manifests.

Optionally creates a verified backup copy of V16 champion artifacts and
registers the V16 champion record under `artifacts/model_registry/`.

Usage:
  cd "c:\\IMPLEMENTAION LEVEL OF WORK\\Dermavision AI"
  .\\.venv\\Scripts\\python.exe scripts/v17_verify_baseline.py --backup --update-snapshot
"""

from __future__ import annotations

import os
import sys

# Configure Windows DLL directories and OpenMP before any C-extensions load
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
if sys.platform == "win32":
    for _p in [
        os.path.join(getattr(sys, "base_exec_prefix", sys.prefix), "Library", "bin"),
        os.path.join(sys.prefix, "Lib", "site-packages", "torch", "lib"),
    ]:
        if os.path.exists(_p):
            try:
                os.add_dll_directory(_p)
            except Exception:
                pass

import argparse
import hashlib
import importlib.metadata
import json
import platform
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def sha256_file(path: Path, chunk_size: int = 65536) -> Optional[str]:
    """Computes streaming SHA-256 hex digest of a file."""
    if not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def run_git_info() -> Dict[str, Any]:
    """Reads Git branch, HEAD commit, and uncommitted working-tree status read-only."""
    info: Dict[str, Any] = {
        "branch": None,
        "head_commit": None,
        "working_tree_clean": None,
        "uncommitted_entries": [],
        "error": None,
    }
    try:
        branch = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
        )
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
        )
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
        )
        if branch.returncode == 0:
            info["branch"] = branch.stdout.strip()
        if head.returncode == 0:
            info["head_commit"] = head.stdout.strip()
        if status.returncode == 0:
            lines = [ln for ln in status.stdout.splitlines() if ln.strip()]
            info["uncommitted_entries"] = lines
            info["working_tree_clean"] = len(lines) == 0
        else:
            info["error"] = status.stderr.strip() or f"git exit code {status.returncode}"
    except Exception as exc:
        info["error"] = str(exc)
    return info


def inspect_environment() -> Dict[str, Any]:
    """Inspects live Python, PyTorch, CUDA, and dependency compatibility."""
    packages_to_check = [
        "torch",
        "torchvision",
        "numpy",
        "pandas",
        "fastapi",
        "pydantic",
        "pillow",
        "uvicorn",
        "pyyaml",
        "python-multipart",
        "pytest",
        "scikit-learn",
        "scipy",
        "timm",
    ]
    pkg_versions: Dict[str, Optional[str]] = {}
    for pkg in packages_to_check:
        try:
            pkg_versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            pkg_versions[pkg] = None

    cuda_available = False
    cuda_device_count = 0
    cuda_device_name = None
    torch_version = pkg_versions.get("torch")
    try:
        import torch

        torch_version = torch.__version__
        cuda_available = bool(torch.cuda.is_available())
        cuda_device_count = int(torch.cuda.device_count()) if cuda_available else 0
        if cuda_available and cuda_device_count > 0:
            cuda_device_name = torch.cuda.get_device_name(0)
    except Exception as exc:
        pkg_versions["torch_import_error"] = str(exc)

    return {
        "os": platform.system(),
        "os_release": platform.release(),
        "python_version": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "torch_version": torch_version,
        "cuda_available": cuda_available,
        "cuda_device_count": cuda_device_count,
        "cuda_device_name": cuda_device_name,
        "packages": pkg_versions,
    }


def collect_artifact_hashes() -> Dict[str, Dict[str, Any]]:
    """Collects file sizes and SHA-256 hashes for core checkpoints, manifests, configs, and artifacts."""
    targets: List[Path] = [
        PROJECT_ROOT / "artifacts" / "checkpoints" / "best_model.pt",
        PROJECT_ROOT / "artifacts" / "checkpoints" / "last_checkpoint.pt",
        PROJECT_ROOT / "artifacts" / "training_history.json",
        PROJECT_ROOT / "artifacts" / "evaluation_results.json",
        PROJECT_ROOT / "artifacts" / "confusion_matrix.csv",
        PROJECT_ROOT / "configs" / "data.yaml",
        PROJECT_ROOT / "configs" / "model.yaml",
        PROJECT_ROOT / "configs" / "train.yaml",
    ]

    manifests_dir = PROJECT_ROOT / "data" / "manifests"
    if manifests_dir.exists():
        for p in sorted(manifests_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in {".csv", ".json"}:
                targets.append(p)

    results: Dict[str, Dict[str, Any]] = {}
    for path in targets:
        rel = str(path.relative_to(PROJECT_ROOT)).replace("\\", "/")
        if path.exists() and path.is_file():
            results[rel] = {
                "exists": True,
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        else:
            results[rel] = {
                "exists": False,
                "size_bytes": 0,
                "sha256": None,
            }
    return results


def create_verified_backup(artifact_hashes: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """
    Creates SHA-256 verified backup of V16 baseline artifacts if absent.
    If a trusted backup already exists, verifies its full 64-char SHA-256 digests
    instead of overwriting trusted historical evidence.
    """
    backup_root = PROJECT_ROOT / "artifacts" / "backups" / "v16_baseline_backup"
    manifest_path = backup_root / "backup_manifest.json"

    if manifest_path.exists():
        existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        existing_files = existing_manifest.get("files", {})
        for rel_path, meta in existing_files.items():
            backup_file = backup_root / rel_path
            expected_backup_sha = str(meta.get("backup_sha256", "")).lower()
            actual_backup_sha = (sha256_file(backup_file) or "").lower()
            if not backup_file.exists() or actual_backup_sha != expected_backup_sha:
                raise RuntimeError(
                    f"Existing trusted backup verification failed for '{rel_path}': "
                    f"expected {expected_backup_sha}, got {actual_backup_sha}"
                )
        existing_manifest["reused_existing_trusted_backup"] = True
        return existing_manifest

    backup_root.mkdir(parents=True, exist_ok=True)
    backed_up: Dict[str, Dict[str, Any]] = {}
    for rel_path, meta in artifact_hashes.items():
        if not meta.get("exists"):
            continue
        src = PROJECT_ROOT / rel_path
        dst = backup_root / rel_path
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        copied_hash = sha256_file(dst)
        if copied_hash != meta["sha256"]:
            raise RuntimeError(
                f"Backup verification hash mismatch for {rel_path}: "
                f"expected {meta['sha256']}, got {copied_hash}"
            )
        backed_up[rel_path] = {
            "source_sha256": meta["sha256"],
            "backup_sha256": copied_hash,
            "size_bytes": meta["size_bytes"],
            "verified": True,
        }

    backup_manifest = {
        "backup_id": "v16_baseline_backup",
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_files": len(backed_up),
        "reused_existing_trusted_backup": False,
        "files": backed_up,
    }
    manifest_path.write_text(json.dumps(backup_manifest, indent=2), encoding="utf-8")

    # Register immutable V16 champion metadata
    registry_dir = PROJECT_ROOT / "artifacts" / "model_registry"
    registry_dir.mkdir(parents=True, exist_ok=True)
    champion_record_path = registry_dir / "v16_champion_record.json"
    if not champion_record_path.exists():
        ckpt_meta = artifact_hashes.get("artifacts/checkpoints/best_model.pt", {})
        champion_record = {
            "model_id": "v16_champion_efficientnet_b0_baseline",
            "version": "16.0.0",
            "architecture": "efficientnet_b0",
            "variant": "baseline",
            "training_regime": "full_finetune",
            "epoch": 6,
            "checkpoint_relative_path": "artifacts/checkpoints/best_model.pt",
            "backup_relative_path": "artifacts/backups/v16_baseline_backup/artifacts/checkpoints/best_model.pt",
            "sha256": ckpt_meta.get("sha256"),
            "size_bytes": ckpt_meta.get("size_bytes"),
            "protected": True,
            "registered_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        champion_record_path.write_text(
            json.dumps(champion_record, indent=2), encoding="utf-8"
        )
    return backup_manifest


def verify_against_trusted_hashes(
    artifact_hashes: Dict[str, Dict[str, Any]],
    snapshot: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Compares complete 64-character SHA-256 digests against the trusted backup manifest
    and prior trusted snapshot hashes. Never masks or overwrites mismatches.
    """
    backup_manifest_path = PROJECT_ROOT / "artifacts" / "backups" / "v16_baseline_backup" / "backup_manifest.json"
    trusted_sources: Dict[str, Tuple[str, str]] = {}

    if backup_manifest_path.exists():
        b_data = json.loads(backup_manifest_path.read_text(encoding="utf-8"))
        for rel, meta in b_data.get("files", {}).items():
            sha = meta.get("source_sha256") or meta.get("backup_sha256")
            if sha:
                trusted_sources[rel] = (str(sha).lower(), "v16_baseline_backup/backup_manifest.json")

    if not trusted_sources:
        prior_hashes = snapshot.get("trusted_baseline_hashes") or snapshot.get("artifact_hashes") or {}
        for rel, meta in prior_hashes.items():
            if isinstance(meta, dict) and meta.get("exists") and meta.get("sha256"):
                trusted_sources[rel] = (str(meta["sha256"]).lower(), "V17_BASELINE_SNAPSHOT.json")

    mismatches: List[Dict[str, Any]] = []
    verified_count = 0
    for rel, (expected_sha, origin) in sorted(trusted_sources.items()):
        actual_meta = artifact_hashes.get(rel, {})
        actual_sha = str(actual_meta.get("sha256") or "").lower()
        if not actual_meta.get("exists") or actual_sha != expected_sha:
            mismatches.append(
                {
                    "file": rel,
                    "expected_sha256": expected_sha,
                    "actual_sha256": actual_sha or None,
                    "trusted_source": origin,
                }
            )
        else:
            verified_count += 1

    return {
        "passed": len(mismatches) == 0,
        "trusted_reference_present": len(trusted_sources) > 0,
        "checked_files": len(trusted_sources),
        "verified_files": verified_count,
        "mismatches": mismatches,
    }


def run_existing_tests_and_build(run_checks: bool) -> Dict[str, Any]:
    """Optionally runs pytest and frontend npm run build to capture real verification results."""
    results: Dict[str, Any] = {
        "executed": run_checks,
        "pytest": None,
        "frontend_build": None,
    }
    if not run_checks:
        return results

    py_exe = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
    python_cmd = str(py_exe) if py_exe.exists() else sys.executable

    pt = subprocess.run(
        [python_cmd, "-m", "pytest", "-v"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
    )
    results["pytest"] = {
        "exit_code": pt.returncode,
        "passed": pt.returncode == 0,
        "output_tail": "\n".join(pt.stdout.splitlines()[-40:] + pt.stderr.splitlines()[-20:]),
    }

    fe = subprocess.run(
        ["npm", "run", "build"],
        cwd=PROJECT_ROOT / "frontend",
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        shell=(sys.platform == "win32"),
        timeout=180,
    )
    results["frontend_build"] = {
        "exit_code": fe.returncode,
        "passed": fe.returncode == 0,
        "output_tail": "\n".join(fe.stdout.splitlines()[-30:] + fe.stderr.splitlines()[-20:]),
    }
    return results


def update_baseline_snapshot(
    git_info: Dict[str, Any],
    env_info: Dict[str, Any],
    artifact_hashes: Dict[str, Dict[str, Any]],
    backup_manifest: Optional[Dict[str, Any]],
    checks_result: Dict[str, Any],
    hash_verification: Dict[str, Any],
) -> Path:
    """
    Updates docs/v17/V17_BASELINE_SNAPSHOT.json with verified runtime values without
    ever silently replacing trusted baseline SHA-256 digests when a mismatch occurs.
    """
    snapshot_path = PROJECT_ROOT / "docs" / "v17" / "V17_BASELINE_SNAPSHOT.json"
    if snapshot_path.exists():
        snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    else:
        snapshot = {}

    now_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    snapshot["captured_at_utc"] = now_utc
    snapshot["sandbox_shell_execution"] = {"available": True, "verified_via": "scripts/v17_verify_baseline.py"}
    snapshot["git"] = git_info
    snapshot["environment_verified"] = env_info
    snapshot["hash_verification"] = hash_verification

    # Only record/initialize trusted_baseline_hashes when all verified hashes match
    if hash_verification.get("passed"):
        snapshot["artifact_hashes"] = artifact_hashes
        if "trusted_baseline_hashes" not in snapshot:
            snapshot["trusted_baseline_hashes"] = artifact_hashes
    else:
        snapshot["observed_mismatched_hashes"] = artifact_hashes

    ckpt_entry = artifact_hashes.get("artifacts/checkpoints/best_model.pt", {})
    if "champion_checkpoint" in snapshot and isinstance(snapshot["champion_checkpoint"], dict):
        if hash_verification.get("passed"):
            snapshot["champion_checkpoint"]["sha256"] = ckpt_entry.get("sha256")
            snapshot["champion_checkpoint"]["size_bytes"] = ckpt_entry.get("size_bytes")
            snapshot["champion_checkpoint"]["sha256_status"] = (
                "VERIFIED" if ckpt_entry.get("sha256") else "MISSING"
            )
        else:
            snapshot["champion_checkpoint"]["sha256_status"] = "HASH_MISMATCH_DETECTED"

    if backup_manifest is not None:
        snapshot["v16_backup"] = {
            "backup_dir": "artifacts/backups/v16_baseline_backup",
            "total_files": backup_manifest["total_files"],
            "created_at_utc": backup_manifest["created_at_utc"],
            "reused_existing_trusted_backup": bool(backup_manifest.get("reused_existing_trusted_backup", False)),
        }

    if checks_result.get("executed"):
        snapshot["verification_runs"] = checks_result

    checks_passed = (
        bool(checks_result.get("executed"))
        and bool((checks_result.get("pytest") or {}).get("passed"))
        and bool((checks_result.get("frontend_build") or {}).get("passed"))
    )
    if not hash_verification.get("passed"):
        val_status = "FAILED_HASH_VERIFICATION"
    elif not checks_result.get("executed"):
        val_status = "INCOMPLETE_VALIDATION"
    elif checks_passed:
        val_status = "VALIDATED"
    else:
        val_status = "FAILED_CHECKS"

    snapshot["validation_status"] = val_status

    gov_rel = Path("artifacts/reports/v17_dataset_governance_audit.json")
    gov_path = PROJECT_ROOT / gov_rel
    if gov_path.exists() and gov_path.is_file():
        try:
            gov_data = json.loads(gov_path.read_text(encoding="utf-8"))
            snapshot["governance_audit_reference"] = {
                "path": str(gov_rel).replace("\\", "/"),
                "sha256": sha256_file(gov_path),
                "audit_version": gov_data.get("audit_version"),
                "algorithm_version": gov_data.get("algorithm_version"),
                "integrity_gate_passed": gov_data.get("integrity_gate_passed"),
                "dependent_training_allowed": gov_data.get("dependent_training_allowed"),
                "dataset_version": gov_data.get("dataset_version"),
            }
        except Exception as exc:
            snapshot["governance_audit_reference"] = {
                "path": str(gov_rel).replace("\\", "/"),
                "error": str(exc),
            }
    history = snapshot.get("validation_history", [])
    if not isinstance(history, list):
        history = []
    history.append(
        {
            "timestamp_utc": now_utc,
            "validation_status": val_status,
            "hash_verification_passed": hash_verification.get("passed"),
            "checks_executed": bool(checks_result.get("executed")),
            "pytest_passed": (checks_result.get("pytest") or {}).get("passed") if checks_result.get("executed") else None,
            "frontend_build_passed": (checks_result.get("frontend_build") or {}).get("passed") if checks_result.get("executed") else None,
        }
    )
    snapshot["validation_history"] = history[-25:]

    snapshot_path.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
    return snapshot_path


def main() -> int:
    parser = argparse.ArgumentParser(description="DermaVision AI V17 Stage A Baseline Verifier")
    parser.add_argument("--backup", action="store_true", help="Create or verify trusted SHA-256 backup of V16 assets")
    parser.add_argument("--update-snapshot", action="store_true", help="Update docs/v17/V17_BASELINE_SNAPSHOT.json")
    parser.add_argument("--run-checks", action="store_true", help="Run pytest and frontend npm run build")
    args = parser.parse_args()

    print("=" * 72)
    print("  DermaVision AI V17 — Stage A Baseline Verification")
    print("  Educational and research use only. Not a medical device.")
    print("=" * 72)

    git_info = run_git_info()
    env_info = inspect_environment()
    artifact_hashes = collect_artifact_hashes()

    snapshot_path = PROJECT_ROOT / "docs" / "v17" / "V17_BASELINE_SNAPSHOT.json"
    existing_snapshot = json.loads(snapshot_path.read_text(encoding="utf-8")) if snapshot_path.exists() else {}
    hash_verification = verify_against_trusted_hashes(artifact_hashes, existing_snapshot)

    print(f"\n[Git] Branch: {git_info.get('branch')} | HEAD: {git_info.get('head_commit')}")
    print(f"[Git] Working tree clean: {git_info.get('working_tree_clean')} ({len(git_info.get('uncommitted_entries', []))} entries)")
    print(f"[Env] Python: {env_info['python_version']} | PyTorch: {env_info['torch_version']} | CUDA: {env_info['cuda_available']}")

    print("\n[Artifacts SHA-256]")
    for rel, info in artifact_hashes.items():
        status = info["sha256"][:16] + "..." if info["sha256"] else "MISSING"
        print(f"  {rel:<52s} {status} ({info['size_bytes']:,} bytes)")

    print(
        f"\n[Trusted Hash Verification] Passed: {hash_verification['passed']} "
        f"({hash_verification['verified_files']}/{hash_verification['checked_files']} matched)"
    )
    for mm in hash_verification["mismatches"]:
        print(f"  [MISMATCH] {mm['file']}: expected {mm['expected_sha256']}, got {mm['actual_sha256']}")

    backup_manifest = None
    if args.backup:
        backup_manifest = create_verified_backup(artifact_hashes)
        reused = backup_manifest.get("reused_existing_trusted_backup", False)
        print(
            f"\n[Backup] {'Verified existing' if reused else 'Created'} {backup_manifest['total_files']} "
            f"files in artifacts/backups/v16_baseline_backup"
        )

    checks_result = run_existing_tests_and_build(args.run_checks)
    if args.run_checks:
        print(f"\n[Pytest] Passed: {checks_result['pytest']['passed']}")
        print(f"[Frontend Build] Passed: {checks_result['frontend_build']['passed']}")

    if args.update_snapshot:
        snap = update_baseline_snapshot(
            git_info, env_info, artifact_hashes, backup_manifest, checks_result, hash_verification
        )
        print(f"\n[Snapshot] Updated {snap}")

    if not hash_verification["passed"]:
        return 1
    if args.run_checks and (
        not checks_result["pytest"]["passed"] or not checks_result["frontend_build"]["passed"]
    ):
        return 1
    if args.backup is False and args.run_checks is False and not hash_verification["trusted_reference_present"]:
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
