r"""
DermaVision AI V17.0.3 — Non-Destructive Versioned Clean Candidate Dataset Builder.

Consumes read-only canonical manifests (`data/manifests/`) plus V17.0.3 governance and
quarantine reports to produce an unapproved candidate dataset version under
`data/manifests/v17_clean_candidate/` (containing all 13 required versioned artifacts)
and optional side-by-side conflict review panels under `artifacts/reports/v17_conflict_review_panels/`.

Safety Rules:
  - NEVER modifies canonical V16 manifests or model checkpoints.
  - NEVER automatically converts SCC to akiec or infers labels from visual similarity / model scores.
  - NEVER uses majority voting on conflicting labels.
  - ALWAYS sets `approved_for_training: false` and `approval_status: "PENDING_EXPLICIT_APPROVAL"`.

Usage:
    .\.venv\Scripts\python.exe scripts/prepare_v17_clean_dataset.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import pandas as pd
from PIL import Image, ImageDraw, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from dermavision.data.governance import (
    AUTHENTIC_LESION_ID,
    CONFIRMED_EXACT_LABEL_CONFLICT,
    CONFIRMED_LABEL_CONFLICT,
    CONFIRMED_NEAR_DUPLICATE,
    DatasetGovernanceAuditor,
    EXACT_DUPLICATE,
    PERMITTED,
    PROHIBITED,
    UNRESOLVED,
    _DisjointSet,
    get_canonical_governance_report_path,
    get_canonical_quarantine_report_path,
)
from dermavision.data.integrity import (
    CANONICAL_CLASSES,
    CANONICAL_MANIFEST_FILENAMES,
    build_fallback_image_index,
    resolve_image_path,
    sha256_file,
)


SPLIT_PRIORITY = {"test": 0, "val": 1, "train": 2}


def _load_ham_dx_type_map(ham_metadata_path: Optional[Path]) -> Dict[str, str]:
    """Loads authentic HAM10000 `dx_type` verification method (histo/follow_up/consensus/confocal)."""
    if not ham_metadata_path or not ham_metadata_path.exists():
        return {}
    try:
        hdf = pd.read_csv(ham_metadata_path)
        if "image_id" in hdf.columns and "dx_type" in hdf.columns:
            return {
                str(r["image_id"]).strip(): str(r["dx_type"]).strip()
                for _, r in hdf.iterrows()
                if pd.notna(r.get("image_id")) and pd.notna(r.get("dx_type"))
            }
    except Exception:
        pass
    return {}


def _rank_representative(rec: Dict[str, Any]) -> Tuple[Any, ...]:
    src = str(rec.get("source_dataset", "")).upper()
    src_prio = 0 if "HAM" in src else (1 if "ISIC" in src else 2)
    auth_prio = 0 if rec.get("lesion_provenance") == AUTHENTIC_LESION_ID else 1
    dx_type = str(rec.get("dx_type", "")).lower()
    histo_prio = 0 if dx_type == "histo" else (1 if dx_type == "confocal" else 2)
    return (
        SPLIT_PRIORITY.get(rec["split"], 99),
        auth_prio,
        histo_prio,
        src_prio,
        -int(rec.get("metadata_score", 0)),
        str(rec["image_id"]),
    )


def _render_side_by_side_panel(
    out_path: Path,
    left_path: Optional[Path],
    right_path: Optional[Path],
    left_caption: str,
    right_caption: str,
    header_text: str,
) -> Optional[str]:
    """Generates a deterministic 560x310 side-by-side PNG panel for human visual review."""
    try:
        canvas = Image.new("RGB", (560, 310), (18, 22, 28))
        draw = ImageDraw.Draw(canvas)
        draw.text((12, 10), header_text[:90], fill=(240, 244, 248))

        def _paste_thumb(p: Optional[Path], x0: int, caption: str) -> None:
            if p and p.exists():
                with Image.open(p) as im:
                    thumb = ImageOps.exif_transpose(im).convert("RGB").resize((240, 220))
                canvas.paste(thumb, (x0, 36))
            else:
                draw.rectangle([x0, 36, x0 + 240, 256], outline=(160, 70, 70), width=2)
                draw.text((x0 + 20, 130), "Image Missing", fill=(220, 120, 120))
            draw.text((x0, 266), caption[:42], fill=(210, 220, 230))

        _paste_thumb(left_path, 20, left_caption)
        _paste_thumb(right_path, 300, right_caption)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(out_path, format="PNG")
        return str(out_path)
    except Exception:
        return None


def _build_class_distribution(split_dfs: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
    by_split: Dict[str, Dict[str, int]] = {}
    total_counts = {c: 0 for c in CANONICAL_CLASSES}
    for sp, df in split_dfs.items():
        sc = {c: 0 for c in CANONICAL_CLASSES}
        if not df.empty and "dx" in df.columns:
            vc = df["dx"].astype(str).str.strip().str.lower().value_counts().to_dict()
            for c in CANONICAL_CLASSES:
                val = int(vc.get(c, 0))
                sc[c] = val
                total_counts[c] += val
        by_split[sp] = {"total": int(len(df)), "classes": sc}
    return {
        "total_active": sum(v["total"] for v in by_split.values()),
        "totals_by_class": total_counts,
        "by_split": by_split,
    }


def prepare_clean_candidate(
    project_root: Path,
    manifest_dir: Path,
    audit_json_path: Path,
    quarantine_json_path: Path,
    proposed_dir: Path,
    output_dir: Path,
    review_panels_dir: Optional[Path] = None,
    label_review_csv_path: Optional[Path] = None,
    ham_metadata_path: Optional[Path] = None,
    max_panels: int = 36,
) -> Dict[str, Any]:
    project_root = Path(project_root).resolve()
    manifest_dir = Path(manifest_dir).resolve()
    output_dir = Path(output_dir).resolve()

    if output_dir == manifest_dir:
        raise ValueError("Refusing to write candidate dataset over canonical manifest_dir.")
    if not audit_json_path.exists():
        raise FileNotFoundError(f"Governance audit JSON not found: {audit_json_path}")

    audit_data = json.loads(audit_json_path.read_text(encoding="utf-8"))
    quarantine_data = (
        json.loads(quarantine_json_path.read_text(encoding="utf-8"))
        if quarantine_json_path.exists()
        else {"overlaps": audit_data.get("quarantine_audit", {}).get("overlaps", [])}
    )

    split_dfs: Dict[str, pd.DataFrame] = {}
    baseline_manifest_hashes: Dict[str, str] = {}
    for sp in ("train", "val", "test"):
        fname = CANONICAL_MANIFEST_FILENAMES[sp]
        fpath = manifest_dir / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Missing canonical manifest: {fpath}")
        baseline_manifest_hashes[fname] = sha256_file(fpath) or ""
        split_dfs[sp] = pd.read_csv(fpath)

    q_path = manifest_dir / "quarantined_records.csv"
    base_quarantine_df = pd.read_csv(q_path) if q_path.exists() else pd.DataFrame(
        columns=["image_id", "dataset_source", "original_label", "reason"]
    )
    if q_path.exists():
        baseline_manifest_hashes["quarantined_records.csv"] = sha256_file(q_path) or ""

    before_dist = _build_class_distribution(split_dfs)
    ham_dx_type_map = _load_ham_dx_type_map(ham_metadata_path)
    fallback_index = build_fallback_image_index(project_root)

    records: List[Dict[str, Any]] = []
    rec_by_key: Dict[Tuple[str, str], Dict[str, Any]] = {}
    rec_by_id: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for sp, df in split_dfs.items():
        for row_idx, row in df.iterrows():
            iid = str(row.get("image_id", "")).strip()
            dx = str(row.get("dx", "")).strip().lower()
            lid = "" if pd.isna(row.get("lesion_id")) else str(row.get("lesion_id", "")).strip()
            src = DatasetGovernanceAuditor._infer_source_dataset(row)
            l_prov = DatasetGovernanceAuditor._classify_lesion_provenance(lid)
            p_prov = DatasetGovernanceAuditor._classify_patient_provenance(row)
            dx_type = ham_dx_type_map.get(iid, str(row.get("dx_type", "")) if pd.notna(row.get("dx_type")) else "")
            meta_score = DatasetGovernanceAuditor._metadata_completeness_score(row, l_prov, p_prov)
            rpath = resolve_image_path(row, project_root, fallback_index)
            rec = {
                "record_idx": len(records),
                "source_row_idx": int(row_idx),
                "split": sp,
                "image_id": iid,
                "dx": dx,
                "lesion_id": lid,
                "lesion_provenance": l_prov,
                "source_dataset": src,
                "dx_type": dx_type,
                "metadata_score": meta_score,
                "image_path_raw": str(row.get("image_path", "")) if pd.notna(row.get("image_path")) else "",
                "resolved_path": rpath,
            }
            records.append(rec)
            rec_by_key[(sp, iid)] = rec
            rec_by_id[iid].append(rec)

    def _find_rec(split_val: Any, image_id_val: Any) -> Optional[Dict[str, Any]]:
        iid = str(image_id_val or "").strip()
        sp = str(split_val or "").strip()
        if (sp, iid) in rec_by_key:
            return rec_by_key[(sp, iid)]
        hits = rec_by_id.get(iid, [])
        return hits[0] if hits else None

    exclusions: Dict[Tuple[str, str], Dict[str, str]] = {}

    def _mark_exclude(rec: Dict[str, Any], category: str, resolution: str, reason: str, kept_id: str = "") -> None:
        key = (rec["split"], rec["image_id"])
        if key not in exclusions:
            exclusions[key] = {
                "image_id": rec["image_id"],
                "split": rec["split"],
                "dx": rec["dx"],
                "source_dataset": rec["source_dataset"],
                "lesion_id": rec["lesion_id"],
                "action": "EXCLUDE",
                "category": category,
                "resolution_classification": resolution,
                "reason": reason,
                "retained_representative_id": kept_id,
            }

    # 1. Quarantine Overlap Resolution (V17-DATA002)
    quarantine_register: List[Dict[str, Any]] = []
    for ov in quarantine_data.get("overlaps", []):
        cls_tier = str(ov.get("classification", "")).upper()
        act_id = str(ov.get("active_image_id", "")).strip()
        act_sp = str(ov.get("active_split", "")).strip()
        rec = _find_rec(act_sp, act_id)
        dx_type_val = ham_dx_type_map.get(act_id, rec["dx_type"] if rec else "")
        if cls_tier == PERMITTED:
            resolution_cls = "VERIFIED_LEGITIMATE_CANONICAL_REPRESENTATIVE"
            action = "RETAIN"
            vstatus = "VERIFIED"
        elif cls_tier == UNRESOLVED:
            resolution_cls = "INCOMPATIBLE_TAXONOMY"
            action = "EXCLUDE"
            vstatus = "PROPOSED_EXCLUSION_UNRESOLVED_BOUNDARY"
            if rec is not None:
                _mark_exclude(
                    rec,
                    category="QUARANTINE_TAXONOMY_BOUNDARY",
                    resolution=resolution_cls,
                    reason=(
                        f"Cross-source taxonomy mismatch ({ov.get('active_source_dataset')} '{ov.get('active_dx')}' "
                        f"vs {ov.get('quarantine_source_dataset')} quarantined '{ov.get('quarantine_original_label')}'); "
                        "never auto-converted."
                    ),
                )
        else:
            resolution_cls = "CONFLICTING_GROUND_TRUTH"
            action = "EXCLUDE"
            vstatus = "PROPOSED_EXCLUSION_PROHIBITED"
            if rec is not None:
                _mark_exclude(
                    rec,
                    category="QUARANTINE_PROHIBITED_OVERLAP",
                    resolution=resolution_cls,
                    reason=str(ov.get("quarantine_reason", "Prohibited quarantine overlap")),
                )

        quarantine_register.append(
            {
                "active_image_id": act_id,
                "active_split": act_sp,
                "active_dx": ov.get("active_dx"),
                "active_source_dataset": ov.get("active_source_dataset"),
                "ham_dx_type": dx_type_val,
                "quarantine_record_id": ov.get("quarantine_record_id"),
                "quarantine_source_dataset": ov.get("quarantine_source_dataset"),
                "quarantine_original_label": ov.get("quarantine_original_label"),
                "overlap_evidence": ov.get("overlap_evidence"),
                "file_sha256": ov.get("file_sha256"),
                "quarantine_tier": cls_tier,
                "resolution_classification": resolution_cls,
                "proposed_action": action,
                "verification_status": vstatus,
            }
        )

    # 2. Confirmed Label Conflicts (V17-DATA001 — Exact & Near-Duplicate Confirmed Conflicts)
    confirmed_near_pairs_csv = proposed_dir / "v17_confirmed_near_pairs.csv"
    confirmed_near_df = (
        pd.read_csv(confirmed_near_pairs_csv) if confirmed_near_pairs_csv.exists() else pd.DataFrame()
    )
    confirmed_near_list: List[Dict[str, Any]] = confirmed_near_df.to_dict(orient="records") if not confirmed_near_df.empty else []

    if not confirmed_near_list:
        pv = audit_data.get("perceptual_verification", {})
        for p in pv.get("confirmed_near_duplicates_sample", []) + pv.get("confirmed_near_conflicts", []):
            sm = p.get("secondary_metrics") or {}
            confirmed_near_list.append({**p, **sm})

    def _as_bool(val: Any) -> bool:
        if isinstance(val, bool):
            return val
        if val is None or (isinstance(val, float) and pd.isna(val)):
            return False
        if isinstance(val, str):
            return val.strip().lower() in {"true", "1", "yes"}
        return bool(val)

    conflict_pairs: List[Dict[str, Any]] = []
    for p in confirmed_near_list:
        if str(p.get("evidence_status", "")) == CONFIRMED_LABEL_CONFLICT or _as_bool(p.get("label_conflict", False)):
            conflict_pairs.append(p)
    for grp in audit_data.get("exact_duplicates", {}).get("exact_label_conflict_groups", []):
        mems = grp.get("members", [])
        for i in range(len(mems)):
            for j in range(i + 1, len(mems)):
                if mems[i].get("dx") != mems[j].get("dx"):
                    conflict_pairs.append(
                        {
                            "evidence_status": CONFIRMED_EXACT_LABEL_CONFLICT,
                            "a_image_id": mems[i]["image_id"],
                            "a_split": mems[i]["split"],
                            "a_dx": mems[i]["dx"],
                            "a_lesion_id": mems[i].get("lesion_id"),
                            "a_source": mems[i].get("source_dataset"),
                            "b_image_id": mems[j]["image_id"],
                            "b_split": mems[j]["split"],
                            "b_dx": mems[j]["dx"],
                            "b_lesion_id": mems[j].get("lesion_id"),
                            "b_source": mems[j].get("source_dataset"),
                            "phash_distance": 0,
                            "phash_crop_distance": 0,
                            "dhash_distance": 0,
                            "dhash_crop_distance": 0,
                            "ssim_full": 1.0,
                            "ssim_crop": 1.0,
                            "ssim_inner": 1.0,
                            "ncc_full": 1.0,
                            "aligned_ncc_crop": 1.0,
                            "aligned_ncc_inner": 1.0,
                            "color_hist_corr": 1.0,
                        }
                    )

    label_conflict_register: List[Dict[str, Any]] = []
    panel_count = 0
    for idx_c, cp in enumerate(conflict_pairs, start=1):
        ra = _find_rec(cp.get("a_split"), cp.get("a_image_id"))
        rb = _find_rec(cp.get("b_split"), cp.get("b_image_id"))
        sha_a = sha256_file(ra["resolved_path"]) if (ra and ra["resolved_path"] and ra["resolved_path"].exists()) else None
        sha_b = sha256_file(rb["resolved_path"]) if (rb and rb["resolved_path"] and rb["resolved_path"].exists()) else None
        prov_a = ham_dx_type_map.get(str(cp.get("a_image_id")), ra["dx_type"] if ra else "") or "source_metadata"
        prov_b = ham_dx_type_map.get(str(cp.get("b_image_id")), rb["dx_type"] if rb else "") or "source_metadata"

        if ra is not None:
            _mark_exclude(
                ra,
                category="CONFIRMED_LABEL_CONFLICT",
                resolution="PROPOSED_EXCLUSION",
                reason=f"Confirmed visual duplicate/conflict with {cp.get('b_image_id')} ({cp.get('a_dx')} vs {cp.get('b_dx')}); never resolved by majority vote.",
            )
        if rb is not None:
            _mark_exclude(
                rb,
                category="CONFIRMED_LABEL_CONFLICT",
                resolution="PROPOSED_EXCLUSION",
                reason=f"Confirmed visual duplicate/conflict with {cp.get('a_image_id')} ({cp.get('a_dx')} vs {cp.get('b_dx')}); never resolved by majority vote.",
            )

        panel_file = ""
        if review_panels_dir is not None and panel_count < max_panels:
            p_out = review_panels_dir / f"CONFLICT_{idx_c:03d}_{cp.get('a_image_id')}_vs_{cp.get('b_image_id')}.png"
            rendered = _render_side_by_side_panel(
                p_out,
                ra["resolved_path"] if ra else None,
                rb["resolved_path"] if rb else None,
                f"{cp.get('a_image_id')} ({cp.get('a_split')}, {cp.get('a_dx')})",
                f"{cp.get('b_image_id')} ({cp.get('b_split')}, {cp.get('b_dx')})",
                f"PAIR C-{idx_c:03d} | {cp.get('evidence_status')} | SSIM={cp.get('ssim_crop')}",
            )
            if rendered:
                panel_file = str(Path(rendered).relative_to(project_root)).replace("\\", "/") if Path(rendered).is_relative_to(project_root) else rendered
                panel_count += 1

        label_conflict_register.append(
            {
                "pair_id": f"CONFLICT_PAIR_{idx_c:03d}",
                "evidence_status": cp.get("evidence_status"),
                "a_image_id": cp.get("a_image_id"),
                "b_image_id": cp.get("b_image_id"),
                "a_image_path": ra["image_path_raw"] if ra else "",
                "b_image_path": rb["image_path_raw"] if rb else "",
                "a_source_dataset": cp.get("a_source"),
                "b_source_dataset": cp.get("b_source"),
                "a_original_label": cp.get("a_dx"),
                "b_original_label": cp.get("b_dx"),
                "a_canonical_label": cp.get("a_dx"),
                "b_canonical_label": cp.get("b_dx"),
                "a_lesion_id": cp.get("a_lesion_id"),
                "b_lesion_id": cp.get("b_lesion_id"),
                "a_split": cp.get("a_split"),
                "b_split": cp.get("b_split"),
                "a_sha256": sha_a,
                "b_sha256": sha_b,
                "phash_distance": cp.get("phash_distance"),
                "phash_crop_distance": cp.get("phash_crop_distance"),
                "dhash_distance": cp.get("dhash_distance"),
                "dhash_crop_distance": cp.get("dhash_crop_distance"),
                "ssim_full": cp.get("ssim_full"),
                "ssim_crop": cp.get("ssim_crop"),
                "ssim_inner": cp.get("ssim_inner"),
                "ncc": cp.get("aligned_ncc_crop") or cp.get("ncc_full"),
                "aligned_ncc_inner": cp.get("aligned_ncc_inner"),
                "color_similarity": cp.get("color_hist_corr"),
                "a_ground_truth_provenance": prov_a,
                "b_ground_truth_provenance": prov_b,
                "diagnostic_annotation_evidence": f"a:{prov_a}|b:{prov_b}",
                "proposed_resolution": "PROPOSED_EXCLUSION_OF_BOTH_RECORDS",
                "verification_status": "ALGORITHM_CONFIRMED_VISUAL_MATCH_REQUIRES_EXPERT_LABEL_ADJUDICATION",
                "review_panel_path": panel_file,
            }
        )

    # 3. Same-Label Exact Duplicates & Confirmed Near-Duplicates Across & Within Splits (V17-DATA003 / V17-DATA004)
    dsu = _DisjointSet(len(records))
    same_label_edge_basis: Dict[Tuple[int, int], str] = {}

    exact_block = audit_data.get("exact_duplicates", {})
    for grp in exact_block.get("cross_split_groups", []) + exact_block.get("within_split_groups", []):
        if grp.get("label_conflict"):
            continue
        mems = grp.get("members", [])
        mapped = [_find_rec(m.get("split"), m.get("image_id")) for m in mems]
        mapped = [m for m in mapped if m is not None]
        if len(mapped) < 2:
            continue
        base_r = mapped[0]
        for other_r in mapped[1:]:
            dsu.union(base_r["record_idx"], other_r["record_idx"])
            same_label_edge_basis[(min(base_r["record_idx"], other_r["record_idx"]), max(base_r["record_idx"], other_r["record_idx"]))] = EXACT_DUPLICATE

    for p in confirmed_near_list:
        if str(p.get("evidence_status", "")) != CONFIRMED_NEAR_DUPLICATE or _as_bool(p.get("label_conflict", False)):
            continue
        ra = _find_rec(p.get("a_split"), p.get("a_image_id"))
        rb = _find_rec(p.get("b_split"), p.get("b_image_id"))
        if ra is None or rb is None or ra["dx"] != rb["dx"]:
            continue
        dsu.union(ra["record_idx"], rb["record_idx"])
        same_label_edge_basis[(min(ra["record_idx"], rb["record_idx"]), max(ra["record_idx"], rb["record_idx"]))] = CONFIRMED_NEAR_DUPLICATE

    comp_map: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for rec in records:
        if (rec["split"], rec["image_id"]) in exclusions:
            continue
        comp_map[dsu.find(rec["record_idx"])].append(rec)

    duplicate_register: List[Dict[str, Any]] = []
    for comp_id, mems in sorted(comp_map.items()):
        if len(mems) <= 1:
            continue
        dxs = {m["dx"] for m in mems}
        if len(dxs) > 1:
            for m in mems:
                _mark_exclude(
                    m,
                    category="TRANSITIVE_COMPONENT_LABEL_CONFLICT",
                    resolution="PROPOSED_EXCLUSION",
                    reason=f"Transitive duplicate component spans multiple diagnoses {sorted(dxs)}.",
                )
            continue
        keeper = sorted(mems, key=_rank_representative)[0]
        comp_splits = sorted({m["split"] for m in mems})
        is_cross = len(comp_splits) > 1
        for m in sorted(mems, key=lambda x: (SPLIT_PRIORITY.get(x["split"], 99), x["image_id"])):
            if m["record_idx"] == keeper["record_idx"]:
                continue
            ek = (min(keeper["record_idx"], m["record_idx"]), max(keeper["record_idx"], m["record_idx"]))
            ev = same_label_edge_basis.get(ek, CONFIRMED_NEAR_DUPLICATE)
            cat = "CROSS_SPLIT_DUPLICATE" if is_cross else "WITHIN_SPLIT_DUPLICATE"
            _mark_exclude(
                m,
                category=cat,
                resolution="PROPOSED_EXCLUSION_DUPLICATE_REPRESENTATIVE_RETAINED",
                reason=f"{ev} of retained representative '{keeper['image_id']}' ({keeper['split']}).",
                kept_id=keeper["image_id"],
            )
            duplicate_register.append(
                {
                    "component_id": f"COMP_{comp_id}",
                    "evidence_status": ev,
                    "cross_split": is_cross,
                    "kept_image_id": keeper["image_id"],
                    "kept_split": keeper["split"],
                    "kept_source_dataset": keeper["source_dataset"],
                    "kept_lesion_id": keeper["lesion_id"],
                    "excluded_image_id": m["image_id"],
                    "excluded_split": m["split"],
                    "excluded_source_dataset": m["source_dataset"],
                    "excluded_lesion_id": m["lesion_id"],
                    "dx": m["dx"],
                    "resolution_policy": "DETERMINISTIC_SPLIT_PROVENANCE_METADATA_RANK",
                }
            )

    # 4. Unresolved Cross-Split Perceptual Candidates (V17-DATA003 — Conservative Isolation)
    review_queue_csv = proposed_dir / "v17_perceptual_review_queue.csv"
    review_queue_rows: List[Dict[str, Any]] = (
        pd.read_csv(review_queue_csv).to_dict(orient="records") if review_queue_csv.exists() else []
    )
    if not review_queue_rows:
        review_queue_rows = audit_data.get("perceptual_verification", {}).get("review_queue_sample", [])

    unresolved_register: List[Dict[str, Any]] = []
    for r_idx, rq in enumerate(review_queue_rows, start=1):
        is_cross = _as_bool(rq.get("cross_split", False))
        ra = _find_rec(rq.get("a_split"), rq.get("a_image_id"))
        rb = _find_rec(rq.get("b_split"), rq.get("b_image_id"))
        if ra is None or rb is None:
            continue
        ka = (ra["split"], ra["image_id"])
        kb = (rb["split"], rb["image_id"])
        both_still_active = (ka not in exclusions) and (kb not in exclusions)

        action_taken = "ALREADY_EXCLUDED" if not both_still_active else ("EXCLUDE_LOWER_SPLIT" if is_cross else "RETAIN_WITHIN_SPLIT_CANDIDATE")
        excluded_target_id = ""
        excluded_target_split = ""

        if is_cross and both_still_active:
            # Conservative exclusion policy for clean V17 candidate: protect higher-priority eval partitions first
            ranked = sorted([ra, rb], key=_rank_representative)
            keep_r, drop_r = ranked[0], ranked[1]
            excluded_target_id = drop_r["image_id"]
            excluded_target_split = drop_r["split"]
            _mark_exclude(
                drop_r,
                category="CROSS_SPLIT_UNRESOLVED_CANDIDATE",
                resolution="PROPOSED_EXCLUSION_CONSERVATIVE_SPLIT_ISOLATION",
                reason=(
                    f"Cross-split {rq.get('evidence_status')} with '{keep_r['image_id']}' ({keep_r['split']}); "
                    "conservatively excluded to prevent unverified leakage across splits."
                ),
                kept_id=keep_r["image_id"],
            )

            if review_panels_dir is not None and panel_count < max_panels:
                p_out = review_panels_dir / f"XSPLIT_{r_idx:04d}_{ra['image_id']}_vs_{rb['image_id']}.png"
                _render_side_by_side_panel(
                    p_out,
                    ra["resolved_path"],
                    rb["resolved_path"],
                    f"{ra['image_id']} ({ra['split']}, {ra['dx']})",
                    f"{rb['image_id']} ({rb['split']}, {rb['dx']})",
                    f"X-SPLIT {rq.get('evidence_status')} | pH={rq.get('phash_distance')}/{rq.get('phash_crop_distance')}",
                )
                panel_count += 1

        if is_cross:
            unresolved_register.append(
                {
                    "review_pair_id": f"XREVIEW_{r_idx:04d}",
                    "evidence_status": rq.get("evidence_status"),
                    "decision_reason": rq.get("decision_reason"),
                    "a_image_id": ra["image_id"],
                    "a_split": ra["split"],
                    "a_dx": ra["dx"],
                    "a_lesion_id": ra["lesion_id"],
                    "b_image_id": rb["image_id"],
                    "b_split": rb["split"],
                    "b_dx": rb["dx"],
                    "b_lesion_id": rb["lesion_id"],
                    "phash_distance": rq.get("phash_distance"),
                    "phash_crop_distance": rq.get("phash_crop_distance"),
                    "ssim_crop": rq.get("ssim_crop"),
                    "ssim_inner": rq.get("ssim_inner"),
                    "aligned_ncc_crop": rq.get("aligned_ncc_crop"),
                    "conservative_action": action_taken,
                    "excluded_image_id": excluded_target_id,
                    "excluded_split": excluded_target_split,
                }
            )

    # 5. Build Cleaned Split DataFrames & Quarantined Records
    output_dir.mkdir(parents=True, exist_ok=True)
    cleaned_splits: Dict[str, pd.DataFrame] = {}
    new_quarantine_rows: List[Dict[str, str]] = []

    for sp, df in split_dfs.items():
        drop_rows = [
            rec["source_row_idx"]
            for rec in records
            if rec["split"] == sp and (sp, rec["image_id"]) in exclusions
        ]
        cleaned = df.drop(index=sorted(set(drop_rows))).copy() if drop_rows else df.copy()
        cleaned_splits[sp] = cleaned
        cleaned.to_csv(output_dir / CANONICAL_MANIFEST_FILENAMES[sp], index=False)

    full_cleaned = pd.concat(
        [cleaned_splits["train"], cleaned_splits["val"], cleaned_splits["test"]],
        ignore_index=True,
    )
    full_cleaned.to_csv(output_dir / CANONICAL_MANIFEST_FILENAMES["full"], index=False)

    # Keep only canonical quarantine rows whose IDs are NOT active + append newly excluded records
    cleaned_active_ids = set(full_cleaned["image_id"].astype(str).str.strip()) if not full_cleaned.empty else set()
    retained_q_base = (
        base_quarantine_df[~base_quarantine_df["image_id"].astype(str).str.strip().isin(cleaned_active_ids)].copy()
        if not base_quarantine_df.empty
        else base_quarantine_df.copy()
    )
    for ex in exclusions.values():
        new_quarantine_rows.append(
            {
                "image_id": ex["image_id"],
                "dataset_source": ex["source_dataset"],
                "original_label": ex["dx"],
                "reason": f"V17 Candidate Exclusion [{ex['category']}]: {ex['reason']}",
            }
        )
    new_q_df = pd.DataFrame(new_quarantine_rows, columns=["image_id", "dataset_source", "original_label", "reason"])
    q_frames = [df_q for df_q in (retained_q_base, new_q_df) if not df_q.empty]
    if q_frames:
        combined_quarantine = pd.concat(q_frames, ignore_index=True).drop_duplicates(
            subset=["image_id", "dataset_source", "original_label"], keep="first"
        )
    else:
        combined_quarantine = pd.DataFrame(columns=["image_id", "dataset_source", "original_label", "reason"])
    combined_quarantine.to_csv(output_dir / "quarantined_records.csv", index=False)

    # 6. Write Registers & Metadata JSONs (All 13 Required Artifacts)
    after_dist = _build_class_distribution(cleaned_splits)
    class_deltas = {
        c: int(after_dist["totals_by_class"][c] - before_dist["totals_by_class"][c])
        for c in CANONICAL_CLASSES
    }
    split_deltas = {
        sp: int(after_dist["by_split"][sp]["total"] - before_dist["by_split"][sp]["total"])
        for sp in ("train", "val", "test")
    }
    class_distribution_doc = {
        "canonical_v16_baseline": before_dist,
        "v17_clean_candidate": after_dist,
        "net_split_deltas": split_deltas,
        "net_class_deltas": class_deltas,
    }
    (output_dir / "class_distribution.json").write_text(
        json.dumps(class_distribution_doc, indent=2), encoding="utf-8"
    )

    change_cols = [
        "image_id", "split", "dx", "source_dataset", "lesion_id",
        "action", "category", "resolution_classification", "retained_representative_id", "reason",
    ]
    change_rows = sorted(exclusions.values(), key=lambda r: (SPLIT_PRIORITY.get(r["split"], 99), r["category"], r["image_id"]))
    pd.DataFrame(change_rows, columns=change_cols).to_csv(output_dir / "dataset_change_register.csv", index=False)

    dup_cols = [
        "component_id", "evidence_status", "cross_split", "kept_image_id", "kept_split",
        "kept_source_dataset", "kept_lesion_id", "excluded_image_id", "excluded_split",
        "excluded_source_dataset", "excluded_lesion_id", "dx", "resolution_policy",
    ]
    pd.DataFrame(duplicate_register, columns=dup_cols).to_csv(
        output_dir / "duplicate_resolution_register.csv", index=False
    )

    conflict_cols = [
        "pair_id", "evidence_status", "a_image_id", "b_image_id", "a_image_path", "b_image_path",
        "a_source_dataset", "b_source_dataset", "a_original_label", "b_original_label",
        "a_canonical_label", "b_canonical_label", "a_lesion_id", "b_lesion_id", "a_split", "b_split",
        "a_sha256", "b_sha256", "phash_distance", "phash_crop_distance", "dhash_distance", "dhash_crop_distance",
        "ssim_full", "ssim_crop", "ssim_inner", "ncc", "aligned_ncc_inner", "color_similarity",
        "a_ground_truth_provenance", "b_ground_truth_provenance", "diagnostic_annotation_evidence",
        "proposed_resolution", "verification_status", "review_panel_path",
    ]
    pd.DataFrame(label_conflict_register, columns=conflict_cols).to_csv(
        output_dir / "label_conflict_register.csv", index=False
    )
    if label_review_csv_path is not None:
        label_review_csv_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(label_conflict_register, columns=conflict_cols).to_csv(label_review_csv_path, index=False)

    q_reg_cols = [
        "active_image_id", "active_split", "active_dx", "active_source_dataset", "ham_dx_type",
        "quarantine_record_id", "quarantine_source_dataset", "quarantine_original_label",
        "overlap_evidence", "file_sha256", "quarantine_tier", "resolution_classification",
        "proposed_action", "verification_status",
    ]
    pd.DataFrame(quarantine_register, columns=q_reg_cols).to_csv(
        output_dir / "quarantine_resolution_register.csv", index=False
    )

    unres_cols = [
        "review_pair_id", "evidence_status", "decision_reason",
        "a_image_id", "a_split", "a_dx", "a_lesion_id",
        "b_image_id", "b_split", "b_dx", "b_lesion_id",
        "phash_distance", "phash_crop_distance", "ssim_crop", "ssim_inner", "aligned_ncc_crop",
        "conservative_action", "excluded_image_id", "excluded_split",
    ]
    pd.DataFrame(unresolved_register, columns=unres_cols).to_csv(
        output_dir / "unresolved_review_register.csv", index=False
    )

    if "patient_id" in full_cleaned.columns:
        missing_patient_count = int(
            full_cleaned["patient_id"].isna().sum()
            + (full_cleaned["patient_id"].dropna().astype(str).str.strip() == "").sum()
        )
    else:
        missing_patient_count = int(after_dist["total_active"])

    dataset_version_doc = {
        "dataset_version": "v17.0.3-clean-candidate",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "approval_status": "PENDING_EXPLICIT_APPROVAL",
        "approved_for_training": False,
        "approved_by": None,
        "approved_at_utc": None,
        "canonical_v16_modified": False,
        "source_audit_version": audit_data.get("audit_version"),
        "source_algorithm_version": audit_data.get("algorithm_version"),
        "baseline_total_records": before_dist["total_active"],
        "retained_total_records": after_dist["total_active"],
        "excluded_total_records": len(exclusions),
        "split_counts": {sp: after_dist["by_split"][sp]["total"] for sp in ("train", "val", "test")},
        "split_deltas": split_deltas,
        "missing_patient_identifiers": missing_patient_count,
        "patient_independence_proven": False,
        "provenance_disclosure": (
            "All retained HAM10000/ISIC2019 records lack reliable patient_id fields; lesion-grouped splits "
            "and duplicate isolation reduce image leakage, but complete patient-level independence cannot be proven."
        ),
        "historical_benchmark_note": (
            "Original data/manifests/unified_test.csv (3,741 records) remains frozen as the V16 historical benchmark. "
            "Evaluation on any cleaned subset drawn from inspected internal splits does NOT constitute an untouched external cohort."
        ),
        "external_cohort_required": True,
    }
    (output_dir / "dataset_version.json").write_text(
        json.dumps(dataset_version_doc, indent=2), encoding="utf-8"
    )

    candidate_files = {}
    for fname in (
        "unified_train.csv",
        "unified_val.csv",
        "unified_test.csv",
        "unified_split_manifest.csv",
        "quarantined_records.csv",
    ):
        fp = output_dir / fname
        candidate_files[fname] = {
            "size_bytes": int(fp.stat().st_size),
            "sha256": sha256_file(fp) or "",
        }

    manifest_hashes_doc = {
        "dataset_version": "v17.0.3-clean-candidate",
        "generated_at_utc": dataset_version_doc["generated_at_utc"],
        "files": candidate_files,
        "baseline_v16_manifest_sha256": baseline_manifest_hashes,
    }
    (output_dir / "manifest_hashes.json").write_text(
        json.dumps(manifest_hashes_doc, indent=2), encoding="utf-8"
    )

    return {
        "output_dir": str(output_dir),
        "dataset_version": dataset_version_doc,
        "class_distribution": class_distribution_doc,
        "excluded_count": len(exclusions),
        "duplicate_resolutions": len(duplicate_register),
        "label_conflict_pairs": len(label_conflict_register),
        "quarantine_overlaps_processed": len(quarantine_register),
        "cross_split_review_pairs": len(unresolved_register),
        "panels_generated": panel_count,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="DermaVision AI V17.0.3 Non-Destructive Clean Candidate Dataset Builder"
    )
    parser.add_argument("--manifest-dir", type=Path, default=PROJECT_ROOT / "data" / "manifests")
    parser.add_argument("--audit-json", type=Path, default=get_canonical_governance_report_path(PROJECT_ROOT))
    parser.add_argument("--quarantine-json", type=Path, default=get_canonical_quarantine_report_path(PROJECT_ROOT))
    parser.add_argument("--proposed-dir", type=Path, default=PROJECT_ROOT / "artifacts" / "reports" / "v17_proposed")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "data" / "manifests" / "v17_clean_candidate")
    parser.add_argument("--review-panels-dir", type=Path, default=PROJECT_ROOT / "artifacts" / "reports" / "v17_conflict_review_panels")
    parser.add_argument("--label-review-csv", type=Path, default=None)
    parser.add_argument("--ham-metadata", type=Path, default=PROJECT_ROOT / "data" / "raw" / "ham10000" / "HAM10000_metadata.csv")
    args = parser.parse_args()

    res = prepare_clean_candidate(
        project_root=PROJECT_ROOT,
        manifest_dir=args.manifest_dir,
        audit_json_path=args.audit_json,
        quarantine_json_path=args.quarantine_json,
        proposed_dir=args.proposed_dir,
        output_dir=args.output_dir,
        review_panels_dir=args.review_panels_dir,
        label_review_csv_path=args.label_review_csv,
        ham_metadata_path=args.ham_metadata,
    )
    dv = res["dataset_version"]
    print("=" * 72)
    print("  DermaVision AI V17.0.3 — Clean Candidate Dataset Prepared")
    print("=" * 72)
    print(f"  Output directory:     {res['output_dir']}")
    print(f"  Approval status:      {dv['approval_status']} (approved_for_training={dv['approved_for_training']})")
    print(f"  Baseline active:      {dv['baseline_total_records']:,}")
    print(f"  Retained candidate:   {dv['retained_total_records']:,} (excluded={dv['excluded_total_records']:,})")
    print(f"  Split counts:         {dv['split_counts']}")
    print(f"  Split deltas:         {dv['split_deltas']}")
    print(f"  Conflicts logged:     {res['label_conflict_pairs']}")
    print(f"  Duplicates resolved:  {res['duplicate_resolutions']}")
    print(f"  Quarantine overlaps:  {res['quarantine_overlaps_processed']}")
    print(f"  Cross-split reviews:  {res['cross_split_review_pairs']}")
    print(f"  Review PNG panels:    {res['panels_generated']}")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
