"""
DermaVision AI V17.0.4 — Multi-Stage Dataset Governance, Verification & Quarantine Auditing.

Implements four distinct duplicate verification evidence levels:
  - Level A: Streaming SHA-256 exact duplicate verification (cross-split, within-split, conflicts).
  - Level B: Multi-signal perceptual candidate screening (full DCT pHash, 90% & 80% center-crop
             DCT pHash, dHash, 90% & 80% center-crop dHash) using blockwise NumPy popcount
             plus bounded same-scale and cross-scale consensus. Candidates ONLY.
  - Level C: Secondary visual verification (aligned center-crop, inner-aperture & full-frame SSIM,
             aligned NCC, color histogram cosine similarity, RGB RMSE/L1, gradient-structure NCC,
             cross-scale overlap verification, variance diagnostics & low-information collision guards).
  - Level D: Explicit evidence classification:
             EXACT_DUPLICATE, CONFIRMED_EXACT_LABEL_CONFLICT,
             NEAR_DUPLICATE_CANDIDATE, CONFIRMED_NEAR_DUPLICATE,
             POTENTIAL_LABEL_CONFLICT, CONFIRMED_LABEL_CONFLICT,
             REVIEW_REQUIRED, INSUFFICIENT_EVIDENCE, REJECTED_SIMILARITY.

Preserves canonical manifests untouched (`unified_train.csv`, `unified_val.csv`, `unified_test.csv`).
Educational and research use only. Not a medical device.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from collections import Counter, OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from dermavision.data.integrity import (
    CANONICAL_CLASS_MAPPING,
    CANONICAL_CLASSES,
    CANONICAL_MANIFEST_FILENAMES,
    build_fallback_image_index,
    resolve_image_path,
    sha256_file,
)

logger = logging.getLogger("dermavision")

ALGORITHM_VERSION = "v17.0.4-multiscale-aperture-ssim-ncc"

# Authoritative canonical report & manifest paths shared across CLI, training Gate 7, backend & baseline verifier
CANONICAL_GOVERNANCE_REPORT_REL = Path("artifacts/reports/v17_dataset_governance_audit.json")
CANONICAL_QUARANTINE_REPORT_REL = Path("artifacts/reports/v17_quarantine_overlap_report.json")
GOVERNANCE_HISTORY_DIR_REL = Path("artifacts/reports/history")
REQUIRED_CANONICAL_MANIFEST_FILES = (
    "unified_train.csv",
    "unified_val.csv",
    "unified_test.csv",
    "unified_split_manifest.csv",
)


def get_canonical_governance_report_path(project_root: Path) -> Path:
    """Returns the single authoritative canonical governance audit report path."""
    return Path(project_root) / CANONICAL_GOVERNANCE_REPORT_REL


def get_canonical_quarantine_report_path(project_root: Path) -> Path:
    """Returns the single authoritative quarantine overlap report path."""
    return Path(project_root) / CANONICAL_QUARANTINE_REPORT_REL

# Level D Duplicate Evidence Statuses
EXACT_DUPLICATE = "EXACT_DUPLICATE"
CONFIRMED_EXACT_LABEL_CONFLICT = "CONFIRMED_EXACT_LABEL_CONFLICT"
NEAR_DUPLICATE_CANDIDATE = "NEAR_DUPLICATE_CANDIDATE"
CONFIRMED_NEAR_DUPLICATE = "CONFIRMED_NEAR_DUPLICATE"
POTENTIAL_LABEL_CONFLICT = "POTENTIAL_LABEL_CONFLICT"
CONFIRMED_LABEL_CONFLICT = "CONFIRMED_LABEL_CONFLICT"
REVIEW_REQUIRED = "REVIEW_REQUIRED"
INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
REJECTED_SIMILARITY = "REJECTED_SIMILARITY"

CONFIRMED_STATUSES = {
    EXACT_DUPLICATE,
    CONFIRMED_EXACT_LABEL_CONFLICT,
    CONFIRMED_NEAR_DUPLICATE,
    CONFIRMED_LABEL_CONFLICT,
}
CONFIRMED_CONFLICT_STATUSES = {
    CONFIRMED_EXACT_LABEL_CONFLICT,
    CONFIRMED_LABEL_CONFLICT,
}
UNCONFIRMED_QUEUE_STATUSES = {
    NEAR_DUPLICATE_CANDIDATE,
    POTENTIAL_LABEL_CONFLICT,
    REVIEW_REQUIRED,
    INSUFFICIENT_EVIDENCE,
}

# Provenance Categories (V17-FIX012)
AUTHENTIC_LESION_ID = "AUTHENTIC_LESION_ID"
SYNTHETIC_SINGLETON_ID = "SYNTHETIC_SINGLETON_ID"
MISSING_LESION_ID = "MISSING_LESION_ID"
AUTHENTIC_PATIENT_ID = "AUTHENTIC_PATIENT_ID"
MISSING_PATIENT_ID = "MISSING_PATIENT_ID"
UNVERIFIED_CROSS_SOURCE_IDENTITY = "UNVERIFIED_CROSS_SOURCE_IDENTITY"

# Quarantine Overlap Classifications (V17-FIX010)
PERMITTED = "PERMITTED"
UNRESOLVED = "UNRESOLVED"
PROHIBITED = "PROHIBITED"

EVALUATION_SPLITS = {"val", "test"}


class GovernanceGateError(RuntimeError):
    """Raised when material unresolved quarantine or leakage risks block dependent training."""
    pass


_LOW_INFO_STD_THRESHOLD = 6.0


def _build_dct_matrix(n: int = 32) -> np.ndarray:
    k = np.arange(n, dtype=np.float64)[:, None]
    i = np.arange(n, dtype=np.float64)[None, :]
    mat = np.cos(np.pi * (2.0 * i + 1.0) * k / (2.0 * n))
    mat[0, :] *= np.sqrt(1.0 / n)
    mat[1:, :] *= np.sqrt(2.0 / n)
    return mat


_DCT_32 = _build_dct_matrix(32)
_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def center_crop_pil(image: Image.Image, crop_ratio: float = 0.8) -> Image.Image:
    """Returns a centered crop covering crop_ratio of width and height."""
    if not (0.1 <= crop_ratio <= 1.0):
        raise ValueError(f"crop_ratio must be in [0.1, 1.0], got {crop_ratio}")
    w, h = image.size
    if w < 4 or h < 4 or crop_ratio >= 0.999:
        return image
    cw = max(2, int(round(w * crop_ratio)))
    ch = max(2, int(round(h * crop_ratio)))
    left = (w - cw) // 2
    top = (h - ch) // 2
    return image.crop((left, top, left + cw, top + ch))


def _bool_bits_to_hex(bits: np.ndarray) -> str:
    """Packs a 64-element boolean array into a 16-char lowercase hex string."""
    flat = bits.astype(np.uint8).ravel()
    value = 0
    for bit in flat:
        value = (value << 1) | int(bit)
    return f"{value:016x}"


def compute_dct_phash(image: Image.Image, hash_size: int = 8, highfreq_factor: int = 4) -> str:
    """Computes a 64-bit DCT-based perceptual hash (pure NumPy + PIL, deterministic).

    Snaps IEEE-754 floating-point residuals near zero so constant/uniform images
    map deterministically to zero AC response instead of random noise hashes.
    """
    img_size = hash_size * highfreq_factor
    gray = ImageOps.exif_transpose(image).convert("L")
    resample = getattr(Image, "Resampling", Image).BILINEAR
    resized = gray.resize((img_size, img_size), resample=resample)
    pixels = np.asarray(resized, dtype=np.float64)
    dct_mat = _DCT_32 if img_size == 32 else _build_dct_matrix(img_size)
    dct = dct_mat @ pixels @ dct_mat.T
    low_freq = dct[:hash_size, :hash_size]
    ac_coeffs = low_freq.ravel()[1:]  # exclude DC term [0, 0]
    if float(np.max(np.abs(ac_coeffs))) < 1e-6:
        bits = np.zeros((hash_size, hash_size), dtype=bool)
        bits[0, 0] = bool(low_freq[0, 0] > 1e-6)
        return _bool_bits_to_hex(bits)
    low_clean = np.where(np.abs(low_freq) < 1e-9, 0.0, low_freq)
    med = float(np.median(low_clean.ravel()[1:]))
    bits = low_clean > med
    return _bool_bits_to_hex(bits)


def compute_dhash(image: Image.Image, hash_size: int = 8) -> str:
    """Computes a 64-bit horizontal gradient difference hash (dHash)."""
    gray = ImageOps.exif_transpose(image).convert("L")
    resample = getattr(Image, "Resampling", Image).BILINEAR
    resized = gray.resize((hash_size + 1, hash_size), resample=resample)
    pixels = np.asarray(resized, dtype=np.float64)
    bits = pixels[:, 1:] > pixels[:, :-1]
    return _bool_bits_to_hex(bits)


def hamming_distance_hex(hex1: str, hex2: str) -> int:
    """Computes Hamming distance between two equal-length hex digests."""
    if not hex1 or not hex2:
        return 64
    return (int(hex1, 16) ^ int(hex2, 16)).bit_count()


def _compute_image_variance_stats(rgb: Image.Image) -> Dict[str, Any]:
    """Computes luminance/RGB spread and dark-vignette border ratio on RGB image."""
    resample = getattr(Image, "Resampling", Image).BILINEAR
    small_full = np.asarray(rgb.resize((64, 64), resample=resample), dtype=np.float32)
    luma_full = 0.299 * small_full[:, :, 0] + 0.587 * small_full[:, :, 1] + 0.114 * small_full[:, :, 2]

    crop_img = center_crop_pil(rgb, 0.8)
    small_crop = np.asarray(crop_img.resize((64, 64), resample=resample), dtype=np.float32)
    luma_crop = 0.299 * small_crop[:, :, 0] + 0.587 * small_crop[:, :, 1] + 0.114 * small_crop[:, :, 2]

    luma_std = float(np.std(luma_full))
    center_luma_std = float(np.std(luma_crop))
    center_rgb_std_max = float(np.max(np.std(small_crop, axis=(0, 1))))

    ring_mask = np.zeros((64, 64), dtype=bool)
    ring_mask[:6, :] = True
    ring_mask[-6:, :] = True
    ring_mask[:, :6] = True
    ring_mask[:, -6:] = True
    border_vignette_ratio = float(np.mean(luma_full[ring_mask] < 25.0))

    is_low_info = bool(center_luma_std < _LOW_INFO_STD_THRESHOLD and center_rgb_std_max < _LOW_INFO_STD_THRESHOLD)
    return {
        "luma_std": round(luma_std, 4),
        "center_luma_std": round(center_luma_std, 4),
        "center_rgb_std_max": round(center_rgb_std_max, 4),
        "border_vignette_ratio": round(border_vignette_ratio, 4),
        "is_low_information": is_low_info,
    }


def _compute_file_digest_payload(
    img_path: Path,
    stat_size: int,
    stat_mtime_ns: int,
    verify_decode: bool = True,
    compute_perceptual: bool = True,
) -> Dict[str, Any]:
    """Stateless worker-safe digest + perceptual hash + variance computation."""
    sha = sha256_file(img_path)
    entry: Dict[str, Any] = {
        "exists": True,
        "size_bytes": stat_size,
        "mtime_ns": stat_mtime_ns,
        "sha256": sha,
        "readable": False,
        "width": None,
        "height": None,
        "mode": None,
        "phash": None,
        "phash_crop90": None,
        "phash_crop": None,
        "dhash": None,
        "dhash_crop90": None,
        "dhash_crop": None,
        "luma_std": None,
        "center_luma_std": None,
        "center_rgb_std_max": None,
        "border_vignette_ratio": None,
        "is_low_information": False,
        "error": None,
    }

    if verify_decode or compute_perceptual:
        try:
            with Image.open(img_path) as im:
                im.load()
                rgb = ImageOps.exif_transpose(im).convert("RGB")
                w, h = rgb.size
                entry["readable"] = w > 0 and h > 0
                entry["width"] = int(w)
                entry["height"] = int(h)
                entry["mode"] = im.mode
                if compute_perceptual and entry["readable"]:
                    cropped90 = center_crop_pil(rgb, 0.9)
                    cropped = center_crop_pil(rgb, 0.8)
                    entry["phash"] = compute_dct_phash(rgb)
                    entry["phash_crop90"] = compute_dct_phash(cropped90)
                    entry["phash_crop"] = compute_dct_phash(cropped)
                    entry["dhash"] = compute_dhash(rgb)
                    entry["dhash_crop90"] = compute_dhash(cropped90)
                    entry["dhash_crop"] = compute_dhash(cropped)
                    entry.update(_compute_image_variance_stats(rgb))
        except Exception as exc:
            entry["readable"] = False
            entry["error"] = f"{type(exc).__name__}: {exc}"

    return entry


class DigestCache:
    """
    Persistent file-fingerprint cache storing SHA-256, decode status, dimensions,
    pHash, 90%/80% center-cropped pHash, dHash, 90%/80% center-cropped dHash, and
    image variance stats keyed by (resolved_path, size_bytes, mtime_ns).
    """

    VERSION = 4

    def __init__(self, cache_path: Optional[Path] = None):
        self.cache_path = Path(cache_path) if cache_path else None
        self._entries: Dict[str, Dict[str, Any]] = {}
        self._dirty = False
        if self.cache_path and self.cache_path.exists():
            self._load()

    def _load(self) -> None:
        try:
            payload = json.loads(self.cache_path.read_text(encoding="utf-8"))
            if (
                payload.get("version") == self.VERSION
                and payload.get("algorithm_version") == ALGORITHM_VERSION
                and isinstance(payload.get("entries"), dict)
            ):
                self._entries = payload["entries"]
            else:
                logger.info(
                    f"[DigestCache] Invalidating stale cache schema/algorithm (expected v{self.VERSION}, {ALGORITHM_VERSION}) at {self.cache_path}."
                )
                self._entries = {}
                self._dirty = True
        except Exception as exc:
            logger.warning(f"[DigestCache] Ignoring unreadable cache {self.cache_path}: {exc}")
            self._entries = {}
            self._dirty = True

    def save(self) -> None:
        if not self.cache_path or not self._dirty:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.cache_path.with_suffix(".tmp")
        payload = {
            "version": self.VERSION,
            "algorithm_version": ALGORITHM_VERSION,
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "entry_count": len(self._entries),
            "entries": self._entries,
        }
        tmp_path.write_text(json.dumps(payload), encoding="utf-8")
        tmp_path.replace(self.cache_path)
        self._dirty = False

    def _is_entry_valid(
        self,
        cached: Optional[Dict[str, Any]],
        stat_size: int,
        stat_mtime_ns: int,
        verify_decode: bool,
        compute_perceptual: bool,
    ) -> bool:
        if not cached:
            return False
        if cached.get("size_bytes") != stat_size or cached.get("mtime_ns") != stat_mtime_ns:
            return False
        if verify_decode and "readable" not in cached:
            return False
        if compute_perceptual:
            req_fields = (
                "phash",
                "phash_crop90",
                "phash_crop",
                "dhash",
                "dhash_crop90",
                "dhash_crop",
                "center_luma_std",
            )
            if cached.get("readable", False) and not all(cached.get(k) is not None for k in req_fields):
                return False
        return True

    def get_or_compute(
        self,
        img_path: Path,
        verify_decode: bool = True,
        compute_perceptual: bool = True,
    ) -> Dict[str, Any]:
        resolved = str(img_path.resolve())
        try:
            stat = img_path.stat()
        except OSError as exc:
            return {
                "exists": False,
                "readable": False,
                "error": str(exc),
                "sha256": None,
                "phash": None,
                "phash_crop90": None,
                "phash_crop": None,
                "dhash": None,
                "dhash_crop90": None,
                "dhash_crop": None,
                "width": None,
                "height": None,
                "mode": None,
                "is_low_information": False,
            }

        cached = self._entries.get(resolved)
        if self._is_entry_valid(cached, stat.st_size, stat.st_mtime_ns, verify_decode, compute_perceptual):
            return cached  # type: ignore[return-value]

        entry = _compute_file_digest_payload(
            img_path,
            stat_size=stat.st_size,
            stat_mtime_ns=stat.st_mtime_ns,
            verify_decode=verify_decode,
            compute_perceptual=compute_perceptual,
        )
        self._entries[resolved] = entry
        self._dirty = True
        return entry

    def get_or_compute_batch(
        self,
        paths: List[Path],
        verify_decode: bool = True,
        compute_perceptual: bool = True,
        max_workers: Optional[int] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """Computes missing/stale digests concurrently across CPU workers, preserving deterministic keys."""
        results: Dict[str, Dict[str, Any]] = {}
        to_compute: List[Tuple[str, Path, int, int]] = []

        for p in paths:
            resolved = str(p.resolve())
            if resolved in results:
                continue
            try:
                st = p.stat()
            except OSError as exc:
                results[resolved] = {
                    "exists": False,
                    "readable": False,
                    "error": str(exc),
                    "sha256": None,
                    "phash": None,
                    "phash_crop90": None,
                    "phash_crop": None,
                    "dhash": None,
                    "dhash_crop90": None,
                    "dhash_crop": None,
                    "width": None,
                    "height": None,
                    "mode": None,
                    "is_low_information": False,
                }
                continue

            cached = self._entries.get(resolved)
            if self._is_entry_valid(cached, st.st_size, st.st_mtime_ns, verify_decode, compute_perceptual):
                results[resolved] = cached  # type: ignore[assignment]
            else:
                to_compute.append((resolved, p, st.st_size, st.st_mtime_ns))

        if to_compute:
            workers = max_workers or min(8, max(1, (os.cpu_count() or 2)))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                computed = list(
                    pool.map(
                        lambda item: _compute_file_digest_payload(
                            item[1], item[2], item[3], verify_decode, compute_perceptual
                        ),
                        to_compute,
                    )
                )
            for (resolved, _, _, _), entry in zip(to_compute, computed):
                self._entries[resolved] = entry
                results[resolved] = entry
            self._dirty = True

        return results


def _pack_hex_rows(hex_list: List[Optional[str]]) -> Tuple[List[int], np.ndarray]:
    """Packs non-empty 64-bit hex digests into an (N, 8) uint8 array plus original indices."""
    valid_indices: List[int] = []
    byte_rows: List[bytes] = []
    for idx, h_hex in enumerate(hex_list):
        if h_hex:
            valid_indices.append(idx)
            byte_rows.append(bytes.fromhex(str(h_hex).zfill(16)))
    if not valid_indices:
        return [], np.zeros((0, 8), dtype=np.uint8)
    return valid_indices, np.frombuffer(b"".join(byte_rows), dtype=np.uint8).reshape(len(valid_indices), 8)


def _blockwise_hamming_index_pairs(
    hex_list: List[Optional[str]],
    max_hamming: int,
    block_size: int = 128,
) -> Dict[Tuple[int, int], int]:
    """
    Exact memory-bounded blockwise NumPy popcount search returning {(i, j): dist} with i < j.
    """
    if not (0 <= max_hamming <= 64):
        raise ValueError(f"max_hamming must be in [0, 64], got {max_hamming}")

    valid_indices, bytes_arr = _pack_hex_rows(hex_list)
    n_valid = len(valid_indices)
    if n_valid < 2:
        return {}

    out: Dict[Tuple[int, int], int] = {}

    for start in range(0, n_valid, block_size):
        end = min(start + block_size, n_valid)
        left_block = bytes_arr[start:end]
        right_block = bytes_arr[start:]
        xor = left_block[:, None, :] ^ right_block[None, :, :]
        dists = _POPCOUNT_LUT[xor].sum(axis=2, dtype=np.uint8)

        bi_arr, tj_arr = np.where(dists <= max_hamming)
        for bi_np, tj_np in zip(bi_arr, tj_arr):
            bi = int(bi_np)
            tj = int(tj_np)
            ci = start + bi
            cj = start + tj
            if cj <= ci:
                continue
            ri_idx = valid_indices[ci]
            rj_idx = valid_indices[cj]
            pair_key = (ri_idx, rj_idx) if ri_idx < rj_idx else (rj_idx, ri_idx)
            out[pair_key] = int(dists[bi, tj])
    return out


def _blockwise_cross_hamming_index_pairs(
    left_hex_list: List[Optional[str]],
    right_hex_list: List[Optional[str]],
    max_hamming: int,
    block_size: int = 128,
) -> Dict[Tuple[int, int], int]:
    """
    Memory-bounded blockwise NumPy popcount search across two distinct hash representations
    (e.g., full-frame vs center-crop), returning canonical deduplicated {(i, j): min_dist} with i < j.
    """
    if not (0 <= max_hamming <= 64):
        raise ValueError(f"max_hamming must be in [0, 64], got {max_hamming}")

    left_indices, left_arr = _pack_hex_rows(left_hex_list)
    right_indices, right_arr = _pack_hex_rows(right_hex_list)
    if not left_indices or not right_indices:
        return {}

    out: Dict[Tuple[int, int], int] = {}
    n_left = len(left_indices)
    for start in range(0, n_left, block_size):
        end = min(start + block_size, n_left)
        xor = left_arr[start:end, None, :] ^ right_arr[None, :, :]
        dists = _POPCOUNT_LUT[xor].sum(axis=2, dtype=np.uint8)

        bi_arr, rj_arr = np.where(dists <= max_hamming)
        for bi_np, rj_np in zip(bi_arr, rj_arr):
            ri_idx = left_indices[start + int(bi_np)]
            rj_idx = right_indices[int(rj_np)]
            if ri_idx == rj_idx:
                continue
            pair_key = (ri_idx, rj_idx) if ri_idx < rj_idx else (rj_idx, ri_idx)
            d_val = int(dists[int(bi_np), int(rj_np)])
            prev = out.get(pair_key)
            if prev is None or d_val < prev:
                out[pair_key] = d_val
    return out


def find_near_duplicate_pairs(
    records: List[Dict[str, Any]],
    hash_field: str = "phash",
    max_hamming: int = 6,
    bands: int = 8,
    exclude_exact_sha: bool = True,
) -> List[Dict[str, Any]]:
    """
    Level B utility: returns perceptual candidate pairs (NOT confirmed duplicates).
    """
    _ = bands
    pair_map = _blockwise_hamming_index_pairs(
        [rec.get(hash_field) for rec in records],
        max_hamming=max_hamming,
    )
    matches: List[Dict[str, Any]] = []
    for (idx_a, idx_b), dist in sorted(pair_map.items()):
        ri = records[idx_a]
        rj = records[idx_b]
        if exclude_exact_sha and ri.get("sha256") and ri.get("sha256") == rj.get("sha256"):
            continue
        matches.append(
            {
                "hash_type": hash_field,
                "hamming_distance": dist,
                "cross_split": ri["split"] != rj["split"],
                "a_image_id": ri["image_id"],
                "a_split": ri["split"],
                "a_dx": ri["dx"],
                "a_lesion_id": ri["lesion_id"],
                "b_image_id": rj["image_id"],
                "b_split": rj["split"],
                "b_dx": rj["dx"],
                "b_lesion_id": rj["lesion_id"],
                "label_conflict": ri["dx"] != rj["dx"],
                "evidence_status": (
                    POTENTIAL_LABEL_CONFLICT if ri["dx"] != rj["dx"] else NEAR_DUPLICATE_CANDIDATE
                ),
            }
        )
    return matches


# ============================================================================
# Level C Secondary Visual Verification Engine
# ============================================================================

class _ThumbnailCache:
    """
    Bounded LRU cache storing 64x64 float32 full, 90% crop, 80% crop, 50% inner-aperture,
    and aligned sub-inner (90%*50%, 80%*50%) RGB arrays for multi-scale aperture verification.
    """

    def __init__(self, max_items: int = 1024):
        self.max_items = max_items
        self._store: "OrderedDict[str, Dict[str, np.ndarray]]" = OrderedDict()

    def get(self, path_str: Optional[str]) -> Optional[Dict[str, np.ndarray]]:
        if not path_str:
            return None
        if path_str in self._store:
            self._store.move_to_end(path_str)
            return self._store[path_str]

        p = Path(path_str)
        if not p.exists():
            return None
        try:
            resample = getattr(Image, "Resampling", Image).BILINEAR
            with Image.open(p) as im:
                rgb = ImageOps.exif_transpose(im).convert("RGB")
                full_arr = np.asarray(rgb.resize((64, 64), resample=resample), dtype=np.float32) / 255.0
                crop90_rgb = center_crop_pil(rgb, 0.9)
                crop90_arr = np.asarray(crop90_rgb.resize((64, 64), resample=resample), dtype=np.float32) / 255.0
                crop_rgb = center_crop_pil(rgb, 0.8)
                crop_arr = np.asarray(crop_rgb.resize((64, 64), resample=resample), dtype=np.float32) / 255.0
                inner_rgb = center_crop_pil(rgb, 0.5)
                inner_arr = np.asarray(inner_rgb.resize((64, 64), resample=resample), dtype=np.float32) / 255.0
                crop90_inner_rgb = center_crop_pil(crop90_rgb, 0.5)
                crop90_inner_arr = np.asarray(crop90_inner_rgb.resize((64, 64), resample=resample), dtype=np.float32) / 255.0
                crop80_inner_rgb = center_crop_pil(crop_rgb, 0.5)
                crop80_inner_arr = np.asarray(crop80_inner_rgb.resize((64, 64), resample=resample), dtype=np.float32) / 255.0
        except Exception:
            return None

        entry = {
            "full": full_arr,
            "crop90": crop90_arr,
            "crop": crop_arr,
            "inner": inner_arr,
            "crop90_inner": crop90_inner_arr,
            "crop80_inner": crop80_inner_arr,
        }
        self._store[path_str] = entry
        if len(self._store) > self.max_items:
            self._store.popitem(last=False)
        return entry


def _blockwise_ssim(img_a: np.ndarray, img_b: np.ndarray, patch_size: int = 8) -> float:
    """Computes blockwise mean SSIM over luminance matrices in [0, 1]."""
    la = 0.299 * img_a[:, :, 0] + 0.587 * img_a[:, :, 1] + 0.114 * img_a[:, :, 2]
    lb = 0.299 * img_b[:, :, 0] + 0.587 * img_b[:, :, 1] + 0.114 * img_b[:, :, 2]
    h, w = la.shape
    hb = (h // patch_size) * patch_size
    wb = (w // patch_size) * patch_size
    if hb < patch_size or wb < patch_size:
        return 0.0

    pa = la[:hb, :wb].reshape(hb // patch_size, patch_size, wb // patch_size, patch_size)
    pa = pa.transpose(0, 2, 1, 3).reshape(-1, patch_size * patch_size)
    pb = lb[:hb, :wb].reshape(hb // patch_size, patch_size, wb // patch_size, patch_size)
    pb = pb.transpose(0, 2, 1, 3).reshape(-1, patch_size * patch_size)

    mu_a = np.mean(pa, axis=1)
    mu_b = np.mean(pb, axis=1)
    var_a = np.var(pa, axis=1)
    var_b = np.var(pb, axis=1)
    cov = np.mean((pa - mu_a[:, None]) * (pb - mu_b[:, None]), axis=1)

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    num = (2.0 * mu_a * mu_b + c1) * (2.0 * cov + c2)
    den = (mu_a ** 2 + mu_b ** 2 + c1) * (var_a + var_b + c2)
    return float(np.mean(num / np.maximum(den, 1e-8)))


def _luma_ncc(img_a: np.ndarray, img_b: np.ndarray) -> float:
    la = (0.299 * img_a[:, :, 0] + 0.587 * img_a[:, :, 1] + 0.114 * img_a[:, :, 2]).ravel()
    lb = (0.299 * img_b[:, :, 0] + 0.587 * img_b[:, :, 1] + 0.114 * img_b[:, :, 2]).ravel()
    da = la - np.mean(la)
    db = lb - np.mean(lb)
    denom = float(np.sqrt(np.sum(da * da) * np.sum(db * db)))
    if denom < 1e-8:
        return 0.0
    return float(np.sum(da * db) / denom)


def _grad_ncc(img_a: np.ndarray, img_b: np.ndarray) -> float:
    la = 0.299 * img_a[:, :, 0] + 0.587 * img_a[:, :, 1] + 0.114 * img_a[:, :, 2]
    lb = 0.299 * img_b[:, :, 0] + 0.587 * img_b[:, :, 1] + 0.114 * img_b[:, :, 2]
    ga = np.hypot(np.diff(la, axis=0)[:, :-1], np.diff(la, axis=1)[:-1, :]).ravel()
    gb = np.hypot(np.diff(lb, axis=0)[:, :-1], np.diff(lb, axis=1)[:-1, :]).ravel()
    da = ga - np.mean(ga)
    db = gb - np.mean(gb)
    denom = float(np.sqrt(np.sum(da * da) * np.sum(db * db)))
    if denom < 1e-8:
        return 0.0
    return float(np.sum(da * db) / denom)


def _color_hist_cosine(img_a: np.ndarray, img_b: np.ndarray, bins: int = 16) -> float:
    vec_a = np.concatenate([np.histogram(img_a[:, :, c], bins=bins, range=(0.0, 1.0))[0] for c in range(3)]).astype(np.float64)
    vec_b = np.concatenate([np.histogram(img_b[:, :, c], bins=bins, range=(0.0, 1.0))[0] for c in range(3)]).astype(np.float64)
    denom = float(np.linalg.norm(vec_a) * np.linalg.norm(vec_b))
    if denom < 1e-8:
        return 0.0
    return float(np.dot(vec_a, vec_b) / denom)


def verify_candidate_pair(
    rec_a: Dict[str, Any],
    rec_b: Dict[str, Any],
    candidate_meta: Dict[str, Any],
    thumb_cache: _ThumbnailCache,
) -> Dict[str, Any]:
    """
    Runs Level C secondary visual verification and returns Level D classification.
    """
    ta = thumb_cache.get(rec_a.get("resolved_path"))
    tb = thumb_cache.get(rec_b.get("resolved_path"))
    if ta is None or tb is None:
        return {
            **candidate_meta,
            "evidence_status": INSUFFICIENT_EVIDENCE,
            "decision_reason": "thumbnail_unavailable_for_secondary_verification",
            "secondary_metrics": None,
        }

    crop_a, crop_b = ta["crop"], tb["crop"]
    full_a, full_b = ta["full"], tb["full"]
    inner_a = ta.get("inner", crop_a)
    inner_b = tb.get("inner", crop_b)

    wa, ha = rec_a.get("width") or 1, rec_a.get("height") or 1
    wb, hb = rec_b.get("width") or 1, rec_b.get("height") or 1
    aspect_a = float(wa) / max(1.0, float(ha))
    aspect_b = float(wb) / max(1.0, float(hb))
    aspect_ratio_diff = round(abs(aspect_a - aspect_b), 4)

    mean_rgb_l1_crop = float(np.mean(np.abs(np.mean(crop_a, axis=(0, 1)) - np.mean(crop_b, axis=(0, 1)))))
    rgb_rmse_crop = float(np.sqrt(np.mean((crop_a - crop_b) ** 2)))

    # Low-information guard (V17-FIX009): uniform/blank frames must NEVER confirm duplicate identity
    if rec_a.get("is_low_information") or rec_b.get("is_low_information"):
        if rgb_rmse_crop > 0.04 or mean_rgb_l1_crop > 0.03:
            status = REJECTED_SIMILARITY
            reason = "low_information_color_mismatch"
        else:
            status = INSUFFICIENT_EVIDENCE
            reason = "low_information_cannot_confirm_identity"
        return {
            **candidate_meta,
            "evidence_status": status,
            "decision_reason": reason,
            "secondary_metrics": {
                "aspect_ratio_diff": aspect_ratio_diff,
                "rgb_rmse_crop": round(rgb_rmse_crop, 4),
                "mean_rgb_l1_crop": round(mean_rgb_l1_crop, 4),
                "low_information_involved": True,
            },
        }

    # Alignment search helper over +/-2px on inner 56x56 region
    def _aligned_patch_metrics(arr_a: np.ndarray, arr_b: np.ndarray) -> Tuple[Tuple[int, int], float, float, float, float]:
        pa = arr_a[4:60, 4:60, :]
        best_sh = (0, 0)
        best_ncc = -1.0
        for dy in (-2, -1, 0, 1, 2):
            for dx_off in (-2, -1, 0, 1, 2):
                pb = arr_b[4 + dy:60 + dy, 4 + dx_off:60 + dx_off, :]
                nv = _luma_ncc(pa, pb)
                if nv > best_ncc:
                    best_ncc = nv
                    best_sh = (dy, dx_off)
        sdy, sdx = best_sh
        aligned = arr_b[4 + sdy:60 + sdy, 4 + sdx:60 + sdx, :]
        ssim_v = _blockwise_ssim(pa, aligned, patch_size=8)
        rmse_v = float(np.sqrt(np.mean((pa - aligned) ** 2)))
        gncc_v = _grad_ncc(pa, aligned)
        return best_sh, best_ncc, ssim_v, rmse_v, gncc_v

    # Detect circular dermoscope vignette / aperture-dominated frames (e.g., BCN20000 black borders)
    luma_crop_a = 0.299 * crop_a[:, :, 0] + 0.587 * crop_a[:, :, 1] + 0.114 * crop_a[:, :, 2]
    luma_crop_b = 0.299 * crop_b[:, :, 0] + 0.587 * crop_b[:, :, 1] + 0.114 * crop_b[:, :, 2]
    dark_frac_crop = max(float(np.mean(luma_crop_a < 0.10)), float(np.mean(luma_crop_b < 0.10)))
    max_border_vig = max(float(rec_a.get("border_vignette_ratio") or 0.0), float(rec_b.get("border_vignette_ratio") or 0.0))
    vignette_dominant = bool(max_border_vig >= 0.25 or dark_frac_crop >= 0.10)

    def _evaluate_scale_pair(
        full_like_a: np.ndarray,
        full_like_b: np.ndarray,
        reg_a: np.ndarray,
        reg_b: np.ndarray,
        in_a: np.ndarray,
        in_b: np.ndarray,
        d_p_scale: int,
        d_d_scale: int,
        scale_label: str,
    ) -> Dict[str, Any]:
        sh, al_ncc_reg, ssim_reg, rmse_reg, gncc_reg = _aligned_patch_metrics(reg_a, reg_b)
        _, al_ncc_in, ssim_in, rmse_in, gncc_in = _aligned_patch_metrics(in_a, in_b)
        ssim_fl = _blockwise_ssim(full_like_a, full_like_b, patch_size=8)
        ncc_fl = _luma_ncc(full_like_a, full_like_b)
        chist_reg = _color_hist_cosine(reg_a, reg_b, bins=16)
        chist_in = _color_hist_cosine(in_a, in_b, bins=16)
        best_ssim_s = max(ssim_fl, ssim_reg)
        best_ncc_s = max(ncc_fl, al_ncc_reg)

        if vignette_dominant:
            # Never allow vignette-ring similarity to inflate confirmation on dark-bordered images;
            # require interior lesion aperture agreement inside 50% center region.
            std_conf = (
                ssim_in >= 0.90
                and al_ncc_in >= 0.92
                and chist_in >= 0.88
                and rmse_in <= 0.08
                and gncc_in >= 0.78
                and d_p_scale <= 4
                and d_d_scale <= 6
            )
            wb_conf = (
                ssim_in >= 0.92
                and al_ncc_in >= 0.97
                and gncc_in >= 0.82
                and chist_in >= 0.80
                and d_p_scale <= 2
                and d_d_scale <= 2
            )
            conf = std_conf or wb_conf
            rev = (
                ssim_in >= 0.74
                and al_ncc_in >= 0.80
                and chist_in >= 0.80
                and rmse_in <= 0.14
                and gncc_in >= 0.50
            )
        else:
            std_conf = (
                ssim_reg >= 0.90
                and best_ncc_s >= 0.92
                and chist_reg >= 0.90
                and rmse_reg <= 0.08
                and gncc_reg >= 0.78
                and d_p_scale <= 4
                and d_d_scale <= 6
            )
            wb_conf = (
                ssim_reg >= 0.92
                and ssim_in >= 0.90
                and al_ncc_reg >= 0.97
                and al_ncc_in >= 0.96
                and gncc_reg >= 0.80
                and chist_reg >= 0.80
                and d_p_scale <= 2
                and d_d_scale <= 2
            )
            conf = std_conf or wb_conf
            rev = (
                best_ssim_s >= 0.72
                and best_ncc_s >= 0.78
                and chist_reg >= 0.80
                and rmse_reg <= 0.14
            )

        tier = 2 if conf else (1 if rev else 0)
        return {
            "confirmed": conf,
            "in_review_band": rev,
            "tier": tier,
            "matched_scale_pair": scale_label,
            "metrics": {
                "aspect_ratio_diff": aspect_ratio_diff,
                "ssim_full": round(ssim_fl, 4),
                "ssim_crop": round(ssim_reg, 4),
                "ssim_inner": round(ssim_in, 4),
                "ncc_full": round(ncc_fl, 4),
                "aligned_ncc_crop": round(al_ncc_reg, 4),
                "aligned_ncc_inner": round(al_ncc_in, 4),
                "best_shift_px": list(sh),
                "color_hist_corr": round(chist_reg, 4),
                "color_hist_inner": round(chist_in, 4),
                "rgb_rmse_crop": round(rmse_reg, 4),
                "rgb_rmse_inner": round(rmse_in, 4),
                "mean_rgb_l1_crop": round(mean_rgb_l1_crop, 4),
                "grad_ncc_crop": round(gncc_reg, 4),
                "grad_ncc_inner": round(gncc_in, 4),
                "dark_frac_crop": round(dark_frac_crop, 4),
                "vignette_dominant": vignette_dominant,
                "matched_scale_pair": scale_label,
                "low_information_involved": False,
            },
        }

    d_p = min(candidate_meta["phash_distance"], candidate_meta["phash_crop_distance"])
    d_d = min(candidate_meta["dhash_distance"], candidate_meta["dhash_crop_distance"])
    label_conflict = rec_a["dx"] != rec_b["dx"]

    best_eval = _evaluate_scale_pair(full_a, full_b, crop_a, crop_b, inner_a, inner_b, d_p, d_d, "same_scale")

    # Multi-scale cross-crop verification only when same-scale did not confirm and
    # aligned cross-scale hash evidence falls within strict perceptual gates.
    if not best_eval["confirmed"]:
        cross_specs = [
            ("crop90_vs_full", "crop90", "full", "crop90_inner", "inner", "phash_crop90", "phash", "dhash_crop90", "dhash"),
            ("full_vs_crop90", "full", "crop90", "inner", "crop90_inner", "phash", "phash_crop90", "dhash", "dhash_crop90"),
            ("crop80_vs_full", "crop", "full", "crop80_inner", "inner", "phash_crop", "phash", "dhash_crop", "dhash"),
            ("full_vs_crop80", "full", "crop", "inner", "crop80_inner", "phash", "phash_crop", "dhash", "dhash_crop"),
        ]
        for label_s, key_ra, key_rb, key_ia, key_ib, pk_a, pk_b, dk_a, dk_b in cross_specs:
            if key_ra not in ta or key_rb not in tb or key_ia not in ta or key_ib not in tb:
                continue
            d_p_s = hamming_distance_hex(rec_a.get(pk_a) or "", rec_b.get(pk_b) or "")
            d_d_s = hamming_distance_hex(rec_a.get(dk_a) or "", rec_b.get(dk_b) or "")
            if d_p_s > 6 or d_d_s > 8:
                continue
            cand_eval = _evaluate_scale_pair(
                ta[key_ra], tb[key_rb], ta[key_ra], tb[key_rb], ta[key_ia], tb[key_ib], d_p_s, d_d_s, label_s
            )
            best_score = (best_eval["tier"], best_eval["metrics"]["ssim_inner"], best_eval["metrics"]["ssim_crop"])
            cand_score = (cand_eval["tier"], cand_eval["metrics"]["ssim_inner"], cand_eval["metrics"]["ssim_crop"])
            if cand_score > best_score:
                best_eval = cand_eval
                if best_eval["confirmed"]:
                    break

    confirmed = best_eval["confirmed"]
    in_review_band = best_eval["in_review_band"]
    sec_metrics = best_eval["metrics"]

    if confirmed:
        status = CONFIRMED_LABEL_CONFLICT if label_conflict else CONFIRMED_NEAR_DUPLICATE
        reason = (
            "secondary_cross_scale_structural_match_confirmed"
            if sec_metrics.get("matched_scale_pair") != "same_scale"
            else "secondary_visual_and_structural_match_confirmed"
        )
    elif in_review_band:
        if label_conflict:
            status = POTENTIAL_LABEL_CONFLICT
            reason = "moderate_visual_similarity_with_label_disagreement"
        elif rec_a["split"] != rec_b["split"]:
            status = REVIEW_REQUIRED
            reason = "moderate_cross_split_visual_similarity"
        else:
            status = NEAR_DUPLICATE_CANDIDATE
            reason = "moderate_within_split_visual_similarity"
    else:
        status = REJECTED_SIMILARITY
        reason = (
            "rejected_vignette_aperture_artifact"
            if vignette_dominant
            else "failed_secondary_ssim_ncc_texture_thresholds"
        )

    return {
        **candidate_meta,
        "evidence_status": status,
        "decision_reason": reason,
        "secondary_metrics": sec_metrics,
    }


class _DisjointSet:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


# ============================================================================
# Main Dataset Governance Auditor
# ============================================================================

class DatasetGovernanceAuditor:
    """
    Full-manifest read-only dataset governance auditor for V17.0.2.
    Never overwrites canonical unified_train.csv / unified_val.csv / unified_test.csv.
    """

    SPLIT_PRIORITY = {"test": 0, "val": 1, "train": 2}
    SPLIT_MANIFEST_FILENAMES = {
        "train": CANONICAL_MANIFEST_FILENAMES["train"],
        "val": CANONICAL_MANIFEST_FILENAMES["val"],
        "test": CANONICAL_MANIFEST_FILENAMES["test"],
    }

    def __init__(
        self,
        project_root: Path,
        manifest_dir: Optional[Path] = None,
        cache_path: Optional[Path] = None,
    ):
        self.project_root = Path(project_root).resolve()
        self.manifest_dir = Path(manifest_dir) if manifest_dir else (self.project_root / "data" / "manifests")
        default_cache = self.project_root / "artifacts" / "reports" / "v17_digest_cache.json"
        self.cache = DigestCache(cache_path or default_cache)

    @staticmethod
    def _classify_lesion_provenance(lesion_id: Any) -> str:
        s = "" if pd.isna(lesion_id) else str(lesion_id).strip()
        if not s:
            return MISSING_LESION_ID
        if s.startswith("HAM_SINGLE_") or s.startswith("ISIC_SINGLE_"):
            return SYNTHETIC_SINGLETON_ID
        return AUTHENTIC_LESION_ID

    @staticmethod
    def _classify_patient_provenance(row: pd.Series) -> str:
        val = row.get("patient_id")
        s = "" if (val is None or pd.isna(val)) else str(val).strip()
        return AUTHENTIC_PATIENT_ID if s else MISSING_PATIENT_ID

    @staticmethod
    def _infer_source_dataset(row: pd.Series) -> str:
        for col in ("dataset_source", "source_dataset", "dataset", "source"):
            val = row.get(col)
            if val is not None and pd.notna(val) and str(val).strip():
                return str(val).strip()
        image_id = str(row.get("image_id", "")).strip()
        if image_id.startswith("HAM_"):
            return "HAM10000"
        if image_id.startswith("ISIC_"):
            return "ISIC"
        return "UNKNOWN"

    @staticmethod
    def _metadata_completeness_score(row: pd.Series, lesion_prov: str, patient_prov: str) -> int:
        score = 0
        if lesion_prov == AUTHENTIC_LESION_ID:
            score += 2
        if patient_prov == AUTHENTIC_PATIENT_ID:
            score += 2
        for col in ("age", "sex", "localization", "dx_type"):
            val = row.get(col)
            if val is not None and pd.notna(val):
                s = str(val).strip().lower()
                if s and s not in {"unknown", "nan", "none", ""}:
                    score += 1
        return score

    @classmethod
    def _select_deterministic_representative(cls, members: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Deterministic representative rule for same-label exact/confirmed duplicate clusters."""
        def _rank(m: Dict[str, Any]) -> Tuple[Any, ...]:
            src = str(m.get("source_dataset", "")).upper()
            src_prio = 0 if "HAM" in src else (1 if "ISIC" in src else 2)
            auth_prio = 0 if m.get("lesion_provenance") == AUTHENTIC_LESION_ID else 1
            res_area = int((m.get("width") or 0) * (m.get("height") or 0))
            return (
                cls.SPLIT_PRIORITY.get(m["split"], 99),
                auth_prio,
                src_prio,
                -int(m.get("metadata_completeness_score", 0)),
                -res_area,
                str(m["image_id"]),
            )
        return sorted(members, key=_rank)[0]

    def _audit_quarantine_and_overlaps(
        self,
        records: List[Dict[str, Any]],
        fallback_index: Dict[str, Path],
    ) -> Dict[str, Any]:
        """
        Matches quarantined records against active records by BOTH image_id and file SHA-256,
        classifying each overlap as PERMITTED, UNRESOLVED, or PROHIBITED.
        """
        quarantine_files = sorted(self.manifest_dir.glob("*quarantin*.csv")) if self.manifest_dir.exists() else []
        excluded_classes: Dict[str, int] = {}
        files_rel: List[str] = []
        q_rows: List[Dict[str, Any]] = []

        for qpath in quarantine_files:
            try:
                rel = str(qpath.relative_to(self.project_root)).replace("\\", "/")
            except Exception:
                rel = qpath.name
            files_rel.append(rel)
            try:
                qdf = pd.read_csv(qpath)
                label_col = "original_label" if "original_label" in qdf.columns else ("dx" if "dx" in qdf.columns else None)
                src_col = "dataset_source" if "dataset_source" in qdf.columns else ("source_dataset" if "source_dataset" in qdf.columns else None)
                for idx_r, qrow in qdf.iterrows():
                    orig_lbl = str(qrow.get(label_col, "MISSING")).strip() if label_col else "MISSING"
                    excluded_classes[orig_lbl] = excluded_classes.get(orig_lbl, 0) + 1
                    qid = str(qrow.get("image_id", "")).strip()
                    qsrc = str(qrow.get(src_col, "UNKNOWN")).strip() if src_col and pd.notna(qrow.get(src_col)) else "UNKNOWN"
                    qreason = str(qrow.get("reason", "")).strip() if pd.notna(qrow.get("reason")) else ""
                    qpath_cand = resolve_image_path(qrow, self.project_root, fallback_index)
                    qsha = None
                    if qpath_cand is not None and qpath_cand.exists():
                        qsha = self.cache.get_or_compute(qpath_cand, verify_decode=False, compute_perceptual=False).get("sha256")
                    q_rows.append(
                        {
                            "row_index": int(idx_r),
                            "file": rel,
                            "image_id": qid,
                            "dataset_source": qsrc,
                            "original_label": orig_lbl,
                            "reason": qreason,
                            "sha256": qsha,
                        }
                    )
            except Exception as exc:
                files_rel[-1] = f"{rel} (unreadable: {exc})"

        by_id: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        by_sha: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for rec in records:
            by_id[rec["image_id"]].append(rec)
            if rec.get("sha256"):
                by_sha[rec["sha256"]].append(rec)

        overlaps: List[Dict[str, Any]] = []
        seen_overlap_keys: Set[Tuple[str, str, str]] = set()
        counts_by_class = {PERMITTED: 0, UNRESOLVED: 0, PROHIBITED: 0}

        for qr in q_rows:
            matched_pairs: List[Tuple[Dict[str, Any], str]] = []
            for rec in by_id.get(qr["image_id"], []):
                matched_pairs.append((rec, "IMAGE_ID_MATCH"))
            if qr["sha256"]:
                for rec in by_sha.get(qr["sha256"], []):
                    if rec["image_id"] != qr["image_id"]:
                        matched_pairs.append((rec, "SHA256_CONTENT_MATCH"))

            for rec, evidence_type in matched_pairs:
                okey = (rec["image_id"], qr["image_id"], evidence_type)
                if okey in seen_overlap_keys:
                    continue
                seen_overlap_keys.add(okey)

                q_lbl_lower = qr["original_label"].lower()
                act_dx_lower = rec["dx"].lower()
                label_agrees = q_lbl_lower == act_dx_lower
                reason_lower = qr["reason"].lower()
                is_conflict_quarantine = (
                    "conflict" in reason_lower
                    or "oncology safety" in reason_lower
                )
                is_dup_quarantine = (
                    "exact byte duplicate" in reason_lower
                    or "duplicate" in reason_lower
                )
                same_source = (
                    qr["dataset_source"].upper() == rec["source_dataset"].upper()
                    or qr["dataset_source"].upper() in {"UNKNOWN", ""}
                    or rec["source_dataset"].upper() in {"UNKNOWN", ""}
                )

                # Deterministic classification under V17-FIX010 policy
                if act_dx_lower not in CANONICAL_CLASS_MAPPING or is_conflict_quarantine:
                    classification = PROHIBITED
                    retained = False
                    res_status = "PROHIBITED_CONFLICT_OR_UNSUPPORTED_CLASS_LEAK"
                    action = f"Remove '{rec['image_id']}' ({rec['split']}) or re-run split reconciliation to prevent label conflict leakage."
                elif evidence_type == "IMAGE_ID_MATCH":
                    if is_dup_quarantine or same_source:
                        classification = PROHIBITED
                        retained = False
                        res_status = "PROHIBITED_QUARANTINED_RECORD_PRESENT_IN_ACTIVE_SPLIT"
                        action = f"Remove quarantined ID '{rec['image_id']}' from '{rec['split']}' manifest."
                    elif q_lbl_lower == "scc" and act_dx_lower == "akiec" and not same_source:
                        classification = UNRESOLVED
                        retained = True
                        res_status = "UNRESOLVED_CROSS_SOURCE_TAXONOMY_BOUNDARY"
                        action = (
                            f"HAM10000 active '{rec['image_id']}' is labeled 'akiec' (Bowen/intraepithelial carcinoma) "
                            f"while {qr['dataset_source']} quarantined the same ID under 'SCC'. Document cross-source "
                            "taxonomy boundary explicitly and resolve cohort mapping before merging external SCC splits."
                        )
                    else:
                        classification = PROHIBITED
                        retained = False
                        res_status = "PROHIBITED_CROSS_SOURCE_LABEL_MISMATCH"
                        action = f"Resolve label disagreement between {rec['source_dataset']} ({act_dx_lower}) and {qr['dataset_source']} ({qr['original_label']})."
                else:
                    # SHA256_CONTENT_MATCH with a different image_id
                    if is_dup_quarantine and label_agrees:
                        classification = PERMITTED
                        retained = True
                        res_status = "PERMITTED_RETAINED_CANONICAL_REPRESENTATIVE"
                        action = (
                            f"No removal needed: '{rec['image_id']}' ({rec['split']}) is the intentionally retained canonical "
                            f"representative for deduplicated twin '{qr['image_id']}'."
                        )
                    else:
                        classification = PROHIBITED
                        retained = False
                        res_status = "PROHIBITED_SHA256_QUARANTINE_CONTENT_LEAK"
                        action = f"Quarantined image content matching '{rec['image_id']}' leaked across manifests."

                counts_by_class[classification] += 1
                overlaps.append(
                    {
                        "classification": classification,
                        "active_image_id": rec["image_id"],
                        "active_split": rec["split"],
                        "active_dx": rec["dx"],
                        "active_source_dataset": rec["source_dataset"],
                        "quarantine_record_id": qr["image_id"],
                        "quarantine_source_dataset": qr["dataset_source"],
                        "quarantine_original_label": qr["original_label"],
                        "quarantine_file": qr["file"],
                        "file_sha256": rec["sha256"],
                        "label_agreement": label_agrees,
                        "quarantine_reason": qr["reason"],
                        "overlap_evidence": evidence_type,
                        "canonical_representative_retained": retained,
                        "resolution_status": res_status,
                        "proposed_corrective_action": action,
                    }
                )

        prohibited_ids = sorted({o["active_image_id"] for o in overlaps if o["classification"] == PROHIBITED})
        unresolved_ids = sorted({o["active_image_id"] for o in overlaps if o["classification"] == UNRESOLVED})
        permitted_ids = sorted({o["active_image_id"] for o in overlaps if o["classification"] == PERMITTED})

        if counts_by_class[PROHIBITED] > 0:
            iso_status = "FAILED_PROHIBITED_OVERLAP"
        elif counts_by_class[UNRESOLVED] > 0:
            iso_status = "UNRESOLVED_CROSS_SOURCE_REVIEW"
        else:
            iso_status = "CLEAN"

        summary_audit = {
            "files_found": files_rel,
            "total_quarantined_rows": len(q_rows),
            "excluded_classes": excluded_classes,
            "total_overlaps": len(overlaps),
            "permitted_overlap_count": counts_by_class[PERMITTED],
            "unresolved_overlap_count": counts_by_class[UNRESOLVED],
            "prohibited_overlap_count": counts_by_class[PROHIBITED],
            "unique_active_ids_in_overlaps": len({o["active_image_id"] for o in overlaps}),
            "quarantine_isolation_status": iso_status,
            "quarantine_gate_passed": counts_by_class[PROHIBITED] == 0,
            "cleanly_isolated": (counts_by_class[PROHIBITED] == 0 and counts_by_class[UNRESOLVED] == 0),
            "prohibited_active_image_ids": prohibited_ids,
            "unresolved_active_image_ids_sample": unresolved_ids[:100],
            "permitted_active_image_ids": permitted_ids,
            "active_overlap_image_ids": sorted({o["active_image_id"] for o in overlaps})[:200],
        }

        detailed_overlap_report = {
            "report_version": "v17.0.2",
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "quarantine_files": files_rel,
            "total_quarantined_rows": len(q_rows),
            "excluded_classes": excluded_classes,
            "summary": {
                "total_overlaps": len(overlaps),
                "permitted_overlaps": counts_by_class[PERMITTED],
                "unresolved_overlaps": counts_by_class[UNRESOLVED],
                "prohibited_overlaps": counts_by_class[PROHIBITED],
                "quarantine_isolation_status": iso_status,
                "quarantine_gate_passed": counts_by_class[PROHIBITED] == 0,
                "cleanly_isolated": summary_audit["cleanly_isolated"],
            },
            "policy": {
                PERMITTED: "Intentionally retained canonical representative matching deduplicated twin content/ID with label agreement.",
                UNRESOLVED: "Cross-source clinical taxonomy boundary requiring review/documentation (e.g., HAM10000 akiec vs ISIC2019 SCC on same ID).",
                PROHIBITED: "Same-source leak, conflicting-label breach, duplicate ID leak, or unsupported class present in active split.",
            },
            "overlaps": overlaps,
        }

        return {"summary": summary_audit, "detailed_report": detailed_overlap_report}

    def run_audit(
        self,
        max_hamming_phash: int = 6,
        max_hamming_dhash: int = 6,
        max_secondary_verify_pairs: int = 25000,
        max_low_info_pairs: Optional[int] = None,
        export_proposed_dir: Optional[Path] = None,
        progress_callback: Optional[Callable[[str, int, int], None]] = None,
    ) -> Dict[str, Any]:
        """
        Executes multi-stage full-manifest governance audit across train, val, and test splits.
        """
        t0 = time.time()
        fallback_index = build_fallback_image_index(self.project_root)

        split_dfs: Dict[str, pd.DataFrame] = {}
        manifest_sha256: Dict[str, str] = {}
        schema_errors: List[str] = []

        for split_name, filename in self.SPLIT_MANIFEST_FILENAMES.items():
            mpath = self.manifest_dir / filename
            if not mpath.exists():
                raise FileNotFoundError(f"Canonical manifest missing: {mpath}")
            manifest_sha256[filename] = sha256_file(mpath)
            df = pd.read_csv(mpath)
            for req in ("image_id", "dx"):
                if req not in df.columns:
                    schema_errors.append(f"{filename}: missing required column '{req}'")
            if "split" in df.columns:
                actual_splits = set(df["split"].dropna().astype(str).unique())
                expected_aliases = {split_name} | ({"validation"} if split_name == "val" else set())
                unexpected = actual_splits - expected_aliases
                if unexpected:
                    schema_errors.append(f"{filename}: unexpected split values {sorted(unexpected)}")
            split_dfs[split_name] = df

        full_manifest_name = CANONICAL_MANIFEST_FILENAMES.get("full", "unified_split_manifest.csv")
        full_manifest_path = self.manifest_dir / full_manifest_name
        if full_manifest_path.exists() and full_manifest_path.is_file():
            manifest_sha256[full_manifest_name] = sha256_file(full_manifest_path)

        dataset_version_meta: Dict[str, Any] = {"dataset_version": "v16_canonical_baseline", "approval_status": "CANONICAL_BASELINE"}
        dv_path = self.manifest_dir / "dataset_version.json"
        if dv_path.exists() and dv_path.is_file():
            try:
                dataset_version_meta = json.loads(dv_path.read_text(encoding="utf-8"))
            except Exception as exc:
                schema_errors.append(f"dataset_version.json unreadable: {exc}")

        if schema_errors:
            raise ValueError(f"Manifest schema verification failed: {schema_errors}")

        # Resolve paths across all splits first so DigestCache can compute uncached files in parallel
        resolved_rows: List[Tuple[str, int, pd.Series, Optional[Path]]] = []
        unique_paths: List[Path] = []
        seen_path_strs: Set[str] = set()

        for split_name, df in split_dfs.items():
            for row_idx, row in df.iterrows():
                rpath = resolve_image_path(row, self.project_root, fallback_index)
                if rpath is not None and rpath.exists():
                    rstr = str(rpath.resolve())
                    if rstr not in seen_path_strs:
                        seen_path_strs.add(rstr)
                        unique_paths.append(rpath)
                resolved_rows.append((split_name, int(row_idx), row, rpath))

        digest_map = self.cache.get_or_compute_batch(
            unique_paths, verify_decode=True, compute_perceptual=True
        )

        records: List[Dict[str, Any]] = []
        missing_files: List[Dict[str, Any]] = []
        unreadable_files: List[Dict[str, Any]] = []
        unsupported_dx: List[Dict[str, Any]] = []
        label_index_mismatches: List[Dict[str, Any]] = []

        split_class_counts: Dict[str, Dict[str, int]] = {sp: defaultdict(int) for sp in split_dfs}
        split_source_counts: Dict[str, Dict[str, int]] = {sp: defaultdict(int) for sp in split_dfs}
        split_prov_counts: Dict[str, Dict[str, int]] = {sp: defaultdict(int) for sp in split_dfs}
        source_prov_counts: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        metadata_completeness: Dict[str, Dict[str, int]] = {}
        real_lesion_splits: Dict[str, Set[str]] = defaultdict(set)

        for split_name, df in split_dfs.items():
            null_counts: Dict[str, int] = {}
            for col in ("lesion_id", "patient_id", "age", "sex", "localization", "dx_type"):
                if col in df.columns:
                    null_counts[col] = int(df[col].isna().sum())
                else:
                    null_counts[col] = int(len(df))
            metadata_completeness[split_name] = null_counts

        total_rows = len(resolved_rows)
        for processed, (split_name, row_idx, row, resolved_path) in enumerate(resolved_rows, start=1):
            if progress_callback and (processed % 1000 == 0 or processed == total_rows):
                progress_callback(split_name, processed, total_rows)

            image_id = str(row.get("image_id", "")).strip()
            dx = str(row.get("dx", "")).strip().lower()
            lesion_id = "" if pd.isna(row.get("lesion_id")) else str(row.get("lesion_id", "")).strip()
            lesion_prov = self._classify_lesion_provenance(lesion_id)
            patient_prov = self._classify_patient_provenance(row)
            src = self._infer_source_dataset(row)
            meta_score = self._metadata_completeness_score(row, lesion_prov, patient_prov)

            if dx not in CANONICAL_CLASS_MAPPING:
                unsupported_dx.append({"split": split_name, "image_id": image_id, "dx": dx})
            else:
                split_class_counts[split_name][dx] += 1
                for idx_col in ("target_idx", "label"):
                    if idx_col in row.index and pd.notna(row.get(idx_col)):
                        raw_idx_val = row[idx_col]
                        try:
                            parsed_idx = int(raw_idx_val)
                        except (TypeError, ValueError):
                            label_index_mismatches.append(
                                {
                                    "split": split_name,
                                    "image_id": image_id,
                                    "dx": dx,
                                    "expected_idx": CANONICAL_CLASS_MAPPING[dx],
                                    "actual_idx": str(raw_idx_val),
                                }
                            )
                            continue
                        if parsed_idx != CANONICAL_CLASS_MAPPING[dx]:
                            label_index_mismatches.append(
                                {
                                    "split": split_name,
                                    "image_id": image_id,
                                    "dx": dx,
                                    "expected_idx": CANONICAL_CLASS_MAPPING[dx],
                                    "actual_idx": parsed_idx,
                                }
                            )

            if lesion_prov == AUTHENTIC_LESION_ID:
                real_lesion_splits[lesion_id].add(split_name)

            split_source_counts[split_name][src] += 1
            split_prov_counts[split_name][lesion_prov] += 1
            split_prov_counts[split_name][patient_prov] += 1
            source_prov_counts[src][lesion_prov] += 1
            source_prov_counts[src][patient_prov] += 1
            if lesion_prov != AUTHENTIC_LESION_ID or patient_prov == MISSING_PATIENT_ID:
                split_prov_counts[split_name][UNVERIFIED_CROSS_SOURCE_IDENTITY] += 1
                source_prov_counts[src][UNVERIFIED_CROSS_SOURCE_IDENTITY] += 1

            if resolved_path is None or not resolved_path.exists():
                missing_files.append({"split": split_name, "image_id": image_id})
                digest_entry: Dict[str, Any] = {
                    "sha256": None,
                    "phash": None,
                    "phash_crop90": None,
                    "phash_crop": None,
                    "dhash": None,
                    "dhash_crop90": None,
                    "dhash_crop": None,
                    "readable": False,
                    "width": None,
                    "height": None,
                    "is_low_information": False,
                    "border_vignette_ratio": None,
                    "center_luma_std": None,
                    "error": "file_not_found",
                }
            else:
                digest_entry = digest_map[str(resolved_path.resolve())]
                if not digest_entry.get("readable", False):
                    unreadable_files.append(
                        {
                            "split": split_name,
                            "image_id": image_id,
                            "path": str(resolved_path),
                            "error": digest_entry.get("error"),
                        }
                    )

            records.append(
                {
                    "record_idx": len(records),
                    "split": split_name,
                    "source_row_idx": row_idx,
                    "image_id": image_id,
                    "dx": dx,
                    "lesion_id": lesion_id,
                    "lesion_provenance": lesion_prov,
                    "patient_provenance": patient_prov,
                    "synthetic_lesion": lesion_prov == SYNTHETIC_SINGLETON_ID,
                    "source_dataset": src,
                    "metadata_completeness_score": meta_score,
                    "resolved_path": str(resolved_path.resolve()) if resolved_path else None,
                    "sha256": digest_entry.get("sha256"),
                    "phash": digest_entry.get("phash"),
                    "phash_crop90": digest_entry.get("phash_crop90"),
                    "phash_crop": digest_entry.get("phash_crop"),
                    "dhash": digest_entry.get("dhash"),
                    "dhash_crop90": digest_entry.get("dhash_crop90"),
                    "dhash_crop": digest_entry.get("dhash_crop"),
                    "readable": bool(digest_entry.get("readable", False)),
                    "width": digest_entry.get("width"),
                    "height": digest_entry.get("height"),
                    "center_luma_std": digest_entry.get("center_luma_std"),
                    "border_vignette_ratio": digest_entry.get("border_vignette_ratio"),
                    "is_low_information": bool(digest_entry.get("is_low_information", False)),
                }
            )

        self.cache.save()

        split_summary: Dict[str, Any] = {}
        for split_name, df in split_dfs.items():
            cnt = int(len(df))
            auth_rows = int(split_prov_counts[split_name].get(AUTHENTIC_LESION_ID, 0))
            syn_rows = int(split_prov_counts[split_name].get(SYNTHETIC_SINGLETON_ID, 0))
            miss_rows = int(split_prov_counts[split_name].get(MISSING_LESION_ID, 0))
            split_summary[split_name] = {
                "count": cnt,
                "authentic_lesion_rows": auth_rows,
                "synthetic_singleton_rows": syn_rows,
                "missing_lesion_rows": miss_rows,
                "missing_patient_rows": int(split_prov_counts[split_name].get(MISSING_PATIENT_ID, 0)),
                "synthetic_singleton_pct": round((syn_rows / max(1, cnt)) * 100.0, 2),
                "class_counts": {c: split_class_counts[split_name].get(c, 0) for c in CANONICAL_CLASSES},
                "source_counts": dict(split_source_counts[split_name]),
            }

        # Real lesion leakage across splits
        leaked_lesions = {lid: sorted(splits) for lid, splits in real_lesion_splits.items() if len(splits) > 1}

        # Image ID uniqueness across splits and within splits
        id_locations: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        sha_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for rec in records:
            id_locations[rec["image_id"]].append(rec)
            if rec["sha256"]:
                sha_groups[rec["sha256"]].append(rec)

        cross_split_image_ids: List[Dict[str, Any]] = []
        within_split_image_ids: List[Dict[str, Any]] = []
        for iid, grp in id_locations.items():
            if len(grp) > 1:
                splits = sorted({g["split"] for g in grp})
                item = {"image_id": iid, "splits": splits, "count": len(grp)}
                if len(splits) > 1:
                    cross_split_image_ids.append(item)
                else:
                    within_split_image_ids.append(item)

        # Level A — Exact SHA-256 Duplicate Verification
        cross_split_exact_groups: List[Dict[str, Any]] = []
        within_split_exact_groups: List[Dict[str, Any]] = []
        exact_label_conflicts: List[Dict[str, Any]] = []
        exact_dup_pair_count = 0

        for sha, grp in sorted(sha_groups.items(), key=lambda kv: kv[0]):
            if len(grp) <= 1:
                continue
            exact_dup_pair_count += (len(grp) * (len(grp) - 1)) // 2
            splits = sorted({g["split"] for g in grp})
            dxs = sorted({g["dx"] for g in grp})
            has_conflict = len(dxs) > 1
            group_id = f"EXACT_{sha[:16]}"
            if has_conflict:
                keeper = None
                dropped_ids: List[str] = []
                res_policy = "MANUAL_CLINICAL_REVIEW_REQUIRED_NO_MAJORITY_VOTE"
                ev_status = CONFIRMED_EXACT_LABEL_CONFLICT
            else:
                keeper = self._select_deterministic_representative(grp)
                dropped_ids = [g["image_id"] for g in grp if g["image_id"] != keeper["image_id"] or g["split"] != keeper["split"]]
                res_policy = "DETERMINISTIC_PRIORITY_SPLIT_SOURCE_METADATA"
                ev_status = EXACT_DUPLICATE

            payload = {
                "group_id": group_id,
                "group_size": len(grp),
                "count": len(grp),
                "split": splits[0] if len(splits) == 1 else ",".join(splits),
                "splits": splits,
                "sha256": sha,
                "image_ids": [g["image_id"] for g in grp],
                "source_datasets": sorted({g["source_dataset"] for g in grp}),
                "lesion_ids": [g["lesion_id"] for g in grp],
                "labels": dxs,
                "dxs": dxs,
                "label_conflict": has_conflict,
                "evidence_status": ev_status,
                "resolution_policy": res_policy,
                "proposed_canonical_representative": keeper["image_id"] if keeper else None,
                "proposed_canonical_split": keeper["split"] if keeper else None,
                "dropped_image_ids": dropped_ids,
                "members": [
                    {
                        "image_id": g["image_id"],
                        "split": g["split"],
                        "dx": g["dx"],
                        "source_dataset": g["source_dataset"],
                        "lesion_id": g["lesion_id"],
                        "lesion_provenance": g["lesion_provenance"],
                        "metadata_completeness_score": g["metadata_completeness_score"],
                        "width": g["width"],
                        "height": g["height"],
                    }
                    for g in grp
                ],
            }
            if len(splits) > 1:
                cross_split_exact_groups.append(payload)
            else:
                within_split_exact_groups.append(payload)
            if has_conflict:
                exact_label_conflicts.append(payload)

        # Level B — Multi-Signal Perceptual Candidate Screening (Bounded Memory, Same-Scale + Cross-Scale)
        raw_phash_pairs = _blockwise_hamming_index_pairs(
            [r["phash"] for r in records], max_hamming=max_hamming_phash
        )
        raw_crop_pairs = _blockwise_hamming_index_pairs(
            [r["phash_crop"] for r in records], max_hamming=max_hamming_phash
        )
        raw_cross90_pairs = _blockwise_cross_hamming_index_pairs(
            [r["phash"] for r in records],
            [r["phash_crop90"] for r in records],
            max_hamming=max_hamming_phash,
        )
        raw_cross80_pairs = _blockwise_cross_hamming_index_pairs(
            [r["phash"] for r in records],
            [r["phash_crop"] for r in records],
            max_hamming=max_hamming_phash,
        )
        candidate_indices = (
            set(raw_phash_pairs.keys())
            | set(raw_crop_pairs.keys())
            | set(raw_cross90_pairs.keys())
            | set(raw_cross80_pairs.keys())
        )

        # Prepack uint8 64-bit hashes for fast O(1) same-scale and cross-scale Hamming checks
        def _pack_hashes(field: str) -> Tuple[np.ndarray, np.ndarray]:
            arr = np.zeros((len(records), 8), dtype=np.uint8)
            valid = np.zeros(len(records), dtype=bool)
            for idx, rec in enumerate(records):
                hx = rec.get(field)
                if hx:
                    arr[idx] = np.frombuffer(bytes.fromhex(str(hx).zfill(16)), dtype=np.uint8)
                    valid[idx] = True
            return arr, valid

        p_arr, p_ok = _pack_hashes("phash")
        p90_arr, p90_ok = _pack_hashes("phash_crop90")
        pc_arr, pc_ok = _pack_hashes("phash_crop")
        d_arr, d_ok = _pack_hashes("dhash")
        d90_arr, d90_ok = _pack_hashes("dhash_crop90")
        dc_arr, dc_ok = _pack_hashes("dhash_crop")

        def _hdist(arr: np.ndarray, ok: np.ndarray, i: int, j: int) -> int:
            if not (ok[i] and ok[j]):
                return 64
            return int(_POPCOUNT_LUT[arr[i] ^ arr[j]].sum())

        def _hdist_cross(
            arr_l: np.ndarray,
            ok_l: np.ndarray,
            i: int,
            arr_r: np.ndarray,
            ok_r: np.ndarray,
            j: int,
        ) -> int:
            if not (ok_l[i] and ok_r[j]):
                return 64
            return int(_POPCOUNT_LUT[arr_l[i] ^ arr_r[j]].sum())

        low_info_count = sum(1 for r in records if r["is_low_information"])
        high_vignette_count = sum(1 for r in records if (r.get("border_vignette_ratio") or 0.0) >= 0.45)
        low_info_pair_cap_applied = False
        low_info_pairs_kept = 0
        within_split_same_label_low_info_kept = 0
        raw_low_info_pairs_seen = 0
        low_info_pairs_capped = 0
        low_info_pairs_capped_cross_split = 0
        low_info_pairs_capped_label_conflict = 0
        low_info_capped_queue_items: List[Dict[str, Any]] = []
        unique_capped_low_info_images: Set[str] = set()
        eff_max_low_info_pairs = (
            int(max_low_info_pairs)
            if max_low_info_pairs is not None
            else (1000 if low_info_count > 50 else 100000)
        )

        level_b_candidates: List[Tuple[int, int, Dict[str, Any]]] = []
        for idx_a, idx_b in sorted(candidate_indices):
            ra, rb = records[idx_a], records[idx_b]
            if ra.get("sha256") and ra.get("sha256") == rb.get("sha256"):
                continue

            d_p = _hdist(p_arr, p_ok, idx_a, idx_b)
            d_pc = _hdist(pc_arr, pc_ok, idx_a, idx_b)
            d_d = _hdist(d_arr, d_ok, idx_a, idx_b)
            d_dc = _hdist(dc_arr, dc_ok, idx_a, idx_b)

            d_p_a90_bf = _hdist_cross(p90_arr, p90_ok, idx_a, p_arr, p_ok, idx_b)
            d_p_af_b90 = _hdist_cross(p_arr, p_ok, idx_a, p90_arr, p90_ok, idx_b)
            d_d_a90_bf = _hdist_cross(d90_arr, d90_ok, idx_a, d_arr, d_ok, idx_b)
            d_d_af_b90 = _hdist_cross(d_arr, d_ok, idx_a, d90_arr, d90_ok, idx_b)

            d_p_a80_bf = _hdist_cross(pc_arr, pc_ok, idx_a, p_arr, p_ok, idx_b)
            d_p_af_b80 = _hdist_cross(p_arr, p_ok, idx_a, pc_arr, pc_ok, idx_b)
            d_d_a80_bf = _hdist_cross(dc_arr, dc_ok, idx_a, d_arr, d_ok, idx_b)
            d_d_af_b80 = _hdist_cross(d_arr, d_ok, idx_a, dc_arr, dc_ok, idx_b)

            cond_same_scale = (
                (d_p <= max_hamming_phash and d_pc <= max_hamming_phash + 2 and min(d_d, d_dc) <= max_hamming_dhash + 4)
                or (d_pc <= max_hamming_phash and d_dc <= max_hamming_dhash + 2)
                or (min(d_p, d_pc) <= 2)
            )
            cond_cross_scale = (
                (d_p_a90_bf <= max_hamming_phash and d_d_a90_bf <= max_hamming_dhash + 2)
                or (d_p_af_b90 <= max_hamming_phash and d_d_af_b90 <= max_hamming_dhash + 2)
                or (d_p_a80_bf <= max_hamming_phash and d_d_a80_bf <= max_hamming_dhash + 2)
                or (d_p_af_b80 <= max_hamming_phash and d_d_af_b80 <= max_hamming_dhash + 2)
            )
            if not (cond_same_scale or cond_cross_scale):
                continue

            is_cross_split = ra["split"] != rb["split"]
            is_label_conflict = ra["dx"] != rb["dx"]

            meta = {
                "a_image_id": ra["image_id"],
                "a_split": ra["split"],
                "a_dx": ra["dx"],
                "a_lesion_id": ra["lesion_id"],
                "a_source": ra["source_dataset"],
                "b_image_id": rb["image_id"],
                "b_split": rb["split"],
                "b_dx": rb["dx"],
                "b_lesion_id": rb["lesion_id"],
                "b_source": rb["source_dataset"],
                "cross_split": is_cross_split,
                "label_conflict": is_label_conflict,
                "phash_distance": d_p,
                "phash_crop_distance": d_pc,
                "dhash_distance": d_d,
                "dhash_crop_distance": d_dc,
                "phash_cross90_distance": min(d_p_a90_bf, d_p_af_b90),
                "phash_cross80_distance": min(d_p_a80_bf, d_p_af_b80),
                "dhash_cross90_distance": min(d_d_a90_bf, d_d_af_b90),
                "dhash_cross80_distance": min(d_d_a80_bf, d_d_af_b80),
                "min_phash_distance": min(d_p, d_pc, d_p_a90_bf, d_p_af_b90, d_p_a80_bf, d_p_af_b80),
            }

            if ra["is_low_information"] and rb["is_low_information"]:
                raw_low_info_pairs_seen += 1
                # Never drop cross-split or label-conflicting low-information pairs under the Level B cap;
                # only excess within-split same-label low-info pairs are deferred to unresolved budget tracking.
                if (not is_cross_split) and (not is_label_conflict):
                    if within_split_same_label_low_info_kept >= eff_max_low_info_pairs:
                        low_info_pair_cap_applied = True
                        low_info_pairs_capped += 1
                        unique_capped_low_info_images.add(ra["image_id"])
                        unique_capped_low_info_images.add(rb["image_id"])
                        if len(low_info_capped_queue_items) < 10000:
                            low_info_capped_queue_items.append(
                                {
                                    **meta,
                                    "evidence_status": REVIEW_REQUIRED,
                                    "decision_reason": "unverified_due_to_low_information_cap",
                                    "secondary_metrics": None,
                                }
                            )
                        continue
                    within_split_same_label_low_info_kept += 1
                low_info_pairs_kept += 1

            level_b_candidates.append((idx_a, idx_b, meta))

        # Prioritize lowest perceptual distances + cross-split pairs when enforcing verify budget
        level_b_candidates.sort(
            key=lambda item: (item[2]["min_phash_distance"], 0 if item[2]["cross_split"] else 1, item[0], item[1])
        )
        candidate_truncation_applied = len(level_b_candidates) > max_secondary_verify_pairs
        to_verify = level_b_candidates[:max_secondary_verify_pairs]
        overflow = level_b_candidates[max_secondary_verify_pairs:]

        # Level C & Level D — Secondary Verification & Classification
        thumb_cache = _ThumbnailCache(max_items=1024)
        status_counts: Counter = Counter()
        confirmed_near_pairs: List[Dict[str, Any]] = []
        confirmed_near_conflicts: List[Dict[str, Any]] = []
        review_queue_pairs: List[Dict[str, Any]] = []
        rejected_pairs_sample: List[Dict[str, Any]] = []
        insufficient_pairs_sample: List[Dict[str, Any]] = []

        unique_candidate_images: Set[str] = set()
        cross_split_candidate_count = 0
        cross_split_confirmed_candidate_pairs = 0
        cross_split_rejected_candidate_pairs = 0
        cross_split_verified_unresolved_candidate_pairs = 0

        for idx_a, idx_b, meta in to_verify:
            ra, rb = records[idx_a], records[idx_b]
            unique_candidate_images.add(ra["image_id"])
            unique_candidate_images.add(rb["image_id"])
            if meta["cross_split"]:
                cross_split_candidate_count += 1

            verified = verify_candidate_pair(ra, rb, meta, thumb_cache)
            st = verified["evidence_status"]
            status_counts[st] += 1

            if st == CONFIRMED_NEAR_DUPLICATE:
                confirmed_near_pairs.append(verified)
                if meta["cross_split"]:
                    cross_split_confirmed_candidate_pairs += 1
            elif st == CONFIRMED_LABEL_CONFLICT:
                confirmed_near_conflicts.append(verified)
                if meta["cross_split"]:
                    cross_split_confirmed_candidate_pairs += 1
            elif st in UNCONFIRMED_QUEUE_STATUSES:
                review_queue_pairs.append(verified)
                if meta["cross_split"]:
                    cross_split_verified_unresolved_candidate_pairs += 1
                if st == INSUFFICIENT_EVIDENCE and len(insufficient_pairs_sample) < 50:
                    insufficient_pairs_sample.append(verified)
            elif st == REJECTED_SIMILARITY:
                if meta["cross_split"]:
                    cross_split_rejected_candidate_pairs += 1
                if len(rejected_pairs_sample) < 50:
                    rejected_pairs_sample.append(verified)

        cross_split_overflow_count = 0
        for idx_a, idx_b, meta in overflow:
            ra, rb = records[idx_a], records[idx_b]
            unique_candidate_images.add(ra["image_id"])
            unique_candidate_images.add(rb["image_id"])
            if meta["cross_split"]:
                cross_split_candidate_count += 1
                cross_split_overflow_count += 1
            st = REVIEW_REQUIRED
            status_counts[st] += 1
            review_queue_pairs.append(
                {
                    **meta,
                    "evidence_status": st,
                    "decision_reason": "unverified_due_to_secondary_verification_budget",
                    "secondary_metrics": None,
                }
            )

        if low_info_pairs_capped > 0:
            status_counts[REVIEW_REQUIRED] += low_info_pairs_capped
            review_queue_pairs.extend(low_info_capped_queue_items)
            unique_candidate_images.update(unique_capped_low_info_images)

        # Level E — Quarantine Overlap Classification (ID + SHA-256)
        quarantine_bundle = self._audit_quarantine_and_overlaps(records, fallback_index)
        self.cache.save()
        quarantine_info = quarantine_bundle["summary"]
        quarantine_detailed = quarantine_bundle["detailed_report"]

        # Confirmed vs Potential & Explicit Accounting Counters (Checks #7, #8, #9)
        confirmed_dup_pairs_all = confirmed_near_pairs + confirmed_near_conflicts
        confirmed_candidate_pairs = len(confirmed_dup_pairs_all)
        rejected_candidate_pairs = status_counts.get(REJECTED_SIMILARITY, 0)
        generated_candidate_pairs = len(level_b_candidates) + low_info_pairs_capped
        verified_candidate_pairs = len(to_verify)
        budget_excluded_pairs = len(overflow) + low_info_pairs_capped
        budget_excluded_cross_split_pairs = cross_split_overflow_count + low_info_pairs_capped_cross_split
        verified_unresolved_candidate_pairs = (
            verified_candidate_pairs - confirmed_candidate_pairs - rejected_candidate_pairs
        )
        unresolved_candidate_count = verified_unresolved_candidate_pairs + budget_excluded_pairs
        cross_split_unresolved_candidate_pairs = (
            cross_split_verified_unresolved_candidate_pairs + budget_excluded_cross_split_pairs
        )
        potential_label_conflict_count = status_counts.get(POTENTIAL_LABEL_CONFLICT, 0)
        confirmed_label_conflict_count = len(exact_label_conflicts) + len(confirmed_near_conflicts)

        # Non-destructive export (`v17_proposed`) using CONFIRMED edges ONLY (V17-FIX007)
        proposed_export = None
        if export_proposed_dir is not None:
            proposed_export = self._export_proposed_manifests(
                split_dfs=split_dfs,
                records=records,
                exact_groups=cross_split_exact_groups + within_split_exact_groups,
                confirmed_near_pairs=confirmed_dup_pairs_all,
                review_queue_pairs=review_queue_pairs,
                within_split_groups=within_split_exact_groups,
                out_dir=Path(export_proposed_dir),
                preserve_eval_partitions=True,
            )

        # Gate evaluation (V17-FIX016)
        gate_failure_reasons: List[str] = []
        if missing_files:
            gate_failure_reasons.append(f"{len(missing_files)} missing image files")
        if unreadable_files:
            gate_failure_reasons.append(f"{len(unreadable_files)} unreadable/corrupt image files")
        if unsupported_dx:
            gate_failure_reasons.append(f"{len(unsupported_dx)} unsupported diagnosis labels")
        if label_index_mismatches:
            gate_failure_reasons.append(f"{len(label_index_mismatches)} label index mismatches")
        if cross_split_image_ids:
            gate_failure_reasons.append(f"{len(cross_split_image_ids)} cross-split image_id collisions")
        if leaked_lesions:
            gate_failure_reasons.append(f"{len(leaked_lesions)} leaked real lesion_id groupings")
        if cross_split_exact_groups:
            gate_failure_reasons.append(f"{len(cross_split_exact_groups)} cross-split exact SHA-256 duplicate groups")
        if exact_label_conflicts:
            gate_failure_reasons.append(f"{len(exact_label_conflicts)} confirmed exact duplicate label conflicts")
        if confirmed_near_conflicts:
            gate_failure_reasons.append(f"{len(confirmed_near_conflicts)} confirmed near-duplicate label conflicts")
        if low_info_pairs_capped_cross_split > 0:
            gate_failure_reasons.append(
                f"{low_info_pairs_capped_cross_split} cross-split low-information pairs excluded by cap"
            )
        if not quarantine_info["quarantine_gate_passed"]:
            gate_failure_reasons.append(
                f"{quarantine_info['prohibited_overlap_count']} PROHIBITED quarantine overlaps detected"
            )

        integrity_gate_passed = len(gate_failure_reasons) == 0

        # Dependent Training Readiness Gate (Check #11: blocks training on material unresolved risks)
        training_block_reasons: List[str] = list(gate_failure_reasons)
        if quarantine_info["unresolved_overlap_count"] > 0:
            training_block_reasons.append(
                f"{quarantine_info['unresolved_overlap_count']} UNRESOLVED cross-source quarantine taxonomy "
                "boundary overlaps require resolution before dependent training"
            )
        if cross_split_unresolved_candidate_pairs > 0:
            training_block_reasons.append(
                f"{cross_split_unresolved_candidate_pairs} cross-split unresolved perceptual candidates/conflicts "
                "require adjudication before dependent training"
            )
        if budget_excluded_cross_split_pairs > 0:
            training_block_reasons.append(
                f"{budget_excluded_cross_split_pairs} cross-split candidate pairs excluded by secondary verification budget"
            )
        dependent_training_allowed = len(training_block_reasons) == 0

        # Provenance Totals (V17-FIX012)
        total_auth_lesions = sum(s["authentic_lesion_rows"] for s in split_summary.values())
        total_synth_singletons = sum(s["synthetic_singleton_rows"] for s in split_summary.values())
        total_missing_lesions = sum(s["missing_lesion_rows"] for s in split_summary.values())
        total_missing_patients = sum(s["missing_patient_rows"] for s in split_summary.values())

        config_payload = {
            "algorithm_version": ALGORITHM_VERSION,
            "max_hamming_phash": max_hamming_phash,
            "max_hamming_dhash": max_hamming_dhash,
            "max_secondary_verify_pairs": max_secondary_verify_pairs,
            "max_low_info_pairs": eff_max_low_info_pairs,
            "low_info_std_threshold": _LOW_INFO_STD_THRESHOLD,
        }
        config_hash = hashlib.sha256(json.dumps(config_payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]
        elapsed = round(time.time() - t0, 3)

        counters = {
            "total_records": total_rows,
            "unique_image_identifiers": len(id_locations),
            "successfully_verified_files": total_rows - len(missing_files) - len(unreadable_files),
            "missing_files": len(missing_files),
            "unreadable_files": len(unreadable_files),
            "exact_duplicate_groups": len(cross_split_exact_groups) + len(within_split_exact_groups),
            "exact_duplicate_pairs": exact_dup_pair_count,
            "cross_split_exact_duplicate_groups": len(cross_split_exact_groups),
            "within_split_exact_duplicate_groups": len(within_split_exact_groups),
            "confirmed_exact_label_conflict_groups": len(exact_label_conflicts),
            "generated_candidate_pairs": generated_candidate_pairs,
            "perceptual_candidate_pairs": generated_candidate_pairs,
            "verified_candidate_pairs": verified_candidate_pairs,
            "unique_records_involved_in_candidate_pairs": len(unique_candidate_images),
            "cross_split_perceptual_candidates": cross_split_candidate_count,
            "cross_split_confirmed_candidate_pairs": cross_split_confirmed_candidate_pairs,
            "cross_split_rejected_candidate_pairs": cross_split_rejected_candidate_pairs,
            "cross_split_verified_unresolved_candidate_pairs": cross_split_verified_unresolved_candidate_pairs,
            "potential_label_conflicts": potential_label_conflict_count,
            "confirmed_label_conflicts": confirmed_label_conflict_count,
            "confirmed_candidate_pairs": confirmed_candidate_pairs,
            "confirmed_near_duplicates": len(confirmed_near_pairs),
            "rejected_candidate_pairs": rejected_candidate_pairs,
            "verified_unresolved_candidate_pairs": verified_unresolved_candidate_pairs,
            "unresolved_candidate_pairs": unresolved_candidate_count,
            "cross_split_unresolved_candidate_pairs": cross_split_unresolved_candidate_pairs,
            "budget_excluded_pairs": budget_excluded_pairs,
            "budget_excluded_overflow_pairs": len(overflow),
            "budget_excluded_low_info_pairs": low_info_pairs_capped,
            "budget_excluded_cross_split_pairs": budget_excluded_cross_split_pairs,
            "insufficient_evidence_pairs": status_counts.get(INSUFFICIENT_EVIDENCE, 0),
            "synthetic_singleton_records": total_synth_singletons,
            "missing_patient_identifiers": total_missing_patients,
            "quarantine_overlaps": quarantine_info["total_overlaps"],
            "permitted_quarantine_overlaps": quarantine_info["permitted_overlap_count"],
            "unresolved_quarantine_overlaps": quarantine_info["unresolved_overlap_count"],
            "prohibited_quarantine_overlaps": quarantine_info["prohibited_overlap_count"],
        }

        report: Dict[str, Any] = {
            "audit_version": "v17.0.4",
            "algorithm_version": ALGORITHM_VERSION,
            "config_hash": config_hash,
            "thresholds": config_payload,
            "dataset_version": dataset_version_meta.get("dataset_version", "v16_canonical_baseline"),
            "dataset_approval_status": dataset_version_meta.get("approval_status", "CANONICAL_BASELINE"),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "elapsed_seconds": elapsed,
            "scan_completed": True,
            "integrity_gate_passed": integrity_gate_passed,
            "gate_failure_reasons": gate_failure_reasons,
            "dependent_training_allowed": dependent_training_allowed,
            "training_block_reasons": training_block_reasons,
            "manifest_dir": str(self.manifest_dir),
            "canonical_manifests_modified": False,
            "manifest_sha256": manifest_sha256,
            "total_active_records": total_rows,
            "counters": counters,
            "splits": split_summary,
            "metadata_missing_counts": metadata_completeness,
            "provenance_summary": {
                "authentic_lesion_records": total_auth_lesions,
                "synthetic_singleton_records": total_synth_singletons,
                "missing_lesion_records": total_missing_lesions,
                "missing_patient_identifiers": total_missing_patients,
                "patient_level_guarantee_possible": False if (total_synth_singletons > 0 or total_missing_patients > 0) else True,
                "limitation_note": (
                    f"{total_synth_singletons} active records carry synthetic singleton IDs (HAM_SINGLE_/ISIC_SINGLE_) "
                    f"and {total_missing_patients} lack patient_id metadata; complete patient-level independence cannot be "
                    "established across synthetic singletons or cross-source registries."
                ),
                "by_source": {k: dict(v) for k, v in sorted(source_prov_counts.items())},
                "by_split": {k: dict(v) for k, v in split_prov_counts.items()},
            },
            "low_information_diagnostics": {
                "low_information_threshold_luma_rgb_std": _LOW_INFO_STD_THRESHOLD,
                "low_information_image_count": low_info_count,
                "high_vignette_border_image_count": high_vignette_count,
                "low_info_pair_cap_applied": low_info_pair_cap_applied,
                "low_info_pairs_evaluated": low_info_pairs_kept,
                "low_info_pairs_capped": low_info_pairs_capped,
                "low_info_pairs_capped_cross_split": low_info_pairs_capped_cross_split,
                "low_info_pairs_capped_label_conflict": low_info_pairs_capped_label_conflict,
                "raw_low_info_pairs_seen": raw_low_info_pairs_seen,
            },
            "schema_and_file_integrity": {
                "missing_files_count": len(missing_files),
                "missing_files_sample": missing_files[:20],
                "unreadable_files_count": len(unreadable_files),
                "unreadable_files_sample": unreadable_files[:20],
                "unsupported_dx_count": len(unsupported_dx),
                "label_index_mismatches_count": len(label_index_mismatches),
                "cross_split_image_id_collisions": cross_split_image_ids,
                "within_split_image_id_collisions": within_split_image_ids,
            },
            "lesion_leakage": {
                "leaked_real_lesions_count": len(leaked_lesions),
                "leaked_real_lesions_sample": dict(list(leaked_lesions.items())[:20]),
                "total_authentic_lesion_rows": total_auth_lesions,
                "total_synthetic_singleton_rows": total_synth_singletons,
            },
            "exact_duplicates": {
                "cross_split_group_count": len(cross_split_exact_groups),
                "within_split_group_count": len(within_split_exact_groups),
                "total_exact_pair_count": exact_dup_pair_count,
                "cross_split_groups": cross_split_exact_groups,
                "within_split_groups": within_split_exact_groups,
                "exact_label_conflict_group_count": len(exact_label_conflicts),
                "exact_label_conflict_groups": exact_label_conflicts,
            },
            "perceptual_verification": {
                "pretrained_embedding_verifier": {
                    "available": False,
                    "reason": "Offline CPU verification policy; randomly initialized neural weights are strictly prohibited.",
                },
                "secondary_verification_coverage": {
                    "generated_candidate_pairs": generated_candidate_pairs,
                    "level_b_candidate_pairs": len(level_b_candidates),
                    "verified_pairs": len(to_verify),
                    "unverified_overflow_pairs": len(overflow),
                    "unverified_overflow_cross_split_pairs": cross_split_overflow_count,
                    "low_info_pairs_capped": low_info_pairs_capped,
                    "budget_excluded_pairs": budget_excluded_pairs,
                    "truncated": candidate_truncation_applied,
                    "verification_limit": max_secondary_verify_pairs,
                },
                "status_breakdown": dict(status_counts),
                "confirmed_near_duplicates_sample": confirmed_near_pairs[:50],
                "confirmed_near_conflicts": confirmed_near_conflicts[:100],
                "review_queue_sample": review_queue_pairs[:100],
                "rejected_similarity_sample": rejected_pairs_sample[:50],
                "insufficient_evidence_sample": insufficient_pairs_sample[:50],
            },
            # Backward-compatible summary block reflecting confirmed vs candidate separation cleanly
            "perceptual_near_duplicates": {
                "thresholds": {
                    "phash_max_hamming": max_hamming_phash,
                    "phash_crop_max_hamming": max_hamming_phash,
                    "phash_cross_crop90_max_hamming": max_hamming_phash,
                    "phash_cross_crop80_max_hamming": max_hamming_phash,
                    "dhash_max_hamming": max_hamming_dhash,
                },
                "total_candidate_pairs": generated_candidate_pairs,
                "unique_candidate_records": len(unique_candidate_images),
                "cross_split_pair_count": cross_split_candidate_count,
                "within_split_pair_count": len(level_b_candidates) - cross_split_candidate_count + low_info_pairs_capped,
                "confirmed_near_duplicate_count": len(confirmed_near_pairs),
                "confirmed_label_conflict_count": len(confirmed_near_conflicts),
                "potential_label_conflict_count": potential_label_conflict_count,
                "rejected_similarity_count": status_counts.get(REJECTED_SIMILARITY, 0),
                "unresolved_review_count": unresolved_candidate_count,
                "budget_excluded_count": budget_excluded_pairs,
                "label_conflict_pair_count": potential_label_conflict_count + len(confirmed_near_conflicts),
            },
            "quarantine_audit": quarantine_info,
            "quarantine_overlap_report": quarantine_detailed,
            "v17_proposed_export": proposed_export,
            "verification_limitations": [
                "Pretrained CNN embedding secondary verification disabled offline to prevent random-weight substitution.",
                f"Complete patient-level independence cannot be guaranteed across {total_synth_singletons:,} synthetic singletons or {total_missing_patients:,} records lacking patient_id fields.",
            ] + (
                [
                    f"Level C secondary verification capped at {max_secondary_verify_pairs} pairs; "
                    f"{len(overflow)} overflow pairs ({cross_split_overflow_count} cross-split) placed in REVIEW_REQUIRED."
                ]
                if candidate_truncation_applied
                else []
            ) + (
                [
                    f"Within-split same-label low-information cap applied ({low_info_pairs_capped} pairs placed in "
                    "REVIEW_REQUIRED/budget_excluded_pairs; cross-split & conflicting pairs were never capped)."
                ]
                if low_info_pair_cap_applied
                else []
            ),
        }
        return report

    def _export_proposed_manifests(
        self,
        split_dfs: Dict[str, pd.DataFrame],
        records: List[Dict[str, Any]],
        exact_groups: List[Dict[str, Any]],
        confirmed_near_pairs: List[Dict[str, Any]],
        review_queue_pairs: List[Dict[str, Any]],
        within_split_groups: List[Dict[str, Any]],
        out_dir: Path,
        preserve_eval_partitions: bool = True,
    ) -> Dict[str, Any]:
        """
        Builds conflict-aware candidate `v17_proposed` manifests under out_dir without
        altering canonical manifests or silently mutating historical evaluation partitions:
          - Unions records ONLY across CONFIRMED exact and Level-C confirmed near-duplicate edges.
          - Unconfirmed Level-B/C candidates go strictly into `v17_perceptual_review_queue.csv`.
          - Confirmed conflicts go into `v17_label_conflicts.csv` (never resolved by majority vote).
          - When `preserve_eval_partitions=True`, rows in `val`/`test` are preserved untouched
            in `v17_proposed_{val,test}.csv` and any eval findings are logged in `v17_eval_partition_findings.csv`.
        """
        out_dir.mkdir(parents=True, exist_ok=True)
        id_to_idx: Dict[Tuple[str, str], int] = {
            (r["split"], r["image_id"]): r["record_idx"] for r in records
        }
        dsu = _DisjointSet(len(records))

        for grp in exact_groups:
            members = grp["members"]
            base_idx = id_to_idx.get((members[0]["split"], members[0]["image_id"]))
            if base_idx is None:
                continue
            for m in members[1:]:
                m_idx = id_to_idx.get((m["split"], m["image_id"]))
                if m_idx is not None:
                    dsu.union(base_idx, m_idx)

        for pair in confirmed_near_pairs:
            ia = id_to_idx.get((pair["a_split"], pair["a_image_id"]))
            ib = id_to_idx.get((pair["b_split"], pair["b_image_id"]))
            if ia is not None and ib is not None:
                dsu.union(ia, ib)

        components: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        for rec in records:
            components[dsu.find(rec["record_idx"])].append(rec)

        drop_indices_by_split: Dict[str, Set[int]] = defaultdict(set)
        conflict_rows: List[Dict[str, Any]] = []
        dedup_removed_rows: List[Dict[str, Any]] = []
        eval_partition_findings: List[Dict[str, Any]] = []

        for comp_id, members in sorted(components.items()):
            if len(members) <= 1:
                continue
            dxs = sorted({m["dx"] for m in members})
            unique_shas = {m["sha256"] for m in members if m.get("sha256")}
            evidence_basis = "EXACT_SHA256" if len(unique_shas) == 1 else "CONFIRMED_NEAR_DUPLICATE"

            if len(dxs) > 1:
                for m in sorted(members, key=lambda x: (self.SPLIT_PRIORITY.get(x["split"], 99), x["image_id"])):
                    if not (preserve_eval_partitions and m["split"] in EVALUATION_SPLITS):
                        drop_indices_by_split[m["split"]].add(m["source_row_idx"])
                    else:
                        eval_partition_findings.append(
                            {
                                "cluster_id": f"CONFLICT_{comp_id}",
                                "finding_type": CONFIRMED_EXACT_LABEL_CONFLICT if evidence_basis == "EXACT_SHA256" else CONFIRMED_LABEL_CONFLICT,
                                "split": m["split"],
                                "image_id": m["image_id"],
                                "dx": m["dx"],
                                "action_in_proposed_export": "PRESERVED_READ_ONLY_HISTORICAL_PARTITION",
                            }
                        )
                    conflict_rows.append(
                        {
                            "cluster_id": f"CONFLICT_{comp_id}",
                            "evidence_status": (
                                CONFIRMED_EXACT_LABEL_CONFLICT
                                if evidence_basis == "EXACT_SHA256"
                                else CONFIRMED_LABEL_CONFLICT
                            ),
                            "evidence_basis": evidence_basis,
                            "image_id": m["image_id"],
                            "split": m["split"],
                            "dx": m["dx"],
                            "source_dataset": m["source_dataset"],
                            "lesion_id": m["lesion_id"],
                            "all_cluster_dxs": "|".join(dxs),
                        }
                    )
            else:
                keeper = self._select_deterministic_representative(members)
                for m in sorted(members, key=lambda x: (self.SPLIT_PRIORITY.get(x["split"], 99), x["image_id"])):
                    if m["record_idx"] == keeper["record_idx"]:
                        continue
                    ev = EXACT_DUPLICATE if evidence_basis == "EXACT_SHA256" else CONFIRMED_NEAR_DUPLICATE
                    if preserve_eval_partitions and m["split"] in EVALUATION_SPLITS:
                        eval_partition_findings.append(
                            {
                                "cluster_id": f"DUP_{comp_id}",
                                "finding_type": ev,
                                "split": m["split"],
                                "image_id": m["image_id"],
                                "dx": m["dx"],
                                "action_in_proposed_export": "PRESERVED_READ_ONLY_HISTORICAL_PARTITION",
                            }
                        )
                        continue
                    drop_indices_by_split[m["split"]].add(m["source_row_idx"])
                    dedup_removed_rows.append(
                        {
                            "cluster_id": f"DUP_{comp_id}",
                            "evidence_status": ev,
                            "kept_image_id": keeper["image_id"],
                            "kept_split": keeper["split"],
                            "kept_source_dataset": keeper["source_dataset"],
                            "dropped_image_id": m["image_id"],
                            "dropped_split": m["split"],
                            "dropped_source_dataset": m["source_dataset"],
                            "dx": m["dx"],
                        }
                    )

        before_counts: Dict[str, int] = {}
        written_counts: Dict[str, int] = {}
        count_deltas: Dict[str, int] = {}
        for split_name, df in split_dfs.items():
            before_counts[split_name] = int(len(df))
            drops = drop_indices_by_split.get(split_name, set())
            cleaned = df.drop(index=sorted(drops)) if drops else df.copy()
            cleaned.to_csv(out_dir / f"v17_proposed_{split_name}.csv", index=False)
            written_counts[split_name] = int(len(cleaned))
            count_deltas[split_name] = written_counts[split_name] - before_counts[split_name]

        eval_findings_cols = [
            "cluster_id", "finding_type", "split", "image_id", "dx", "action_in_proposed_export"
        ]
        pd.DataFrame(eval_partition_findings, columns=eval_findings_cols).to_csv(
            out_dir / "v17_eval_partition_findings.csv", index=False
        )

        conflict_cols = [
            "cluster_id", "evidence_status", "evidence_basis",
            "image_id", "split", "dx", "source_dataset", "lesion_id", "all_cluster_dxs",
        ]
        pd.DataFrame(conflict_rows, columns=conflict_cols).to_csv(
            out_dir / "v17_label_conflicts.csv", index=False
        )

        dedup_cols = [
            "cluster_id", "evidence_status", "kept_image_id", "kept_split",
            "kept_source_dataset", "dropped_image_id", "dropped_split",
            "dropped_source_dataset", "dx",
        ]
        pd.DataFrame(dedup_removed_rows, columns=dedup_cols).to_csv(
            out_dir / "v17_dedup_dropped.csv", index=False
        )

        def _flatten_pair_row(p: Dict[str, Any]) -> Dict[str, Any]:
            sm = p.get("secondary_metrics") or {}
            return {
                "evidence_status": p.get("evidence_status"),
                "decision_reason": p.get("decision_reason"),
                "cross_split": p.get("cross_split"),
                "label_conflict": p.get("label_conflict"),
                "a_image_id": p.get("a_image_id"),
                "a_split": p.get("a_split"),
                "a_dx": p.get("a_dx"),
                "a_lesion_id": p.get("a_lesion_id"),
                "a_source": p.get("a_source"),
                "b_image_id": p.get("b_image_id"),
                "b_split": p.get("b_split"),
                "b_dx": p.get("b_dx"),
                "b_lesion_id": p.get("b_lesion_id"),
                "b_source": p.get("b_source"),
                "phash_distance": p.get("phash_distance"),
                "phash_crop_distance": p.get("phash_crop_distance"),
                "dhash_distance": p.get("dhash_distance"),
                "dhash_crop_distance": p.get("dhash_crop_distance"),
                "ssim_full": sm.get("ssim_full"),
                "ssim_crop": sm.get("ssim_crop"),
                "ssim_inner": sm.get("ssim_inner"),
                "ncc_full": sm.get("ncc_full"),
                "aligned_ncc_crop": sm.get("aligned_ncc_crop"),
                "aligned_ncc_inner": sm.get("aligned_ncc_inner"),
                "color_hist_corr": sm.get("color_hist_corr"),
                "color_hist_inner": sm.get("color_hist_inner"),
                "rgb_rmse_crop": sm.get("rgb_rmse_crop"),
                "rgb_rmse_inner": sm.get("rgb_rmse_inner"),
                "grad_ncc_crop": sm.get("grad_ncc_crop"),
                "grad_ncc_inner": sm.get("grad_ncc_inner"),
                "vignette_dominant": sm.get("vignette_dominant"),
            }

        review_cols = [
            "evidence_status", "decision_reason", "cross_split", "label_conflict",
            "a_image_id", "a_split", "a_dx", "a_lesion_id", "a_source",
            "b_image_id", "b_split", "b_dx", "b_lesion_id", "b_source",
            "phash_distance", "phash_crop_distance", "dhash_distance", "dhash_crop_distance",
            "ssim_full", "ssim_crop", "ssim_inner", "ncc_full",
            "aligned_ncc_crop", "aligned_ncc_inner", "color_hist_corr", "color_hist_inner",
            "rgb_rmse_crop", "rgb_rmse_inner", "grad_ncc_crop", "grad_ncc_inner",
            "vignette_dominant",
        ]
        review_rows_flat = [_flatten_pair_row(p) for p in review_queue_pairs]
        pd.DataFrame(review_rows_flat, columns=review_cols).to_csv(
            out_dir / "v17_perceptual_review_queue.csv", index=False
        )

        confirmed_rows_flat = [_flatten_pair_row(p) for p in confirmed_near_pairs]
        pd.DataFrame(confirmed_rows_flat, columns=review_cols).to_csv(
            out_dir / "v17_confirmed_near_pairs.csv", index=False
        )

        val_modified = count_deltas.get("val", 0) != 0
        test_modified = count_deltas.get("test", 0) != 0

        within_split_doc = {
            "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "canonical_manifests_activated": False,
            "approval_required": True,
            "historical_eval_partitions_preserved": preserve_eval_partitions,
            "historical_val_partition_modified": val_modified,
            "historical_test_partition_modified": test_modified,
            "before_split_counts": before_counts,
            "proposed_split_counts": written_counts,
            "count_deltas": count_deltas,
            "within_split_exact_group_count": len(within_split_groups),
            "groups": within_split_groups,
        }
        (out_dir / "v17_within_split_duplicates.json").write_text(
            json.dumps(within_split_doc, indent=2), encoding="utf-8"
        )

        return {
            "output_dir": str(out_dir),
            "canonical_manifests_activated": False,
            "historical_eval_partitions_preserved": preserve_eval_partitions,
            "historical_val_partition_modified": val_modified,
            "historical_test_partition_modified": test_modified,
            "eval_partition_finding_rows": len(eval_partition_findings),
            "before_split_counts": before_counts,
            "written_split_counts": written_counts,
            "count_deltas": count_deltas,
            "dropped_duplicate_rows": len(dedup_removed_rows),
            "quarantined_conflict_rows": len(conflict_rows),
            "review_queue_pair_count": len(review_queue_pairs),
            "within_split_exact_groups_documented": len(within_split_groups),
        }


def check_training_governance_gate(
    project_root: Path,
    manifest_dir: Optional[Path] = None,
    audit_report_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Pre-flight governance gate (Gate 7) executed before model training.
    Supports canonical and explicitly approved versioned dataset manifests while
    failing closed whenever:
      1. Any required manifest (`unified_{train,val,test}.csv`, `unified_split_manifest.csv`) is missing.
      2. A versioned candidate manifest lacks explicit approval (`approved_for_training: true`)
         or fails `manifest_hashes.json` verification.
      3. Active manifests contain PROHIBITED or UNRESOLVED quarantine overlaps.
      4. The single authoritative governance audit report is missing, incompatible (`algorithm_version` /
         `config_hash`), or stale (`manifest_sha256` mismatch).
      5. Any missing/unreadable files, lesion leakage, confirmed conflicts, cross-split exact/unresolved
         duplicates, or cross-split budget exclusions exist.
      6. The preserved V16 champion checkpoint hash deviates from its trusted registry record.
    """
    project_root = Path(project_root)
    manifest_dir = Path(manifest_dir) if manifest_dir else (project_root / "data" / "manifests")
    reasons: List[str] = []

    current_manifest_sha256: Dict[str, str] = {}
    active_by_id: Dict[str, List[Dict[str, str]]] = defaultdict(list)

    for fname in REQUIRED_CANONICAL_MANIFEST_FILES:
        fpath = manifest_dir / fname
        if not fpath.exists() or not fpath.is_file():
            reasons.append(f"Missing canonical manifest: {fname}")
            continue
        current_manifest_sha256[fname] = sha256_file(fpath) or ""

    split_files = {
        "train": CANONICAL_MANIFEST_FILENAMES["train"],
        "val": CANONICAL_MANIFEST_FILENAMES["val"],
        "test": CANONICAL_MANIFEST_FILENAMES["test"],
    }
    for split_name, fname in split_files.items():
        fpath = manifest_dir / fname
        if not fpath.exists() or not fpath.is_file():
            continue
        df = pd.read_csv(fpath)
        src_col = (
            "dataset_source"
            if "dataset_source" in df.columns
            else ("source_dataset" if "source_dataset" in df.columns else None)
        )
        for _, row in df.iterrows():
            iid = str(row.get("image_id", "")).strip()
            dx = str(row.get("dx", "")).strip().lower()
            src = (
                str(row.get(src_col, "UNKNOWN")).strip()
                if src_col and pd.notna(row.get(src_col))
                else DatasetGovernanceAuditor._infer_source_dataset(row)
            )
            if iid:
                active_by_id[iid].append({"split": split_name, "dx": dx, "source": src})

    # Versioned dataset manifest approval & hash verification (Section 13)
    dataset_version = "v16_canonical_baseline"
    dv_path = manifest_dir / "dataset_version.json"
    if dv_path.exists() and dv_path.is_file():
        try:
            dv_data = json.loads(dv_path.read_text(encoding="utf-8"))
            dataset_version = str(dv_data.get("dataset_version", "unknown"))
            approval_status = str(dv_data.get("approval_status", "UNAPPROVED")).upper()
            if not bool(dv_data.get("approved_for_training", False)) or approval_status != "APPROVED":
                reasons.append(
                    f"Versioned dataset '{dataset_version}' has approval_status='{approval_status}' "
                    "(approved_for_training=False); explicit approval required before training."
                )
        except Exception as exc:
            reasons.append(f"Unreadable dataset_version.json in '{manifest_dir}': {exc}")

    mh_path = manifest_dir / "manifest_hashes.json"
    if mh_path.exists() and mh_path.is_file():
        try:
            mh_data = json.loads(mh_path.read_text(encoding="utf-8"))
            files_map = mh_data.get("files", {})
            if isinstance(files_map, dict):
                for rel_name, meta in files_map.items():
                    target_f = manifest_dir / rel_name
                    expected_sha = meta.get("sha256") if isinstance(meta, dict) else meta
                    actual_sha = sha256_file(target_f) if target_f.exists() else None
                    if expected_sha and actual_sha != expected_sha:
                        reasons.append(
                            f"Versioned manifest hash mismatch for '{rel_name}' (expected {str(expected_sha)[:12]}..., got {str(actual_sha)[:12]}...)"
                        )
        except Exception as exc:
            reasons.append(f"Unreadable manifest_hashes.json in '{manifest_dir}': {exc}")

    # Fast quarantine ID/policy check against active splits (~50ms)
    quarantine_files = sorted(manifest_dir.glob("*quarantin*.csv")) if manifest_dir.exists() else []
    q_prohibited = 0
    q_unresolved = 0
    for qpath in quarantine_files:
        try:
            qdf = pd.read_csv(qpath)
        except Exception as exc:
            reasons.append(f"Unreadable quarantine manifest '{qpath.name}': {exc}")
            continue
        label_col = "original_label" if "original_label" in qdf.columns else ("dx" if "dx" in qdf.columns else None)
        src_col = (
            "dataset_source"
            if "dataset_source" in qdf.columns
            else ("source_dataset" if "source_dataset" in qdf.columns else None)
        )
        for _, qrow in qdf.iterrows():
            qid = str(qrow.get("image_id", "")).strip()
            if not qid or qid not in active_by_id:
                continue
            qlbl = str(qrow.get(label_col, "")).strip().lower() if label_col else ""
            qsrc = str(qrow.get(src_col, "UNKNOWN")).strip().upper() if src_col and pd.notna(qrow.get(src_col)) else "UNKNOWN"
            qreason = str(qrow.get("reason", "")).strip().lower() if pd.notna(qrow.get("reason")) else ""
            for act in active_by_id[qid]:
                asrc = act["source"].upper()
                same_src = (qsrc == asrc) or qsrc in {"UNKNOWN", ""} or asrc in {"UNKNOWN", ""}
                if "conflict" in qreason or "oncology safety" in qreason or "duplicate" in qreason or same_src:
                    q_prohibited += 1
                elif qlbl == "scc" and act["dx"] == "akiec" and not same_src:
                    q_unresolved += 1
                else:
                    q_prohibited += 1

    if q_prohibited > 0:
        reasons.append(f"{q_prohibited} PROHIBITED quarantine ID overlaps present in active training/eval splits")
    if q_unresolved > 0:
        reasons.append(
            f"{q_unresolved} UNRESOLVED cross-source quarantine taxonomy overlaps (akiec vs SCC) active; resolve before training"
        )

    # Single authoritative governance report check (fail-closed if absent, incompatible, or stale)
    selected_report = (
        Path(audit_report_path)
        if audit_report_path is not None
        else get_canonical_governance_report_path(project_root)
    )

    if not selected_report.exists() or not selected_report.is_file():
        reasons.append(
            f"Missing authoritative governance audit report ({selected_report.name}); "
            "execute scripts/audit_dataset_governance.py before dependent training."
        )
    else:
        try:
            audit_data = json.loads(selected_report.read_text(encoding="utf-8"))
        except Exception as exc:
            reasons.append(f"Unreadable governance audit report '{selected_report.name}': {exc}")
            audit_data = {}

        if audit_data:
            rep_alg = audit_data.get("algorithm_version")
            if rep_alg != ALGORITHM_VERSION:
                reasons.append(
                    f"Incompatible governance audit algorithm_version '{rep_alg}' (expected '{ALGORITHM_VERSION}'); re-run audit_dataset_governance.py."
                )
            if not audit_data.get("config_hash"):
                reasons.append(f"Governance audit report '{selected_report.name}' missing config_hash.")
            if audit_data.get("manifest_sha256") != current_manifest_sha256:
                reasons.append(
                    f"Governance audit report '{selected_report.name}' is stale (manifest_sha256 mismatch); re-run audit_dataset_governance.py."
                )
            else:
                if not audit_data.get("integrity_gate_passed", False):
                    for fr in audit_data.get("gate_failure_reasons", ["integrity_gate_passed is False"]):
                        if fr not in reasons:
                            reasons.append(str(fr))
                if not audit_data.get("dependent_training_allowed", False):
                    for br in audit_data.get("training_block_reasons", []):
                        if br not in reasons:
                            reasons.append(str(br))
                c = audit_data.get("counters", {})
                if int(c.get("missing_files", 0)) > 0 or int(c.get("unreadable_files", 0)) > 0:
                    reasons.append(
                        f"File integrity failure ({c.get('missing_files', 0)} missing, {c.get('unreadable_files', 0)} unreadable)"
                    )
                if int(c.get("confirmed_label_conflicts", 0)) > 0:
                    msg = f"{c['confirmed_label_conflicts']} confirmed label conflicts in active manifests"
                    if msg not in reasons:
                        reasons.append(msg)
                if int(c.get("cross_split_exact_duplicate_groups", 0)) > 0:
                    msg = f"{c['cross_split_exact_duplicate_groups']} cross-split exact duplicate groups"
                    if msg not in reasons:
                        reasons.append(msg)
                if int(c.get("cross_split_unresolved_candidate_pairs", 0)) > 0:
                    msg = f"{c['cross_split_unresolved_candidate_pairs']} cross-split unresolved perceptual candidates"
                    if not any("cross-split unresolved" in r for r in reasons):
                        reasons.append(msg)
                if int(c.get("budget_excluded_cross_split_pairs", 0)) > 0:
                    msg = f"{c['budget_excluded_cross_split_pairs']} cross-split candidate pairs excluded by budget"
                    if not any("excluded by" in r for r in reasons):
                        reasons.append(msg)

    # Trusted V16 champion checkpoint integrity verification when present
    champ_record_path = project_root / "artifacts" / "model_registry" / "v16_champion_record.json"
    champ_ckpt_path = project_root / "artifacts" / "checkpoints" / "best_model.pt"
    if champ_record_path.exists() and champ_ckpt_path.exists():
        try:
            champ_rec = json.loads(champ_record_path.read_text(encoding="utf-8"))
            expected_champ_sha = champ_rec.get("sha256")
            if expected_champ_sha:
                actual_champ_sha = sha256_file(champ_ckpt_path)
                if actual_champ_sha != expected_champ_sha:
                    reasons.append(
                        f"Protected V16 champion checksum mismatch (expected {expected_champ_sha[:12]}..., got {str(actual_champ_sha)[:12]}...)"
                    )
        except Exception as exc:
            reasons.append(f"Unable to verify V16 champion record: {exc}")

    if reasons:
        raise GovernanceGateError("; ".join(reasons))

    return {
        "dependent_training_allowed": True,
        "dataset_version": dataset_version,
        "manifest_sha256": current_manifest_sha256,
        "audit_report": str(selected_report),
        "reasons": [],
    }


class ExternalCohortAuditor:
    """
    Audits candidate external validation cohorts (without downloading datasets)
    for license compliance, dermoscopic modality, 7-class taxonomy mapping,
    and zero exact/perceptual overlap with internal canonical manifests.
    """

    ALLOWED_LICENSES = {
        "cc0",
        "cc-by",
        "cc-by-4.0",
        "cc-by-nc",
        "cc-by-nc-4.0",
        "public-research",
        "isic-open",
    }

    def audit_cohort(
        self,
        cohort_df: pd.DataFrame,
        image_root: Path,
        cohort_name: str,
        dx_mapping: Optional[Dict[str, str]] = None,
        internal_sha256_set: Optional[Set[str]] = None,
        internal_phash_ints: Optional[List[int]] = None,
        max_hamming: int = 6,
    ) -> Dict[str, Any]:
        if cohort_df is None or len(cohort_df) == 0:
            raise ValueError(f"External cohort '{cohort_name}' is empty.")

        image_root = Path(image_root)
        dx_col = "dx" if "dx" in cohort_df.columns else "label"
        if "image_id" not in cohort_df.columns or dx_col not in cohort_df.columns:
            raise ValueError(f"External cohort '{cohort_name}' must contain 'image_id' and '{dx_col}' columns.")

        licenses = sorted({str(v).strip().lower() for v in cohort_df.get("license", pd.Series(dtype=str)).dropna()})
        modalities = sorted({str(v).strip().lower() for v in cohort_df.get("modality", pd.Series(dtype=str)).dropna()})

        license_ok = bool(licenses) and all(lic in self.ALLOWED_LICENSES for lic in licenses)
        modality_ok = (not modalities) or all("dermoscopy" in mod or "derm" in mod for mod in modalities)

        unmapped_labels: Set[str] = set()
        missing_images: List[str] = []
        unreadable_images: List[str] = []
        exact_overlaps: List[str] = []
        perceptual_overlaps: List[Dict[str, Any]] = []
        class_counts: Dict[str, int] = defaultdict(int)

        internal_shas = internal_sha256_set or set()
        internal_phashes = internal_phash_ints or []

        for _, row in cohort_df.iterrows():
            image_id = str(row["image_id"]).strip()
            raw_dx = str(row[dx_col]).strip().lower()
            mapped_dx = dx_mapping.get(raw_dx, raw_dx) if dx_mapping else raw_dx
            if mapped_dx not in CANONICAL_CLASS_MAPPING:
                unmapped_labels.add(raw_dx)
            else:
                class_counts[mapped_dx] += 1

            img_path = None
            if "image_path" in cohort_df.columns and pd.notna(row.get("image_path")):
                cand = Path(str(row["image_path"]))
                img_path = cand if cand.is_absolute() else (image_root / cand)
            else:
                for ext in (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"):
                    cand = image_root / f"{image_id}{ext}"
                    if cand.exists():
                        img_path = cand
                        break

            if img_path is None or not img_path.exists():
                missing_images.append(image_id)
                continue

            sha = sha256_file(img_path)
            if sha is None:
                unreadable_images.append(image_id)
                continue
            if sha in internal_shas:
                exact_overlaps.append(image_id)
            if internal_phashes:
                try:
                    with Image.open(img_path) as im:
                        ph_int = int(compute_dct_phash(ImageOps.exif_transpose(im).convert("RGB")), 16)
                except Exception:
                    unreadable_images.append(image_id)
                    continue
                for iph in internal_phashes:
                    dist = (ph_int ^ iph).bit_count()
                    if dist <= max_hamming:
                        perceptual_overlaps.append({"image_id": image_id, "hamming": dist})
                        break

        approved = (
            license_ok
            and modality_ok
            and len(unmapped_labels) == 0
            and len(missing_images) == 0
            and len(unreadable_images) == 0
            and len(exact_overlaps) == 0
            and len(perceptual_overlaps) == 0
        )

        return {
            "cohort_name": cohort_name,
            "row_count": int(len(cohort_df)),
            "approved_for_external_eval": approved,
            "license_ok": license_ok,
            "licenses_found": licenses,
            "modality_ok": modality_ok,
            "modalities_found": modalities,
            "unmapped_labels": sorted(unmapped_labels),
            "missing_images": missing_images,
            "unreadable_images": unreadable_images,
            "exact_internal_overlaps": exact_overlaps,
            "perceptual_internal_overlaps": perceptual_overlaps,
            "class_counts": dict(class_counts),
        }
