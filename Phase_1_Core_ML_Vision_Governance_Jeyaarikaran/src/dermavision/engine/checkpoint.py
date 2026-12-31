"""
DermaVision AI — Production Checkpoint Serialization, Integrity & Recovery Manager.
Safely saves, verifies, restores, and protects PyTorch model weights, optimizer states,
and embedded deployment metadata (canonical 7-class taxonomy, temperature, preprocessing).
"""

from pathlib import Path
from typing import Dict, Any, Optional, List
import hashlib
import math
import tempfile
import os

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

from dermavision.logging_config import logger

CANONICAL_CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CANONICAL_CLASSES)}
IDX_TO_CLASS = {i: c for i, c in enumerate(CANONICAL_CLASSES)}
SUPPORTED_VARIANTS = {"baseline", "cbam", "transformer", "hybrid"}

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
DEFAULT_PROTECTED_CHAMPION_PATH = (_REPO_ROOT / "artifacts" / "checkpoints" / "best_model.pt").resolve()
DEFAULT_PROTECTED_LAST_PATH = (_REPO_ROOT / "artifacts" / "checkpoints" / "last_checkpoint.pt").resolve()


class CheckpointIntegrityError(RuntimeError):
    """Raised when a checkpoint is missing, corrupted, hash-mismatched, or schema-invalid."""


class ChampionOverwriteError(RuntimeError):
    """Raised when a save operation attempts to overwrite a protected champion checkpoint."""


def compute_checkpoint_sha256(path: Path, chunk_size: int = 65536) -> str:
    """Computes streaming SHA-256 hex digest for a checkpoint file."""
    p = Path(path)
    if not p.exists() or not p.is_file():
        raise CheckpointIntegrityError(f"Checkpoint file does not exist: {p}")
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_checkpoint_integrity(
    checkpoint_path: Path,
    expected_sha256: Optional[str] = None,
    expected_classes: Optional[List[str]] = None,
    device: str = "cpu",
) -> Dict[str, Any]:
    """
    Validates checkpoint file existence, SHA-256 hash (if provided),
    deserialization safety, required weights dict, canonical class ordering,
    and supported architecture variant.
    """
    if not TORCH_AVAILABLE:
        raise RuntimeError("PyTorch is required to verify checkpoints.")

    p = Path(checkpoint_path)
    if not p.exists() or not p.is_file():
        raise CheckpointIntegrityError(f"Checkpoint not found: {p}")
    if p.stat().st_size == 0:
        raise CheckpointIntegrityError(f"Checkpoint file is empty (0 bytes): {p}")

    actual_sha = compute_checkpoint_sha256(p)
    if expected_sha256 and actual_sha.lower() != expected_sha256.lower():
        raise CheckpointIntegrityError(
            f"Checkpoint SHA-256 mismatch for '{p.name}': expected {expected_sha256[:16]}..., got {actual_sha[:16]}..."
        )

    try:
        state = torch.load(p, map_location=device, weights_only=False)
    except Exception as exc:
        raise CheckpointIntegrityError(f"Failed to deserialize checkpoint '{p.name}': {exc}") from exc

    if not isinstance(state, dict):
        raise CheckpointIntegrityError(f"Checkpoint '{p.name}' payload is not a valid state dictionary.")

    model_state = state.get("model_state_dict")
    if not isinstance(model_state, dict) or len(model_state) == 0:
        raise CheckpointIntegrityError(f"Checkpoint '{p.name}' lacks a valid 'model_state_dict'.")

    for tensor_name, tensor_val in model_state.items():
        if not isinstance(tensor_val, torch.Tensor):
            raise CheckpointIntegrityError(
                f"Checkpoint '{p.name}' contains non-tensor entry '{tensor_name}' in model_state_dict."
            )

    expected_cls = expected_classes or CANONICAL_CLASSES
    ckpt_classes = state.get("classes")
    if ckpt_classes is not None and list(ckpt_classes) != list(expected_cls):
        raise CheckpointIntegrityError(
            f"Checkpoint '{p.name}' class order mismatch: expected {expected_cls}, got {ckpt_classes}."
        )

    ckpt_map = state.get("class_to_idx")
    expected_map = {c: i for i, c in enumerate(expected_cls)}
    if ckpt_map is not None and dict(ckpt_map) != expected_map:
        raise CheckpointIntegrityError(
            f"Checkpoint '{p.name}' class_to_idx mismatch: expected {expected_map}, got {ckpt_map}."
        )

    variant = str(state.get("arch_variant", "")).lower()
    if variant not in SUPPORTED_VARIANTS:
        raise CheckpointIntegrityError(
            f"Checkpoint '{p.name}' specifies unsupported arch_variant '{variant}'."
        )

    state["_verified_sha256"] = actual_sha
    return state


class CheckpointManager:
    """
    Manages atomic checkpoint saving, top-k model retention, and resume operations.
    Embeds complete deployment metadata into each .pt artifact and blocks
    accidental overwrites of protected champion checkpoints.
    """

    def __init__(
        self,
        checkpoint_dir: Path,
        protected_paths: Optional[List[Path]] = None,
        allow_champion_overwrite: bool = False,
    ):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.best_checkpoint_path = self.checkpoint_dir / "best_model.pt"
        self.last_checkpoint_path = self.checkpoint_dir / "last_checkpoint.pt"
        self.allow_champion_overwrite = allow_champion_overwrite

        if protected_paths is not None:
            self.protected_paths = [Path(p).resolve() for p in protected_paths]
        elif allow_champion_overwrite:
            self.protected_paths = []
        else:
            self.protected_paths = [DEFAULT_PROTECTED_CHAMPION_PATH, DEFAULT_PROTECTED_LAST_PATH]

    def _assert_not_protected(self, target_path: Path) -> None:
        if self.allow_champion_overwrite:
            return
        resolved = target_path.resolve()
        for protected in self.protected_paths:
            if resolved == protected and protected.exists():
                raise ChampionOverwriteError(
                    f"Refusing to overwrite protected champion checkpoint '{target_path.name}'. "
                    "Use an isolated training run directory under artifacts/training_runs/."
                )

    def save(
        self,
        model: Any,
        optimizer: Any,
        scheduler: Optional[Any],
        epoch: int,
        metrics: Dict[str, Any],
        best_val_macro_f1: float,
        arch_variant: str = "hybrid",
        preprocessing_config: Optional[Dict[str, Any]] = None,
        temperature: float = 1.0,
        is_best: bool = False,
        scaler: Optional[Any] = None,
        config: Optional[Dict[str, Any]] = None,
        early_stopping_state: Optional[Dict[str, Any]] = None,
        rng_states: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """
        Atomically saves training state to disk with full deployment metadata.
        """
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch is required for saving checkpoints.")

        if preprocessing_config is None:
            preprocessing_config = {
                "input_size": [224, 224],
                "mean": [0.485, 0.456, 0.406],
                "std": [0.229, 0.224, 0.225],
            }

        # Validate all target paths BEFORE performing any write so neither
        # last_checkpoint.pt nor best_model.pt can be partially clobbered.
        self._assert_not_protected(self.last_checkpoint_path)
        if is_best:
            self._assert_not_protected(self.best_checkpoint_path)

        safe_temp = float(temperature) if (temperature is not None and math.isfinite(float(temperature)) and float(temperature) > 0) else 1.0

        state: Dict[str, Any] = {
            "epoch": epoch,
            "best_val_macro_f1": float(best_val_macro_f1),
            "arch_variant": arch_variant,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict() if optimizer else None,
            "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
            "scaler_state_dict": scaler.state_dict() if scaler else None,
            "class_to_idx": CLASS_TO_IDX,
            "idx_to_class": IDX_TO_CLASS,
            "classes": CANONICAL_CLASSES,
            "preprocessing_config": preprocessing_config,
            "temperature": safe_temp,
            "metrics": metrics,
            "config": config or {},
            "early_stopping_state": early_stopping_state,
            "rng_states": rng_states,
        }

        self._atomic_save(state, self.last_checkpoint_path)

        if is_best:
            self._atomic_save(state, self.best_checkpoint_path)
            logger.info(
                f"[CheckpointManager] New best model saved to '{self.best_checkpoint_path}' "
                f"(val_macro_f1: {best_val_macro_f1:.4f})"
            )
            return self.best_checkpoint_path

        return self.last_checkpoint_path

    def _atomic_save(self, state: Dict[str, Any], target_path: Path) -> None:
        """Writes to a temporary file in the same directory then replaces target atomically."""
        self._assert_not_protected(target_path)
        target_dir = target_path.parent
        target_dir.mkdir(parents=True, exist_ok=True)
        fd, temp_file_path = tempfile.mkstemp(dir=str(target_dir), suffix=".tmp")
        os.close(fd)

        try:
            torch.save(state, temp_file_path)
            os.replace(temp_file_path, str(target_path))
        except Exception as e:
            if os.path.exists(temp_file_path):
                os.remove(temp_file_path)
            raise e

    def load(
        self,
        checkpoint_path: Path,
        model: Any,
        optimizer: Optional[Any] = None,
        scheduler: Optional[Any] = None,
        scaler: Optional[Any] = None,
        device: str = "cpu",
        strict: bool = True,
        expected_sha256: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Loads checkpoint with integrity verification and strict state_dict validation.
        """
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch is required for loading checkpoints.")

        checkpoint_path = Path(checkpoint_path)
        logger.info(f"[CheckpointManager] Loading checkpoint from '{checkpoint_path}' onto device '{device}'...")
        state = verify_checkpoint_integrity(
            checkpoint_path,
            expected_sha256=expected_sha256,
            device=device,
        )

        model.load_state_dict(state["model_state_dict"], strict=strict)
        logger.info(f"[CheckpointManager] Model state_dict loaded with strict={strict}.")

        if optimizer and state.get("optimizer_state_dict"):
            optimizer.load_state_dict(state["optimizer_state_dict"])
            logger.info("[CheckpointManager] Optimizer state restored.")

        if scheduler and state.get("scheduler_state_dict"):
            scheduler.load_state_dict(state["scheduler_state_dict"])
            logger.info("[CheckpointManager] Scheduler state restored.")

        if scaler and state.get("scaler_state_dict"):
            scaler.load_state_dict(state["scaler_state_dict"])
            logger.info("[CheckpointManager] GradScaler state restored.")

        return state
