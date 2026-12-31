"""
DermaVision AI — Production PyTorch Inference Predictor.
Loads trained checkpoints, applies deterministic eval transforms,
temperature scaling, and returns calibrated 7-class probabilities.
"""

from pathlib import Path
from typing import Dict, Any, Optional, List
import math
import os
import time
import numpy as np
from PIL import Image

try:
    import torch
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

from dermavision.inference.geometry import PreprocessedImageResult, load_and_preprocess_image
from dermavision.evaluation.reliability import load_external_calibration

from dermavision.logging_config import logger
from dermavision.models import create_model
from dermavision.engine.checkpoint import verify_checkpoint_integrity, CheckpointIntegrityError

CANONICAL_CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]

CLASS_LABELS: Dict[str, str] = {
    "akiec": "Actinic keratoses / intraepithelial carcinoma",
    "bcc": "Basal cell carcinoma",
    "bkl": "Benign keratosis-like lesions",
    "df": "Dermatofibroma",
    "mel": "Melanoma (malignant)",
    "nv": "Melanocytic nevus (benign mole)",
    "vasc": "Vascular lesions"
}


class ModelNotFoundError(Exception):
    """Raised when the trained model checkpoint is not found on disk."""
    pass


class DermaVisionPredictor:
    """
    Standard PyTorch inference engine for DermaVision AI.
    Loads checkpoint weights with strict validation and serves production predictions.
    """
    def __init__(self, checkpoint_path: Optional[Path] = None, device: Optional[str] = None):
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch is required for DermaVisionPredictor.")

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        default_ckpt = os.environ.get("DERMAVISION_CHECKPOINT_PATH") or "artifacts/checkpoints/best_model.pt"
        self.checkpoint_path = Path(checkpoint_path or default_ckpt)
        self.checkpoint_sha256_full: str = "unavailable"
        self.checkpoint_sha256: str = "unknown"
        self.model: Optional[Any] = None
        self.arch_variant: str = "hybrid"
        self.checkpoint_temperature: float = 1.0
        self.temperature: float = 1.0
        self.calibration_status: str = "UNCALIBRATED"
        self.calibration_source: Optional[str] = None
        self.classes: List[str] = CANONICAL_CLASSES
        self.class_to_idx: Dict[str, int] = {c: i for i, c in enumerate(CANONICAL_CLASSES)}
        self.idx_to_class: Dict[int, str] = {i: c for i, c in enumerate(CANONICAL_CLASSES)}

        # Canonical model input resolution & backward-compatible shared transform accessor
        self.image_size = (224, 224)
        self.transform = lambda img: load_and_preprocess_image(img, model_input_size=self.image_size).tensor

        self._load_checkpoint()

    def _load_checkpoint(self) -> None:
        if not self.checkpoint_path.exists():
            raise ModelNotFoundError(
                f"Model checkpoint not found at '{self.checkpoint_path.name}'. "
                "Please run the training pipeline before requesting predictions."
            )

        logger.info(f"[Predictor] Loading checkpoint weights from '{self.checkpoint_path}'...")
        state = verify_checkpoint_integrity(
            self.checkpoint_path,
            expected_classes=CANONICAL_CLASSES,
            device=self.device,
        )
        full_sha = str(state.get("_verified_sha256", "unavailable"))
        self.checkpoint_sha256_full = full_sha
        self.checkpoint_sha256 = full_sha[:16]

        self.arch_variant = state.get("arch_variant", "hybrid")
        raw_temp = state.get("temperature", 1.0)
        try:
            temp_val = float(raw_temp) if raw_temp is not None else 1.0
        except (TypeError, ValueError):
            temp_val = 1.0
        ckpt_temp = temp_val if (math.isfinite(temp_val) and temp_val > 1e-4) else 1.0
        self.checkpoint_temperature = ckpt_temp
        ext_cal = load_external_calibration(self.checkpoint_sha256_full)
        if abs(ckpt_temp - 1.0) < 1e-4 and ext_cal["calibration_status"] == "POST_HOC_TEMPERATURE_SCALED":
            self.temperature = float(ext_cal["temperature"])
            self.calibration_status = str(ext_cal["calibration_status"])
            self.calibration_source = ext_cal.get("calibration_source")
        else:
            self.temperature = ckpt_temp
            self.calibration_status = "CHECKPOINT_CALIBRATED" if abs(self.temperature - 1.0) >= 1e-4 else "UNCALIBRATED"
            self.calibration_source = "checkpoint" if abs(self.temperature - 1.0) >= 1e-4 else None
        if "classes" in state and state["classes"]:
            self.classes = list(state["classes"])
            self.class_to_idx = state.get("class_to_idx") or {c: i for i, c in enumerate(self.classes)}
            self.idx_to_class = state.get("idx_to_class") or {i: c for i, c in enumerate(self.classes)}

        # Instantiate model architecture
        self.model = create_model(
            architecture="efficientnet_b0",
            variant=self.arch_variant,
            num_classes=len(self.classes),
            pretrained=False
        )

        # Load weights strictly
        self.model.load_state_dict(state["model_state_dict"], strict=True)
        self.model.to(self.device)
        self.model.eval()

        logger.info(
            f"[Predictor] Loaded {self.arch_variant} model successfully on device '{self.device}' "
            f"(calibrated temperature T={self.temperature:.4f})."
        )

    def predict_preprocessed(self, preprocessed: PreprocessedImageResult) -> Dict[str, Any]:
        """Runs deterministic forward inference on a `PreprocessedImageResult`."""
        if self.model is None:
            raise ModelNotFoundError("Model is not loaded.")

        start_t = time.time()
        img_tensor = preprocessed.tensor.unsqueeze(0).to(self.device)

        safe_temp = self.temperature if (math.isfinite(self.temperature) and self.temperature > 1e-4) else 1.0
        with torch.inference_mode():
            logits = self.model(img_tensor)
            raw_logits_np = logits.squeeze(0).cpu().numpy()
            # Temperature scaling
            scaled_logits = logits / safe_temp
            probs = F.softmax(scaled_logits, dim=1).squeeze(0).cpu().numpy()

        inference_ms = round((time.time() - start_t) * 1000.0, 2)

        # Map to classes
        prob_dict = {
            self.classes[i]: round(float(probs[i]), 4)
            for i in range(len(self.classes))
        }

        raw_logits_dict = {
            self.classes[i]: round(float(raw_logits_np[i]), 4)
            for i in range(len(self.classes))
        }

        # Sort using unrounded probabilities to avoid rounding-tie argmax drift
        ranked_indices = np.argsort(probs)[::-1]
        top_idx = int(ranked_indices[0])
        predicted_code = self.classes[top_idx]
        top_prob_raw = float(probs[top_idx])
        second_prob_raw = float(probs[int(ranked_indices[1])]) if len(ranked_indices) > 1 else 0.0

        top_prob = round(top_prob_raw, 4)
        margin = round(max(0.0, top_prob_raw - second_prob_raw), 4)

        # Shannon entropy (clamped >= 0.0 to avoid -0.0)
        probs_clipped = np.clip(probs.astype(np.float64), 1e-12, 1.0)
        entropy = max(0.0, float(-np.sum(probs_clipped * np.log2(probs_clipped))))

        return {
            "predicted_code": predicted_code,
            "display_label": CLASS_LABELS.get(predicted_code, predicted_code.upper()),
            "confidence": top_prob,
            "probabilities": prob_dict,
            "raw_logits": raw_logits_dict,
            "checkpoint_sha256": self.checkpoint_sha256,
            "checkpoint_sha256_full": self.checkpoint_sha256_full,
            "margin": margin,
            "entropy": round(float(entropy), 2),
            "inference_ms": inference_ms,
            "model_variant": self.arch_variant,
            "temperature": self.temperature,
            "calibration_status": self.calibration_status,
            "calibration_source": self.calibration_source,
            "image_dimensions": preprocessed.transform.post_exif_dimensions,
            "preprocessing": preprocessed.transform.to_dict(),
        }

    def predict(self, image_pil: Image.Image) -> Dict[str, Any]:
        """
        Runs deterministic forward inference on PIL Image via the canonical shared preprocessor.
        Returns full prediction dictionary.
        """
        preprocessed = load_and_preprocess_image(image_pil, model_input_size=self.image_size)
        return self.predict_preprocessed(preprocessed)

