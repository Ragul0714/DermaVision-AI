"""
DermaVision AI — PyTorch Hook-Based Grad-CAM, Grad-CAM++, LayerCAM, Multi-Layer
Fusion & CBAM Spatial Attention Explainability.

Guarantees:
- Scoped hook lifecycle via try/finally (0 retained hooks across all paths/errors)
- Runtime feature-map resolution tracking (never assumed)
- Pure float32 bilinear map restoration back to post-EXIF original coordinates
- Explicit detection of non-finite, zero-gradient, or flat/constant maps
- Honest CBAM availability checks (UNAVAILABLE_BASELINE_CHECKPOINT for V16 baseline)
"""

from __future__ import annotations

import base64
import io
import math
from contextlib import contextmanager
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageFilter

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

from dermavision.inference.geometry import (
    PreprocessedImageResult,
    PreprocessingTransform,
    load_and_preprocess_image,
    normalize_point,
    restore_activation_map_float32,
    with_native_map_resolution,
)
from dermavision.logging_config import logger
from dermavision.vision.colormaps import (
    SUPPORTED_COLORMAPS,
    apply_colormap,
    blend_overlay,
    render_transparent_overlay,
    validate_colormap,
)

CANONICAL_CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CANONICAL_CLASSES)}
SUPPORTED_METHODS = {"gradcam", "gradcam++", "layercam", "multilayer"}


def _resolve_target_layer(model: Any) -> Tuple[Any, str]:
    """Selects the deepest spatial 4D feature module for EfficientNet/CBAM/Transformer models."""
    if TORCH_AVAILABLE:
        transformer = getattr(model, "transformer", None)
        if getattr(model, "use_transformer", False) and transformer is not None and not isinstance(transformer, nn.Identity):
            return transformer, "model.transformer"
        cbam = getattr(model, "cbam", None)
        if getattr(model, "use_cbam", False) and cbam is not None and not isinstance(cbam, nn.Identity):
            return cbam, "model.cbam"
    features = getattr(model, "features", None)
    if features is not None and len(features) > 0:
        return features[-1], "model.features[-1]"
    raise ValueError("Unsupported model architecture: unable to resolve a 4D spatial convolutional target layer.")


def _normalize_cam_2d(raw_map: np.ndarray) -> Tuple[np.ndarray, str]:
    arr = np.asarray(raw_map, dtype=np.float32)
    if not np.isfinite(arr).all():
        return np.zeros(arr.shape, dtype=np.float32), "NON_FINITE"
    c_min = float(arr.min())
    c_max = float(arr.max())
    c_rng = c_max - c_min
    if c_max <= 1e-12 or c_rng <= max(1e-12, 1e-6 * c_max):
        return np.zeros(arr.shape, dtype=np.float32), "FLAT_OR_ZERO_GRADIENT"
    return ((arr - c_min) / c_rng).astype(np.float32), "OK"


def extract_cbam_spatial_attention(
    model: Any,
    img_tensor: torch.Tensor,
    device: str = "cpu",
) -> Dict[str, Any]:
    """
    Extracts genuine CBAM spatial attention map(s) from trained CBAM checkpoints.
    Explicitly returns UNAVAILABLE_BASELINE_CHECKPOINT for baseline models without CBAM.
    """
    if not TORCH_AVAILABLE:
        return {
            "available": False,
            "cbam_available": False,
            "status": "UNAVAILABLE_NO_TORCH",
            "reason": "UNAVAILABLE_NO_TORCH",
            "native_resolution": None,
            "map_f32": None,
            "message": "PyTorch runtime is unavailable.",
        }

    cbam = getattr(model, "cbam", None)
    use_cbam = bool(getattr(model, "use_cbam", False))
    if not use_cbam or cbam is None or isinstance(cbam, nn.Identity):
        return {
            "available": False,
            "cbam_available": False,
            "status": "UNAVAILABLE_BASELINE_CHECKPOINT",
            "reason": "UNAVAILABLE_BASELINE_CHECKPOINT",
            "native_resolution": None,
            "map_f32": None,
            "message": "Active checkpoint uses EfficientNet-B0 baseline without trained CBAM spatial attention modules.",
        }

    sa_deep = getattr(cbam, "sa", None)
    if sa_deep is None:
        return {
            "available": False,
            "cbam_available": False,
            "status": "UNAVAILABLE_INCOMPATIBLE_CBAM",
            "reason": "UNAVAILABLE_INCOMPATIBLE_CBAM",
            "native_resolution": None,
            "map_f32": None,
            "message": "CBAM module does not expose a SpatialAttention ('sa') submodule.",
        }

    sa_mid = getattr(getattr(model, "cbam_mid", None), "sa", None)
    captured: Dict[str, torch.Tensor] = {}
    handles: List[Any] = []

    def _make_hook(key: str):
        def _hook(_mod, _inp, output):
            captured[key] = output.detach()
        return _hook

    handles.append(sa_deep.register_forward_hook(_make_hook("deep")))
    if sa_mid is not None:
        handles.append(sa_mid.register_forward_hook(_make_hook("mid")))

    try:
        model.eval()
        x = img_tensor.to(device)
        if x.dim() == 3:
            x = x.unsqueeze(0)
        with torch.inference_mode():
            _ = model(x)
    finally:
        for h in handles:
            h.remove()

    deep_t = captured.get("deep")
    if deep_t is None or deep_t.dim() != 4:
        return {
            "available": False,
            "cbam_available": False,
            "status": "CBAM_CAPTURE_FAILED",
            "reason": "CBAM_CAPTURE_FAILED",
            "native_resolution": None,
            "map_f32": None,
            "message": "Failed to capture 4D spatial attention map from CBAM module.",
        }

    deep_np = deep_t.squeeze().cpu().numpy().astype(np.float32)
    native_h, native_w = int(deep_np.shape[0]), int(deep_np.shape[1])

    mid_t = captured.get("mid")
    if mid_t is not None and mid_t.dim() == 4:
        mid_np = mid_t.squeeze().cpu().numpy().astype(np.float32)
        native_h, native_w = int(mid_np.shape[0]), int(mid_np.shape[1])
        deep_up = F.interpolate(
            torch.from_numpy(deep_np).unsqueeze(0).unsqueeze(0),
            size=(native_h, native_w),
            mode="bilinear",
            align_corners=False,
        ).squeeze().numpy()
        raw_fused = 0.5 * mid_np + 0.5 * deep_up
        cbam_norm, cbam_status = _normalize_cam_2d(raw_fused)
    else:
        cbam_norm, cbam_status = _normalize_cam_2d(deep_np)

    return {
        "available": True,
        "cbam_available": True,
        "status": cbam_status,
        "reason": "OK" if cbam_status == "OK" else cbam_status,
        "native_resolution": [native_h, native_w],
        "map_f32": cbam_norm,
        "message": "Genuine CBAM spatial attention extracted from trained model weights.",
    }


class GradCAM:
    """
    Computes Gradient-weighted Class Activation Mapping (Grad-CAM, Grad-CAM++,
    LayerCAM, and Multi-Layer fusion) with scoped hook cleanup and float32 geometry preservation.
    """

    def __init__(self, model: Any, target_layer: Optional[Any] = None, device: str = "cpu"):
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch is required for GradCAM.")

        self.model = model.to(device)
        self.device = device
        if target_layer is not None:
            self.target_layer = target_layer
            self.target_layer_name = type(target_layer).__name__
            self._custom_target_layer = True
        else:
            self.target_layer, self.target_layer_name = _resolve_target_layer(self.model)
            self._custom_target_layer = False

        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None
        self._forward_handle: Optional[Any] = None
        self._backward_handle: Optional[Any] = None
        self._stage_activations: Dict[str, torch.Tensor] = {}
        self._extra_handles: List[Any] = []
        self._last_native_cam: Optional[np.ndarray] = None
        self._last_native_resolution: Optional[Tuple[int, int]] = None
        self._last_stage_maps: Dict[str, Dict[str, Any]] = {}

    def _register_hooks(self, capture_stages: Optional[Dict[str, Any]] = None) -> None:
        self.remove_hooks()

        def forward_hook(_module, _inp, output):
            self.activations = output

        self._forward_handle = self.target_layer.register_forward_hook(forward_hook)

        if capture_stages:
            for stage_name, stage_mod in capture_stages.items():
                def _make_stage_hook(sname: str):
                    def _shook(_m, _i, out):
                        self._stage_activations[sname] = out
                    return _shook
                self._extra_handles.append(stage_mod.register_forward_hook(_make_stage_hook(stage_name)))

    def remove_hooks(self) -> None:
        """Removes every forward/backward hook registered by this instance."""
        if self._forward_handle is not None:
            self._forward_handle.remove()
            self._forward_handle = None
        if self._backward_handle is not None:
            self._backward_handle.remove()
            self._backward_handle = None
        for handle in self._extra_handles:
            handle.remove()
        self._extra_handles.clear()

    @contextmanager
    def _scoped_hooks(self, capture_stages: Optional[Dict[str, Any]] = None):
        self.activations = None
        self.gradients = None
        self._stage_activations = {}
        self._register_hooks(capture_stages=capture_stages)
        try:
            yield
        finally:
            self.remove_hooks()
            self.activations = None
            self.gradients = None
            self._stage_activations = {}

    def _stage_modules_for_method(self, norm_method: str) -> Dict[str, Any]:
        if self._custom_target_layer or norm_method in {"gradcam", "gradcam++"}:
            return {}
        features = getattr(self.model, "features", None)
        if features is None:
            return {}
        stages: Dict[str, Any] = {}
        if norm_method == "layercam" and len(features) > 5:
            stages["mid_14"] = features[5]
        elif norm_method == "multilayer":
            if len(features) > 3:
                stages["low_28"] = features[3]
            if len(features) > 5:
                stages["mid_14"] = features[5]
        return stages

    @staticmethod
    def _single_layer_cam_from_tensors(
        acts: torch.Tensor,
        grads: torch.Tensor,
        method: str,
    ) -> Tuple[np.ndarray, str]:
        if not torch.isfinite(grads).all() or not torch.isfinite(acts).all():
            h, w = int(acts.shape[2]), int(acts.shape[3])
            return np.zeros((h, w), dtype=np.float32), "NON_FINITE"

        acts_f64 = acts.to(dtype=torch.float64)
        grads_f64 = grads.to(dtype=torch.float64)

        if method == "gradcam++":
            grad_pos = F.relu(grads_f64)
            grad_2 = grad_pos.pow(2)
            grad_3 = grad_pos.pow(3)
            acts_pos = F.relu(acts_f64)
            denom = torch.clamp(
                2.0 * grad_2 + torch.sum(acts_pos * grad_3, dim=(2, 3), keepdim=True),
                min=1e-18,
            )
            alpha = torch.where(grad_pos > 0, grad_2 / denom, torch.zeros_like(grad_pos))
            weights = torch.sum(alpha * grad_pos, dim=(2, 3), keepdim=True)
            cam = torch.sum(weights * acts_f64, dim=1, keepdim=True)
        elif method in {"layercam", "multilayer"}:
            # LayerCAM pixel-wise positive gradient weighting: sum_c(ReLU(grad) * ReLU(act))
            pos_grad = F.relu(grads_f64)
            pos_act = F.relu(acts_f64)
            cam = torch.sum(pos_grad * pos_act, dim=1, keepdim=True)
        else:
            weights = torch.mean(grads_f64, dim=(2, 3), keepdim=True)
            cam = torch.sum(weights * acts_f64, dim=1, keepdim=True)

        cam = F.relu(cam)
        cam_2d = cam.squeeze(0).squeeze(0).cpu().numpy()
        return _normalize_cam_2d(cam_2d)

    def _compute_cam_and_logits(
        self,
        img_tensor: torch.Tensor,
        target_class_idx: Optional[int],
        method: str = "gradcam",
    ) -> Tuple[np.ndarray, torch.Tensor, int, str]:
        """
        Runs forward pass and computes normalized 2D [0, 1] CAM upsampled cleanly in
        float32 to input size (H, W), raw logits, resolved class idx, and status.
        Also preserves the unresized native float32 feature-map CAM in `_last_native_cam`.
        """
        norm_method = method.lower().strip()
        if norm_method not in SUPPORTED_METHODS:
            raise ValueError(f"Unsupported attribution method '{method}'. Supported: {sorted(SUPPORTED_METHODS)}")

        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        self._last_native_cam = None
        self._last_native_resolution = None
        self._last_stage_maps = {}

        x = img_tensor.to(self.device)
        if x.dim() == 3:
            x = x.unsqueeze(0)
        x = x.detach().requires_grad_(True)
        in_h, in_w = int(x.shape[2]), int(x.shape[3])

        extra_stages = self._stage_modules_for_method(norm_method)

        with torch.enable_grad(), self._scoped_hooks(capture_stages=extra_stages):
            outputs = self.model(x)
            if self.activations is None:
                raise RuntimeError("Grad-CAM forward hook failed to capture target layer activations.")
            if self.activations.dim() != 4:
                raise ValueError(
                    f"Target layer '{self.target_layer_name}' produced {self.activations.dim()}D tensor; "
                    "4D (B, C, H, W) spatial feature map is required."
                )

            resolved_idx = int(torch.argmax(outputs, dim=1).item()) if target_class_idx is None else int(target_class_idx)
            if resolved_idx < 0 or resolved_idx >= outputs.shape[1]:
                raise ValueError(f"target_class_idx {resolved_idx} is out of range for {outputs.shape[1]} classes.")

            score = outputs[0, resolved_idx]
            hook_tensors: List[torch.Tensor] = [self.activations]
            stage_names: List[str] = ["deep"]
            for sname, sact in self._stage_activations.items():
                if sact is not None and sact.dim() == 4:
                    hook_tensors.append(sact)
                    stage_names.append(sname)

            all_grads = torch.autograd.grad(score, hook_tensors, retain_graph=False, create_graph=False, allow_unused=True)
            detached_pairs: Dict[str, Tuple[torch.Tensor, Optional[torch.Tensor]]] = {}
            for sname, act_t, grad_t in zip(stage_names, hook_tensors, all_grads):
                detached_pairs[sname] = (act_t.detach(), grad_t.detach() if grad_t is not None else None)
            logits_detached = outputs.detach()

        deep_act, deep_grad = detached_pairs["deep"]
        if deep_grad is None:
            self._last_native_resolution = (int(deep_act.shape[2]), int(deep_act.shape[3]))
            self._last_native_cam = np.zeros(self._last_native_resolution, dtype=np.float32)
            return np.zeros((in_h, in_w), dtype=np.float32), logits_detached, resolved_idx, "FLAT_OR_ZERO_GRADIENT"

        if norm_method in {"gradcam", "gradcam++"} or len(detached_pairs) == 1:
            native_cam, status_str = self._single_layer_cam_from_tensors(deep_act, deep_grad, norm_method)
            self._last_native_cam = native_cam
            self._last_native_resolution = (int(native_cam.shape[0]), int(native_cam.shape[1]))
            if status_str != "OK":
                return np.zeros((in_h, in_w), dtype=np.float32), logits_detached, resolved_idx, status_str
            cam_up = F.interpolate(
                torch.from_numpy(native_cam).unsqueeze(0).unsqueeze(0),
                size=(in_h, in_w),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0).squeeze(0).numpy()
            return np.clip(cam_up, 0.0, 1.0).astype(np.float32), logits_detached, resolved_idx, "OK"

        # LayerCAM or Multi-Layer fusion in float32
        stage_weights = (
            {"low_28": 0.25, "mid_14": 0.35, "deep": 0.40}
            if norm_method == "multilayer"
            else {"mid_14": 0.50, "deep": 0.50}
        )

        # Target native resolution is the finest fused stage captured at runtime (e.g., 14x14 or 28x28)
        valid_cams: List[Tuple[str, np.ndarray, float]] = []
        any_non_finite = False
        finest_h, finest_w = int(deep_act.shape[2]), int(deep_act.shape[3])

        for sname, (s_act, s_grad) in detached_pairs.items():
            if s_grad is None:
                continue
            sh, sw = int(s_act.shape[2]), int(s_act.shape[3])
            if sh * sw > finest_h * finest_w:
                finest_h, finest_w = sh, sw
            scam, sstatus = self._single_layer_cam_from_tensors(s_act, s_grad, norm_method)
            self._last_stage_maps[sname] = {
                "resolution": [sh, sw],
                "status": sstatus,
                "map_f32": scam,
            }
            if sstatus == "NON_FINITE":
                any_non_finite = True
            elif sstatus == "OK":
                valid_cams.append((sname, scam, float(stage_weights.get(sname, 0.4))))

        self._last_native_resolution = (finest_h, finest_w)
        if any_non_finite:
            self._last_native_cam = np.zeros((finest_h, finest_w), dtype=np.float32)
            return np.zeros((in_h, in_w), dtype=np.float32), logits_detached, resolved_idx, "NON_FINITE"
        if not valid_cams:
            self._last_native_cam = np.zeros((finest_h, finest_w), dtype=np.float32)
            return np.zeros((in_h, in_w), dtype=np.float32), logits_detached, resolved_idx, "FLAT_OR_ZERO_GRADIENT"

        fused_native = np.zeros((finest_h, finest_w), dtype=np.float32)
        total_w = 0.0
        for _, scam, w_coef in valid_cams:
            t_s = torch.from_numpy(scam).unsqueeze(0).unsqueeze(0)
            up_s = F.interpolate(t_s, size=(finest_h, finest_w), mode="bilinear", align_corners=False).squeeze().numpy()
            fused_native += w_coef * up_s
            total_w += w_coef
        if total_w > 0.0:
            fused_native /= total_w

        fused_norm, fused_status = _normalize_cam_2d(fused_native)
        self._last_native_cam = fused_norm
        if fused_status != "OK":
            return np.zeros((in_h, in_w), dtype=np.float32), logits_detached, resolved_idx, fused_status

        cam_up = F.interpolate(
            torch.from_numpy(fused_norm).unsqueeze(0).unsqueeze(0),
            size=(in_h, in_w),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0).squeeze(0).numpy()
        return np.clip(cam_up, 0.0, 1.0).astype(np.float32), logits_detached, resolved_idx, "OK"

    def generate_heatmap(
        self,
        img_tensor: torch.Tensor,
        target_class_idx: int,
        method: str = "gradcam",
    ) -> np.ndarray:
        """Runs forward & gradient pass to compute 2D heatmap normalized to [0, 1]."""
        cam, _, _, _ = self._compute_cam_and_logits(
            img_tensor=img_tensor,
            target_class_idx=target_class_idx,
            method=method,
        )
        return cam

    @staticmethod
    def _encode_png_data_uri(pil_img: Image.Image) -> str:
        buf = io.BytesIO()
        pil_img.save(buf, format="PNG")
        return f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode('utf-8')}"

    @staticmethod
    def _compute_contour_rgba(cam_resized: np.ndarray, orig_w: int, orig_h: int) -> np.ndarray:
        """Draws resolution-scaled 50% (amber) and 75% (cyan) neural activation iso-contours."""
        contour_rgba = np.zeros((orig_h, orig_w, 4), dtype=np.uint8)
        if float(cam_resized.max()) <= 1e-6:
            return contour_rgba

        min_dim = min(orig_w, orig_h)
        k = max(3, min(9, int(round(min_dim / 140.0)) * 2 + 1))

        # 50% moderate-saliency activation contour (warm amber)
        mask50 = Image.fromarray(((cam_resized >= 0.50).astype(np.uint8) * 255), mode="L")
        dil50 = mask50.filter(ImageFilter.MaxFilter(k))
        edge50 = (np.array(dil50, dtype=np.uint8) > 0) & (np.array(mask50, dtype=np.uint8) == 0)
        contour_rgba[edge50] = [250, 204, 21, 210]

        # 75% peak-core activation contour (crisp cyan)
        mask75 = Image.fromarray(((cam_resized >= 0.75).astype(np.uint8) * 255), mode="L")
        dil75 = mask75.filter(ImageFilter.MaxFilter(k))
        edge75 = (np.array(dil75, dtype=np.uint8) > 0) & (np.array(mask75, dtype=np.uint8) == 0)
        contour_rgba[edge75] = [20, 240, 210, 245]

        return contour_rgba

    @staticmethod
    def _render_native_preview_png(cam_native: np.ndarray, orig_w: int, orig_h: int, colormap: str = "jet") -> str:
        """Renders crisp nearest-neighbor grid view of the true native feature-map resolution."""
        rgb = apply_colormap(cam_native, colormap=colormap)
        pil_native = Image.fromarray(rgb, mode="RGB").resize((orig_w, orig_h), Image.Resampling.NEAREST)
        return GradCAM._encode_png_data_uri(pil_native)

    @staticmethod
    def _compute_saliency_metrics(
        cam_resized: np.ndarray,
        valid_mask: np.ndarray,
        orig_w: int,
        orig_h: int,
        attr_status: str,
        target_layer_name: str,
        norm_method: str,
        predicted_class: str,
        predicted_prob: float,
        resolved_class: str,
        target_prob: float,
        native_resolution: Tuple[int, int],
        lesion_mask: Optional[np.ndarray] = None,
    ) -> Tuple[Optional[Dict[str, int]], Optional[Dict[str, float]], Optional[Dict[str, int]], Optional[Dict[str, float]], Dict[str, Any]]:
        if attr_status == "OK":
            masked_cam = np.where(valid_mask, cam_resized, 0.0)
            y_max, x_max = np.unravel_index(np.argmax(masked_cam), masked_cam.shape)
            hotspot_coords = {"x": int(x_max), "y": int(y_max)}
            hotspot_norm = normalize_point(float(x_max), float(y_max), orig_w, orig_h)

            valid_vals = masked_cam[valid_mask] if np.any(valid_mask) else masked_cam.ravel()
            top_thresh = float(np.quantile(valid_vals, 0.80))
            top_weights = np.where((masked_cam >= top_thresh) & valid_mask, masked_cam, 0.0)
            w_sum = float(top_weights.sum())
            if w_sum > 1e-8:
                yy, xx = np.mgrid[0:orig_h, 0:orig_w]
                cx = float((xx * top_weights).sum() / w_sum)
                cy = float((yy * top_weights).sum() / w_sum)
            else:
                cx, cy = float(x_max), float(y_max)
            weighted_centroid = {"x": int(round(cx)), "y": int(round(cy))}
            weighted_centroid_norm = normalize_point(cx, cy, orig_w, orig_h)

            high_area_pct = round(float(np.mean(valid_vals >= 0.50) * 100.0), 2)
            core_area_pct = round(float(np.mean(valid_vals >= 0.75) * 100.0), 2)

            bh = max(1, int(round(orig_h * 0.10)))
            bw = max(1, int(round(orig_w * 0.10)))
            border_mask = np.ones((orig_h, orig_w), dtype=bool)
            border_mask[bh:max(bh, orig_h - bh), bw:max(bw, orig_w - bw)] = False
            border_mask &= valid_mask
            total_mass = float(masked_cam.sum())
            border_ratio = round(float(masked_cam[border_mask].sum() / total_mass), 4) if total_mass > 1e-8 else 0.0
            artifact_warning = border_ratio >= 0.35

            inside_lesion_share_pct: Optional[float] = None
            outside_lesion_share_pct: Optional[float] = None
            if lesion_mask is not None and lesion_mask.shape == masked_cam.shape and np.any(lesion_mask) and total_mass > 1e-8:
                in_mass = float(masked_cam[lesion_mask].sum())
                inside_lesion_share_pct = round((in_mass / total_mass) * 100.0, 2)
                outside_lesion_share_pct = round(100.0 - inside_lesion_share_pct, 2)

            flat = valid_vals.ravel().astype(np.float64)
            s = float(flat.sum())
            if s > 1e-12 and flat.size > 1:
                p = flat / s
                nz = p[p > 0]
                ent = -float(np.sum(nz * np.log(nz)))
                max_ent = float(np.log(flat.size))
                concentration = round(max(0.0, min(1.0, 1.0 - (ent / max_ent))), 4)
            else:
                concentration = 0.0
        else:
            hotspot_coords = None
            hotspot_norm = None
            weighted_centroid = None
            weighted_centroid_norm = None
            high_area_pct = 0.0
            core_area_pct = 0.0
            border_ratio = None
            artifact_warning = False
            concentration = None
            inside_lesion_share_pct = None
            outside_lesion_share_pct = None

        metrics_dict = {
            "attribution_status": attr_status,
            "layer_kind": "NEURAL_ACTIVATION_MAP",
            "target_layer_name": target_layer_name,
            "method_code": norm_method,
            "native_map_resolution": [int(native_resolution[0]), int(native_resolution[1])],
            "display_resolution": [int(orig_w), int(orig_h)],
            "predicted_class": predicted_class,
            "predicted_probability": predicted_prob,
            "target_class": resolved_class,
            "target_class_probability": target_prob,
            "is_counterfactual": resolved_class != predicted_class,
            "high_activation_area_pct": high_area_pct,
            "peak_core_area_pct": core_area_pct,
            "border_attention_ratio": border_ratio,
            "artifact_focus_warning": artifact_warning,
            "spatial_concentration_score": concentration,
            "inside_lesion_activation_pct": inside_lesion_share_pct,
            "outside_lesion_activation_pct": outside_lesion_share_pct,
        }
        return hotspot_coords, hotspot_norm, weighted_centroid, weighted_centroid_norm, metrics_dict

    def render_cam_outputs(
        self,
        img_rgb: Image.Image,
        cam_native: np.ndarray,
        attr_status: str,
        transform: PreprocessingTransform,
        colormap: str = "jet",
        alpha_threshold: float = 0.15,
    ) -> Dict[str, Any]:
        """Restores float32 native CAM to original dimensions and renders visual PNG layers."""
        cmap = validate_colormap(colormap)
        orig_w, orig_h = img_rgb.size
        cam_resized, valid_mask = restore_activation_map_float32(cam_native, transform)
        if attr_status != "OK":
            cam_resized = np.zeros((orig_h, orig_w), dtype=np.float32)

        jet_uint8 = apply_colormap(cam_resized, colormap=cmap)
        alpha_rgba = render_transparent_overlay(
            cam_resized,
            colormap=cmap,
            threshold=alpha_threshold,
            max_alpha=235,
            valid_mask=valid_mask,
        )
        img_np = np.asarray(img_rgb, dtype=np.float32) / 255.0
        overlay = blend_overlay(
            img_np,
            cam_resized,
            colormap=cmap,
            threshold=alpha_threshold,
            opacity=0.65,
            valid_mask=valid_mask,
        )
        contour_rgba = self._compute_contour_rgba(np.where(valid_mask, cam_resized, 0.0), orig_w, orig_h)
        native_preview_uri = self._render_native_preview_png(cam_native, orig_w, orig_h, colormap=cmap)

        return {
            "cam_resized_f32": cam_resized,
            "valid_mask": valid_mask,
            "original_image_base64": self._encode_png_data_uri(img_rgb),
            "heatmap_base64": self._encode_png_data_uri(Image.fromarray(overlay)),
            "alpha_heatmap_base64": self._encode_png_data_uri(Image.fromarray(alpha_rgba, mode="RGBA")),
            "raw_heatmap_base64": self._encode_png_data_uri(Image.fromarray(jet_uint8)),
            "contour_base64": self._encode_png_data_uri(Image.fromarray(contour_rgba, mode="RGBA")),
            "native_heatmap_base64": native_preview_uri,
        }

    def generate_overlay(
        self,
        image_pil: Image.Image,
        target_class: Optional[str] = None,
        method: str = "gradcam",
        temperature: float = 1.0,
        colormap: str = "jet",
        alpha_threshold: float = 0.15,
        preprocessing: Optional[PreprocessingTransform] = None,
        preprocessed: Optional[PreprocessedImageResult] = None,
    ) -> Dict[str, Any]:
        """
        Computes Grad-CAM / Grad-CAM++ / LayerCAM / Multi-Layer and returns aligned PNG overlays,
        raw/alpha/contour/native views, coordinates, and quantitative saliency telemetry.
        """
        cmap = validate_colormap(colormap)
        if target_class is not None:
            key = target_class.strip().lower()
            if key not in CLASS_TO_IDX:
                raise ValueError(
                    f"Unsupported target_class '{target_class}'. Expected one of: {', '.join(CANONICAL_CLASSES)}."
                )
            requested_idx: Optional[int] = CLASS_TO_IDX[key]
        else:
            requested_idx = None

        prep = preprocessed if preprocessed is not None else load_and_preprocess_image(image_pil, model_input_size=(224, 224))
        img_rgb = prep.image_rgb
        orig_w, orig_h = img_rgb.size
        tensor = prep.tensor

        _, logits, resolved_idx, attr_status = self._compute_cam_and_logits(
            img_tensor=tensor,
            target_class_idx=requested_idx,
            method=method,
        )
        resolved_class = CANONICAL_CLASSES[resolved_idx]
        native_cam = self._last_native_cam if self._last_native_cam is not None else np.zeros((7, 7), dtype=np.float32)
        native_res = self._last_native_resolution or (int(native_cam.shape[0]), int(native_cam.shape[1]))

        geom = with_native_map_resolution(preprocessing or prep.transform, native_res)

        rendered = self.render_cam_outputs(
            img_rgb=img_rgb,
            cam_native=native_cam,
            attr_status=attr_status,
            transform=geom,
            colormap=cmap,
            alpha_threshold=alpha_threshold,
        )
        cam_resized = rendered["cam_resized_f32"]
        valid_mask = rendered["valid_mask"]

        try:
            temp_val = float(temperature) if temperature is not None else 1.0
        except (TypeError, ValueError):
            temp_val = 1.0
        safe_temp = temp_val if (math.isfinite(temp_val) and temp_val > 1e-6) else 1.0
        raw_probs = F.softmax(logits, dim=1)[0].cpu().numpy()
        probs = F.softmax(logits / safe_temp, dim=1)[0].cpu().numpy()
        pred_idx = int(np.argmax(probs))
        predicted_class = CANONICAL_CLASSES[pred_idx]
        predicted_prob = round(float(probs[pred_idx]), 4)
        target_prob = round(float(probs[resolved_idx]), 4)

        norm_method = method.lower().strip()
        hotspot_coords, hotspot_norm, weighted_centroid, weighted_centroid_norm, sm = self._compute_saliency_metrics(
            cam_resized=cam_resized,
            valid_mask=valid_mask,
            orig_w=orig_w,
            orig_h=orig_h,
            attr_status=attr_status,
            target_layer_name=self.target_layer_name,
            norm_method=norm_method,
            predicted_class=predicted_class,
            predicted_prob=predicted_prob,
            resolved_class=resolved_class,
            target_prob=target_prob,
            native_resolution=native_res,
        )

        method_names = {
            "gradcam": "Grad-CAM",
            "gradcam++": "Grad-CAM++",
            "layercam": "LayerCAM",
            "multilayer": "Multi-Layer Fusion",
        }
        use_cbam = bool(getattr(self.model, "use_cbam", False))
        use_transformer = bool(getattr(self.model, "use_transformer", False))
        arch_tag = "hybrid CBAM/Transformer backbone" if (use_cbam or use_transformer) else "EfficientNet-B0 baseline"
        method_desc = f"PyTorch {method_names.get(norm_method, norm_method)} ({self.target_layer_name}; {arch_tag})"

        return {
            "original_image_base64": rendered["original_image_base64"],
            "heatmap_base64": rendered["heatmap_base64"],
            "alpha_heatmap_base64": rendered["alpha_heatmap_base64"],
            "raw_heatmap_base64": rendered["raw_heatmap_base64"],
            "contour_base64": rendered["contour_base64"],
            "native_heatmap_base64": rendered["native_heatmap_base64"],
            "native_cam_f32": native_cam,
            "restored_cam_f32": cam_resized,
            "valid_mask": valid_mask,
            "native_map_resolution": (int(native_res[0]), int(native_res[1])),
            "stage_maps": {k: dict(v) for k, v in self._last_stage_maps.items()},
            "preprocessing": geom.to_dict(),
            "colormap": cmap,
            "target_class": resolved_class,
            "target_class_idx": resolved_idx,
            "predicted_class": predicted_class,
            "predicted_probability": predicted_prob,
            "target_class_probability": target_prob,
            "probabilities": {CANONICAL_CLASSES[i]: round(float(probs[i]), 4) for i in range(7)},
            "raw_probabilities": {CANONICAL_CLASSES[i]: round(float(raw_probs[i]), 4) for i in range(7)},
            "raw_logits": {CANONICAL_CLASSES[i]: round(float(logits[0, i].item()), 6) for i in range(7)},
            "hotspot_coords": hotspot_coords,
            "hotspot_coords_norm": hotspot_norm,
            "weighted_centroid": weighted_centroid,
            "weighted_centroid_norm": weighted_centroid_norm,
            "image_dimensions": (int(orig_w), int(orig_h)),
            "attribution_status": attr_status,
            "method": method_desc,
            "saliency_metrics": sm,
        }
