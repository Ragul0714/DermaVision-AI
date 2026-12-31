"""
DermaVision AI — Spatial Geometry & Preprocessing Provenance Engine.

Preserves raw/post-EXIF image dimensions, orientation metadata, crop/padding/resize
transforms, and performs float32 bilinear map restoration so every visual layer
(original, segmentation mask, lesion boundary, edge detection, activation map,
spatial grid, and overlay) aligns pixel-for-pixel without uint8 pre-resize banding.
"""

from __future__ import annotations

import io
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np

try:
    import torch
    import torch.nn.functional as F
    from torchvision import transforms as T
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

from PIL import Image, ImageOps


IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class PreprocessingTransform:
    """Immutable provenance record describing geometric & intensity preprocessing."""

    raw_dimensions: Tuple[int, int]
    post_exif_dimensions: Tuple[int, int]
    aspect_ratio: float
    exif_orientation: int = 1
    exif_transposed: bool = False
    model_input_size: Tuple[int, int] = (224, 224)
    transform_mode: str = "direct_resize"
    crop_box: Optional[Tuple[int, int, int, int]] = None  # (x0, y0, x1, y1) in post-EXIF coords
    pad_box: Optional[Tuple[int, int, int, int]] = None  # (left, top, right, bottom) in model coords
    scale_x: float = 1.0
    scale_y: float = 1.0
    normalization_mean: Tuple[float, float, float] = IMAGENET_MEAN
    normalization_std: Tuple[float, float, float] = IMAGENET_STD
    native_map_resolution: Optional[Tuple[int, int]] = None
    color_mode: str = "RGB"
    exif_orientation_raw: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        orig_w, orig_h = int(self.raw_dimensions[0]), int(self.raw_dimensions[1])
        post_w, post_h = int(self.post_exif_dimensions[0]), int(self.post_exif_dimensions[1])
        d["raw_dimensions"] = [orig_w, orig_h]
        d["post_exif_dimensions"] = [post_w, post_h]
        d["original_width"] = orig_w
        d["original_height"] = orig_h
        d["color_mode"] = str(self.color_mode)
        d["exif_orientation"] = int(self.exif_orientation)
        d["exif_orientation_raw"] = self.exif_orientation_raw
        d["oriented_size"] = [post_w, post_h]
        d["oriented_width"] = post_w
        d["oriented_height"] = post_h
        d["resize_scale_x"] = float(self.scale_x)
        d["resize_scale_y"] = float(self.scale_y)
        d["crop"] = "none" if self.crop_box is None else list(self.crop_box)
        d["model_input_size"] = list(self.model_input_size)
        d["crop_box"] = list(self.crop_box) if self.crop_box is not None else None
        d["pad_box"] = list(self.pad_box) if self.pad_box is not None else None
        d["native_map_resolution"] = (
            list(self.native_map_resolution) if self.native_map_resolution is not None else None
        )
        d["normalization"] = {
            "mean": list(self.normalization_mean),
            "std": list(self.normalization_std),
        }
        return d


@dataclass(frozen=True)
class PreprocessedImageResult:
    """Unified output of shared EXIF-first image loading and model tensor preprocessing."""

    image_rgb: Image.Image
    tensor: Any
    transform: PreprocessingTransform


def build_preprocessing_transform(
    raw_dimensions: Tuple[int, int],
    post_exif_dimensions: Tuple[int, int],
    exif_orientation: Optional[int] = None,
    exif_transposed: bool = False,
    model_input_size: Tuple[int, int] = (224, 224),
    transform_mode: str = "direct_resize",
    crop_box: Optional[Tuple[int, int, int, int]] = None,
    pad_box: Optional[Tuple[int, int, int, int]] = None,
    native_map_resolution: Optional[Tuple[int, int]] = None,
    color_mode: str = "RGB",
    exif_orientation_raw: Optional[int] = None,
) -> PreprocessingTransform:
    """Constructs a validated PreprocessingTransform for image -> model input."""
    orig_w, orig_h = int(post_exif_dimensions[0]), int(post_exif_dimensions[1])
    mw, mh = int(model_input_size[0]), int(model_input_size[1])

    if crop_box is not None:
        x0, y0, x1, y1 = crop_box
        active_w = max(1, int(x1 - x0))
        active_h = max(1, int(y1 - y0))
    else:
        active_w = max(1, orig_w)
        active_h = max(1, orig_h)

    if pad_box is not None:
        pl, pt, pr, pb = pad_box
        unpadded_w = max(1, mw - int(pl) - int(pr))
        unpadded_h = max(1, mh - int(pt) - int(pb))
    else:
        unpadded_w, unpadded_h = mw, mh

    scale_x = round(float(unpadded_w) / float(active_w), 6)
    scale_y = round(float(unpadded_h) / float(active_h), 6)
    aspect_ratio = round(float(orig_w) / float(max(1, orig_h)), 4)
    normalized_ori = (
        int(exif_orientation)
        if isinstance(exif_orientation, int) and 1 <= int(exif_orientation) <= 8
        else 1
    )

    return PreprocessingTransform(
        raw_dimensions=(int(raw_dimensions[0]), int(raw_dimensions[1])),
        post_exif_dimensions=(orig_w, orig_h),
        aspect_ratio=aspect_ratio,
        exif_orientation=normalized_ori,
        exif_transposed=bool(exif_transposed),
        model_input_size=(mw, mh),
        transform_mode=str(transform_mode),
        crop_box=tuple(int(v) for v in crop_box) if crop_box is not None else None,  # type: ignore[arg-type]
        pad_box=tuple(int(v) for v in pad_box) if pad_box is not None else None,  # type: ignore[arg-type]
        scale_x=scale_x,
        scale_y=scale_y,
        native_map_resolution=(
            (int(native_map_resolution[0]), int(native_map_resolution[1]))
            if native_map_resolution is not None
            else None
        ),
        color_mode=str(color_mode),
        exif_orientation_raw=exif_orientation_raw,
    )


def with_native_map_resolution(
    transform: PreprocessingTransform,
    native_map_resolution: Tuple[int, int],
) -> PreprocessingTransform:
    """Returns a copy of `transform` annotated with runtime native activation map shape."""
    return replace(
        transform,
        native_map_resolution=(int(native_map_resolution[0]), int(native_map_resolution[1])),
    )


def _read_exif_orientation_tag(img: Image.Image) -> Tuple[Optional[int], int]:
    """Reads EXIF orientation tag (274) before transposition; defaults normalized tag to 1."""
    raw_val: Optional[int] = None
    try:
        exif = img.getexif()
        if exif:
            val = exif.get(274)
            if val is not None:
                raw_val = int(val)
    except Exception:
        raw_val = None
    normalized = raw_val if (raw_val is not None and 1 <= raw_val <= 8) else 1
    return raw_val, normalized


def _process_pil_image(
    raw_img: Image.Image,
    model_input_size: Tuple[int, int] = (224, 224),
) -> PreprocessedImageResult:
    """Applies EXIF transposition FIRST, then RGB conversion, then champion tensor transform."""
    raw_w, raw_h = raw_img.size
    color_mode = str(raw_img.mode)
    exif_raw, exif_ori = _read_exif_orientation_tag(raw_img)

    # Mandatory Phase 1 sequence: EXIF transpose FIRST, then convert to RGB.
    transposed = ImageOps.exif_transpose(raw_img)
    rgb = transposed.convert("RGB")
    clean_rgb = Image.new("RGB", rgb.size)
    clean_rgb.paste(rgb)

    post_w, post_h = clean_rgb.size
    exif_transposed = (exif_ori != 1) or ((post_w, post_h) != (raw_w, raw_h))

    mw, mh = int(model_input_size[0]), int(model_input_size[1])
    if TORCH_AVAILABLE:
        tensor_transform = T.Compose(
            [
                T.Resize((mh, mw)),
                T.ToTensor(),
                T.Normalize(mean=list(IMAGENET_MEAN), std=list(IMAGENET_STD)),
            ]
        )
        tensor = tensor_transform(clean_rgb)
    else:
        resized = clean_rgb.resize((mw, mh), Image.Resampling.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        mean_np = np.asarray(IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3)
        std_np = np.asarray(IMAGENET_STD, dtype=np.float32).reshape(1, 1, 3)
        tensor = np.transpose((arr - mean_np) / std_np, (2, 0, 1)).astype(np.float32)

    transform = build_preprocessing_transform(
        raw_dimensions=(int(raw_w), int(raw_h)),
        post_exif_dimensions=(int(post_w), int(post_h)),
        exif_orientation=exif_ori,
        exif_transposed=exif_transposed,
        model_input_size=(mw, mh),
        transform_mode="direct_resize",
        crop_box=None,
        color_mode=color_mode,
        exif_orientation_raw=exif_raw,
    )
    return PreprocessedImageResult(image_rgb=clean_rgb, tensor=tensor, transform=transform)


def load_and_preprocess_image(
    source: Union[str, Path, bytes, io.BytesIO, Image.Image],
    model_input_size: Tuple[int, int] = (224, 224),
) -> PreprocessedImageResult:
    """
    Single canonical image loading and preprocessing entrypoint shared by CLI,
    /predict, /batch-predict, and /explain.

    Preserves champion `(224, 224)` resize and ImageNet normalization while
    recording original dimensions, color mode, EXIF orientation, oriented size,
    resize scale factors, and `crop='none'`.
    """
    if isinstance(source, Image.Image):
        return _process_pil_image(source, model_input_size=model_input_size)
    if isinstance(source, (bytes, bytearray)):
        with Image.open(io.BytesIO(bytes(source))) as raw_img:
            raw_img.load()
            return _process_pil_image(raw_img, model_input_size=model_input_size)
    if isinstance(source, io.BytesIO):
        source.seek(0)
        with Image.open(source) as raw_img:
            raw_img.load()
            return _process_pil_image(raw_img, model_input_size=model_input_size)
    if isinstance(source, (str, Path)):
        with Image.open(Path(source)) as raw_img:
            raw_img.load()
            return _process_pil_image(raw_img, model_input_size=model_input_size)
    raise TypeError(f"Unsupported image source type: {type(source).__name__}")


def _bilinear_resize_float32(arr_2d: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """Resizes a 2D float32 map strictly in floating-point precision (no uint8 quantization)."""
    src = np.asarray(arr_2d, dtype=np.float32)
    if src.shape == (target_h, target_w):
        return src.copy()
    if TORCH_AVAILABLE:
        t = torch.from_numpy(src).unsqueeze(0).unsqueeze(0)
        out = F.interpolate(t, size=(int(target_h), int(target_w)), mode="bilinear", align_corners=False)
        return out.squeeze(0).squeeze(0).cpu().numpy().astype(np.float32)
    pil_f = Image.fromarray(src, mode="F").resize((int(target_w), int(target_h)), Image.Resampling.BILINEAR)
    return np.asarray(pil_f, dtype=np.float32)


def restore_activation_map_float32(
    cam_native: np.ndarray,
    transform: PreprocessingTransform,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Maps a native-resolution float32 activation map cleanly back onto the post-EXIF
    original image coordinate grid using pure float32 bilinear interpolation.

    Reverses padding first (if `pad_box` is recorded), then restores into the full
    `(orig_h, orig_w)` canvas or exclusively inside `crop_box`, returning
    `(restored_map_f32, valid_mask)` where uncropped/unseen regions have `valid_mask == False`
    and zero activation rather than fabricated fill.
    """
    orig_w, orig_h = transform.post_exif_dimensions
    mw, mh = transform.model_input_size

    native_f32 = np.asarray(cam_native, dtype=np.float32)
    if native_f32.ndim != 2:
        native_f32 = np.squeeze(native_f32).astype(np.float32)

    # Reverse padding if letterbox padding was applied during preprocessing
    if transform.pad_box is not None:
        left, top, right, bottom = transform.pad_box
        model_plane = _bilinear_resize_float32(native_f32, mh, mw)
        y_end = max(top + 1, mh - bottom)
        x_end = max(left + 1, mw - right)
        unpadded = model_plane[top:y_end, left:x_end]
    else:
        unpadded = native_f32

    if transform.crop_box is not None:
        x0, y0, x1, y1 = transform.crop_box
        x0c = max(0, min(orig_w - 1, int(x0)))
        y0c = max(0, min(orig_h - 1, int(y0)))
        x1c = max(x0c + 1, min(orig_w, int(x1)))
        y1c = max(y0c + 1, min(orig_h, int(y1)))
        roi = _bilinear_resize_float32(unpadded, y1c - y0c, x1c - x0c)
        restored = np.zeros((orig_h, orig_w), dtype=np.float32)
        valid_mask = np.zeros((orig_h, orig_w), dtype=bool)
        restored[y0c:y1c, x0c:x1c] = np.clip(roi, 0.0, 1.0)
        valid_mask[y0c:y1c, x0c:x1c] = True
        return restored, valid_mask

    restored = np.clip(_bilinear_resize_float32(unpadded, orig_h, orig_w), 0.0, 1.0).astype(np.float32)
    valid_mask = np.ones((orig_h, orig_w), dtype=bool)
    return restored, valid_mask


def normalize_point(x: float, y: float, width: int, height: int) -> Dict[str, float]:
    """Maps pixel coordinates (x, y) to normalized [0, 1] coordinates consistently."""
    nx = float(x) / float(max(1, width - 1)) if width > 1 else 0.5
    ny = float(y) / float(max(1, height - 1)) if height > 1 else 0.5
    return {
        "x": round(max(0.0, min(1.0, nx)), 4),
        "y": round(max(0.0, min(1.0, ny)), 4),
    }


def norm_to_pixel(nx: float, ny: float, width: int, height: int) -> Dict[str, int]:
    """Maps normalized [0, 1] coordinates back to integer pixel coordinates."""
    px = int(round(max(0.0, min(1.0, float(nx))) * max(1, width - 1))) if width > 1 else 0
    py = int(round(max(0.0, min(1.0, float(ny))) * max(1, height - 1))) if height > 1 else 0
    return {"x": px, "y": py}
