"""
DermaVision AI — Single Image Prediction CLI.
=============================================
Loads the active production checkpoint (artifacts/checkpoints/best_model.pt)
and runs deep learning inference on any dermoscopic image.

Usage:
  cd "c:\\IMPLEMENTAION LEVEL OF WORK\\Dermavision AI"

  # Predict default sample image:
  .\\.venv\\Scripts\\python.exe scripts/predict.py

  # Predict specific image:
  .\\.venv\\Scripts\\python.exe scripts/predict.py --image "path/to/image.jpg"

  # Predict and generate Grad-CAM explainability heatmap:
  .\\.venv\\Scripts\\python.exe scripts/predict.py --image "path/to/image.jpg" --explain
"""

import sys
import os

# Configure Windows DLL directories and OpenMP before any C-extensions load
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
if sys.platform == "win32":
    for p in [
        os.path.join(getattr(sys, "base_exec_prefix", sys.prefix), "Library", "bin"),
        os.path.join(sys.prefix, "Lib", "site-packages", "torch", "lib"),
    ]:
        if os.path.exists(p):
            try:
                os.add_dll_directory(p)
            except Exception:
                pass

import torch
import argparse
import hashlib
from pathlib import Path
from typing import Optional
from dermavision.inference.geometry import load_and_preprocess_image
from dermavision.inference.predictor import DermaVisionPredictor, CLASS_LABELS, CANONICAL_CLASSES

HIGH_RISK_CLASSES = {"mel", "bcc"}
MODERATE_RISK_CLASSES = {"akiec"}


def find_default_sample() -> Optional[Path]:
    """Finds a representative sample image from the local dataset."""
    sample_candidates = [
        PROJECT_ROOT / "data" / "raw" / "ham10000" / "HAM10000_images_part_1" / "ISIC_0024454.jpg", # BCC
        PROJECT_ROOT / "data" / "raw" / "ham10000" / "HAM10000_images_part_1" / "ISIC_0024400.jpg", # MEL
        PROJECT_ROOT / "data" / "raw" / "ham10000" / "HAM10000_images_part_1" / "ISIC_0024311.jpg", # NV
    ]
    for c in sample_candidates:
        if c.exists():
            return c
    # Fallback to any jpg in raw
    for p in (PROJECT_ROOT / "data" / "raw").rglob("*.jpg"):
        return p
    return None


def main():
    parser = argparse.ArgumentParser(description="DermaVision AI — Run Image Prediction")
    parser.add_argument(
        "--image", "-i",
        type=str,
        default=None,
        help="Path to dermoscopic image file (.jpg/.png)"
    )
    parser.add_argument(
        "--checkpoint", "-c",
        type=str,
        default="artifacts/checkpoints/best_model.pt",
        help="Path to trained PyTorch checkpoint"
    )
    parser.add_argument(
        "--explain", "-e",
        action="store_true",
        help="Generate and save Grad-CAM explainability heatmap"
    )
    args = parser.parse_args()

    # 1. Resolve image path
    if args.image:
        img_path = Path(args.image)
        if not img_path.is_absolute():
            img_path = PROJECT_ROOT / img_path
    else:
        img_path = find_default_sample()
        if not img_path:
            print("[ERROR] No image specified and no dataset sample found.")
            sys.exit(1)
        print(f"[Info] No --image argument provided. Using sample: {img_path.name}")

    if not img_path.exists():
        print(f"[ERROR] Image not found at: {img_path}")
        sys.exit(1)

    # 2. Resolve checkpoint path
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.is_absolute():
        ckpt_path = PROJECT_ROOT / ckpt_path
    if not ckpt_path.exists():
        print(f"[ERROR] Checkpoint not found at: {ckpt_path}")
        print("Please train a model first: .\\.venv\\Scripts\\python.exe scripts/train_full.py")
        sys.exit(1)

    print("=" * 72)
    print("  DermaVision AI — Clinical AI Lesion Inference")
    print("  Educational and research use only. Not a medical device.")
    print("=" * 72)

    # 3. Load image & hash via shared Phase 1 preprocessor
    img_bytes = img_path.read_bytes()
    img_sha256 = hashlib.sha256(img_bytes).hexdigest()
    preprocessed = load_and_preprocess_image(img_path)
    image_pil = preprocessed.image_rgb
    w, h = image_pil.size
    prep_meta = preprocessed.transform.to_dict()

    print(f"\n[Input] Image:       {img_path.name}")
    print(f"[Input] Dimensions:  {w} x {h} px (raw={prep_meta['original_width']}x{prep_meta['original_height']}, mode={prep_meta['color_mode']}, EXIF={prep_meta['exif_orientation']})")
    print(f"[Input] SHA-256:     {img_sha256[:16]}...")
    print(f"[Input] Checkpoint:  {ckpt_path.name}")

    # 4. Initialize Predictor & Run Inference
    device = "cuda" if torch.cuda.is_available() else "cpu"
    predictor = DermaVisionPredictor(checkpoint_path=ckpt_path, device=device)
    result = predictor.predict_preprocessed(preprocessed)

    predicted_code = result["predicted_code"]
    display_label = result["display_label"]
    confidence = result["confidence"]
    probabilities = result["probabilities"]
    inference_ms = result["inference_ms"]

    # 5. Risk Assessment
    if predicted_code in HIGH_RISK_CLASSES or probabilities.get("mel", 0.0) > 0.25:
        risk_level = "HIGH SUSPICION (Urgent Specialist Review)"
    elif predicted_code in MODERATE_RISK_CLASSES or probabilities.get("bcc", 0.0) > 0.25:
        risk_level = "MODERATE SUSPICION (Clinical Correlation Advised)"
    else:
        risk_level = "LOW RISK (Benign Characteristic)"

    # 6. Display Primary Results
    print("\n" + "-" * 72)
    print("  RESEARCH MODEL PREDICTION (NOT A CLINICAL DIAGNOSIS)")
    print("-" * 72)
    print(f"  Primary Class:       [{predicted_code.upper()}] {display_label}")
    print(f"  Confidence:          {confidence * 100:.2f}%")
    print(f"  Research Risk Tier:  {risk_level}")
    print(f"  Inference Latency:   {inference_ms} ms (Device: {device})")
    print(f"  Entropy / Margin:    Entropy={result['entropy']} | Margin={result['margin']}")

    # 7. Probability Profile Bar Chart
    print("\n" + "-" * 72)
    print("  7-CLASS PROBABILITY DISTRIBUTION")
    print("-" * 72)
    for code in CANONICAL_CLASSES:
        prob = probabilities.get(code, 0.0)
        pct = prob * 100
        bar_len = int(prob * 40)
        bar = "█" * bar_len + "░" * (40 - bar_len)
        marker = " ◄ [TOP]" if code == predicted_code else ""
        name = CLASS_LABELS.get(code, code).split("/")[0].strip()
        print(f"  {code.upper():<6} {name:<30} {pct:6.2f}% |{bar}|{marker}")

    # 8. Optional Grad-CAM Saliency Map
    if args.explain:
        print("\n" + "-" * 72)
        print("  GENERATING GRAD-CAM SALIENCY HEATMAP...")
        print("-" * 72)
        try:
            from dermavision.models.gradcam import GradCAM
            gradcam = GradCAM(model=predictor.model, device=predictor.device)
            cam_res = gradcam.generate_overlay(
                image_pil=image_pil,
                target_class=predicted_code,
                temperature=predictor.temperature,
                preprocessed=preprocessed,
            )

            # Save output PNG image
            out_dir = PROJECT_ROOT / "artifacts" / "explainability_outputs"
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / f"gradcam_{img_path.stem}_{predicted_code}.png"

            # Extract heatmap base64 to PNG image file
            import base64
            b64_data = cam_res["heatmap_base64"].split(",")[-1]
            out_path.write_bytes(base64.b64decode(b64_data))
            print(f"  [Saved] Saliency heatmap saved to: {out_path}")
            hotspot = cam_res.get("hotspot_coords")
            if isinstance(hotspot, dict) and "x" in hotspot and "y" in hotspot:
                print(f"  [Focus] Attention Hotspot Peak: ({hotspot['x']}, {hotspot['y']})")
            else:
                print(f"  [Focus] Attribution status: {cam_res.get('attribution_status', 'UNAVAILABLE')} (no hotspot peak)")
        except Exception as e:
            print(f"  [Warning] Grad-CAM generation failed: {e}")

    print("\n" + "=" * 72)
    print("  MANDATORY CLINICAL DISCLAIMER:")
    print("  DermaVision AI is a research decision-support tool.")
    print("  Predictions must never replace formal histopathology or biopsy by a dermatologist.")
    print("=" * 72 + "\n")


if __name__ == "__main__":
    main()
