"""
DermaVision AI — HEAD-ONLY Classifier Calibration (Quick Bootstrap).
=====================================================================
⚠ WARNING: This script only trains the LINEAR CLASSIFICATION HEAD while the
  EfficientNet-B0 backbone remains FROZEN at ImageNet weights. It is intended
  for rapid bootstrapping and smoke-testing only.

For production-quality training, use scripts/train_full.py which fine-tunes
ALL parameters (backbone + attention + classifier) on the full unified
multi-dataset manifests.

The checkpoint produced here is tagged with:
    training_regime = "head_only_calibration"
so inference and the API can distinguish it from a fully fine-tuned model.
"""

import sys
import time
from pathlib import Path
import argparse
import pandas as pd
import numpy as np
from PIL import Image, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import torch
import torch.nn as nn
from torchvision import transforms as T

from dermavision.models import create_model
from dermavision.engine.checkpoint import CheckpointManager

CANONICAL_CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CANONICAL_CLASSES)}
CLASS_NAMES = {
    "akiec": "Actinic Keratosis",
    "bcc": "Basal Cell Carcinoma",
    "bkl": "Benign Keratosis",
    "df": "Dermatofibroma",
    "mel": "Melanoma (Malignant)",
    "nv": "Melanocytic Nevus",
    "vasc": "Vascular Lesion"
}


def build_image_index(search_dirs: list) -> dict:
    """Builds a fast stem-to-path index for all dermoscopy image files."""
    index = {}
    for d in search_dirs:
        if d.exists():
            for p in d.rglob("*.[jJ][pP][gG]"):
                if p.stem not in index:
                    index[p.stem] = p
    return index


def main():
    parser = argparse.ArgumentParser(description="Calibrate DermaVision AI classifier head.")
    parser.add_argument("--variant", type=str, default="baseline", choices=["baseline", "hybrid", "cbam", "transformer"],
                        help="Architecture variant (default: baseline for pure pretrained ImageNet representations)")
    parser.add_argument("--samples-per-class", type=int, default=220,
                        help="Number of representative training images per class (default: 220)")
    parser.add_argument("--epochs", type=int, default=50,
                        help="Number of training epochs for classifier head (default: 50)")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Isolated output directory for calibrated checkpoint (never overwrites V16 champion)",
    )
    args = parser.parse_args()

    print("=" * 68)
    print("  [DermaVision AI] Rapid Production Classifier Calibration")
    print(f"  Architecture: EfficientNet-B0 (variant='{args.variant}')")
    print("  Datasets: HAM10000 + ISIC 2019 Dermoscopy")
    print("=" * 68)

    # 1. Image indexing
    search_dirs = [
        Path("data/raw/ham10000"),
        Path("data/raw/isic2019"),
    ]
    print(f"\n[1/6] Indexing dermoscopy image files across {[str(p) for p in search_dirs]}...")
    image_index = build_image_index(search_dirs)
    print(f"  -> Indexed {len(image_index):,} images on disk.")
    if len(image_index) == 0:
        print("[ERROR] No image files found in data/raw. Please verify data path.")
        sys.exit(1)

    # 2. Canonical manifest loading (unified_train.csv only)
    train_manifest = Path("data/manifests/unified_train.csv")
    if not train_manifest.exists():
        print("[ERROR] Canonical unified manifest 'data/manifests/unified_train.csv' not found.")
        print("Legacy manifests are prohibited. Run: python -m dermavision.cli prepare-multidataset")
        sys.exit(1)

    df_train = pd.read_csv(train_manifest)
    print(f"\n[2/6] Loading manifest '{train_manifest}' ({len(df_train):,} total training records)...")

    # Select balanced training sample
    selected_samples = []
    for cls in CANONICAL_CLASSES:
        cls_df = df_train[df_train["dx"] == cls]
        # Filter to images that actually exist on disk
        cls_df = cls_df[cls_df["image_id"].isin(image_index)]
        n_take = min(len(cls_df), args.samples_per_class)
        sampled = cls_df.sample(n=n_take, random_state=42)
        selected_samples.append(sampled)
        print(f"  - {cls.upper():<6} ({CLASS_NAMES[cls]}): {n_take} images")

    train_subset = pd.concat(selected_samples).sample(frac=1.0, random_state=42).reset_index(drop=True)
    print(f"  -> Total calibration set: {len(train_subset)} balanced images.")

    # 3. Model setup
    print(f"\n[3/6] Instantiating EfficientNet-B0 (variant='{args.variant}', pretrained=True)...")
    model = create_model(
        architecture="efficientnet_b0",
        variant=args.variant,
        num_classes=7,
        pretrained=True
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    print(f"  -> Running on device: '{device}'")

    transform = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # 4. Feature extraction
    print(f"\n[4/6] Extracting 1,280-dim feature vectors from pretrained backbone...")
    features_list = []
    labels_list = []
    t_start = time.time()

    for idx, row in train_subset.iterrows():
        img_id = row["image_id"]
        dx = row["dx"]
        img_path = image_index.get(img_id)
        if not img_path:
            continue

        try:
            with Image.open(img_path) as pil_img:
                tensor = transform(ImageOps.exif_transpose(pil_img).convert("RGB")).unsqueeze(0).to(device)
            with torch.no_grad():
                feat = model.extract_features(tensor).cpu()
                features_list.append(feat)
                labels_list.append(CLASS_TO_IDX[dx])
        except Exception as e:
            continue

        if (idx + 1) % 150 == 0 or (idx + 1) == len(train_subset):
            elapsed = time.time() - t_start
            rate = (idx + 1) / max(0.1, elapsed)
            print(f"  -> Processed {idx + 1}/{len(train_subset)} ({rate:.1f} img/s, {elapsed:.1f}s elapsed)")

    X = torch.cat(features_list, dim=0)
    y = torch.tensor(labels_list, dtype=torch.long)
    print(f"  -> Feature matrix: {X.shape}, Target labels: {y.shape}")

    # 5. Class weighting with Malignancy & High-Risk sensitivity emphasis
    # (Melanoma, Basal Cell Carcinoma, and Actinic Keratoses)
    counts = np.bincount(y.numpy(), minlength=7)
    base_weights = len(y) / (7.0 * np.maximum(counts, 1).astype(np.float32))
    # Melanoma sensitivity boost (1.35x) to ensure early malignant lesion detection
    base_weights[CLASS_TO_IDX["mel"]] *= 1.35
    # Basal Cell Carcinoma sensitivity boost (1.30x) to avoid misclassifying pigmented BCC as benign nv
    base_weights[CLASS_TO_IDX["bcc"]] *= 1.30
    # Actinic Keratoses pre-malignant boost (1.20x)
    base_weights[CLASS_TO_IDX["akiec"]] *= 1.20
    weight_tensor = torch.tensor(base_weights, dtype=torch.float32).to(device)

    # 6. Train classification head
    print(f"\n[5/6] Training linear classification head ({args.epochs} epochs)...")
    classifier = model.classifier.to(device)
    classifier.train()

    optimizer = torch.optim.AdamW(classifier.parameters(), lr=0.003, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss(weight=weight_tensor)

    dataset_size = len(X)
    batch_size = 64
    X_dev = X.to(device)
    y_dev = y.to(device)

    for epoch in range(1, args.epochs + 1):
        perm = torch.randperm(dataset_size)
        total_loss = 0.0
        correct = 0

        for b_start in range(0, dataset_size, batch_size):
            b_idx = perm[b_start:b_start + batch_size]
            bx, by = X_dev[b_idx], y_dev[b_idx]

            optimizer.zero_grad()
            logits = classifier(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(b_idx)
            preds = logits.argmax(dim=1)
            correct += (preds == by).sum().item()

        scheduler.step()

        if epoch % 10 == 0 or epoch == args.epochs:
            epoch_loss = total_loss / dataset_size
            epoch_acc = (correct / dataset_size) * 100.0
            print(f"  [Epoch {epoch:02d}/{args.epochs:02d}] Loss: {epoch_loss:.4f} | Training Acc: {epoch_acc:.1f}%")

    # Evaluate per-class recall
    classifier.eval()
    with torch.no_grad():
        train_logits = classifier(X_dev)
        train_preds = train_logits.argmax(dim=1).cpu().numpy()
        targets_np = y.numpy()

    print("\n  Per-Class Calibration Performance:")
    for cls in CANONICAL_CLASSES:
        c_idx = CLASS_TO_IDX[cls]
        mask = (targets_np == c_idx)
        if mask.sum() > 0:
            rec = (train_preds[mask] == c_idx).mean() * 100.0
            print(f"    - {cls.upper():<6} ({CLASS_NAMES[cls]}): Sensitivity/Recall = {rec:5.1f}% (N={mask.sum()})")

    # 7. Checkpoint serialization (isolated run directory; protects V16 champion)
    print("\n[6/6] Packaging and saving isolated calibration checkpoint...")
    model.classifier = classifier.cpu()
    model.eval()

    if args.output_dir:
        checkpoint_dir = Path(args.output_dir)
    else:
        run_stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
        checkpoint_dir = PROJECT_ROOT / "artifacts" / "training_runs" / f"head_calib_{run_stamp}" / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_mgr = CheckpointManager(checkpoint_dir, allow_champion_overwrite=False)

    mel_idx = CLASS_TO_IDX["mel"]
    mel_mask = (targets_np == mel_idx)
    mel_sens = float((train_preds[mel_mask] == mel_idx).mean()) if mel_mask.sum() > 0 else None

    bcc_idx = CLASS_TO_IDX["bcc"]
    bcc_mask = (targets_np == bcc_idx)
    bcc_sens = float((train_preds[bcc_mask] == bcc_idx).mean()) if bcc_mask.sum() > 0 else None

    # NOTE: These metrics are computed on the TRAINING calibration set only.
    # They are NOT validation metrics. Do NOT treat them as model quality evidence.
    train_accuracy = float((train_preds == targets_np).mean())

    # Compute per-class F1 on the training calibration set (NOT validation)
    per_class_f1 = []
    for c_idx in range(7):
        tp = int(((train_preds == c_idx) & (targets_np == c_idx)).sum())
        fp = int(((train_preds == c_idx) & (targets_np != c_idx)).sum())
        fn = int(((train_preds != c_idx) & (targets_np == c_idx)).sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        per_class_f1.append(f1)
    calib_macro_f1 = float(np.mean(per_class_f1))

    metrics = {
        "training_regime": "head_only_calibration",
        "calib_set_accuracy": train_accuracy,
        "calib_set_macro_f1": calib_macro_f1,
        "melanoma_sensitivity": mel_sens,
        "bcc_sensitivity": bcc_sens,
        "note": "Metrics computed on head-only calibration set, NOT a held-out validation split.",
    }

    print(f"\n  [Calibration Metrics]")
    print(f"    Accuracy (calib set): {train_accuracy * 100:.1f}%")
    print(f"    Macro-F1 (calib set): {calib_macro_f1:.4f}")
    print(f"    ⚠ These are NOT validation metrics. Use train_full.py for proper evaluation.")

    saved_path = checkpoint_mgr.save(
        model=model,
        optimizer=None,
        scheduler=None,
        epoch=args.epochs,
        metrics=metrics,
        best_val_macro_f1=calib_macro_f1,
        arch_variant=args.variant,
        preprocessing_config={
            "input_size": [224, 224],
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225]
        },
        temperature=1.0,
        is_best=True,
        config={
            "training_regime": "head_only_calibration",
            "disclaimer": "Educational and research use only. Not a medical device.",
        },
    )

    print("=" * 68)
    print("[SUCCESS] Calibrated head-only checkpoint saved to isolated run directory:")
    print(f"  -> {saved_path.resolve()}")
    print("  -> V16 Champion (artifacts/checkpoints/best_model.pt): PRESERVED (unmodified)")
    print(f"  -> Architecture: EfficientNet-B0 ({args.variant})")
    mel_str = f"{mel_sens * 100.0:.1f}%" if mel_sens is not None else "N/A"
    bcc_str = f"{bcc_sens * 100.0:.1f}%" if bcc_sens is not None else "N/A"
    print(f"  -> Melanoma (MEL) Calibration Recall: {mel_str}")
    print(f"  -> Basal Cell Carcinoma (BCC) Calibration Recall: {bcc_str}")
    print("=" * 68)


if __name__ == "__main__":
    main()
