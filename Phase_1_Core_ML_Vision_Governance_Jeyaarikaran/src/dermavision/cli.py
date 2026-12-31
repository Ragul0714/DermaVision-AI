import sys
import argparse
from pathlib import Path
import yaml
import pandas as pd
from dermavision.config import load_data_config, ConfigurationError
from dermavision.data.validation import DatasetValidator, DatasetValidationError
from dermavision.data.splits import DatasetSplitter, SplitLeakageError
from dermavision.logging_config import logger

def validate_data_command(args: argparse.Namespace) -> int:
    """Executes dataset integrity validation."""
    logger.info(f"Validating dataset using config: {args.config}")
    try:
        config = load_data_config(args.config)
        validator = DatasetValidator(config)
        report = validator.validate(strict=args.strict, verify_image_bytes=not args.fast)

        if report["status"] == "PASSED":
            logger.info("Dataset validation completed successfully. All integrity checks passed.")
            return 0
        else:
            logger.error("Dataset validation detected issues. See report for details.")
            return 1 if args.strict else 0
    except (ConfigurationError, DatasetValidationError) as e:
        logger.error(f"Validation Failed: {e}")
        return 1
    except Exception as e:
        logger.exception(f"Unexpected error during dataset validation: {e}")
        return 2

def prepare_data_command(args: argparse.Namespace) -> int:
    """Validates dataset and generates leakage-resistant split manifests."""
    logger.info(f"Preparing data and creating split manifests using config: {args.config}")
    try:
        config = load_data_config(args.config)

        # 1. First validate
        validator = DatasetValidator(config)
        validator.validate(strict=True, verify_image_bytes=False)
        logger.info("Dataset pre-validation passed.")

        # 2. Read metadata and generate splits
        meta_path = config.dataset.raw_dir / config.dataset.metadata_filename
        df = pd.read_csv(meta_path)

        splitter = DatasetSplitter(config)
        _, meta = splitter.create_splits(df)

        logger.info("Split manifest created successfully.")
        logger.info(f"Manifest SHA-256: {meta.get('manifest_sha256')}")
        return 0
    except (ConfigurationError, DatasetValidationError, SplitLeakageError) as e:
        logger.error(f"Preparation Failed: {e}")
        return 1
    except Exception as e:
        logger.exception(f"Unexpected error during data preparation: {e}")
        return 2

def train_command(args: argparse.Namespace) -> int:
    """Trains a DermaVision model using configured hyperparameters."""
    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader
        from dermavision.models import create_model
        from dermavision.data.dataset import HAM10000Dataset
        from dermavision.data.transforms import get_train_transforms, get_eval_transforms
        from dermavision.engine.trainer import Trainer, FocalLoss, compute_class_weights
        from dermavision.engine.checkpoint import CheckpointManager
        from dermavision.engine.callbacks import EarlyStopping
    except ImportError as e:
        logger.error(f"PyTorch or required training dependencies missing: {e}")
        return 1

    logger.info("Initializing DermaVision training pipeline...")
    data_config = load_data_config(args.data_config)

    with open(args.model_config, "r", encoding="utf-8") as f:
        model_cfg = yaml.safe_load(f)["model"]

    with open(args.train_config, "r", encoding="utf-8") as f:
        train_cfg = yaml.safe_load(f)

    # 1. Canonical Manifest Verification & Pre-Flight Integrity Gates (full + Gate 7)
    import time as _time
    from dermavision.data.integrity import IntegrityGatekeeper, MissingCanonicalManifestError, LegacyManifestRejectedError
    from dermavision.data.governance import check_training_governance_gate, GovernanceGateError

    project_root = Path(__file__).resolve().parent.parent.parent
    gatekeeper = IntegrityGatekeeper(
        manifest_dir=data_config.dataset.manifest_dir,
        project_root=project_root,
        canonical_classes=data_config.classes.canonical_order,
        class_mapping=data_config.classes.mapping
    )

    try:
        manifest_paths = gatekeeper.verify_canonical_manifests()
    except (MissingCanonicalManifestError, LegacyManifestRejectedError) as e:
        logger.error(f"[PreFlight] Canonical manifest error: {e}")
        logger.error("Run 'python -m dermavision.cli prepare-multidataset' against an isolated manifest directory before training.")
        return 1

    # Pre-flight gate checks (100% path & cross-split exact duplicate verification) + Gate 7 governance gate
    gatekeeper.run_preflight_checks(
        config_order=data_config.classes.canonical_order,
        config_mapping=data_config.classes.mapping,
        max_image_check=None,
        sample_hash_size=None,
    )
    try:
        check_training_governance_gate(project_root, manifest_dir=data_config.dataset.manifest_dir)
    except GovernanceGateError as exc:
        logger.error(f"[Gate 7 Blocked] Dependent training halted: {exc}")
        return 1

    # 2. Read canonical train manifest to compute class weights
    train_df = pd.read_csv(manifest_paths["train"])
    label_col = data_config.schema_.label_col
    train_counts = train_df[label_col].value_counts().to_dict()

    use_weights = train_cfg.get("loss", {}).get("use_class_weights", True)
    class_weights = None
    if use_weights:
        class_weights = compute_class_weights(train_counts, data_config.classes.canonical_order)

    # 3. Canonical Datasets & Loaders
    batch_size = int(train_cfg["optimization"].get("batch_size", 32))
    num_workers = int(train_cfg["optimization"].get("num_workers", 0))

    val_df = pd.read_csv(manifest_paths["val"])
    train_ds = HAM10000Dataset(
        df=train_df,
        config=data_config,
        transform=get_train_transforms(data_config.preprocessing)
    )
    val_ds = HAM10000Dataset(
        df=val_df,
        config=data_config,
        transform=get_eval_transforms(data_config.preprocessing)
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    # 4. Model instantiation
    variant = args.variant or model_cfg.get("variant", "hybrid")
    model = create_model(
        architecture=model_cfg.get("architecture", "efficientnet_b0"),
        variant=variant,
        num_classes=int(model_cfg.get("num_classes", 7)),
        pretrained=bool(model_cfg.get("pretrained", True)),
        dropout_rate=float(model_cfg.get("dropout_rate", 0.2))
    )

    # 5. Loss Criterion Selection
    loss_criterion_name = train_cfg.get("loss", {}).get("criterion", "cross_entropy").lower()
    if loss_criterion_name == "focal_loss":
        criterion = FocalLoss(alpha=class_weights, gamma=2.0)
        logger.info("[Loss] Using FocalLoss with class weights.")
    elif use_weights and class_weights is not None:
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        logger.info("[Loss] Using Weighted CrossEntropyLoss.")
    else:
        criterion = nn.CrossEntropyLoss()
        logger.info("[Loss] Using standard unweighted CrossEntropyLoss.")

    # 6. Optimizer & Scheduler
    lr = float(train_cfg["optimization"].get("learning_rate", 1e-4))
    wd = float(train_cfg["optimization"].get("weight_decay", 1e-2))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    epochs = int(args.epochs or train_cfg["optimization"].get("epochs", 30))
    scheduler_type = train_cfg.get("scheduler", {}).get("type", "cosine_annealing")
    if scheduler_type == "cosine_annealing":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    else:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

    # 7. Checkpoint Manager (run-isolated; protects V16 champion) & Early Stopping
    run_id = f"cli_run_{_time.strftime('%Y%m%d_%H%M%S', _time.gmtime())}"
    checkpoint_dir = project_root / "artifacts" / "training_runs" / run_id / "checkpoints"
    checkpoint_mgr = CheckpointManager(checkpoint_dir, allow_champion_overwrite=False)
    early_stopping = EarlyStopping(
        monitor=train_cfg.get("early_stopping", {}).get("monitor", "val_macro_f1"),
        patience=int(train_cfg.get("early_stopping", {}).get("patience", 5))
    )

    start_epoch = 1
    initial_best_val_f1 = 0.0
    if args.resume:
        resume_path = Path(args.resume)
        if not resume_path.exists():
            logger.error(f"[Resume] Requested resume checkpoint does not exist: '{resume_path}'.")
            return 1
        state = checkpoint_mgr.load(resume_path, model, optimizer, scheduler)
        start_epoch = int(state.get("epoch", 0)) + 1
        initial_best_val_f1 = float(state.get("best_val_macro_f1", 0.0))
        es_state = state.get("early_stopping_state")
        if isinstance(es_state, dict):
            early_stopping.best_score = es_state.get("best_score", initial_best_val_f1)
            early_stopping.wait_count = int(es_state.get("wait_count", 0))
            early_stopping.best_epoch = int(es_state.get("best_epoch", state.get("epoch", 0)))
        logger.info(f"[Resume] Resuming training from epoch {start_epoch} (best_val_f1={initial_best_val_f1:.4f})...")

    preprocessing_dict = {
        "input_size": list(data_config.preprocessing.image_size),
        "mean": list(data_config.preprocessing.mean),
        "std": list(data_config.preprocessing.std)
    }

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        checkpoint_manager=checkpoint_mgr,
        early_stopping=early_stopping,
        use_amp=bool(train_cfg["training"].get("mixed_precision", True)),
        max_epochs=epochs,
        arch_variant=variant,
        preprocessing_config=preprocessing_dict,
        config={"model": model_cfg, "train": train_cfg}
    )

    trainer.fit(start_epoch=start_epoch, initial_best_val_f1=initial_best_val_f1)
    return 0

def evaluate_command(args: argparse.Namespace) -> int:
    """Evaluates a trained checkpoint on held-out test split and generates full metrics & reports."""
    try:
        import torch
        from torch.utils.data import DataLoader
        from dermavision.models import create_model
        from dermavision.data.dataset import HAM10000Dataset
        from dermavision.data.transforms import get_eval_transforms
        from dermavision.evaluation.metrics import evaluate_model_on_dataset
    except ImportError as e:
        logger.error(f"PyTorch or required evaluation dependencies missing: {e}")
        return 1

    logger.info("Initializing DermaVision evaluation pipeline...")
    data_config = load_data_config(args.data_config)

    # Load canonical test split
    from dermavision.data.integrity import IntegrityGatekeeper, MissingCanonicalManifestError

    gatekeeper = IntegrityGatekeeper(
        manifest_dir=data_config.dataset.manifest_dir,
        canonical_classes=data_config.classes.canonical_order,
        class_mapping=data_config.classes.mapping
    )
    try:
        manifest_paths = gatekeeper.verify_canonical_manifests()
    except MissingCanonicalManifestError as exc:
        logger.error(f"[Evaluation] Canonical test manifest unavailable: {exc}")
        return 1
    test_csv = manifest_paths["test"]
    logger.info(f"[Evaluation] Loading canonical test split from '{test_csv}'...")

    test_df = pd.read_csv(test_csv)
    test_ds = HAM10000Dataset(
        df=test_df,
        config=data_config,
        transform=get_eval_transforms(data_config.preprocessing)
    )
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)

    # Locate and verify checkpoint
    from dermavision.engine.checkpoint import CANONICAL_CLASSES, CheckpointIntegrityError, verify_checkpoint_integrity

    ckpt_path = Path(args.checkpoint or "artifacts/checkpoints/best_model.pt")
    if not ckpt_path.exists():
        logger.error(f"Checkpoint not found at '{ckpt_path}'. Train a model first via 'scripts/train_full.py'.")
        return 1

    try:
        state = verify_checkpoint_integrity(ckpt_path, expected_classes=CANONICAL_CLASSES, device="cpu")
    except CheckpointIntegrityError as exc:
        logger.error(f"Checkpoint integrity verification failed for '{ckpt_path}': {exc}")
        return 1
    variant = state.get("arch_variant", "baseline")
    temperature = float(state.get("temperature", 1.0))

    model = create_model("efficientnet_b0", variant=variant, num_classes=7, pretrained=False)
    model.load_state_dict(state["model_state_dict"], strict=True)

    output_dir = Path(args.output_dir or "artifacts/reports")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    logger.info(f"Evaluating {variant} model on {len(test_ds)} held-out test images...")
    metrics = evaluate_model_on_dataset(
        model=model,
        data_loader=test_loader,
        output_dir=output_dir,
        temperature=temperature,
        device=device
    )

    def _fmt_metric(val: object) -> str:
        return f"{float(val):.4f}" if isinstance(val, (int, float)) and not isinstance(val, bool) else "N/A"

    logger.info("=" * 60)
    logger.info(f"Evaluation Complete! Results on Test Split ({len(test_ds)} images):")
    logger.info(f"  - Overall Accuracy:  {_fmt_metric(metrics.get('overall_accuracy'))}")
    logger.info(f"  - Balanced Accuracy: {_fmt_metric(metrics.get('balanced_accuracy'))}")
    logger.info(f"  - Macro F1-Score:    {_fmt_metric(metrics.get('macro_f1'))}")
    logger.info(f"  - Macro ROC-AUC:      {_fmt_metric(metrics.get('macro_roc_auc'))}")
    logger.info(f"  - Expected Calib Err: {_fmt_metric(metrics.get('expected_calibration_error'))}")
    logger.info(f"Artifacts saved to '{output_dir.resolve()}'.")
    logger.info("=" * 60)
    return 0

def prepare_multidataset_command(args: argparse.Namespace) -> int:
    """Audits and creates unified leakage-resistant splits combining HAM10000 and ISIC 2019."""
    logger.info("Executing Multi-Dataset Integration Pipeline (HAM10000 + ISIC 2019)...")
    try:
        from dermavision.data.multidataset import MultiDatasetIntegrator
        integrator = MultiDatasetIntegrator()
        report = integrator.run_pipeline()
        logger.info("[SUCCESS] Multi-dataset integration completed successfully.")
        logger.info(f"Unified 7-class samples: {report['audit']['total_unified_7class_records']:,}")
        logger.info(f"Quarantined non-7-class samples (SCC/UNK): {report['audit']['quarantined_records_count']:,}")
        return 0
    except Exception as e:
        logger.exception(f"Multi-dataset integration failed: {e}")
        return 1

def main() -> None:
    parser = argparse.ArgumentParser(
        prog="dermavision",
        description="DermaVision AI — Research & Educational Dermoscopic Classification CLI"
    )
    subparsers = parser.add_subparsers(dest="command", help="Available subcommands")

    # validate-data
    val_parser = subparsers.add_parser("validate-data", help="Validate metadata and image files")
    val_parser.add_argument("--config", "-c", type=str, default="configs/data.yaml", help="Path to data.yaml")
    val_parser.add_argument("--strict", action="store_true", help="Fail with nonzero exit code on any integrity issue")
    val_parser.add_argument("--fast", action="store_true", help="Skip individual image byte loading check")
    val_parser.set_defaults(func=validate_data_command)

    # prepare-data
    prep_parser = subparsers.add_parser("prepare-data", help="Validate and generate leakage-free split manifests")
    prep_parser.add_argument("--config", "-c", type=str, default="configs/data.yaml", help="Path to data.yaml")
    prep_parser.set_defaults(func=prepare_data_command)

    # prepare-multidataset
    multi_parser = subparsers.add_parser("prepare-multidataset", help="Audit and merge HAM10000 + ISIC 2019 into unified splits")
    multi_parser.set_defaults(func=prepare_multidataset_command)

    # train
    train_parser = subparsers.add_parser("train", help="Train model with configured parameters")
    train_parser.add_argument("--data-config", type=str, default="configs/data.yaml", help="Path to data.yaml")
    train_parser.add_argument("--model-config", type=str, default="configs/model.yaml", help="Path to model.yaml")
    train_parser.add_argument("--train-config", type=str, default="configs/train.yaml", help="Path to train.yaml")
    train_parser.add_argument("--variant", type=str, default=None, choices=["baseline", "cbam", "hybrid", "transformer"], help="Model variant")
    train_parser.add_argument("--epochs", type=int, default=None, help="Override number of training epochs")
    train_parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume training from")
    train_parser.set_defaults(func=train_command)

    # evaluate
    eval_parser = subparsers.add_parser("evaluate", help="Evaluate trained checkpoint on test split")
    eval_parser.add_argument("--data-config", type=str, default="configs/data.yaml", help="Path to data.yaml")
    eval_parser.add_argument("--checkpoint", type=str, default="artifacts/checkpoints/best_model.pt", help="Path to checkpoint")
    eval_parser.add_argument("--output-dir", type=str, default="artifacts/reports", help="Directory for reports")
    eval_parser.set_defaults(func=evaluate_command)

    args = parser.parse_args()
    if not hasattr(args, "func"):
        parser.print_help()
        sys.exit(1)

    exit_code = args.func(args)
    sys.exit(exit_code)

if __name__ == "__main__":
    main()
