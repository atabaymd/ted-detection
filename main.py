#!/usr/bin/env python3
"""
TED Detection & Severity Grading System — Main Entry Point.

QUICK START (for Ata's setup):
  # Step 1: Set up dataset from Desktop folders
  python3 main.py --mode setup \
      --normal_dir ~/Desktop/dataset_normal \
      --ted_dir ~/Desktop/TED_photo

  # Step 2: Train the model
  python3 main.py --mode train --data_dir ./dataset --epochs 50

  # Step 3: Predict on new patient photo
  python3 main.py --mode predict --image patient.jpg \
      --model_path outputs/models/best_fold1.pth

OTHER MODES:
  python3 main.py --mode evaluate --data_dir ./dataset --model_path outputs/models/best_fold1.pth
  python3 main.py --mode batch_predict --image_dir ./test_images --model_path outputs/models/best_fold1.pth
  python3 main.py --mode demo
"""

import argparse
import sys
import os
import shutil
import torch
import numpy as np
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ted_config import Config
from models.tdn import build_tdn
from data.dataset import TEDDataset, create_kfold_dataloaders
from training.train import Trainer
from training.evaluate import evaluate_model, print_evaluation_report
from inference.predict import TEDPredictor
from utils.visualization import (
    plot_roc_curve, plot_training_history, plot_confusion_matrix_multi,
)


def setup_mode(args, config: Config):
    """
    Set up dataset directory from the user's source folders.

    For BINARY mode (TED vs Healthy):
      --normal_dir ~/Desktop/dataset_normal
      --ted_dir ~/Desktop/TED_photo

    For 3-CLASS mode (Healthy / Mild GO / Moderate-Severe GO):
      --normal_dir ~/Desktop/dataset_normal
      --mild_dir ~/Desktop/Mild_GO
      --moderate_severe_dir ~/Desktop/Moderate_Severe_GO
    """
    target = Path(args.data_dir)

    print("\n" + "=" * 60)
    print("  DATASET SETUP")
    print("=" * 60)

    if args.normal_dir:
        src = Path(args.normal_dir).expanduser()
        dst = target / "Normal"
        if src.exists():
            dst.mkdir(parents=True, exist_ok=True)
            count = _link_or_copy_images(src, dst)
            print(f"  Normal/Healthy:     {count} images → {dst}")
        else:
            print(f"  ERROR: {src} not found")

    if args.ted_dir:
        src = Path(args.ted_dir).expanduser()
        dst = target / "TED"
        if src.exists():
            dst.mkdir(parents=True, exist_ok=True)
            count = _link_or_copy_images(src, dst)
            print(f"  TED:                {count} images → {dst}")
        else:
            print(f"  ERROR: {src} not found")

    if args.mild_dir:
        src = Path(args.mild_dir).expanduser()
        dst = target / "Mild_GO"
        if src.exists():
            dst.mkdir(parents=True, exist_ok=True)
            count = _link_or_copy_images(src, dst)
            print(f"  Mild GO:            {count} images → {dst}")
        else:
            print(f"  ERROR: {src} not found")

    if args.moderate_severe_dir:
        src = Path(args.moderate_severe_dir).expanduser()
        dst = target / "Moderate_Severe_GO"
        if src.exists():
            dst.mkdir(parents=True, exist_ok=True)
            count = _link_or_copy_images(src, dst)
            print(f"  Moderate-Severe GO: {count} images → {dst}")
        else:
            print(f"  ERROR: {src} not found")

    print(f"\n  Dataset ready at: {target}")
    print(f"\n  Next step: python3 main.py --mode train --data_dir {target}")
    print("=" * 60)


def _link_or_copy_images(src: Path, dst: Path) -> int:
    """Symlink (or copy) images from src to dst."""
    extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
    count = 0
    for f in sorted(src.iterdir()):
        if f.suffix.lower() in extensions:
            target = dst / f.name
            if not target.exists():
                try:
                    os.symlink(str(f.resolve()), str(target))
                except OSError:
                    shutil.copy2(str(f), str(target))
            count += 1
    return count


def train_mode(args, config: Config):
    """Train TED detection model with k-fold cross-validation."""
    print("\n" + "=" * 60)
    print("  TRAINING — TED Detection & Severity Grading")
    print("=" * 60)

    if args.epochs:
        config.train.epochs = args.epochs
    if args.batch_size:
        config.train.batch_size = args.batch_size
    if args.lr:
        config.train.learning_rate = args.lr
    if args.folds:
        config.train.num_folds = args.folds

    # Create dataset (auto-detects 2-class or 3-class)
    dataset = TEDDataset(
        data_dir=args.data_dir,
        train_config=config.train,
        crop_config=config.crop,
        precompute=True,
    )

    if len(dataset) == 0:
        print("ERROR: No images found. Run --mode setup first or check --data_dir.")
        return

    # Update model config based on detected classes
    config.model.num_classes = dataset.num_classes
    config.severity.num_classes = dataset.num_classes
    print(f"\n  Detected {dataset.num_classes} classes: {dataset.class_names}")
    print(f"  Training {config.train.num_folds}-fold CV for {config.train.epochs} epochs\n")

    # K-fold splits
    fold_loaders = create_kfold_dataloaders(
        dataset,
        n_folds=config.train.num_folds,
        batch_size=config.train.batch_size,
        seed=config.train.seed,
    )

    # Class weights for imbalanced data
    class_weights = dataset.get_class_weights() if config.train.use_class_weights else None
    if class_weights is not None:
        print(f"  Class weights: {class_weights.numpy()}")

    # Train
    trainer = Trainer(config)
    results = trainer.train_kfold(fold_loaders, class_weights)

    # Save plots
    for i, r in enumerate(results['fold_results']):
        plot_training_history(
            r['history'],
            save_path=str(config.paths.log_dir / f"history_fold{i+1}.png"),
            fold_idx=i,
        )

    print(f"\n  Models: {config.paths.model_dir}")
    print(f"  Plots:  {config.paths.log_dir}")

    # Run final evaluation with best fold's model
    best_fold = np.argmax([r['best_metric'] for r in results['fold_results']])
    print(f"\n  Best fold: {best_fold + 1}")
    print(f"  Use for prediction: outputs/models/best_fold{best_fold + 1}.pth")


def evaluate_mode(args, config: Config):
    """Evaluate a trained model."""
    print("\n" + "=" * 60)
    print("  EVALUATION")
    print("=" * 60)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = torch.load(args.model_path, map_location=device, weights_only=False)
    num_classes = checkpoint.get('num_classes', config.model.num_classes)

    model = build_tdn(
        pretrained=False, fusion_method=config.model.fusion_method,
        hidden_dims=config.model.mlp_hidden_dims,
        num_classes=num_classes, device=device,
    )
    model.load_state_dict(checkpoint['model_state_dict'])

    dataset = TEDDataset(
        data_dir=args.data_dir, train_config=config.train,
        crop_config=config.crop, precompute=True,
    )

    from torch.utils.data import DataLoader
    loader = DataLoader(dataset, batch_size=config.train.batch_size, shuffle=False)

    metrics = evaluate_model(model, loader, device, num_classes)
    print_evaluation_report(metrics, "Full Dataset Evaluation")

    if 'confusion_matrix' in metrics:
        plot_confusion_matrix_multi(
            metrics['confusion_matrix'],
            dataset.class_names,
            save_path=str(config.paths.log_dir / "confusion_matrix.png"),
        )


def predict_mode(args, config: Config):
    """Predict on a single image with full severity grading."""
    print("\n" + "=" * 60)
    print("  PREDICTION — TED Detection & Severity Grading")
    print("=" * 60)

    predictor = TEDPredictor(model_path=args.model_path, config=config)

    result = predictor.predict(
        args.image,
        generate_heatmap=True,
        save_dir=str(config.paths.heatmap_dir),
    )

    if 'error' in result:
        print(f"\n  Error: {result['error']}")
        return

    # Print the full report
    print(result['report'])


def batch_predict_mode(args, config: Config):
    """Predict on a directory of images."""
    print("\n" + "=" * 60)
    print("  BATCH PREDICTION")
    print("=" * 60)

    predictor = TEDPredictor(model_path=args.model_path, config=config)

    image_dir = Path(args.image_dir)
    extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
    images = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in extensions)

    if not images:
        print(f"  No images found in {image_dir}")
        return

    print(f"  Processing {len(images)} images...\n")

    results_summary = []
    for img_path in images:
        result = predictor.predict(
            str(img_path),
            generate_heatmap=True,
            save_dir=str(config.paths.heatmap_dir),
        )

        if 'error' in result:
            status = f"ERROR: {result['error']}"
        else:
            ca = result['combined_assessment']
            m = result['measurements']
            status = (f"{ca['final_assessment']:25s} | "
                     f"Retraction: {m.get('max_lid_retraction_mm', 0):.1f}mm | "
                     f"Exo: {m.get('max_exophthalmos_index', 0):.1f}mm")
            results_summary.append({
                'file': img_path.name,
                'assessment': ca['final_assessment'],
                'retraction': m.get('max_lid_retraction_mm', 0),
                'exo_index': m.get('max_exophthalmos_index', 0),
            })

        print(f"  {img_path.name:30s} → {status}")

    # Summary
    print(f"\n  {'─'*50}")
    assessments = [r['assessment'] for r in results_summary]
    for label in set(assessments):
        print(f"  {label}: {assessments.count(label)}")
    print(f"  Total: {len(results_summary)}")


def demo_mode(args, config: Config):
    """Print system information and usage guide."""
    print("\n" + "=" * 60)
    print("  TED DETECTION & SEVERITY GRADING SYSTEM")
    print("=" * 60)
    print("""
  This system detects Thyroid Eye Disease (Graves' Orbitopathy)
  from facial photographs and grades severity as:

    • Healthy        — No TED features detected
    • Mild GO        — Lid retraction <2mm, exophthalmos <3mm
    • Moderate-Severe GO — Lid retraction ≥2mm OR exophthalmos ≥3mm

  ─── SETUP ────────────────────────────────────────────────

  Step 1: Organize your data
    python3 main.py --mode setup \\
        --normal_dir ~/Desktop/dataset_normal \\
        --ted_dir ~/Desktop/TED_photo

  Step 2: Train the model (3-fold cross-validation)
    python3 main.py --mode train --data_dir ./dataset --epochs 50

  Step 3: Predict on a patient photo
    python3 main.py --mode predict \\
        --image patient.jpg \\
        --model_path outputs/models/best_fold1.pth

  Step 4: Batch predict on a folder
    python3 main.py --mode batch_predict \\
        --image_dir ./new_patients \\
        --model_path outputs/models/best_fold1.pth

  ─── ADVANCED: 3-CLASS TRAINING ───────────────────────────

  For direct severity classification (requires labeled data):
    python3 main.py --mode setup \\
        --normal_dir ~/Desktop/dataset_normal \\
        --mild_dir ~/Desktop/Mild_GO \\
        --moderate_severe_dir ~/Desktop/Moderate_Severe_GO

  ─── SYSTEM INFO ──────────────────────────────────────────
    """)
    print(f"  Device:     {'CUDA (' + torch.cuda.get_device_name(0) + ')' if torch.cuda.is_available() else 'CPU'}")
    print(f"  PyTorch:    {torch.__version__}")
    print(f"  Backbone:   ResNet-50 (shared weights)")
    print(f"  Fusion:     {config.model.fusion_method}")
    print(f"  Crop:       Dtop={config.crop.dtop_multiplier}×, Dbottom={config.crop.dbottom_multiplier}×, "
          f"D_h={config.crop.doutside_multiplier}×")
    print(f"  Patch:      {config.crop.patch_width}×{config.crop.patch_height}")
    print(f"  Severity:   Lid retraction threshold = {config.severity.lid_retraction_mild_max}mm")
    print(f"              Exophthalmos threshold = {config.severity.exophthalmos_mild_max}mm")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="TED Detection & Severity Grading System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--mode", default="demo",
                        choices=["setup", "train", "evaluate", "predict",
                                 "batch_predict", "demo"])
    parser.add_argument("--data_dir", default="./dataset")
    parser.add_argument("--image", default=None)
    parser.add_argument("--image_dir", default=None)
    parser.add_argument("--model_path", default=None)

    # Setup mode: source directories
    parser.add_argument("--normal_dir", default=None,
                        help="Path to Normal/Healthy photos folder")
    parser.add_argument("--ted_dir", default=None,
                        help="Path to TED patient photos folder")
    parser.add_argument("--mild_dir", default=None,
                        help="Path to Mild GO photos folder (optional)")
    parser.add_argument("--moderate_severe_dir", default=None,
                        help="Path to Moderate-Severe GO photos folder (optional)")

    # Training parameters
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--folds", type=int, default=None)
    parser.add_argument("--fusion", default="average",
                        choices=["average", "concatenate", "maxpool"])

    args = parser.parse_args()
    config = Config()
    config.model.fusion_method = args.fusion

    torch.manual_seed(config.train.seed)
    np.random.seed(config.train.seed)

    modes = {
        "setup": setup_mode,
        "train": train_mode,
        "evaluate": evaluate_mode,
        "predict": predict_mode,
        "batch_predict": batch_predict_mode,
        "demo": demo_mode,
    }
    modes[args.mode](args, config)


if __name__ == "__main__":
    main()
