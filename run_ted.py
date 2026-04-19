#!/usr/bin/env python3
"""
TED Detector v2.3 — Unified Command-Line Interface.

Usage:
  python3 run_ted.py <command> [options]

Commands:
  info          Show system info and module availability
  predict       Run full GO assessment on a single photo
  batch         Batch predict on a folder of photos
  train-go      Train the GO detection model (TDN)
  train-cas     Train CAS inflammatory sign models
  train-hertel  Train ZoeDepth exophthalmometry model
  train-seg     Train ocular segmentation model
  gui           Launch the graphical interface

Examples:
  # Quick single-image assessment
  python3 run_ted.py predict --image patient.jpg --model best_fold1.pth

  # Batch assessment with CSV export
  python3 run_ted.py batch --image-dir ./patients --model best_fold1.pth --csv results.csv

  # Train GO detection (binary: TED vs Healthy)
  python3 run_ted.py train-go --data-dir ./dataset --epochs 50

  # Train CAS sign detection with Compositional AUC loss
  python3 run_ted.py train-cas --data-dir ./cas_data --loss cauc

  # Train ZoeDepth Hertel regression (with real measurements)
  python3 run_ted.py train-hertel --data-dir ./hertel_data --use-depth

  # Train Hertel with bootstrap (no real Hertel measurements needed)
  python3 run_ted.py train-hertel --data-dir ./photos --bootstrap --use-depth

  # Train ocular segmentation
  python3 run_ted.py train-seg --data-dir ./seg_data --epochs 200

  # System info
  python3 run_ted.py info
"""

import argparse
import sys
import os
import csv
import json
import time
from pathlib import Path
from datetime import datetime

# Ensure project root on path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  UTILITY HELPERS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}


def _resolve_device(device: str) -> str:
    """Pick best available device."""
    import torch
    if device == 'auto':
        if torch.cuda.is_available():
            return 'cuda'
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return 'mps'
        return 'cpu'
    return device


def _find_images(directory: str) -> list:
    d = Path(directory)
    if not d.is_dir():
        print(f"  ✗ Directory not found: {directory}")
        sys.exit(1)
    imgs = sorted(p for p in d.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    if not imgs:
        print(f"  ✗ No images found in {directory}")
        sys.exit(1)
    return imgs


def _find_model(path_arg: str) -> str:
    """Resolve model path — check as-is, then in ~/Documents/TED_Detector/."""
    if path_arg is None:
        # Try auto-discover
        candidates = [
            Path.home() / "Documents" / "TED_Detector" / "outputs" / "models",
            Path("outputs") / "models",
        ]
        for c in candidates:
            if c.is_dir():
                pths = sorted(c.glob("*.pth"))
                if pths:
                    print(f"  ℹ Auto-detected model: {pths[0]}")
                    return str(pths[0])
        print("  ✗ No --model provided and no .pth files found automatically.")
        print("    Supply --model /path/to/best_foldN.pth")
        sys.exit(1)

    p = Path(path_arg)
    if p.exists():
        return str(p)
    # Try ~/Documents/TED_Detector/outputs/models/
    alt = Path.home() / "Documents" / "TED_Detector" / "outputs" / "models" / path_arg
    if alt.exists():
        return str(alt)
    print(f"  ✗ Model file not found: {path_arg}")
    sys.exit(1)


def _find_optional_models(
    hertel_arg: str = None,
    cas_arg: str = None,
    seg_arg: str = None,
):
    """Auto-discover optional trained models when not explicitly provided.

    Search order: ~/Documents/TED_Detector/outputs/<type>/ then ./<type>/
    Returns (hertel_model_path, cas_model_dir, seg_model_path) — any may be None.
    """
    USER_DIR = Path.home() / "Documents" / "TED_Detector"

    # ── Hertel model ──
    hertel_path = hertel_arg
    if hertel_path is None:
        for d in [USER_DIR / "outputs" / "hertel_models",
                  Path("hertel_model_output")]:
            if d.is_dir():
                pths = sorted(d.glob("hertel_fold*_best.pt")) + sorted(d.glob("*.pth"))
                if pths:
                    hertel_path = str(pths[0])
                    print(f"  ℹ Auto-detected Hertel model: {pths[0].name}")
                    break

    # ── CAS model directory ──
    cas_dir = cas_arg
    if cas_dir is None:
        for d in [USER_DIR / "outputs" / "cas_models",
                  Path("cas_model_output")]:
            if d.is_dir() and any(d.glob("cas_*_best.pt")):
                cas_dir = str(d)
                print(f"  ℹ Auto-detected CAS models: {d}")
                break

    # ── Segmentation model ──
    seg_path = seg_arg
    if seg_path is None:
        for d in [USER_DIR / "outputs" / "seg_models",
                  Path("seg_model_output")]:
            if d.is_dir():
                pths = sorted(d.glob("*.pth")) + sorted(d.glob("*.pt"))
                if pths:
                    seg_path = str(pths[-1])
                    print(f"  ℹ Auto-detected segmentation model: {pths[-1].name}")
                    break

    return hertel_path, cas_dir, seg_path


def _banner(title: str):
    w = 62
    print()
    print("═" * w)
    print(f"  {title}")
    print("═" * w)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  COMMAND: info
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def cmd_info(args):
    """Show system info and module availability."""
    import torch

    _banner("TED Detector v2.3 — System Information")

    # Device
    if torch.cuda.is_available():
        dev = f"CUDA ({torch.cuda.get_device_name(0)})"
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        dev = "Apple MPS (Metal)"
    else:
        dev = "CPU"

    print(f"\n  Device:      {dev}")
    print(f"  PyTorch:     {torch.__version__}")
    try:
        import cv2
        print(f"  OpenCV:      {cv2.__version__}")
    except ImportError:
        print("  OpenCV:      ✗ Not installed")

    # Module availability
    print(f"\n  {'─'*50}")
    print("  Module Availability:")
    print(f"  {'─'*50}")

    modules = {
        'Core (PLN + TDN)': True,
        'Measurements':     True,
        'Proptosis 2D':     True,
    }

    try:
        import timm
        modules['timm (for ViT)'] = True
    except ImportError:
        modules['timm (for ViT)'] = False

    try:
        from models.proptosis_zoedepth import ZoeDepthExophthalmometer
        modules['ZoeDepth Hertel'] = True
    except ImportError:
        modules['ZoeDepth Hertel'] = False

    try:
        from models.cas_losses import CompositionalAUCLoss
        modules['Compositional AUC Loss (TAOD-Net)'] = True
    except ImportError:
        modules['Compositional AUC Loss (TAOD-Net)'] = False

    try:
        from models.cas_detector import CASEstimator
        modules['CAS Sign Detector (TAOD-Net)'] = True
    except ImportError:
        modules['CAS Sign Detector (TAOD-Net)'] = False

    try:
        from models.ocular_seg import OcularSegNet
        modules['Ocular Segmentation (DSR-Net)'] = True
    except ImportError:
        modules['Ocular Segmentation (DSR-Net)'] = False

    try:
        from models.dual_branch_cas import DualBranchCASClassifier
        modules['Dual-Branch CAS (TBRM-Net)'] = True
    except ImportError:
        modules['Dual-Branch CAS (TBRM-Net)'] = False

    for name, ok in modules.items():
        mark = "✓" if ok else "✗"
        print(f"    {mark}  {name}")

    # Trained models
    print(f"\n  {'─'*50}")
    print("  Trained Models:")
    print(f"  {'─'*50}")

    search_dirs = [
        Path.home() / "Documents" / "TED_Detector" / "outputs" / "models",
        Path("outputs") / "models",
        Path("hertel_model_output"),
        Path("seg_model_output"),
        Path("cas_model_output"),
    ]
    found_any = False
    for d in search_dirs:
        if d.is_dir():
            for pth in sorted(d.glob("*.pth")) + sorted(d.glob("*.pt")):
                size_mb = pth.stat().st_size / 1024 / 1024
                print(f"    {pth.name:40s} ({size_mb:.1f} MB)  → {pth.parent}")
                found_any = True
    if not found_any:
        print("    (none found)")

    print()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  COMMAND: predict
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def cmd_predict(args):
    """Full GO assessment on a single image."""
    import torch
    from ted_config import Config
    from inference.predict import TEDPredictor

    _banner("TED Detector — Single Image Assessment")

    model_path = _find_model(args.model)
    device = _resolve_device(args.device)
    config = Config()

    img_path = Path(args.image)
    if not img_path.exists():
        print(f"  ✗ Image not found: {args.image}")
        sys.exit(1)

    print(f"  Image:   {img_path.name}")
    print(f"  Model:   {Path(model_path).name}")
    print(f"  Device:  {device}")

    # Auto-discover optional models when not explicitly provided
    hertel_model, cas_dir, seg_model = _find_optional_models(
        hertel_arg=args.hertel_model,
        cas_arg=args.cas_model_dir,
        seg_arg=args.seg_model,
    )

    # Build predictor with optional modules
    predictor = TEDPredictor(
        model_path=model_path,
        config=config,
        device=device,
        hertel_model_path=hertel_model,
        cas_model_dir=cas_dir,
        seg_model_path=seg_model,
    )

    # Save directory
    save_dir = args.save_dir or str(Path(img_path).parent / "ted_results")

    t0 = time.time()
    result = predictor.predict(
        str(img_path),
        generate_heatmap=not args.no_heatmap,
        save_dir=save_dir,
    )
    elapsed = time.time() - t0

    if 'error' in result:
        print(f"\n  ✗ Error: {result['error']}")
        sys.exit(1)

    # Print report
    print(result.get('report', ''))
    print(f"\n  ⏱ Processed in {elapsed:.2f}s")

    if not args.no_heatmap:
        print(f"  📁 Results saved to: {save_dir}")

    # Export JSON if requested
    if args.json:
        _export_result_json(result, args.json, img_path.name)
        print(f"  📄 JSON exported to: {args.json}")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  COMMAND: batch
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def cmd_batch(args):
    """Batch predict on a directory of images."""
    import torch
    from ted_config import Config
    from inference.predict import TEDPredictor

    _banner("TED Detector — Batch Assessment")

    model_path = _find_model(args.model)
    device = _resolve_device(args.device)
    config = Config()
    images = _find_images(args.image_dir)

    print(f"  Images:  {len(images)} files in {args.image_dir}")
    print(f"  Model:   {Path(model_path).name}")
    print(f"  Device:  {device}")

    # Auto-discover optional models when not explicitly provided
    hertel_model, cas_dir, seg_model = _find_optional_models(
        hertel_arg=args.hertel_model,
        cas_arg=args.cas_model_dir,
        seg_arg=args.seg_model,
    )
    print()

    predictor = TEDPredictor(
        model_path=model_path,
        config=config,
        device=device,
        hertel_model_path=hertel_model,
        cas_model_dir=cas_dir,
        seg_model_path=seg_model,
    )

    save_dir = args.save_dir or str(Path(args.image_dir) / "ted_results")
    os.makedirs(save_dir, exist_ok=True)

    csv_rows = []
    t0_all = time.time()

    for i, img_path in enumerate(images, 1):
        t0 = time.time()
        result = predictor.predict(
            str(img_path),
            generate_heatmap=not args.no_heatmap,
            save_dir=save_dir,
        )
        elapsed = time.time() - t0

        if 'error' in result:
            status = f"ERROR: {result['error']}"
            row = {'filename': img_path.name, 'assessment': 'ERROR', 'error': result['error']}
        else:
            ca = result.get('combined_assessment', {})
            m = result.get('measurements', {})
            p = result.get('proptosis_estimation', {}) or result.get('proptosis_2d', {})

            assessment = ca.get('final_assessment', 'Unknown')
            retraction = m.get('max_lid_retraction_mm', 0)
            exo = m.get('max_exophthalmos_index', 0)

            r_hertel = p.get('right_hertel_mm', '')
            l_hertel = p.get('left_hertel_mm', '')
            hertel_asym = p.get('hertel_asymmetry_mm', '')

            status = f"{assessment:30s} | Retract {retraction:.1f}mm | Exo {exo:.1f}mm"

            row = {
                'filename': img_path.name,
                'assessment': assessment,
                'dl_class': ca.get('dl_classification', ''),
                'mrd1_right_mm': m.get('mrd1_right_mm', ''),
                'mrd1_left_mm': m.get('mrd1_left_mm', ''),
                'mrd2_right_mm': m.get('mrd2_right_mm', ''),
                'mrd2_left_mm': m.get('mrd2_left_mm', ''),
                'max_lid_retraction_mm': retraction,
                'max_exophthalmos_index': exo,
                'hertel_right_mm': r_hertel,
                'hertel_left_mm': l_hertel,
                'hertel_asymmetry_mm': hertel_asym,
            }

            # CAS signs if available
            cas = result.get('cas_assessment', {})
            if cas:
                row['cas_score'] = cas.get('total_score', '')
                for sign in ['RE', 'RC', 'SE', 'IC', 'CE']:
                    row[f'cas_{sign}'] = cas.get(f'{sign}_present', '')

        csv_rows.append(row)
        print(f"  [{i:3d}/{len(images)}] {img_path.name:35s} → {status}  ({elapsed:.1f}s)")

    total_elapsed = time.time() - t0_all

    # Summary
    print(f"\n  {'─'*58}")
    assessments = [r['assessment'] for r in csv_rows]
    for label in sorted(set(assessments)):
        print(f"    {label}: {assessments.count(label)}")
    print(f"    Total: {len(csv_rows)}  |  Time: {total_elapsed:.1f}s  "
          f"({total_elapsed/len(csv_rows):.2f}s per image)")

    # CSV export
    if args.csv:
        csv_path = Path(args.csv)
        with open(csv_path, 'w', newline='') as f:
            fieldnames = list(csv_rows[0].keys())
            # Ensure all keys captured
            for row in csv_rows:
                for k in row.keys():
                    if k not in fieldnames:
                        fieldnames.append(k)
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(csv_rows)
        print(f"\n  📄 CSV exported to: {csv_path}")

    if not args.no_heatmap:
        print(f"  📁 Results saved to: {save_dir}")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  COMMAND: train-go
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def cmd_train_go(args):
    """Train the GO detection model (TDN)."""
    import torch
    import numpy as np
    from ted_config import Config
    from models.tdn import build_tdn
    from data.dataset import TEDDataset, create_kfold_dataloaders
    from training.train import Trainer

    _banner("TED Detector — GO Detection Training")

    config = Config()
    device = _resolve_device(args.device)

    if args.epochs:
        config.train.epochs = args.epochs
    if args.batch_size:
        config.train.batch_size = args.batch_size
    if args.lr:
        config.train.lr = args.lr
    if args.folds:
        config.train.k_folds = args.folds
    config.model.fusion_method = args.fusion

    torch.manual_seed(config.train.seed)
    np.random.seed(config.train.seed)

    data_dir = Path(args.data_dir)
    if not data_dir.is_dir():
        print(f"  ✗ Data directory not found: {args.data_dir}")
        print("    Use: python3 run_ted.py train-go --data-dir ./dataset")
        sys.exit(1)

    print(f"  Data:     {data_dir}")
    print(f"  Epochs:   {config.train.epochs}")
    print(f"  Folds:    {config.train.k_folds}")
    print(f"  Batch:    {config.train.batch_size}")
    print(f"  LR:       {config.train.lr}")
    print(f"  Fusion:   {config.model.fusion_method}")
    print(f"  Device:   {device}")

    # Check for existing trained models
    skip_go_training = False
    if not getattr(args, 'force', False):
        existing_go = sorted(config.paths.model_dir.glob("best_fold*.pth"),
                             key=lambda p: p.stat().st_mtime,
                             reverse=True) if config.paths.model_dir.exists() else []
        if existing_go:
            import time
            best = existing_go[0]
            age_h = (time.time() - best.stat().st_mtime) / 3600
            age_str = f"{age_h:.0f}h ago" if age_h < 48 else f"{age_h/24:.0f}d ago"
            print(f"\n  ⚠ Found existing GO model: {best.name}  ({age_str})")
            print(f"    {len(existing_go)} fold model(s) in {config.paths.model_dir}")
            resp = input("    Retrain and overwrite? [y/N] ").strip().lower()
            if resp not in ('y', 'yes'):
                print(f"\n  ✓ Using existing model: {best}")
                print(f"    To force retrain: add --force flag")
                skip_go_training = True

    if not skip_go_training:
        dataset = TEDDataset(str(data_dir), config)
        print(f"  Samples:  {len(dataset)}")
        print(f"  Classes:  {dataset.num_classes}")
        print()

        fold_loaders = create_kfold_dataloaders(
            dataset, n_splits=config.train.k_folds,
            batch_size=config.train.batch_size,
        )

        for fold_idx, (train_loader, val_loader) in enumerate(fold_loaders, 1):
            print(f"  ── Fold {fold_idx}/{config.train.k_folds} ──")
            model = build_tdn(
                num_classes=dataset.num_classes,
                fusion=config.model.fusion_method,
            )
            trainer = Trainer(
                model=model, config=config, device=device,
                fold=fold_idx,
            )
            trainer.train(train_loader, val_loader)
            print()

        print("  ✓ GO model training complete.")
        print(f"  📁 Models saved to: {config.paths.model_dir}")

    # ── Phase 2: Automatic bootstrap Hertel training ──
    if not args.no_hertel:
        hertel_output = str(Path(args.output_dir or "outputs") / "hertel_models")
        existing = list(Path(hertel_output).glob("*.pt")) + \
                   list(Path(hertel_output).glob("*.pth")) \
                   if Path(hertel_output).is_dir() else []

        if existing and not args.force_hertel:
            print(f"\n{'─' * 62}")
            print("  PHASE 2: Bootstrap Hertel — SKIPPED")
            print(f"{'─' * 62}")
            print(f"  Found {len(existing)} existing Hertel model(s) in:")
            print(f"  {hertel_output}")
            print(f"  Reusing existing models (delete them to retrain).")
            print(f"  Use --no-hertel to suppress this check.")
        else:
            print(f"\n{'─' * 62}")
            print("  PHASE 2: Bootstrap Hertel Exophthalmometry")
            print(f"{'─' * 62}")
            print("  Using same dataset images as teacher input")
            print("  ProptosisEstimator2D generates pseudo-labels (±2.5mm)")
            print()

            try:
                from models.proptosis_zoedepth import HertelTrainer

                os.makedirs(hertel_output, exist_ok=True)

                hertel_trainer = HertelTrainer(
                    data_dir=str(data_dir),
                    output_dir=hertel_output,
                    use_depth=False,   # RGB-only for speed
                    n_folds=3,         # fewer folds for bootstrap
                    epochs=30,         # fewer epochs (pseudo-labels)
                    batch_size=16,
                    lr=1e-4,
                    bootstrap=True,
                )
                hertel_trainer.train()
                print(f"\n  ✓ Bootstrap Hertel training complete.")
                print(f"  📁 Hertel models saved to: {hertel_output}")
                print(f"  ℹ  RGB-only bootstrap (±2.5mm). Fine-tune with real readings later.")
            except ImportError:
                print("  ℹ  Hertel bootstrap skipped (install timm for ZoeDepth)")
            except Exception as e:
                print(f"  ⚠  Hertel bootstrap failed: {e}")
                print(f"     (GO model was saved successfully)")
    else:
        print("  ℹ  Hertel bootstrap skipped (--no-hertel flag)")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  COMMAND: train-cas
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def cmd_train_cas(args):
    """Train CAS inflammatory sign detection models."""
    _banner("TED Detector — CAS Sign Training")

    try:
        from models.cas_detector import CASTrainer, CAS_SIGNS
    except ImportError:
        print("  ✗ CAS detector module requires: torch, torchvision, timm")
        sys.exit(1)

    device = _resolve_device(args.device)
    data_dir = Path(args.data_dir)

    if not data_dir.is_dir():
        print(f"  ✗ Data directory not found: {args.data_dir}")
        print("    Expected structure: images/ + labels.csv")
        sys.exit(1)

    loss_type = args.loss
    signs = args.signs.split(',') if args.signs else CAS_SIGNS

    print(f"  Data:     {data_dir}")
    print(f"  Loss:     {loss_type}")
    print(f"  Signs:    {', '.join(signs)}")
    print(f"  Epochs:   S1={args.epochs_s1} + S2={args.epochs_s2}")
    print(f"  Device:   {device}")
    print()

    if args.architecture == 'dual':
        print("  Architecture: Dual-Branch (TBRM-Net inspired)")
        try:
            from models.dual_branch_cas import DualBranchCASClassifier
        except ImportError:
            print("  ✗ Dual-branch module requires: timm")
            sys.exit(1)
    else:
        print("  Architecture: Single-Branch ViT (TAOD-Net)")

    print()
    print("  ─── Training Pipeline ───")
    print(f"  Stage 1: Multi-label pretraining ({args.epochs_s1} epochs, CE loss)")
    print(f"  Stage 2: Combined L(C) fine-tuning ({args.epochs_s2} epochs, {loss_type} loss)")
    print(f"           Lambda per sign from TAOD-Net Table 7:")
    print(f"           RE=0.0, RC=0.3, SE=1.0, IC=0.7, CE=1.0")
    print()

    # Create trainer
    trainer = CASTrainer(
        data_dir=str(data_dir),
        output_dir=args.output_dir or 'cas_model_output',
        device=device,
        signs=signs,
        loss_type=loss_type,
        stage1_epochs=args.epochs_s1,
        stage2_epochs=args.epochs_s2,
        batch_size=args.batch_size or 64,
    )
    trainer.train()
    print(f"\n  ✓ CAS training complete.")
    print(f"  📁 Models saved to: {args.output_dir or 'cas_model_output'}")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  COMMAND: train-hertel
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def cmd_train_hertel(args):
    """Train ZoeDepth-based Hertel exophthalmometry model."""
    _banner("TED Detector — ZoeDepth Hertel Training")

    try:
        from models.proptosis_zoedepth import HertelTrainer
    except ImportError:
        print("  ✗ ZoeDepth module requires: torch, torchvision, timm")
        sys.exit(1)

    device = _resolve_device(args.device)
    data_dir = Path(args.data_dir)
    bootstrap = args.bootstrap

    if not data_dir.is_dir():
        print(f"  ✗ Data directory not found: {args.data_dir}")
        sys.exit(1)

    images_dir = data_dir / "images"
    if not images_dir.is_dir():
        # Allow flat directory of images for bootstrap mode
        if bootstrap:
            images_dir = data_dir
        else:
            print(f"  ✗ images/ directory not found in {data_dir}")
            sys.exit(1)

    if bootstrap:
        # Count images only — no labels.csv needed
        IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
        n_images = sum(1 for p in images_dir.iterdir()
                       if p.suffix.lower() in IMAGE_EXTS)
        print(f"  Mode:        BOOTSTRAP (pseudo-labels from 2D estimator)")
        print(f"  Data:        {data_dir}")
        print(f"  Images:      {n_images}")
        print(f"  Labels:      Auto-generated (ProptosisEstimator2D teacher)")
        print(f"  Teacher acc: ±2.5 mm (landmark-based geometric)")
        print()
        print("  ℹ  The 2D estimator generates Hertel pseudo-labels for every")
        print("     photo.  The ZoeDepth model learns depth-aware cues beyond")
        print("     what the 2D teacher can capture.  Fine-tune later with real")
        print("     Hertel readings for best accuracy.")
    else:
        labels_csv = data_dir / "labels.csv"
        if not labels_csv.exists():
            print(f"  ✗ labels.csv not found in {data_dir}")
            print(f"    Tip: use --bootstrap to train without real Hertel measurements")
            sys.exit(1)
        with open(labels_csv) as f:
            n_samples = sum(1 for _ in f) - 1
        n_images = len(list(images_dir.glob('*')))
        print(f"  Mode:        SUPERVISED (real Hertel readings)")
        print(f"  Data:        {data_dir}")
        print(f"  Samples:     {n_samples} (CSV rows)")
        print(f"  Images:      {n_images}")

    use_depth = args.use_depth
    print(f"  Depth maps:  {'Yes (ZoeDepth dual-stream)' if use_depth else 'No (RGB-only)'}")
    print(f"  Folds:       {args.folds}")
    print(f"  Epochs:      {args.epochs}")
    print(f"  Batch size:  {args.batch_size}")
    print(f"  LR:          {args.lr}")
    print(f"  Device:      {device}")
    print()

    if use_depth:
        print("  Architecture: Dual-stream ResNet-18 (RGB + ZoeDepth)")
        if bootstrap:
            print("  Expected MAE: ~2.0–2.5 mm (limited by teacher accuracy)")
        else:
            print("  Expected MAE: 1.24–1.27 mm (Park et al. 2025)")
    else:
        print("  Architecture: Single-stream ResNet-18 (RGB only)")
        if bootstrap:
            print("  Expected MAE: ~2.5–3.0 mm (limited by teacher accuracy)")
        else:
            print("  Expected MAE: 1.35–1.45 mm")
    print()

    trainer = HertelTrainer(
        data_dir=str(data_dir),
        output_dir=args.output_dir or 'hertel_model_output',
        use_depth=use_depth,
        n_folds=args.folds,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        bootstrap=bootstrap,
    )
    trainer.train()
    print(f"\n  ✓ Hertel training complete.")
    print(f"  📁 Models saved to: {args.output_dir or 'hertel_model_output'}")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  COMMAND: train-seg
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def cmd_train_seg(args):
    """Train the ocular segmentation model."""
    _banner("TED Detector — Ocular Segmentation Training")

    try:
        from models.ocular_seg import (
            OcularSegTrainer, SEG_CLASSES, CLASS_WEIGHTS,
        )
    except ImportError:
        print("  ✗ Ocular segmentation module requires: torch, torchvision")
        sys.exit(1)

    device = _resolve_device(args.device)
    data_dir = Path(args.data_dir)

    if not data_dir.is_dir():
        print(f"  ✗ Data directory not found: {args.data_dir}")
        print("    Expected structure: images/ + masks/")
        sys.exit(1)

    images_dir = data_dir / "images"
    masks_dir = data_dir / "masks"

    if not images_dir.is_dir():
        print(f"  ✗ images/ not found in {data_dir}")
        sys.exit(1)
    if not masks_dir.is_dir():
        print(f"  ✗ masks/ not found in {data_dir}")
        sys.exit(1)

    n_images = len(list(images_dir.glob('*')))
    n_masks = len(list(masks_dir.glob('*')))

    print(f"  Data:           {data_dir}")
    print(f"  Images:         {n_images}")
    print(f"  Masks:          {n_masks}")
    print(f"  Epochs:         {args.epochs}")
    print(f"  Batch size:     {args.batch_size}")
    print(f"  LR:             {args.lr}")
    print(f"  Device:         {device}")
    print(f"  Class weights:  {CLASS_WEIGHTS}")
    print(f"\n  Segmentation classes:")
    for idx, name in SEG_CLASSES.items():
        print(f"    {idx}: {name} (weight={CLASS_WEIGHTS[idx]:.1f})")
    print()

    trainer = OcularSegTrainer(
        data_dir=str(data_dir),
        output_dir=args.output_dir or 'seg_model_output',
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )
    trainer.train()
    print(f"\n  ✓ Segmentation training complete.")
    print(f"  📁 Models saved to: {args.output_dir or 'seg_model_output'}")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  COMMAND: gui
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def cmd_gui(args):
    """Launch the graphical interface."""
    _banner("TED Detector — Launching GUI")
    print("  Starting tkinter interface...")
    print()
    import gui_app
    gui_app.main()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  JSON EXPORT
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def _export_result_json(result: dict, json_path: str, filename: str):
    """Export prediction result to JSON (strip non-serializable fields)."""
    export = {
        'filename': filename,
        'timestamp': datetime.now().isoformat(),
        'version': '2.3',
    }
    for key in ['combined_assessment', 'measurements', 'dl_classification',
                'proptosis_estimation', 'proptosis_2d', 'proptosis_dl',
                'cas_assessment']:
        if key in result and result[key] is not None:
            export[key] = result[key]

    with open(json_path, 'w') as f:
        json.dump(export, f, indent=2, default=str)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  ARGUMENT PARSING
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def build_parser():
    parser = argparse.ArgumentParser(
        prog='run_ted',
        description='TED Detector v2.3 — Thyroid Eye Disease Detection & Grading',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
examples:
  python3 run_ted.py info
  python3 run_ted.py predict --image patient.jpg --model best_fold1.pth
  python3 run_ted.py batch --image-dir ./patients --model best_fold1.pth --csv out.csv
  python3 run_ted.py train-go --data-dir ./dataset --epochs 50
  python3 run_ted.py train-cas --data-dir ./cas_data --loss cauc
  python3 run_ted.py train-hertel --data-dir ./photos --bootstrap --use-depth
  python3 run_ted.py train-seg --data-dir ./seg_data --epochs 200
  python3 run_ted.py gui
        """,
    )
    sub = parser.add_subparsers(dest='command', help='Available commands')

    # ── info ──
    sub.add_parser('info', help='Show system info and module availability')

    # ── predict ──
    p_pred = sub.add_parser('predict', help='Assess a single patient photo')
    p_pred.add_argument('--image', '-i', required=True,
                        help='Path to facial photograph')
    p_pred.add_argument('--model', '-m', default=None,
                        help='Path to trained TDN model (.pth)')
    p_pred.add_argument('--hertel-model', default=None,
                        help='Path to trained Hertel model (.pt)')
    p_pred.add_argument('--cas-model-dir', default=None,
                        help='Directory with trained CAS sign models')
    p_pred.add_argument('--seg-model', default=None,
                        help='Path to trained segmentation model (.pth)')
    p_pred.add_argument('--save-dir', default=None,
                        help='Directory for heatmaps and results')
    p_pred.add_argument('--json', default=None,
                        help='Export result to JSON file')
    p_pred.add_argument('--no-heatmap', action='store_true',
                        help='Skip heatmap generation (faster)')
    p_pred.add_argument('--device', default='auto',
                        choices=['auto', 'cuda', 'mps', 'cpu'])

    # ── batch ──
    p_batch = sub.add_parser('batch', help='Batch assess a directory of photos')
    p_batch.add_argument('--image-dir', '-d', required=True,
                         help='Directory of facial photographs')
    p_batch.add_argument('--model', '-m', default=None,
                         help='Path to trained TDN model (.pth)')
    p_batch.add_argument('--hertel-model', default=None,
                         help='Path to trained Hertel model (.pt)')
    p_batch.add_argument('--cas-model-dir', default=None,
                         help='Directory with trained CAS sign models')
    p_batch.add_argument('--seg-model', default=None,
                         help='Path to trained segmentation model (.pth)')
    p_batch.add_argument('--save-dir', default=None,
                         help='Directory for results')
    p_batch.add_argument('--csv', default=None,
                         help='Export batch results to CSV')
    p_batch.add_argument('--no-heatmap', action='store_true',
                         help='Skip heatmap generation (faster)')
    p_batch.add_argument('--device', default='auto',
                         choices=['auto', 'cuda', 'mps', 'cpu'])

    # ── train-go ──
    p_go = sub.add_parser('train-go', help='Train GO detection + bootstrap Hertel')
    p_go.add_argument('--data-dir', required=True,
                      help='Dataset directory (Normal/ + TED/ subfolders)')
    p_go.add_argument('--epochs', type=int, default=50)
    p_go.add_argument('--batch-size', type=int, default=32)
    p_go.add_argument('--lr', type=float, default=1e-4)
    p_go.add_argument('--folds', type=int, default=3)
    p_go.add_argument('--fusion', default='average',
                      choices=['average', 'concatenate', 'maxpool'])
    p_go.add_argument('--force', action='store_true',
                      help='Force retrain even if models already exist')
    p_go.add_argument('--no-hertel', action='store_true',
                      help='Skip automatic bootstrap Hertel training')
    p_go.add_argument('--force-hertel', action='store_true',
                      help='Force retrain bootstrap Hertel even if models exist')
    p_go.add_argument('--output-dir', default=None,
                      help='Output directory for models')
    p_go.add_argument('--device', default='auto',
                      choices=['auto', 'cuda', 'mps', 'cpu'])

    # ── train-cas ──
    p_cas = sub.add_parser('train-cas',
                           help='Train CAS inflammatory sign models')
    p_cas.add_argument('--data-dir', required=True,
                       help='CAS data directory (images/ + labels.csv)')
    p_cas.add_argument('--loss', default='cauc',
                       choices=['cauc', 'ce', 'focal'],
                       help='Loss function (cauc = Compositional AUC)')
    p_cas.add_argument('--architecture', default='single',
                       choices=['single', 'dual'],
                       help='single = TAOD-Net ViT; dual = TBRM-Net ViT+CNN')
    p_cas.add_argument('--signs', default=None,
                       help='Comma-separated signs to train (default: all 5)')
    p_cas.add_argument('--epochs-s1', type=int, default=100,
                       help='Stage 1 (pretraining) epochs')
    p_cas.add_argument('--epochs-s2', type=int, default=100,
                       help='Stage 2 (fine-tuning) epochs')
    p_cas.add_argument('--batch-size', type=int, default=64)
    p_cas.add_argument('--output-dir', default=None)
    p_cas.add_argument('--device', default='auto',
                       choices=['auto', 'cuda', 'mps', 'cpu'])

    # ── train-hertel ──
    p_hertel = sub.add_parser('train-hertel',
                              help='Train ZoeDepth Hertel exophthalmometry')
    p_hertel.add_argument('--data-dir', required=True,
                          help='Image directory (images/ subdir, or flat dir for bootstrap)')
    p_hertel.add_argument('--bootstrap', action='store_true',
                          help='Train with pseudo-labels from 2D estimator (no labels.csv needed)')
    p_hertel.add_argument('--use-depth', action='store_true',
                          help='Use ZoeDepth depth maps (dual-stream)')
    p_hertel.add_argument('--epochs', type=int, default=100)
    p_hertel.add_argument('--batch-size', type=int, default=16)
    p_hertel.add_argument('--lr', type=float, default=1e-4)
    p_hertel.add_argument('--folds', type=int, default=5)
    p_hertel.add_argument('--output-dir', default=None)
    p_hertel.add_argument('--device', default='auto',
                          choices=['auto', 'cuda', 'mps', 'cpu'])

    # ── train-seg ──
    p_seg = sub.add_parser('train-seg',
                           help='Train ocular segmentation model')
    p_seg.add_argument('--data-dir', required=True,
                       help='Segmentation data (images/ + masks/)')
    p_seg.add_argument('--epochs', type=int, default=200)
    p_seg.add_argument('--batch-size', type=int, default=8)
    p_seg.add_argument('--lr', type=float, default=5e-4)
    p_seg.add_argument('--output-dir', default=None)
    p_seg.add_argument('--device', default='auto',
                       choices=['auto', 'cuda', 'mps', 'cpu'])

    # ── gui ──
    sub.add_parser('gui', help='Launch graphical interface')

    return parser


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  MAIN
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def main():
    parser = build_parser()
    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        print("\n  Tip: run 'python3 run_ted.py info' to check your setup.\n")
        sys.exit(0)

    dispatch = {
        'info':          cmd_info,
        'predict':       cmd_predict,
        'batch':         cmd_batch,
        'train-go':      cmd_train_go,
        'train-cas':     cmd_train_cas,
        'train-hertel':  cmd_train_hertel,
        'train-seg':     cmd_train_seg,
        'gui':           cmd_gui,
    }

    try:
        dispatch[args.command](args)
    except KeyboardInterrupt:
        print("\n\n  Interrupted.")
        sys.exit(130)


if __name__ == '__main__':
    main()
