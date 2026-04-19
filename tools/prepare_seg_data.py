#!/usr/bin/env python3
"""
prepare_seg_data.py — LabelMe → Segmentation Training Pipeline
================================================================

End-to-end tool that converts LabelMe polygon annotations into
class-indexed masks for OcularSegNet training.

Workflow:
  1. Annotate periocular crops in LabelMe (polygon tool)
  2. Run this script to convert JSON → uint8 masks + colorized viz
  3. Train OcularSegNet via GUI or CLI

Usage:
  # Convert LabelMe annotations to training masks
  python3 tools/prepare_seg_data.py convert \\
      --input  /path/to/labelme_project/ \\
      --output /path/to/seg_training_data/

  # Validate existing masks (check class distribution, missing files)
  python3 tools/prepare_seg_data.py validate \\
      --data-dir /path/to/seg_training_data/

  # Generate colorized visualizations from existing masks
  python3 tools/prepare_seg_data.py visualize \\
      --data-dir /path/to/seg_training_data/

  # Full pipeline: convert + validate + train
  python3 tools/prepare_seg_data.py train \\
      --input  /path/to/labelme_project/ \\
      --epochs 200 --batch-size 8

LabelMe setup:
  pip install labelme
  labelme /path/to/periocular_crops/ \\
      --labels tools/labelme_labels.txt \\
      --nosortlabels

Author: TED Detector Project
"""

import argparse
import json
import os
import sys
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

try:
    from PIL import Image, ImageDraw
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

# ─────────────────────────────────────────────────────────────
# CLASS DEFINITIONS (must match ocular_seg.py exactly)
# ─────────────────────────────────────────────────────────────

LABEL_TO_CLASS = {
    '_background_':     0,
    'background':       0,
    'sclera':           1,
    'iris':             2,
    'pupil':            3,
    'upper_lid_margin': 4,
    'lower_lid_margin': 5,
    'caruncle_plica':   6,
}

CLASS_NAMES = {
    0: 'background',
    1: 'sclera',
    2: 'iris',
    3: 'pupil',
    4: 'upper_lid_margin',
    5: 'lower_lid_margin',
    6: 'caruncle_plica',
}

# Visualization colors (RGB)
CLASS_COLORS = {
    0: (0, 0, 0),           # background — black
    1: (255, 255, 255),      # sclera — white
    2: (70, 130, 230),       # iris — blue
    3: (30, 50, 150),        # pupil — dark blue
    4: (50, 205, 50),        # upper lid margin — green
    5: (255, 215, 0),        # lower lid margin — yellow/gold
    6: (220, 50, 50),        # caruncle/plica — red
}

# Training weights (from Han et al.)
CLASS_WEIGHTS = [1.0, 1.0, 4.0, 4.0, 6.0, 6.0, 8.0]

TARGET_SIZE = 224


# ─────────────────────────────────────────────────────────────
# 1. LABELME JSON → MASK CONVERSION
# ─────────────────────────────────────────────────────────────

def labelme_json_to_mask(json_path: str, target_size: int = TARGET_SIZE) -> Tuple[np.ndarray, dict]:
    """Convert a single LabelMe JSON file to a class-indexed mask.

    LabelMe saves annotations as JSON with polygon vertices per shape.
    This function renders those polygons into a uint8 mask where
    pixel values correspond to class indices.

    Args:
        json_path: Path to LabelMe JSON annotation file
        target_size: Output mask dimension (square)

    Returns:
        mask: (target_size, target_size) uint8 array, values 0-6
        info: dict with metadata (image size, label counts, warnings)
    """
    with open(json_path, 'r') as f:
        data = json.load(f)

    img_h = data.get('imageHeight', target_size)
    img_w = data.get('imageWidth', target_size)

    # Create mask at original image resolution
    mask = np.zeros((img_h, img_w), dtype=np.uint8)

    warnings = []
    label_counts = {}

    # Normalize common label variations
    label_map = {
        'sclera': 'sclera',
        'sklera': 'sclera',
        'beyaz': 'sclera',           # Turkish: white
        'iris': 'iris',
        'göz bebegi': 'pupil',       # Turkish
        'goz bebegi': 'pupil',
        'pupil': 'pupil',
        'pupilla': 'pupil',
        'upper_lid_margin': 'upper_lid_margin',
        'upper lid margin': 'upper_lid_margin',
        'upper lid': 'upper_lid_margin',
        'upper': 'upper_lid_margin',
        'üst kapak': 'upper_lid_margin',    # Turkish
        'ust kapak': 'upper_lid_margin',
        'lower_lid_margin': 'lower_lid_margin',
        'lower lid margin': 'lower_lid_margin',
        'lower lid': 'lower_lid_margin',
        'lower': 'lower_lid_margin',
        'alt kapak': 'lower_lid_margin',    # Turkish
        'caruncle_plica': 'caruncle_plica',
        'caruncle': 'caruncle_plica',
        'plica': 'caruncle_plica',
        'karunkül': 'caruncle_plica',       # Turkish
        'karunkul': 'caruncle_plica',
        'background': 'background',
        '_background_': 'background',
    }

    # Sort shapes so that smaller structures are drawn LAST (on top)
    # This ensures pupil overlays iris, lid margins overlay sclera, etc.
    DRAW_ORDER = {
        'background': 0, '_background_': 0,
        'sclera': 1,
        'iris': 2,
        'caruncle_plica': 3,
        'upper_lid_margin': 4,
        'lower_lid_margin': 5,
        'pupil': 6,  # drawn last (on top of iris)
    }

    def _get_draw_order(shape):
        raw = shape.get('label', '').strip().lower()
        normalized = label_map.get(raw, raw)
        return DRAW_ORDER.get(normalized, 0)

    shapes = sorted(data.get('shapes', []), key=_get_draw_order)

    for shape in shapes:
        label = shape.get('label', '').strip().lower()

        normalized = label_map.get(label, label)
        class_id = LABEL_TO_CLASS.get(normalized)

        if class_id is None:
            warnings.append(f"Unknown label '{label}' — skipped")
            continue

        if class_id == 0:
            continue  # background is default, no need to draw

        label_counts[normalized] = label_counts.get(normalized, 0) + 1

        # Get polygon points
        points = shape.get('points', [])
        if len(points) < 3:
            warnings.append(f"Label '{label}' has < 3 points — skipped")
            continue

        shape_type = shape.get('shape_type', 'polygon')

        if shape_type == 'polygon':
            _fill_polygon(mask, points, class_id)
        elif shape_type == 'circle':
            _fill_circle(mask, points, class_id)
        elif shape_type == 'rectangle':
            _fill_rectangle(mask, points, class_id)
        else:
            # Try as polygon anyway
            _fill_polygon(mask, points, class_id)

    # Resize to target size
    if mask.shape[0] != target_size or mask.shape[1] != target_size:
        mask = _resize_mask(mask, target_size)

    info = {
        'original_size': (img_h, img_w),
        'output_size': (target_size, target_size),
        'label_counts': label_counts,
        'warnings': warnings,
        'classes_present': sorted(set(mask.flatten().tolist())),
    }

    return mask, info


def _fill_polygon(mask: np.ndarray, points: list, value: int):
    """Fill a polygon region on the mask."""
    pts = np.array(points, dtype=np.int32)

    if HAS_CV2:
        cv2.fillPoly(mask, [pts], value)
    elif HAS_PIL:
        h, w = mask.shape
        img = Image.fromarray(mask)
        draw = ImageDraw.Draw(img)
        flat_pts = [tuple(p) for p in pts.tolist()]
        draw.polygon(flat_pts, fill=value)
        mask[:] = np.array(img)
    else:
        # Fallback: scanline fill (slow but no dependencies)
        _scanline_fill(mask, pts, value)


def _fill_circle(mask: np.ndarray, points: list, value: int):
    """Fill a circle from LabelMe circle annotation (center + edge point)."""
    if len(points) < 2:
        return
    cx, cy = points[0]
    ex, ey = points[1]
    radius = int(np.sqrt((cx - ex) ** 2 + (cy - ey) ** 2))

    if HAS_CV2:
        cv2.circle(mask, (int(cx), int(cy)), radius, value, -1)
    else:
        yy, xx = np.ogrid[:mask.shape[0], :mask.shape[1]]
        circle = (yy - cy) ** 2 + (xx - cx) ** 2 <= radius ** 2
        mask[circle] = value


def _fill_rectangle(mask: np.ndarray, points: list, value: int):
    """Fill a rectangle from LabelMe rectangle annotation (2 corner points)."""
    if len(points) < 2:
        return
    x1, y1 = int(points[0][0]), int(points[0][1])
    x2, y2 = int(points[1][0]), int(points[1][1])
    x1, x2 = min(x1, x2), max(x1, x2)
    y1, y2 = min(y1, y2), max(y1, y2)
    mask[y1:y2+1, x1:x2+1] = value


def _scanline_fill(mask: np.ndarray, pts: np.ndarray, value: int):
    """Simple scanline polygon fill (no dependency fallback)."""
    from functools import reduce

    min_y = max(0, pts[:, 1].min())
    max_y = min(mask.shape[0] - 1, pts[:, 1].max())
    n = len(pts)

    for y in range(int(min_y), int(max_y) + 1):
        x_intersections = []
        for i in range(n):
            j = (i + 1) % n
            yi, yj = pts[i][1], pts[j][1]
            if (yi <= y < yj) or (yj <= y < yi):
                xi = pts[i][0] + (y - yi) / (yj - yi) * (pts[j][0] - pts[i][0])
                x_intersections.append(int(xi))
        x_intersections.sort()
        for k in range(0, len(x_intersections) - 1, 2):
            x1 = max(0, x_intersections[k])
            x2 = min(mask.shape[1] - 1, x_intersections[k + 1])
            mask[y, x1:x2+1] = value


def _resize_mask(mask: np.ndarray, size: int) -> np.ndarray:
    """Resize mask using nearest-neighbor (preserves class labels)."""
    if HAS_CV2:
        return cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)
    elif HAS_PIL:
        img = Image.fromarray(mask)
        img = img.resize((size, size), Image.NEAREST)
        return np.array(img)
    else:
        # Manual nearest-neighbor resize
        h, w = mask.shape
        out = np.zeros((size, size), dtype=np.uint8)
        for y in range(size):
            for x in range(size):
                sy = int(y * h / size)
                sx = int(x * w / size)
                out[y, x] = mask[sy, sx]
        return out


# ─────────────────────────────────────────────────────────────
# 2. COLORIZED VISUALIZATION
# ─────────────────────────────────────────────────────────────

def colorize_mask(mask: np.ndarray) -> np.ndarray:
    """Convert class-indexed mask to RGB visualization."""
    h, w = mask.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    for cls_id, color in CLASS_COLORS.items():
        rgb[mask == cls_id] = color
    return rgb


def overlay_mask_on_image(
    image: np.ndarray,
    mask: np.ndarray,
    alpha: float = 0.5,
) -> np.ndarray:
    """Blend colorized mask over the original image."""
    color_mask = colorize_mask(mask)

    if HAS_CV2:
        # Resize image to mask size if needed
        if image.shape[:2] != mask.shape:
            image = cv2.resize(image, (mask.shape[1], mask.shape[0]))
        # Convert BGR to RGB if needed
        if len(image.shape) == 3 and image.shape[2] == 3:
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            rgb = image
    else:
        rgb = image

    # Blend where mask is not background
    overlay = rgb.copy()
    fg = mask > 0
    overlay[fg] = (
        (1 - alpha) * rgb[fg].astype(float) +
        alpha * color_mask[fg].astype(float)
    ).astype(np.uint8)

    return overlay


def create_legend_image(size: int = 224) -> np.ndarray:
    """Create a class color legend image."""
    legend_h = 35 * len(CLASS_NAMES) + 20
    legend = np.ones((legend_h, size, 3), dtype=np.uint8) * 40

    y = 10
    for cls_id, cls_name in CLASS_NAMES.items():
        color = CLASS_COLORS[cls_id]
        legend[y:y+25, 10:45] = color

        if HAS_CV2:
            weight_str = f" (w={CLASS_WEIGHTS[cls_id]:.1f})"
            cv2.putText(legend, f"{cls_id}: {cls_name}{weight_str}",
                        (55, y + 18), cv2.FONT_HERSHEY_SIMPLEX,
                        0.40, (200, 200, 200), 1, cv2.LINE_AA)
        y += 35

    return legend


def save_image(img: np.ndarray, path: str):
    """Save an image (RGB) to disk."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)

    if HAS_CV2:
        if len(img.shape) == 3 and img.shape[2] == 3:
            bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(path), bgr)
        else:
            cv2.imwrite(str(path), img)
    elif HAS_PIL:
        Image.fromarray(img).save(str(path))
    else:
        raise RuntimeError("Neither cv2 nor PIL available — cannot save images")


# ─────────────────────────────────────────────────────────────
# 3. BATCH CONVERSION
# ─────────────────────────────────────────────────────────────

def convert_labelme_project(
    input_dir: str,
    output_dir: str,
    target_size: int = TARGET_SIZE,
    copy_images: bool = True,
) -> dict:
    """Convert all LabelMe JSON files in a directory to training masks.

    Args:
        input_dir:    Directory containing images + LabelMe JSON files
        output_dir:   Output directory (creates images/, masks/, visualizations/)
        target_size:  Mask output size (square)
        copy_images:  Whether to copy/resize original images to output

    Returns:
        Summary dict with statistics
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)

    images_out = output_path / "images"
    masks_out = output_path / "masks"
    viz_out = output_path / "visualizations"

    images_out.mkdir(parents=True, exist_ok=True)
    masks_out.mkdir(parents=True, exist_ok=True)
    viz_out.mkdir(parents=True, exist_ok=True)

    # Find all JSON annotation files
    json_files = sorted(input_path.glob("*.json"))
    if not json_files:
        # Check subdirectories
        json_files = sorted(input_path.rglob("*.json"))

    json_files = [j for j in json_files if j.name != 'labelme_labels.txt']

    print(f"\n{'='*60}")
    print(f"  LabelMe → Segmentation Mask Conversion")
    print(f"{'='*60}")
    print(f"  Input:  {input_dir}")
    print(f"  Output: {output_dir}")
    print(f"  Found:  {len(json_files)} annotation files")
    print(f"  Target: {target_size}×{target_size}")
    print()

    total_stats = {
        'total': len(json_files),
        'success': 0,
        'failed': 0,
        'warnings': 0,
        'class_pixel_counts': {i: 0 for i in range(7)},
        'files_missing_classes': [],
        'errors': [],
    }

    for json_file in json_files:
        stem = json_file.stem
        print(f"  Processing: {stem}", end="")

        try:
            mask, info = labelme_json_to_mask(str(json_file), target_size)

            # Save class-indexed mask
            mask_path = masks_out / f"{stem}.png"
            save_image(mask, str(mask_path))

            # Save colorized visualization
            color_viz = colorize_mask(mask)
            save_image(color_viz, str(viz_out / f"{stem}_mask.png"))

            # Try to load and overlay on original image
            img_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff']
            img_found = False
            for ext in img_extensions:
                img_path = json_file.with_suffix(ext)
                if not img_path.exists():
                    # Try same name in parent directory
                    img_path = json_file.parent / f"{stem}{ext}"
                if img_path.exists():
                    img_found = True

                    if copy_images:
                        # Load, resize, and save to output
                        if HAS_CV2:
                            img = cv2.imread(str(img_path))
                            if img is not None:
                                img_resized = cv2.resize(img, (target_size, target_size))
                                cv2.imwrite(str(images_out / f"{stem}.png"), img_resized)

                                # Create overlay visualization
                                img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
                                overlay = overlay_mask_on_image(img_rgb, mask, alpha=0.45)
                                save_image(overlay, str(viz_out / f"{stem}_overlay.png"))
                        elif HAS_PIL:
                            img = Image.open(str(img_path))
                            img = img.resize((target_size, target_size), Image.LANCZOS)
                            img.save(str(images_out / f"{stem}.png"))

                            img_arr = np.array(img)
                            overlay = overlay_mask_on_image(img_arr, mask, alpha=0.45)
                            save_image(overlay, str(viz_out / f"{stem}_overlay.png"))
                    break

            # Accumulate statistics
            for cls_id in range(7):
                total_stats['class_pixel_counts'][cls_id] += int((mask == cls_id).sum())

            missing = set(range(7)) - set(info['classes_present'])
            if missing - {0}:  # ignore missing background
                total_stats['files_missing_classes'].append(
                    (stem, sorted(missing - {0}))
                )

            if info['warnings']:
                total_stats['warnings'] += len(info['warnings'])
                for w in info['warnings']:
                    print(f"  ⚠ {w}")

            total_stats['success'] += 1

            # Status indicator
            n_classes = len(info['classes_present'])
            img_tag = "📷" if img_found else "⚠️ no image"
            print(f"  ✓  {n_classes} classes  {img_tag}")

        except Exception as e:
            total_stats['failed'] += 1
            total_stats['errors'].append((stem, str(e)))
            print(f"  ✗  {e}")

    # Save legend
    legend = create_legend_image(target_size)
    save_image(legend, str(viz_out / "class_legend.png"))

    # Print summary
    _print_conversion_summary(total_stats, target_size)

    # Save summary JSON
    summary_path = output_path / "conversion_summary.json"
    with open(summary_path, 'w') as f:
        json.dump({
            'total_files': total_stats['total'],
            'successful': total_stats['success'],
            'failed': total_stats['failed'],
            'warnings': total_stats['warnings'],
            'class_pixel_distribution': {
                CLASS_NAMES[k]: v for k, v in total_stats['class_pixel_counts'].items()
            },
            'files_missing_classes': total_stats['files_missing_classes'],
            'errors': total_stats['errors'],
        }, f, indent=2)

    return total_stats


def _print_conversion_summary(stats: dict, target_size: int):
    """Print formatted conversion summary."""
    total_pixels = target_size * target_size * stats['success']

    print(f"\n{'─'*60}")
    print(f"  CONVERSION SUMMARY")
    print(f"{'─'*60}")
    print(f"  ✓ Success:   {stats['success']}/{stats['total']}")

    if stats['failed']:
        print(f"  ✗ Failed:    {stats['failed']}")
    if stats['warnings']:
        print(f"  ⚠ Warnings:  {stats['warnings']}")

    print(f"\n  Class pixel distribution:")
    for cls_id, count in stats['class_pixel_counts'].items():
        pct = 100 * count / total_pixels if total_pixels > 0 else 0
        bar = "█" * int(pct / 2)
        w = CLASS_WEIGHTS[cls_id]
        print(f"    {cls_id} {CLASS_NAMES[cls_id]:20s}  {pct:5.1f}%  {bar}  (weight={w})")

    if stats['files_missing_classes']:
        print(f"\n  ⚠ Files missing expected classes:")
        for stem, missing in stats['files_missing_classes'][:10]:
            names = [CLASS_NAMES[c] for c in missing]
            print(f"    {stem}: missing {', '.join(names)}")
        if len(stats['files_missing_classes']) > 10:
            print(f"    ... and {len(stats['files_missing_classes']) - 10} more")

    # Training readiness assessment
    n = stats['success']
    print(f"\n  Training readiness:")
    if n < 50:
        print(f"    ⚠ {n} masks — too few for reliable training")
        print(f"      Minimum: 100, recommended: 200+, optimal: 300+")
    elif n < 100:
        print(f"    ⚠ {n} masks — minimal, expect limited accuracy")
        print(f"      Recommended: 200+, optimal: 300+")
    elif n < 200:
        print(f"    ✓ {n} masks — sufficient for initial training")
        print(f"      Optimal: 300+ for best accuracy")
    else:
        print(f"    ✓ {n} masks — good dataset size for training")

    print(f"{'─'*60}\n")


# ─────────────────────────────────────────────────────────────
# 4. VALIDATION
# ─────────────────────────────────────────────────────────────

def validate_seg_data(data_dir: str) -> dict:
    """Validate a prepared segmentation training dataset.

    Checks:
      - images/ and masks/ directories exist
      - Each image has a corresponding mask
      - Masks are uint8 with values in 0-6
      - All 7 classes represented across dataset
      - Class distribution is reasonable
    """
    data_path = Path(data_dir)
    images_dir = data_path / "images"
    masks_dir = data_path / "masks"

    print(f"\n{'='*60}")
    print(f"  Segmentation Dataset Validation")
    print(f"{'='*60}")
    print(f"  Directory: {data_dir}")

    issues = []
    warnings = []

    # Check directories
    if not images_dir.exists():
        issues.append("images/ directory not found")
    if not masks_dir.exists():
        issues.append("masks/ directory not found")

    if issues:
        for i in issues:
            print(f"  ✗ {i}")
        return {'valid': False, 'issues': issues}

    # List files
    image_files = set()
    for ext in ('*.jpg', '*.jpeg', '*.png', '*.bmp'):
        image_files.update(p.stem for p in images_dir.glob(ext))

    mask_files = set()
    for ext in ('*.png', '*.bmp'):
        mask_files.update(p.stem for p in masks_dir.glob(ext))

    print(f"  Images: {len(image_files)}")
    print(f"  Masks:  {len(mask_files)}")

    # Check matching
    images_without_masks = image_files - mask_files
    masks_without_images = mask_files - image_files
    matched = image_files & mask_files

    if images_without_masks:
        warnings.append(f"{len(images_without_masks)} images without masks")
        for f in sorted(images_without_masks)[:5]:
            print(f"    ⚠ No mask for: {f}")

    if masks_without_images:
        warnings.append(f"{len(masks_without_images)} masks without images")

    print(f"  Matched pairs: {len(matched)}")

    # Validate mask contents
    class_pixel_counts = {i: 0 for i in range(7)}
    invalid_masks = []
    total_pixels = 0

    for stem in sorted(matched):
        mask_path = masks_dir / f"{stem}.png"
        if HAS_CV2:
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        elif HAS_PIL:
            mask = np.array(Image.open(str(mask_path)))
        else:
            continue

        if mask is None:
            invalid_masks.append(f"{stem}: failed to load")
            continue

        unique = set(mask.flatten().tolist())
        invalid_values = unique - set(range(7))
        if invalid_values:
            invalid_masks.append(f"{stem}: invalid pixel values {invalid_values}")
            continue

        for cls_id in range(7):
            class_pixel_counts[cls_id] += int((mask == cls_id).sum())
        total_pixels += mask.size

    if invalid_masks:
        issues.extend(invalid_masks)
        for m in invalid_masks[:5]:
            print(f"  ✗ {m}")

    # Class distribution
    print(f"\n  Class distribution across dataset:")
    missing_classes = []
    for cls_id, count in class_pixel_counts.items():
        pct = 100 * count / total_pixels if total_pixels > 0 else 0
        bar = "█" * int(pct / 2)
        status = "✓" if count > 0 else "✗"
        print(f"    {status} {cls_id} {CLASS_NAMES[cls_id]:20s}  {pct:5.1f}%  {bar}")
        if count == 0 and cls_id > 0:
            missing_classes.append(CLASS_NAMES[cls_id])

    if missing_classes:
        warnings.append(f"Missing classes: {', '.join(missing_classes)}")
        print(f"\n  ⚠ Some classes have no annotated pixels!")
        print(f"    Missing: {', '.join(missing_classes)}")
        print(f"    This will impair segmentation quality for those structures.")

    # Summary
    valid = len(issues) == 0
    print(f"\n  {'✓ VALID' if valid else '✗ INVALID'} — "
          f"{len(matched)} matched pairs, "
          f"{len(issues)} issues, "
          f"{len(warnings)} warnings")
    print(f"{'─'*60}\n")

    return {
        'valid': valid,
        'matched': len(matched),
        'issues': issues,
        'warnings': warnings,
        'class_pixel_counts': class_pixel_counts,
    }


# ─────────────────────────────────────────────────────────────
# 5. VISUALIZE EXISTING MASKS
# ─────────────────────────────────────────────────────────────

def visualize_seg_data(data_dir: str, max_images: int = 50):
    """Generate colorized visualizations from existing masks."""
    data_path = Path(data_dir)
    masks_dir = data_path / "masks"
    images_dir = data_path / "images"
    viz_dir = data_path / "visualizations"
    viz_dir.mkdir(parents=True, exist_ok=True)

    mask_files = sorted(masks_dir.glob("*.png"))
    print(f"\n  Generating visualizations for {min(len(mask_files), max_images)} masks...")

    for mask_path in mask_files[:max_images]:
        stem = mask_path.stem

        if HAS_CV2:
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        elif HAS_PIL:
            mask = np.array(Image.open(str(mask_path)))
        else:
            continue

        if mask is None:
            continue

        # Colorized mask
        color = colorize_mask(mask)
        save_image(color, str(viz_dir / f"{stem}_mask.png"))

        # Overlay if image exists
        img_path = images_dir / f"{stem}.png"
        if not img_path.exists():
            img_path = images_dir / f"{stem}.jpg"

        if img_path.exists():
            if HAS_CV2:
                img = cv2.imread(str(img_path))
                if img is not None:
                    img = cv2.resize(img, (mask.shape[1], mask.shape[0]))
                    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    overlay = overlay_mask_on_image(img_rgb, mask, alpha=0.45)
                    save_image(overlay, str(viz_dir / f"{stem}_overlay.png"))

        print(f"    ✓ {stem}")

    # Legend
    legend = create_legend_image()
    save_image(legend, str(viz_dir / "class_legend.png"))
    print(f"\n  Saved to: {viz_dir}")


# ─────────────────────────────────────────────────────────────
# 6. INTEGRATED TRAINING LAUNCHER
# ─────────────────────────────────────────────────────────────

def run_training(
    input_dir: Optional[str],
    data_dir: Optional[str],
    output_model_dir: str,
    epochs: int = 200,
    batch_size: int = 8,
    lr: float = 5e-4,
    target_size: int = TARGET_SIZE,
):
    """Full pipeline: convert (optional) → validate → train.

    Args:
        input_dir:        LabelMe project dir (if conversion needed)
        data_dir:         Pre-converted training data dir (if already converted)
        output_model_dir: Where to save trained model
        epochs, batch_size, lr: Training hyperparameters
    """
    # Step 1: Convert if input_dir provided
    if input_dir:
        if data_dir is None:
            data_dir = str(Path(input_dir).parent / "seg_training_data")

        print("\n  STEP 1/3: Converting LabelMe annotations → masks\n")
        stats = convert_labelme_project(input_dir, data_dir, target_size)

        if stats['success'] == 0:
            print("  ✗ No masks were generated. Cannot train.")
            sys.exit(1)
    elif data_dir is None:
        print("  ✗ Provide either --input (LabelMe project) or --data-dir")
        sys.exit(1)

    # Step 2: Validate
    print("\n  STEP 2/3: Validating dataset\n")
    validation = validate_seg_data(data_dir)

    if not validation['valid']:
        print("  ⚠ Dataset has issues. Fix before training:")
        for issue in validation['issues']:
            print(f"    • {issue}")
        resp = input("  Continue anyway? [y/N] ").strip().lower()
        if resp not in ('y', 'yes'):
            return

    # Step 3: Train
    print("\n  STEP 3/3: Training OcularSegNet\n")

    try:
        # Add project root to path
        project_root = Path(__file__).parent.parent
        if str(project_root) not in sys.path:
            sys.path.insert(0, str(project_root))

        from models.ocular_seg import OcularSegTrainer
    except ImportError as e:
        print(f"  ✗ Cannot import OcularSegTrainer: {e}")
        print("    Ensure PyTorch is installed: pip install torch torchvision")
        sys.exit(1)

    trainer = OcularSegTrainer(
        data_dir=data_dir,
        output_dir=output_model_dir,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
    )
    trainer.train()


# ─────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="TED Detector — Segmentation Data Preparation Tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Start annotating (run in terminal)
  labelme /path/to/periocular_crops/ --labels tools/labelme_labels.txt --nosortlabels

  # Convert LabelMe JSON annotations to training masks
  python3 tools/prepare_seg_data.py convert --input /path/to/annotated/ --output seg_data/

  # Validate prepared dataset
  python3 tools/prepare_seg_data.py validate --data-dir seg_data/

  # Generate colorized visualizations
  python3 tools/prepare_seg_data.py visualize --data-dir seg_data/

  # Full pipeline: convert + validate + train
  python3 tools/prepare_seg_data.py train --input /path/to/annotated/ --epochs 200
        """,
    )

    sub = parser.add_subparsers(dest='command', help='Command')

    # ── convert ──
    p_conv = sub.add_parser('convert', help='Convert LabelMe JSON → training masks')
    p_conv.add_argument('--input', '-i', required=True,
                        help='LabelMe project directory (images + JSON files)')
    p_conv.add_argument('--output', '-o', required=True,
                        help='Output directory for training data')
    p_conv.add_argument('--size', type=int, default=TARGET_SIZE,
                        help=f'Mask output size (default: {TARGET_SIZE})')
    p_conv.add_argument('--no-images', action='store_true',
                        help='Skip copying/resizing original images')

    # ── validate ──
    p_val = sub.add_parser('validate', help='Validate prepared segmentation dataset')
    p_val.add_argument('--data-dir', '-d', required=True,
                       help='Prepared dataset directory (images/ + masks/)')

    # ── visualize ──
    p_viz = sub.add_parser('visualize', help='Generate colorized mask visualizations')
    p_viz.add_argument('--data-dir', '-d', required=True,
                       help='Dataset directory')
    p_viz.add_argument('--max', type=int, default=50,
                       help='Max images to visualize (default: 50)')

    # ── train ──
    p_train = sub.add_parser('train', help='Full pipeline: convert → validate → train')
    p_train.add_argument('--input', '-i',
                         help='LabelMe project dir (skip if already converted)')
    p_train.add_argument('--data-dir', '-d',
                         help='Pre-converted dataset dir')
    p_train.add_argument('--model-dir', '-m',
                         default='~/Documents/TED_Detector/outputs/seg_models',
                         help='Output directory for trained model')
    p_train.add_argument('--epochs', type=int, default=200)
    p_train.add_argument('--batch-size', type=int, default=8)
    p_train.add_argument('--lr', type=float, default=5e-4)
    p_train.add_argument('--size', type=int, default=TARGET_SIZE)

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(0)

    if args.command == 'convert':
        convert_labelme_project(
            args.input, args.output,
            target_size=args.size,
            copy_images=not args.no_images,
        )

    elif args.command == 'validate':
        validate_seg_data(args.data_dir)

    elif args.command == 'visualize':
        visualize_seg_data(args.data_dir, args.max)

    elif args.command == 'train':
        model_dir = os.path.expanduser(args.model_dir)
        run_training(
            input_dir=args.input,
            data_dir=args.data_dir,
            output_model_dir=model_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            target_size=args.size,
        )


if __name__ == "__main__":
    main()
