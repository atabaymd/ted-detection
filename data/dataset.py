"""
Dataset classes for TED Detection & Severity Grading.

Supports two folder structures:

  BINARY MODE (auto-detected if 2 folders found):
    dataset/
    ├── Normal/      or  Healthy/      → label 0
    └── TED/         or  TED_photo/    → label 1

  THREE-CLASS MODE (auto-detected if 3 folders found):
    dataset/
    ├── Normal/              → label 0 (Healthy)
    ├── Mild_GO/             → label 1 (Mild GO)
    └── Moderate_Severe_GO/  → label 2 (Moderate-Severe GO)

The system will auto-detect the folder structure and assign labels accordingly.
For binary mode, severity grading is done post-hoc via measurements.
"""

import os
import sys
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
from sklearn.model_selection import StratifiedKFold
from typing import List, Tuple, Optional, Dict
from pathlib import Path
from tqdm import tqdm

from ted_config import Config, TrainConfig, CropConfig
from models.pln import PeriocularLandmarkNetwork
from data.preprocessing import FacePreprocessor


# Folder name aliases for auto-detection
HEALTHY_ALIASES = {'normal', 'healthy', 'control', 'dataset_normal', 'controls'}
TED_ALIASES = {'ted', 'ted_photo', 'ted_photos', 'graves', 'go', 'patient', 'patients', 'orbitopathy'}
MILD_ALIASES = {'mild', 'mild_go', 'mild_ted'}
MODERATE_SEVERE_ALIASES = {'moderate_severe', 'moderate_severe_go', 'mod_severe',
                           'moderate', 'severe', 'moderate_severe_ted'}

IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}


class TEDDataset(Dataset):
    """
    Flexible dataset that auto-detects folder structure.

    Can work with:
      - 2 folders (binary: Healthy vs TED)
      - 3 folders (3-class: Healthy vs Mild vs Moderate-Severe)
      - Arbitrary class folders via explicit class_map
    """

    def __init__(
        self,
        data_dir: str,
        transform: Optional[transforms.Compose] = None,
        train_config: TrainConfig = None,
        crop_config: CropConfig = None,
        class_map: Optional[Dict[str, int]] = None,
        precompute: bool = True,
        pln_device: str = "auto",
    ):
        self.data_dir = Path(data_dir)
        self.cfg = train_config or TrainConfig()
        self.transform = transform or self._default_transform()
        self.preprocessor = FacePreprocessor(crop_config or CropConfig())

        self.samples: List[Tuple[str, int]] = []
        self.class_names: List[str] = []
        self.num_classes: int = 0

        self._detect_and_collect(class_map)

        self.precomputed = {}
        self._pln = None  # lazy-init PLN for non-precomputed fallback
        self._pln_device = pln_device
        if precompute and len(self.samples) > 0:
            self._precompute_all(pln_device)

    def _detect_and_collect(self, class_map: Optional[Dict[str, int]]):
        """Auto-detect folder structure and collect samples."""
        if class_map:
            self._collect_with_map(class_map)
            return

        subdirs = [d for d in self.data_dir.iterdir() if d.is_dir()]
        subdir_names = {d.name.lower(): d for d in subdirs}

        # Try to match folder names to known categories
        healthy_dir = None
        ted_dir = None
        mild_dir = None
        modsev_dir = None

        for name, path in subdir_names.items():
            if name in HEALTHY_ALIASES:
                healthy_dir = path
            elif name in MILD_ALIASES:
                mild_dir = path
            elif name in MODERATE_SEVERE_ALIASES:
                modsev_dir = path
            elif name in TED_ALIASES:
                ted_dir = path

        # Determine mode
        if mild_dir or modsev_dir:
            # 3-class mode
            self.num_classes = 3
            self.class_names = ["Healthy", "Mild GO", "Moderate-Severe GO"]
            print("[Dataset] Detected 3-class mode (Healthy / Mild GO / Moderate-Severe GO)")

            if healthy_dir:
                self._scan_dir(healthy_dir, 0)
            if mild_dir:
                self._scan_dir(mild_dir, 1)
            if modsev_dir:
                self._scan_dir(modsev_dir, 2)
            if ted_dir and not mild_dir and not modsev_dir:
                # TED dir exists but no severity split → assign as class 1 (TED general)
                self._scan_dir(ted_dir, 1)

        elif healthy_dir and ted_dir:
            # Binary mode
            self.num_classes = 2
            self.class_names = ["Healthy", "TED"]
            print("[Dataset] Detected binary mode (Healthy vs TED)")
            self._scan_dir(healthy_dir, 0)
            self._scan_dir(ted_dir, 1)

        elif len(subdirs) == 2:
            # Fallback: use first two subdirectories alphabetically
            sorted_dirs = sorted(subdirs, key=lambda d: d.name.lower())
            self.num_classes = 2
            self.class_names = [sorted_dirs[0].name, sorted_dirs[1].name]
            print(f"[Dataset] Using folders: {self.class_names[0]} (class 0), "
                  f"{self.class_names[1]} (class 1)")
            self._scan_dir(sorted_dirs[0], 0)
            self._scan_dir(sorted_dirs[1], 1)

        elif len(subdirs) >= 3:
            sorted_dirs = sorted(subdirs, key=lambda d: d.name.lower())[:3]
            self.num_classes = 3
            self.class_names = [d.name for d in sorted_dirs]
            print(f"[Dataset] Using 3 folders: {self.class_names}")
            for i, d in enumerate(sorted_dirs):
                self._scan_dir(d, i)
        else:
            print(f"[Dataset] ERROR: Could not detect folder structure in {self.data_dir}")
            print(f"  Found subdirectories: {[d.name for d in subdirs]}")
            print(f"  Expected: Normal/ + TED/ or Normal/ + Mild_GO/ + Moderate_Severe_GO/")

        # Print summary
        for i, name in enumerate(self.class_names):
            count = sum(1 for _, l in self.samples if l == i)
            print(f"  Class {i} ({name}): {count} images")
        print(f"  Total: {len(self.samples)} images")

    def _scan_dir(self, directory: Path, label: int):
        for f in sorted(directory.iterdir()):
            if f.suffix.lower() in IMAGE_EXTENSIONS:
                self.samples.append((str(f), label))

    def _collect_with_map(self, class_map: Dict[str, int]):
        self.num_classes = max(class_map.values()) + 1
        self.class_names = [""] * self.num_classes
        for folder_name, label in class_map.items():
            path = self.data_dir / folder_name
            if path.exists():
                self._scan_dir(path, label)
                self.class_names[label] = folder_name

    def _precompute_all(self, device: str):
        from utils.device import get_device
        device = get_device(device)
        print(f"[Dataset] Precomputing landmarks and crops on {device}...")
        pln = PeriocularLandmarkNetwork(device=device)
        success = 0

        for idx, (img_path, _) in enumerate(tqdm(self.samples, desc="Processing",
                                                     disable=getattr(sys, 'frozen', False))):
            image = cv2.imread(img_path)
            if image is None:
                continue
            face = self.preprocessor.preprocess_face(image, self.cfg.face_resize)
            landmarks = pln.detect_landmarks(face)
            if not landmarks['success']:
                continue
            patches = self.preprocessor.process_image(face, landmarks)
            if patches is not None:
                self.precomputed[idx] = patches
                success += 1

        print(f"[Dataset] Preprocessed {success}/{len(self.samples)} images successfully")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        img_path, label = self.samples[idx]

        if idx in self.precomputed:
            patches = self.precomputed[idx]
        else:
            image = cv2.imread(img_path)
            if image is None:
                return self._dummy_sample(label)
            face = self.preprocessor.preprocess_face(image, self.cfg.face_resize)
            if self._pln is None:
                self._pln = PeriocularLandmarkNetwork(device=self._pln_device)
            landmarks = self._pln.detect_landmarks(face)
            patches = self.preprocessor.process_image(face, landmarks)
            if patches is None:
                return self._dummy_sample(label)

        left_eye = cv2.cvtColor(patches['left_eye_patch'], cv2.COLOR_BGR2RGB)
        pseudo_right = cv2.cvtColor(patches['pseudo_right_eye_patch'], cv2.COLOR_BGR2RGB)

        if self.transform:
            left_eye = self.transform(left_eye)
            pseudo_right = self.transform(pseudo_right)

        return {
            'left_eye': left_eye,
            'pseudo_right_eye': pseudo_right,
            'label': torch.tensor(label, dtype=torch.long),
            'path': img_path,
        }

    def _dummy_sample(self, label: int) -> dict:
        return {
            'left_eye': torch.zeros(3, 60, 80),
            'pseudo_right_eye': torch.zeros(3, 60, 80),
            'label': torch.tensor(label, dtype=torch.long),
            'path': "",
        }

    def _default_transform(self) -> transforms.Compose:
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                mean=list(self.cfg.normalize_mean),
                std=list(self.cfg.normalize_std),
            ),
        ])

    def get_labels(self) -> np.ndarray:
        return np.array([l for _, l in self.samples])

    def get_class_weights(self) -> torch.Tensor:
        labels = self.get_labels()
        counts = np.bincount(labels, minlength=self.num_classes)
        weights = 1.0 / (counts + 1e-6)
        weights = weights / weights.sum() * self.num_classes
        return torch.tensor(weights, dtype=torch.float32)


def create_kfold_dataloaders(
    dataset: TEDDataset,
    n_folds: int = 3,
    batch_size: int = 8,
    seed: int = 42,
) -> List[Tuple[DataLoader, DataLoader]]:
    labels = dataset.get_labels()
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)

    fold_loaders = []
    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(labels, labels)):
        train_loader = DataLoader(
            Subset(dataset, train_idx), batch_size=batch_size,
            shuffle=True, num_workers=0, pin_memory=False, drop_last=True,
        )
        val_loader = DataLoader(
            Subset(dataset, val_idx), batch_size=batch_size,
            shuffle=False, num_workers=0, pin_memory=False,
        )
        print(f"  Fold {fold_idx+1}: Train={len(train_idx)}, Val={len(val_idx)}")
        fold_loaders.append((train_loader, val_loader))

    return fold_loaders
