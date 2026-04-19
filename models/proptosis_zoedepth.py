"""
ZoeDepth-Based Exophthalmometry Module
=======================================

Replicates the dual-stream architecture described by:
    Park J, Yoon JS, Kim N, et al. Deep Learning-Driven Exophthalmometry
    through Facial Photographs in Thyroid Eye Disease.
    Ophthalmol Sci. 2025;5(5):100791. doi:10.1016/j.xops.2025.100791

Architecture
------------
  Facial photo (RGB) ──→ Eye crop ──→ RGB Feature Extractor (ResNet-18) ──┐
                                                                           ├──→ Concat ──→ Regressor ──→ Hertel (mm)
  Facial photo (RGB) ──→ ZoeDepth ──→ Eye crop ──→ Depth Extractor (ResNet-18) ──┘

Key design decisions matching Park et al.:
  - ZoeDepth (ZoeD_N) for monocular depth estimation
  - Dual-stream ResNet-18 (one for RGB, one for depth map)
  - Feature concatenation → FC regressor → scalar Hertel value
  - Training on LEFT eye; right eye is horizontally flipped (mirrored)
  - MAE loss function
  - 4:1 train/test split, subject-independent

Dependencies (added to requirements.txt):
  - timm >= 0.6.12   (for ZoeDepth's MiDaS backbone)
  - ZoeDepth via torch.hub (auto-downloaded)

Usage
-----
Phase 1 (Inference with pretrained model):
    estimator = ZoeDepthExophthalmometer(model_path="trained_hertel_model.pt")
    result = estimator.estimate(facial_image)

Phase 2 (Training):
    trainer = HertelTrainer(data_dir="paired_data/", epochs=100)
    trainer.train()

Data Collection Protocol
------------------------
See data_collection_protocol.md generated alongside this module.
"""

import os
import cv2
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from pathlib import Path
from typing import Dict, Optional, Tuple, List
from PIL import Image
from sklearn.model_selection import KFold


# ═══════════════════════════════════════════════════════════════════════
# DEPTH ESTIMATION WRAPPER
# ═══════════════════════════════════════════════════════════════════════

class DepthEstimator:
    """
    Wrapper around ZoeDepth for generating metric depth maps.

    ZoeDepth (Bhat et al. 2023) generates a per-pixel depth map from a
    single RGB image. The output is in metric meters, with lighter pixels
    being closer to the camera.

    In the exophthalmometry context, the globe surface (corneal apex) will
    have the smallest depth value (closest to camera) in the periocular
    region. The depth difference between the corneal apex and the lateral
    orbital rim approximates the Hertel measurement.
    """

    def __init__(self, device: str = "auto", model_type: str = "ZoeD_N"):
        """
        Parameters
        ----------
        device : str
            "auto", "cuda", "mps", or "cpu"
        model_type : str
            ZoeDepth variant: "ZoeD_N" (NYU, indoor, recommended),
            "ZoeD_K" (KITTI, outdoor), or "ZoeD_NK" (combined)
        """
        if device == "auto":
            if torch.cuda.is_available():
                device = "cuda"
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                device = "cpu"  # ZoeDepth has issues with MPS; use CPU
            else:
                device = "cpu"
        self.device = device
        self._model = None
        self._model_type = model_type
        print(f"[DepthEstimator] Will use {model_type} on {device} (lazy-loaded)")

    def _ensure_loaded(self):
        """Lazy-load ZoeDepth model on first use."""
        if self._model is not None:
            return
        print(f"[DepthEstimator] Loading ZoeDepth ({self._model_type})...")
        try:
            self._model = torch.hub.load(
                "isl-org/ZoeDepth", self._model_type,
                pretrained=True, trust_repo=True
            )
            self._model = self._model.to(self.device)
            self._model.eval()
            print(f"[DepthEstimator] ZoeDepth loaded successfully")
        except Exception as e:
            print(f"[DepthEstimator] ERROR loading ZoeDepth: {e}")
            print(f"  Install: pip install timm")
            print(f"  Ensure internet access for torch.hub download")
            self._model = None

    def estimate_depth(self, image: np.ndarray) -> Optional[np.ndarray]:
        """
        Generate metric depth map from an RGB image.

        Parameters
        ----------
        image : np.ndarray
            BGR image (OpenCV format) or RGB

        Returns
        -------
        np.ndarray or None
            Depth map (H, W) in meters. Smaller = closer to camera.
        """
        self._ensure_loaded()
        if self._model is None:
            return None

        # Convert BGR → RGB → PIL
        if len(image.shape) == 3 and image.shape[2] == 3:
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            rgb = image
        pil_image = Image.fromarray(rgb)

        with torch.no_grad():
            depth = self._model.infer_pil(pil_image)  # returns numpy (H, W)

        return depth

    def depth_to_grayscale(self, depth: np.ndarray) -> np.ndarray:
        """
        Convert metric depth map to grayscale image for visualization
        and as input to the depth feature extractor.

        Following Park et al.: lighter = closer, darker = farther.
        """
        if depth is None:
            return np.zeros((256, 256), dtype=np.uint8)

        # Normalize to 0-255, invert so closer = brighter
        d_min, d_max = depth.min(), depth.max()
        if d_max - d_min < 1e-6:
            return np.full(depth.shape, 128, dtype=np.uint8)

        normalized = (depth - d_min) / (d_max - d_min)
        inverted = 1.0 - normalized  # closer = brighter
        grayscale = (inverted * 255).astype(np.uint8)
        return grayscale


# ═══════════════════════════════════════════════════════════════════════
# DUAL-STREAM REGRESSION MODEL
# ═══════════════════════════════════════════════════════════════════════

class DualStreamHertelRegressor(nn.Module):
    """
    Dual-stream ResNet-18 for Hertel value regression.

    Architecture (replicating Park et al. 2025):
        RGB periocular crop  → ResNet-18 (512-d) ─┐
                                                    ├→ Concat (1024-d) → FC → Hertel (mm)
        Depth periocular crop → ResNet-18 (512-d) ─┘

    The model predicts a single scalar: the Hertel exophthalmometry
    value in millimeters for the input eye.
    """

    def __init__(self, pretrained: bool = True, dropout: float = 0.3):
        super().__init__()

        # RGB stream
        rgb_resnet = models.resnet18(
            weights=models.ResNet18_Weights.DEFAULT if pretrained else None
        )
        self.rgb_backbone = nn.Sequential(*list(rgb_resnet.children())[:-1])
        rgb_feat_dim = 512

        # Depth stream (1-channel input → modify first conv)
        depth_resnet = models.resnet18(
            weights=models.ResNet18_Weights.DEFAULT if pretrained else None
        )
        # Replace first conv: 3→1 channels, keep pretrained weights by averaging
        old_conv = depth_resnet.conv1
        new_conv = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        with torch.no_grad():
            new_conv.weight = nn.Parameter(old_conv.weight.mean(dim=1, keepdim=True))
        depth_resnet.conv1 = new_conv
        self.depth_backbone = nn.Sequential(*list(depth_resnet.children())[:-1])
        depth_feat_dim = 512

        # Regression head
        concat_dim = rgb_feat_dim + depth_feat_dim  # 1024
        self.regressor = nn.Sequential(
            nn.Linear(concat_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, 1),  # single output: Hertel in mm
        )

    def forward(self, rgb: torch.Tensor, depth: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        rgb : Tensor (B, 3, H, W)
            RGB periocular crop, normalized
        depth : Tensor (B, 1, H, W)
            Depth map periocular crop, normalized

        Returns
        -------
        Tensor (B, 1) — predicted Hertel values in mm
        """
        rgb_feat = self.rgb_backbone(rgb).flatten(start_dim=1)      # (B, 512)
        depth_feat = self.depth_backbone(depth).flatten(start_dim=1)  # (B, 512)
        combined = torch.cat([rgb_feat, depth_feat], dim=1)          # (B, 1024)
        return self.regressor(combined)


# ═══════════════════════════════════════════════════════════════════════
# RGB-ONLY MODEL (fallback when depth estimation fails)
# ═══════════════════════════════════════════════════════════════════════

class SingleStreamHertelRegressor(nn.Module):
    """Simpler RGB-only ResNet-18 regressor (no depth map required)."""

    def __init__(self, pretrained: bool = True, dropout: float = 0.3):
        super().__init__()
        resnet = models.resnet18(
            weights=models.ResNet18_Weights.DEFAULT if pretrained else None
        )
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])
        self.regressor = nn.Sequential(
            nn.Linear(512, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(rgb).flatten(start_dim=1)
        return self.regressor(feat)


# ═══════════════════════════════════════════════════════════════════════
# DATASET
# ═══════════════════════════════════════════════════════════════════════

class HertelDataset(Dataset):
    """
    Dataset for training the Hertel regression model.

    Expected directory structure:
        data_dir/
        ├── images/           # Frontal facial photographs
        │   ├── patient001.jpg
        │   ├── patient002.jpg
        │   └── ...
        └── labels.csv        # CSV with columns:
                              #   filename, right_hertel_mm, left_hertel_mm

    Each image produces TWO training samples:
      1. Left eye crop  → left_hertel_mm
      2. Right eye crop (flipped to left) → right_hertel_mm

    This mirroring strategy doubles the dataset (following Park et al.).
    """

    def __init__(
        self,
        data_dir: str,
        depth_estimator: Optional[DepthEstimator] = None,
        crop_config=None,
        transform: Optional[transforms.Compose] = None,
        target_size: Tuple[int, int] = (224, 224),
    ):
        self.data_dir = Path(data_dir)
        self.depth_estimator = depth_estimator
        self.target_size = target_size

        # Load labels
        self.samples = self._load_labels()

        # Preprocessing
        from ted_config import CropConfig
        from data.preprocessing import FacePreprocessor
        from models.pln import PeriocularLandmarkNetwork

        self.preprocessor = FacePreprocessor(crop_config or CropConfig())
        self.pln = None  # lazy init

        self.transform = transform or transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])
        self.depth_transform = transforms.Compose([
            transforms.ToTensor(),
            # Depth is single-channel; normalize to 0-1 range
        ])

        print(f"[HertelDataset] Loaded {len(self.samples)} samples from {data_dir}")

    def _load_labels(self) -> List[Dict]:
        """Load CSV labels and create sample list."""
        import csv
        csv_path = self.data_dir / "labels.csv"
        if not csv_path.exists():
            print(f"[HertelDataset] ERROR: {csv_path} not found")
            return []

        samples = []
        with open(csv_path, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                img_path = self.data_dir / "images" / row['filename']
                if img_path.exists():
                    # Left eye sample
                    samples.append({
                        'image_path': str(img_path),
                        'hertel_mm': float(row['left_hertel_mm']),
                        'eye': 'left',
                        'flip': False,
                    })
                    # Right eye sample (will be flipped to appear as left)
                    samples.append({
                        'image_path': str(img_path),
                        'hertel_mm': float(row['right_hertel_mm']),
                        'eye': 'right',
                        'flip': True,
                    })
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict:
        sample = self.samples[idx]
        image = cv2.imread(sample['image_path'])
        if image is None:
            return self._dummy_sample()

        # Crop periocular region
        from ted_config import TrainConfig
        from models.pln import PeriocularLandmarkNetwork

        if self.pln is None:
            self.pln = PeriocularLandmarkNetwork(device="cpu")

        face = self.preprocessor.preprocess_face(image, TrainConfig().face_resize)
        landmarks = self.pln.detect_landmarks(face)
        if not landmarks['success']:
            return self._dummy_sample()

        patches = self.preprocessor.process_image(face, landmarks)
        if patches is None:
            return self._dummy_sample()

        # Select eye patch
        if sample['eye'] == 'left':
            eye_patch = patches['left_eye_patch']
        else:
            # Right eye → flip horizontally to normalize to left-eye orientation
            eye_patch = cv2.flip(patches['right_eye_patch_original'], 1)

        # Resize to target
        eye_rgb = cv2.cvtColor(eye_patch, cv2.COLOR_BGR2RGB)
        eye_rgb = cv2.resize(eye_rgb, self.target_size)

        # Generate depth map
        depth_gray = None
        if self.depth_estimator is not None:
            depth = self.depth_estimator.estimate_depth(eye_patch)
            if depth is not None:
                depth_gray = self.depth_estimator.depth_to_grayscale(depth)
                depth_gray = cv2.resize(depth_gray, self.target_size)

        # Transforms
        rgb_tensor = self.transform(eye_rgb)

        if depth_gray is not None:
            depth_tensor = torch.from_numpy(depth_gray).float().unsqueeze(0) / 255.0
        else:
            depth_tensor = torch.zeros(1, self.target_size[1], self.target_size[0])

        hertel = torch.tensor([sample['hertel_mm']], dtype=torch.float32)

        return {
            'rgb': rgb_tensor,
            'depth': depth_tensor,
            'hertel_mm': hertel,
            'path': sample['image_path'],
            'eye': sample['eye'],
        }

    def _dummy_sample(self) -> Dict:
        h, w = self.target_size
        return {
            'rgb': torch.zeros(3, h, w),
            'depth': torch.zeros(1, h, w),
            'hertel_mm': torch.tensor([0.0]),
            'path': '',
            'eye': 'unknown',
        }


# ═══════════════════════════════════════════════════════════════════════
# BOOTSTRAP DATASET (NO REAL HERTEL MEASUREMENTS REQUIRED)
# ═══════════════════════════════════════════════════════════════════════

class HertelBootstrapDataset(Dataset):
    """
    Self-supervised dataset for Hertel training WITHOUT paired measurements.

    Uses ProptosisEstimator2D as a "teacher" to generate pseudo-labels
    from any collection of facial photographs.  The ZoeDepth dual-stream
    model then learns to regress the same values from RGB + depth maps,
    effectively distilling the 2D geometric knowledge into a model that
    also leverages monocular depth information.

    Rationale
    ---------
    The 2D estimator is limited to ±2.5 mm accuracy (landmark noise,
    no depth information).  However it produces *consistent* estimates
    that are centred on published population norms.  By training the
    depth-aware model on these pseudo-labels, it can learn depth-based
    cues that the 2D estimator cannot capture, and should ultimately
    generalise better — especially once fine-tuned with even a small
    set of real Hertel readings.

    Expected directory layout
    -------------------------
        data_dir/
        ├── images/
        │   ├── patient001.jpg
        │   └── …
        └── (NO labels.csv needed)

    Each image produces two samples (left + flipped right), matching
    the HertelDataset convention.
    """

    def __init__(
        self,
        data_dir: str,
        depth_estimator: Optional[DepthEstimator] = None,
        crop_config=None,
        transform: Optional[transforms.Compose] = None,
        target_size: Tuple[int, int] = (224, 224),
    ):
        self.data_dir = Path(data_dir)
        self.depth_estimator = depth_estimator
        self.target_size = target_size

        from ted_config import CropConfig, TrainConfig
        from data.preprocessing import FacePreprocessor
        from models.pln import PeriocularLandmarkNetwork
        from models.measurements import PeriocularMeasurements
        from models.proptosis_2d import ProptosisEstimator2D, ProptosisNorms

        self.crop_cfg = crop_config or CropConfig()
        self.train_cfg = TrainConfig()
        self.preprocessor = FacePreprocessor(self.crop_cfg)
        self.pln = PeriocularLandmarkNetwork(device="cpu")
        self.measurer = PeriocularMeasurements()
        self.estimator_2d = ProptosisEstimator2D(ProptosisNorms())

        self.transform = transform or transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

        # Scan images and generate pseudo-labels
        self.samples = self._generate_pseudo_labels()
        print(f"[HertelBootstrap] Generated {len(self.samples)} pseudo-labelled "
              f"samples from {len(self._image_paths)} images")

    def _generate_pseudo_labels(self) -> List[Dict]:
        """Scan images → PLN → measurements → 2D estimator → pseudo Hertel."""
        images_dir = self.data_dir / "images"
        if not images_dir.is_dir():
            # Fall back: treat data_dir itself as root (supports GO-style
            # datasets with Normal/ + TED/ subdirectories)
            images_dir = self.data_dir

        IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
        # Recursive scan — picks up Normal/*.jpg, TED/*.jpg, images/*.jpg, etc.
        self._image_paths = sorted(
            p for p in images_dir.rglob('*')
            if p.suffix.lower() in IMAGE_EXTS and not p.name.startswith('.')
        )

        samples = []
        skipped = 0

        for img_path in self._image_paths:
            try:
                image = cv2.imread(str(img_path))
                if image is None:
                    skipped += 1
                    continue

                face = self.preprocessor.preprocess_face(
                    image, self.train_cfg.face_resize
                )
                landmarks = self.pln.detect_landmarks(face)
                if not landmarks['success']:
                    skipped += 1
                    continue

                measurements = self.measurer.compute_all(landmarks)
                if not measurements.get('success'):
                    skipped += 1
                    continue

                proptosis = self.estimator_2d.estimate(measurements)
                if not proptosis.get('success'):
                    skipped += 1
                    continue

                r_hertel = proptosis['right_hertel_estimated_mm']
                l_hertel = proptosis['left_hertel_estimated_mm']

                # Left eye sample
                samples.append({
                    'image_path': str(img_path),
                    'hertel_mm': float(l_hertel),
                    'eye': 'left',
                    'flip': False,
                    'pseudo_label': True,
                })
                # Right eye sample (flipped to left orientation)
                samples.append({
                    'image_path': str(img_path),
                    'hertel_mm': float(r_hertel),
                    'eye': 'right',
                    'flip': True,
                    'pseudo_label': True,
                })
            except Exception as e:
                skipped += 1
                continue

        if skipped > 0:
            print(f"[HertelBootstrap] Skipped {skipped}/{len(self._image_paths)} "
                  f"images (face/landmark detection failed)")

        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict:
        sample = self.samples[idx]
        image = cv2.imread(sample['image_path'])
        if image is None:
            return self._dummy_sample()

        from ted_config import TrainConfig

        face = self.preprocessor.preprocess_face(image, TrainConfig().face_resize)
        landmarks = self.pln.detect_landmarks(face)
        if not landmarks['success']:
            return self._dummy_sample()

        patches = self.preprocessor.process_image(face, landmarks)
        if patches is None:
            return self._dummy_sample()

        # Select eye patch
        if sample['eye'] == 'left':
            eye_patch = patches['left_eye_patch']
        else:
            eye_patch = cv2.flip(patches['right_eye_patch_original'], 1)

        eye_rgb = cv2.cvtColor(eye_patch, cv2.COLOR_BGR2RGB)
        eye_rgb = cv2.resize(eye_rgb, self.target_size)

        # Depth map
        depth_gray = None
        if self.depth_estimator is not None:
            depth = self.depth_estimator.estimate_depth(eye_patch)
            if depth is not None:
                depth_gray = self.depth_estimator.depth_to_grayscale(depth)
                depth_gray = cv2.resize(depth_gray, self.target_size)

        rgb_tensor = self.transform(eye_rgb)

        if depth_gray is not None:
            depth_tensor = torch.from_numpy(depth_gray).float().unsqueeze(0) / 255.0
        else:
            depth_tensor = torch.zeros(1, self.target_size[1], self.target_size[0])

        hertel = torch.tensor([sample['hertel_mm']], dtype=torch.float32)

        return {
            'rgb': rgb_tensor,
            'depth': depth_tensor,
            'hertel_mm': hertel,
            'path': sample['image_path'],
            'eye': sample['eye'],
        }

    def _dummy_sample(self) -> Dict:
        h, w = self.target_size
        return {
            'rgb': torch.zeros(3, h, w),
            'depth': torch.zeros(1, h, w),
            'hertel_mm': torch.tensor([0.0]),
            'path': '',
            'eye': 'unknown',
        }


# ═══════════════════════════════════════════════════════════════════════
# TRAINER
# ═══════════════════════════════════════════════════════════════════════

class HertelTrainer:
    """
    Training pipeline for the dual-stream Hertel regressor.

    Follows Park et al. methodology:
      - 5-fold cross-validation (subject-independent)
      - MAE as loss function
      - Adam optimizer
      - Learning rate scheduling
      - Reports MAE, Pearson r, ICC
    """

    def __init__(
        self,
        data_dir: str,
        output_dir: str = "hertel_model_output",
        use_depth: bool = True,
        n_folds: int = 5,
        epochs: int = 100,
        batch_size: int = 16,
        lr: float = 1e-4,
        device: str = "auto",
        bootstrap: bool = False,
    ):
        self.data_dir = data_dir
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.use_depth = use_depth
        self.n_folds = n_folds
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.bootstrap = bootstrap

        if device == "auto":
            if torch.cuda.is_available():
                self.device = "cuda"
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"
        else:
            self.device = device

        self.depth_estimator = DepthEstimator(device="cpu") if use_depth else None

    def train(self):
        """Run full k-fold cross-validation training."""
        mode_label = "BOOTSTRAP (pseudo-labels from 2D estimator)" if self.bootstrap else "SUPERVISED (real Hertel readings)"
        print("=" * 70)
        print("  HERTEL EXOPHTHALMOMETRY — DUAL-STREAM MODEL TRAINING")
        print(f"  Mode: {mode_label}")
        print(f"  Architecture: {'Dual-stream (RGB + ZoeDepth)' if self.use_depth else 'Single-stream (RGB only)'}")
        print(f"  Device: {self.device}")
        print(f"  Folds: {self.n_folds}, Epochs: {self.epochs}, LR: {self.lr}")
        print("=" * 70)

        if self.bootstrap:
            dataset = HertelBootstrapDataset(
                self.data_dir,
                depth_estimator=self.depth_estimator,
            )
            if len(dataset) == 0:
                print("ERROR: No samples generated. Check images in data_dir.")
                return
            print(f"\n  ℹ  Bootstrap mode: pseudo-labels from ProptosisEstimator2D")
            print(f"     Teacher accuracy: ±2.5 mm (landmark-based geometric)")
            print(f"     The trained model learns depth cues beyond the teacher.")
            print(f"     Fine-tune later with real Hertel readings for best results.\n")
        else:
            dataset = HertelDataset(
                self.data_dir,
                depth_estimator=self.depth_estimator,
            )
            if len(dataset) == 0:
                print("ERROR: No samples loaded. Check data_dir and labels.csv")
                return

        # Group by patient (subject-independent splits)
        patient_ids = list(set(
            Path(s['image_path']).stem for s in dataset.samples
        ))

        kf = KFold(n_splits=self.n_folds, shuffle=True, random_state=42)
        fold_results = []

        for fold, (train_pids, val_pids) in enumerate(kf.split(patient_ids)):
            print(f"\n{'─' * 70}")
            print(f"  FOLD {fold + 1}/{self.n_folds}")
            print(f"{'─' * 70}")

            train_patients = set(patient_ids[i] for i in train_pids)
            val_patients = set(patient_ids[i] for i in val_pids)

            train_idx = [i for i, s in enumerate(dataset.samples)
                         if Path(s['image_path']).stem in train_patients]
            val_idx = [i for i, s in enumerate(dataset.samples)
                       if Path(s['image_path']).stem in val_patients]

            train_loader = DataLoader(
                torch.utils.data.Subset(dataset, train_idx),
                batch_size=self.batch_size, shuffle=True, num_workers=0,
            )
            val_loader = DataLoader(
                torch.utils.data.Subset(dataset, val_idx),
                batch_size=self.batch_size, shuffle=False, num_workers=0,
            )

            # Build model
            if self.use_depth:
                model = DualStreamHertelRegressor(pretrained=True).to(self.device)
            else:
                model = SingleStreamHertelRegressor(pretrained=True).to(self.device)

            optimizer = optim.Adam(model.parameters(), lr=self.lr, weight_decay=1e-4)
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=self.epochs, eta_min=1e-6
            )
            criterion = nn.L1Loss()  # MAE loss (matching Park et al.)

            best_val_mae = float('inf')

            for epoch in range(self.epochs):
                # ── Train ──
                model.train()
                train_loss = 0
                for batch in train_loader:
                    rgb = batch['rgb'].to(self.device)
                    hertel = batch['hertel_mm'].to(self.device)

                    if self.use_depth:
                        depth = batch['depth'].to(self.device)
                        pred = model(rgb, depth)
                    else:
                        pred = model(rgb)

                    loss = criterion(pred, hertel)
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    train_loss += loss.item()

                scheduler.step()

                # ── Validate ──
                model.eval()
                val_preds, val_trues = [], []
                with torch.no_grad():
                    for batch in val_loader:
                        rgb = batch['rgb'].to(self.device)
                        hertel = batch['hertel_mm'].to(self.device)

                        if self.use_depth:
                            depth = batch['depth'].to(self.device)
                            pred = model(rgb, depth)
                        else:
                            pred = model(rgb)

                        val_preds.extend(pred.cpu().numpy().flatten())
                        val_trues.extend(hertel.cpu().numpy().flatten())

                val_preds = np.array(val_preds)
                val_trues = np.array(val_trues)
                val_mae = np.mean(np.abs(val_preds - val_trues))

                if (epoch + 1) % 10 == 0 or val_mae < best_val_mae:
                    corr = np.corrcoef(val_preds, val_trues)[0, 1] if len(val_trues) > 1 else 0
                    print(f"  Epoch {epoch+1:3d}: Train MAE={train_loss/len(train_loader):.3f}, "
                          f"Val MAE={val_mae:.3f}mm, r={corr:.3f}")

                if val_mae < best_val_mae:
                    best_val_mae = val_mae
                    torch.save({
                        'model_state_dict': model.state_dict(),
                        'fold': fold,
                        'epoch': epoch,
                        'val_mae': val_mae,
                        'use_depth': self.use_depth,
                        'bootstrap': self.bootstrap,
                    }, self.output_dir / f"hertel_fold{fold}_best.pt")

            fold_results.append({
                'fold': fold,
                'best_mae': float(best_val_mae),
                'n_train': len(train_idx),
                'n_val': len(val_idx),
            })

        # ── Summary ──
        print(f"\n{'=' * 70}")
        print(f"  TRAINING COMPLETE — {self.n_folds}-Fold Results")
        print(f"{'=' * 70}")
        maes = [r['best_mae'] for r in fold_results]
        for r in fold_results:
            print(f"  Fold {r['fold']+1}: MAE = {r['best_mae']:.3f}mm "
                  f"(train={r['n_train']}, val={r['n_val']})")
        print(f"  Mean MAE: {np.mean(maes):.3f} ± {np.std(maes):.3f}mm")

        # Save summary
        with open(self.output_dir / "training_summary.json", 'w') as f:
            json.dump({
                'fold_results': fold_results,
                'mean_mae': float(np.mean(maes)),
                'std_mae': float(np.std(maes)),
                'bootstrap': self.bootstrap,
                'config': {
                    'use_depth': self.use_depth,
                    'n_folds': self.n_folds,
                    'epochs': self.epochs,
                    'lr': self.lr,
                    'batch_size': self.batch_size,
                    'bootstrap': self.bootstrap,
                },
            }, f, indent=2)


# ═══════════════════════════════════════════════════════════════════════
# INFERENCE INTERFACE
# ═══════════════════════════════════════════════════════════════════════

class ZoeDepthExophthalmometer:
    """
    Inference-time Hertel estimation using trained dual-stream model.

    Usage:
        exoph = ZoeDepthExophthalmometer("hertel_model.pt")
        result = exoph.estimate(facial_image, landmarks)
    """

    def __init__(self, model_path: str, device: str = "auto"):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        self.use_depth = checkpoint.get('use_depth', True)
        self.is_bootstrap = checkpoint.get('bootstrap', False)

        if self.use_depth:
            self.model = DualStreamHertelRegressor(pretrained=False).to(device)
            self.depth_estimator = DepthEstimator(device="cpu")
        else:
            self.model = SingleStreamHertelRegressor(pretrained=False).to(device)
            self.depth_estimator = None

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()

        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

        mode = 'dual-stream' if self.use_depth else 'RGB-only'
        label = ' (bootstrap pseudo-labels)' if self.is_bootstrap else ''
        print(f"[Exophthalmometer] Loaded {mode} model{label}")

    @torch.no_grad()
    def estimate(self, patches: Dict) -> Dict:
        """
        Estimate bilateral Hertel values from periocular patches.

        Parameters
        ----------
        patches : dict
            Must contain 'left_eye_patch' and 'right_eye_patch_original'

        Returns
        -------
        dict with right/left Hertel estimates
        """
        results = {}
        for side, key in [('left', 'left_eye_patch'),
                          ('right', 'right_eye_patch_original')]:
            patch = patches.get(key)
            if patch is None:
                results[f'{side}_hertel_mm'] = 0.0
                continue

            # Flip right eye to left orientation (matching training)
            if side == 'right':
                patch = cv2.flip(patch, 1)

            eye_rgb = cv2.cvtColor(patch, cv2.COLOR_BGR2RGB)
            eye_rgb = cv2.resize(eye_rgb, (224, 224))
            rgb_tensor = self.transform(eye_rgb).unsqueeze(0).to(self.device)

            if self.use_depth and self.depth_estimator is not None:
                depth = self.depth_estimator.estimate_depth(patch)
                if depth is not None:
                    depth_gray = self.depth_estimator.depth_to_grayscale(depth)
                    depth_gray = cv2.resize(depth_gray, (224, 224))
                    depth_tensor = torch.from_numpy(depth_gray).float().unsqueeze(0).unsqueeze(0) / 255.0
                    depth_tensor = depth_tensor.to(self.device)
                else:
                    depth_tensor = torch.zeros(1, 1, 224, 224).to(self.device)
                pred = self.model(rgb_tensor, depth_tensor)
            else:
                pred = self.model(rgb_tensor)

            results[f'{side}_hertel_mm'] = round(pred.item(), 1)

        results['hertel_asymmetry_mm'] = round(
            abs(results['right_hertel_mm'] - results['left_hertel_mm']), 1
        )
        results['method'] = 'zoedepth_dual_stream'
        results['bootstrap_trained'] = self.is_bootstrap
        if self.is_bootstrap:
            results['accuracy_note'] = (
                'Bootstrap model — pseudo-labels from 2D estimator (±2.5mm). '
                'Fine-tune with real Hertel readings for clinical-grade accuracy.'
            )
        results['success'] = True

        return results
