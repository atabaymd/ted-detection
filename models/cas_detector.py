"""
CAS Inflammatory Sign Detection Module.

Detects five Clinical Activity Score (CAS) inflammatory signs from
facial photographs:
  1. RE — Redness of Eyelids
  2. RC — Redness of Conjunctiva
  3. SE — Swelling of Eyelids
  4. IC — Inflammation of Caruncle / Plica
  5. CE — Conjunctival Edema

Architecture informed by:
  - Oh et al. (Comput Ind Eng 2025;203:111024) — TAOD-Net:
    Two-stage learning strategy with combined loss, domain-knowledge
    ROI cropping, ViT backbone.  Code: github.com/yongkyung-oh/TAOD-Net
  - Han et al. (Front Cell Dev Biol 2025;13:1609231) — TBRM-Net:
    Dual-branch feature fusion for structure-specific inflammation
    classification; semantic segmentation for quantitative assessment.

Key adaptations for our TED Detector pipeline:
  - Uses our PLN (periocular landmark network) landmarks instead of
    Dlib 68-point detector for ROI cropping
  - Three sign-specific ROIs derived from landmarks:
      Periocular region  → RE, SE  (eyelid signs)
      Palpebral fissure  → RC, CE  (conjunctival signs)
      Medial fissure     → IC      (caruncle/plica)
  - Supports ViT-Small and ResNet-18 backbones (configurable)
  - Two-stage training: pretrain multi-label → fine-tune combined loss
  - Produces per-sign probabilities + estimated CAS total (0–5)
"""

import numpy as np
import cv2
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from pathlib import Path

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import Dataset, DataLoader
    from torchvision import transforms
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False

try:
    import timm
    _TIMM_AVAILABLE = True
except ImportError:
    _TIMM_AVAILABLE = False

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):
        return iterable

try:
    from PIL import Image
    _PIL_AVAILABLE = True
except ImportError:
    _PIL_AVAILABLE = False


# ─────────────────────────────────────────────────────────────
# 1.  CAS SIGN DEFINITIONS AND ROI MAPPING
# ─────────────────────────────────────────────────────────────

CAS_SIGNS = ['RE', 'RC', 'SE', 'IC', 'CE']
CAS_SIGN_NAMES = {
    'RE': 'Redness of Eyelids',
    'RC': 'Redness of Conjunctiva',
    'SE': 'Swelling of Eyelids',
    'IC': 'Inflammation of Caruncle/Plica',
    'CE': 'Conjunctival Edema',
}

# Maps each CAS sign to the ROI type used for classification.
# Following TAOD-Net (Oh et al. 2025) domain-knowledge mapping:
#   Periocular region  → RE, SE
#   Palpebral fissure  → RC, CE
#   Medial palpebral   → IC
SIGN_TO_ROI = {
    'RE': 'periocular',
    'RC': 'palpebral_fissure',
    'SE': 'periocular',
    'IC': 'medial_fissure',
    'CE': 'palpebral_fissure',
}

# Optimal lambda values from TAOD-Net Table 7 (with domain cropping)
# λ balances multi-label loss (inter-sign correlations) vs binary loss
# (sign-specific optimization) in the combined loss L(C)
OPTIMAL_LAMBDA = {
    'RE': 0.0,   # Pure binary — RE benefits from dedicated focus
    'RC': 0.3,   # Mostly binary with some multi-label context
    'SE': 1.0,   # Pure multi-label — SE correlates strongly with others
    'IC': 0.7,   # Mostly multi-label (IC often co-occurs with RC, CE)
    'CE': 1.0,   # Pure multi-label — CE highly correlated with other signs
}


# ─────────────────────────────────────────────────────────────
# 2.  ROI CROPPING FROM PLN LANDMARKS
# ─────────────────────────────────────────────────────────────

@dataclass
class ROICropConfig:
    """Configuration for ROI cropping from PLN landmarks.

    The PLN returns a dict containing:
      - left_eye_pts / right_eye_pts  (6 or 8 points around eye contour)
      - left_brow_pts / right_brow_pts
      - left_eye_center / right_eye_center
      - left_dhalf / right_dhalf  (half inter-canthus distance)

    We define three ROI types matching TAOD-Net:
      periocular:       Enlarged region around the eye (eyelid signs)
      palpebral_fissure: Tight crop of the eye opening (conjunctival signs)
      medial_fissure:   Inner canthus / caruncle region
    """
    # Periocular ROI — includes upper/lower lids + brow
    periocular_x_mult: float = 3.5    # ← half-width = mult × dhalf
    periocular_top_mult: float = 3.5   # ← includes brow
    periocular_bot_mult: float = 3.0   # ← includes lower lid fold

    # Palpebral fissure ROI — tight eye opening
    fissure_x_mult: float = 2.8
    fissure_top_mult: float = 1.5
    fissure_bot_mult: float = 1.5

    # Medial fissure ROI — caruncle/plica region
    medial_x_inner_mult: float = 1.5   # ← toward nose
    medial_x_outer_mult: float = 0.8   # ← small lateral extent
    medial_top_mult: float = 1.5
    medial_bot_mult: float = 1.5

    # Output crop size (matches ViT input)
    crop_size: Tuple[int, int] = (224, 224)


def crop_roi(
    image: np.ndarray,
    eye_center: np.ndarray,
    dhalf: float,
    roi_type: str,
    inner_canthus: Optional[np.ndarray] = None,
    cfg: ROICropConfig = None,
) -> np.ndarray:
    """Crop a region of interest from a facial image.

    Args:
        image:         Face image (BGR, 450×450 after preprocessing)
        eye_center:    (x, y) center of the eye
        dhalf:         Half inter-canthus distance (scaling reference)
        roi_type:      'periocular', 'palpebral_fissure', or 'medial_fissure'
        inner_canthus: (x, y) of inner canthus (needed for medial ROI)
        cfg:           ROI crop configuration

    Returns:
        Cropped and resized ROI image (H, W, 3)
    """
    if cfg is None:
        cfg = ROICropConfig()

    h_img, w_img = image.shape[:2]
    cx, cy = int(eye_center[0]), int(eye_center[1])

    if roi_type == 'periocular':
        x1 = max(0, int(cx - cfg.periocular_x_mult * dhalf))
        x2 = min(w_img, int(cx + cfg.periocular_x_mult * dhalf))
        y1 = max(0, int(cy - cfg.periocular_top_mult * dhalf))
        y2 = min(h_img, int(cy + cfg.periocular_bot_mult * dhalf))

    elif roi_type == 'palpebral_fissure':
        x1 = max(0, int(cx - cfg.fissure_x_mult * dhalf))
        x2 = min(w_img, int(cx + cfg.fissure_x_mult * dhalf))
        y1 = max(0, int(cy - cfg.fissure_top_mult * dhalf))
        y2 = min(h_img, int(cy + cfg.fissure_bot_mult * dhalf))

    elif roi_type == 'medial_fissure':
        if inner_canthus is not None:
            mcx, mcy = int(inner_canthus[0]), int(inner_canthus[1])
        else:
            # Approximate: inner canthus is ~dhalf nasal to eye center
            mcx = int(cx + dhalf * 0.8)  # toward midline
            mcy = cy
        x1 = max(0, int(mcx - cfg.medial_x_inner_mult * dhalf))
        x2 = min(w_img, int(mcx + cfg.medial_x_outer_mult * dhalf))
        y1 = max(0, int(mcy - cfg.medial_top_mult * dhalf))
        y2 = min(h_img, int(mcy + cfg.medial_bot_mult * dhalf))

    else:
        raise ValueError(f"Unknown roi_type: {roi_type}")

    # Safety: ensure non-degenerate crop
    if x2 <= x1 or y2 <= y1:
        return np.zeros((*cfg.crop_size, 3), dtype=np.uint8)

    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        return np.zeros((*cfg.crop_size, 3), dtype=np.uint8)

    return cv2.resize(crop, cfg.crop_size)


def extract_all_rois(
    image: np.ndarray,
    landmarks: dict,
    cfg: ROICropConfig = None,
) -> Dict[str, Dict[str, np.ndarray]]:
    """Extract all CAS-relevant ROIs for both eyes.

    Returns:
        {
          'left':  {'periocular': img, 'palpebral_fissure': img, 'medial_fissure': img},
          'right': {'periocular': img, 'palpebral_fissure': img, 'medial_fissure': img},
        }
    """
    if cfg is None:
        cfg = ROICropConfig()

    if not landmarks.get('success'):
        return {}

    rois = {}
    for side in ['left', 'right']:
        center = landmarks[f'{side}_eye_center']
        dhalf = landmarks[f'{side}_dhalf']

        # Get inner canthus for medial ROI
        eye_pts = landmarks.get(f'{side}_eye_pts')
        inner_canthus = None
        if eye_pts is not None and len(eye_pts) >= 6:
            if side == 'left':
                # For left eye, inner canthus is the rightmost point
                inner_canthus = eye_pts[np.argmax(eye_pts[:, 0])]
            else:
                # For right eye, inner canthus is the leftmost point
                inner_canthus = eye_pts[np.argmin(eye_pts[:, 0])]

        side_rois = {}
        for roi_type in ['periocular', 'palpebral_fissure', 'medial_fissure']:
            side_rois[roi_type] = crop_roi(
                image, center, dhalf, roi_type, inner_canthus, cfg
            )
        rois[side] = side_rois

    return rois


# ─────────────────────────────────────────────────────────────
# 3.  SIGN-SPECIFIC CLASSIFICATION MODEL
# ─────────────────────────────────────────────────────────────

if _TORCH_AVAILABLE:

    class CASSignModel(nn.Module):
        """Single CAS sign classifier.

        Architecture follows TAOD-Net: backbone feature extractor + FC head.
        The backbone is pretrained (ImageNet) and the FC head is trainable.

        In the two-stage strategy:
          Stage 1 (pretrain):  All parameters trainable, multi-label loss
          Stage 2 (fine-tune): Backbone frozen, FC head trainable, combined loss
        """

        BACKBONES = {
            'vit_small':  ('vit_small_patch16_224', 384),
            'vit_base':   ('vit_base_patch16_224',  768),
            'resnet18':   ('resnet18', 512),
            'resnet50':   ('resnet50', 2048),
        }

        def __init__(
            self,
            setting: str = 'multi',
            backbone: str = 'vit_small',
            hidden_dim: int = 256,
            dropout: float = 0.5,
            num_classes: int = 5,
        ):
            super().__init__()
            self.setting = setting
            self.backbone_name = backbone

            model_name, feat_dim = self.BACKBONES[backbone]
            self.feat_dim = feat_dim

            # Target output dimension
            if setting in ('multi', 'combined', 'adaptive'):
                target_num = num_classes  # 5 CAS signs
            else:
                target_num = 1  # Binary for single sign

            # Backbone (pretrained)
            self.backbone = timm.create_model(model_name, pretrained=True)
            if 'vit' in backbone:
                self.backbone.head = nn.Identity()
            else:
                self.backbone.fc = nn.Identity()

            # Batch normalization on input
            self.input_bn = nn.BatchNorm2d(3)

            # Classification head (following TAOD-Net architecture)
            self.fc = nn.Sequential(
                nn.Linear(feat_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.LeakyReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, target_num),
            )
            self._init_fc()

        def _init_fc(self):
            """Xavier initialization for FC head (TAOD-Net convention)."""
            for m in self.fc.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    if m.bias is not None:
                        m.bias.data.fill_(0.01)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = self.input_bn(x.float())
            features = self.backbone(x)
            return self.fc(features)

        def freeze_backbone(self):
            """Freeze backbone for Stage 2 fine-tuning."""
            for param in self.backbone.parameters():
                param.requires_grad = False
            for param in self.input_bn.parameters():
                param.requires_grad = False

        def unfreeze_backbone(self):
            """Unfreeze backbone (for Stage 1 or full training)."""
            for param in self.backbone.parameters():
                param.requires_grad = True
            for param in self.input_bn.parameters():
                param.requires_grad = True


    # ─────────────────────────────────────────────────────────
    # 4.  COMBINED LOSS FUNCTION
    # ─────────────────────────────────────────────────────────

    class CombinedCASLoss(nn.Module):
        """Combined loss L(C) from TAOD-Net Eq. (2):

            L(C)_j = λ · L(M)(x, Y) + (1 - λ) · L(B)_j(x, y_j)

        where:
          L(M) = multi-label BCE loss (captures inter-sign correlations)
          L(B)_j = binary BCE loss for sign j (optimizes sign-specific boundary)
          λ ∈ [0, 1] = balancing parameter

        This combined loss captures label dependencies (e.g., P(RC|RE)=0.462)
        while still allowing sign-specific optimization.
        """

        def __init__(self, lamda: float = 0.5, sign_idx: int = 0):
            super().__init__()
            self.lamda = lamda
            self.sign_idx = sign_idx
            self.bce_multi = nn.BCEWithLogitsLoss(reduction='mean')
            self.bce_binary = nn.BCEWithLogitsLoss(reduction='mean')

        def forward(
            self,
            logits: torch.Tensor,     # (B, 5) multi-label output
            labels: torch.Tensor,     # (B, 5) multi-label ground truth
        ) -> torch.Tensor:

            loss_multi = self.bce_multi(logits, labels)
            loss_binary = self.bce_binary(
                logits[:, self.sign_idx],
                labels[:, self.sign_idx],
            )

            return self.lamda * loss_multi + (1 - self.lamda) * loss_binary


    # ─────────────────────────────────────────────────────────
    # 5.  CAS DATASET
    # ─────────────────────────────────────────────────────────

    class CASDataset(Dataset):
        """Dataset for CAS inflammatory sign training.

        Expected data structure:
          data_dir/
            images/
              P001.jpg
              P002.jpg
              ...
            cas_labels.csv

        cas_labels.csv columns:
          filename, RE_left, RC_left, SE_left, IC_left, CE_left,
                    RE_right, RC_right, SE_right, IC_right, CE_right

        Each image generates TWO samples (left eye, right eye).
        Right eye is flipped to left orientation (following TAOD-Net).
        """

        def __init__(
            self,
            data_dir: str,
            roi_type: str = 'periocular',
            transform=None,
            landmarks_dict: Optional[dict] = None,
        ):
            import pandas as pd

            self.data_dir = Path(data_dir)
            self.roi_type = roi_type
            self.transform = transform
            self.landmarks_dict = landmarks_dict or {}

            # Load labels
            labels_df = pd.read_csv(self.data_dir / 'cas_labels.csv')
            self.samples = []

            for _, row in labels_df.iterrows():
                fname = row['filename']
                # Left eye sample
                left_labels = [
                    row.get('RE_left', 0), row.get('RC_left', 0),
                    row.get('SE_left', 0), row.get('IC_left', 0),
                    row.get('CE_left', 0),
                ]
                self.samples.append((fname, 'left', left_labels))

                # Right eye sample (will be flipped)
                right_labels = [
                    row.get('RE_right', 0), row.get('RC_right', 0),
                    row.get('SE_right', 0), row.get('IC_right', 0),
                    row.get('CE_right', 0),
                ]
                self.samples.append((fname, 'right', right_labels))

            self.roi_cfg = ROICropConfig()

        def __len__(self):
            return len(self.samples)

        def __getitem__(self, idx):
            fname, side, labels = self.samples[idx]
            img_path = self.data_dir / 'images' / fname

            image = cv2.imread(str(img_path))
            if image is None:
                # Return zero image
                img_tensor = torch.zeros(3, 224, 224)
                return {'img': img_tensor, 'label': torch.FloatTensor(labels)}

            # Get landmarks (precomputed or detect on the fly)
            landmarks = self.landmarks_dict.get(fname)

            if landmarks and landmarks.get('success'):
                roi = crop_roi(
                    image,
                    landmarks[f'{side}_eye_center'],
                    landmarks[f'{side}_dhalf'],
                    self.roi_type,
                    cfg=self.roi_cfg,
                )
            else:
                # Fallback: center crop
                h, w = image.shape[:2]
                s = min(h, w) // 3
                cy, cx = h // 2, w // 2
                roi = image[cy-s:cy+s, cx-s:cx+s]
                roi = cv2.resize(roi, self.roi_cfg.crop_size)

            # Flip right eye to left orientation
            if side == 'right':
                roi = cv2.flip(roi, 1)

            # Convert to PIL for transforms
            roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(roi_rgb)

            if self.transform:
                img_tensor = self.transform(pil_img)
            else:
                img_tensor = transforms.ToTensor()(pil_img)

            return {
                'img': img_tensor,
                'label': torch.FloatTensor(labels),
            }


    # ─────────────────────────────────────────────────────────
    # 6.  TWO-STAGE TRAINER
    # ─────────────────────────────────────────────────────────

    class CASTrainer:
        """Two-stage training pipeline following TAOD-Net Algorithm 1.

        Stage 1 — Pretraining:
          For each ROI type, train a multi-label model with L(M) loss.
          All backbone + FC parameters are trainable.
          This learns dataset representation and inter-sign correlations.

        Stage 2 — Fine-tuning:
          For each sign j, freeze backbone, tune FC head with L(C):
            L(C)_j = λ_j · L(M) + (1 - λ_j) · L(B)_j
          Optimal λ_j varies per sign (see OPTIMAL_LAMBDA above).

        Usage:
            trainer = CASTrainer(data_dir='cas_data/', backbone='vit_small')
            trainer.train()
        """

        def __init__(
            self,
            data_dir: str,
            output_dir: str = 'cas_model_output',
            backbone: str = 'vit_small',
            signs: Optional[List[str]] = None,
            loss_type: str = 'combined',
            stage1_epochs: int = 50,
            stage2_epochs: int = 50,
            epochs_stage1: int = None,
            epochs_stage2: int = None,
            batch_size: int = 64,
            lr_stage1: float = 1e-3,
            lr_stage2: float = 1e-3,
            n_folds: int = 5,
            device: str = 'cuda',
        ):
            # Validate optional dependencies are available
            if not _TIMM_AVAILABLE:
                raise ImportError(
                    "CASTrainer requires 'timm'. Install it with: pip install timm"
                )
            if not _PIL_AVAILABLE:
                raise ImportError(
                    "CASTrainer requires 'Pillow'. Install it with: pip install Pillow"
                )

            self.data_dir = Path(data_dir)
            self.output_dir = Path(output_dir)
            self.output_dir.mkdir(parents=True, exist_ok=True)

            # Which CAS signs to train (default: all 5)
            self.signs = signs if signs is not None else list(CAS_SIGNS)

            # Loss type: 'combined' (TAOD-Net L(C)), 'binary', or 'multilabel'
            self.loss_type = loss_type

            self.backbone = backbone
            # Support both naming conventions (GUI uses stage1_epochs, internal uses epochs_stage1)
            self.epochs_stage1 = epochs_stage1 if epochs_stage1 is not None else stage1_epochs
            self.epochs_stage2 = epochs_stage2 if epochs_stage2 is not None else stage2_epochs
            self.batch_size = batch_size
            self.lr_stage1 = lr_stage1
            self.lr_stage2 = lr_stage2
            self.n_folds = n_folds

            if device == 'cuda' and torch.cuda.is_available():
                self.device = torch.device('cuda')
            elif device == 'mps' and hasattr(torch.backends, 'mps'):
                self.device = torch.device('mps')
            else:
                self.device = torch.device('cpu')

            # Standard transforms (following TAOD-Net)
            self.train_transform = transforms.Compose([
                transforms.Resize((256, 256)),
                transforms.RandomCrop((224, 224)),
                transforms.ColorJitter(
                    brightness=0.01, contrast=0.01,
                    saturation=0.01, hue=0.01
                ),
                transforms.ToTensor(),
                transforms.Normalize(
                    [0.485, 0.456, 0.406],
                    [0.229, 0.224, 0.225]
                ),
            ])
            self.val_transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(
                    [0.485, 0.456, 0.406],
                    [0.229, 0.224, 0.225]
                ),
            ])

        def train(self):
            """Execute full two-stage training for selected CAS signs."""
            results = {}

            # Group signs by ROI type to share Stage 1 pretrained weights
            roi_groups = {}
            for sign in self.signs:
                roi = SIGN_TO_ROI[sign]
                if roi not in roi_groups:
                    roi_groups[roi] = []
                roi_groups[roi].append(sign)

            # Stage 1: Pretrain one model per ROI type
            pretrained_weights = {}
            for roi_type, signs in roi_groups.items():
                print(f"\n{'='*60}")
                print(f"  STAGE 1 — Pretraining for ROI: {roi_type}")
                print(f"  Signs: {signs}")
                print(f"{'='*60}")

                model = CASSignModel(
                    setting='multi',
                    backbone=self.backbone,
                    num_classes=5,
                ).to(self.device)

                dataset = CASDataset(
                    str(self.data_dir),
                    roi_type=roi_type,
                    transform=self.train_transform,
                )
                loader = DataLoader(
                    dataset,
                    batch_size=self.batch_size,
                    shuffle=True,
                    drop_last=False,
                    num_workers=0,
                )

                optimizer = optim.Adam(
                    model.parameters(),
                    lr=self.lr_stage1,
                    weight_decay=1e-5,
                )
                criterion = nn.BCEWithLogitsLoss(reduction='mean')
                scheduler = optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=10, eta_min=1e-5
                )

                for epoch in range(self.epochs_stage1):
                    model.train()
                    epoch_loss = 0.0
                    n_batches = 0

                    for batch in loader:
                        x = batch['img'].to(self.device)
                        y = batch['label'].to(self.device)

                        optimizer.zero_grad()
                        logits = model(x)
                        loss = criterion(logits, y)
                        loss.backward()
                        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        optimizer.step()

                        epoch_loss += loss.item()
                        n_batches += 1

                    scheduler.step()

                    if (epoch + 1) % 10 == 0:
                        avg_loss = epoch_loss / max(n_batches, 1)
                        print(f"  [Stage1 {roi_type}] Epoch {epoch+1}: "
                              f"loss={avg_loss:.4f}")

                # Save pretrained backbone weights
                pretrained_weights[roi_type] = {
                    k: v.clone() for k, v in model.state_dict().items()
                }
                torch.save(
                    model.state_dict(),
                    self.output_dir / f'pretrained_{roi_type}.pt',
                )

            # Stage 2: Fine-tune per sign with combined loss
            for sign_idx, sign in enumerate(self.signs):
                roi_type = SIGN_TO_ROI[sign]
                lamda = OPTIMAL_LAMBDA[sign]

                print(f"\n{'='*60}")
                print(f"  STAGE 2 — Fine-tuning sign: {sign} "
                      f"({CAS_SIGN_NAMES[sign]})")
                print(f"  ROI: {roi_type}, λ={lamda}")
                print(f"{'='*60}")

                # Initialize from Stage 1 pretrained weights
                model = CASSignModel(
                    setting='multi',
                    backbone=self.backbone,
                    num_classes=5,
                ).to(self.device)
                model.load_state_dict(
                    pretrained_weights[roi_type], strict=False
                )

                # Freeze backbone, train only FC head
                model.freeze_backbone()

                dataset = CASDataset(
                    str(self.data_dir),
                    roi_type=roi_type,
                    transform=self.train_transform,
                )
                loader = DataLoader(
                    dataset,
                    batch_size=self.batch_size,
                    shuffle=True,
                    drop_last=False,
                    num_workers=0,
                )

                # FC-only optimizer
                optimizer = optim.Adam(
                    model.fc.parameters(),
                    lr=self.lr_stage2,
                    weight_decay=1e-5,
                )

                # Select loss based on loss_type setting
                if self.loss_type == 'binary':
                    criterion = CombinedCASLoss(
                        lamda=0.0, sign_idx=sign_idx
                    )
                elif self.loss_type == 'multilabel':
                    criterion = CombinedCASLoss(
                        lamda=1.0, sign_idx=sign_idx
                    )
                else:  # 'combined' — use optimal per-sign lambda
                    criterion = CombinedCASLoss(
                        lamda=lamda, sign_idx=sign_idx
                    )
                scheduler = optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=10, eta_min=1e-5
                )

                best_loss = float('inf')
                best_state = None

                for epoch in range(self.epochs_stage2):
                    model.train()
                    epoch_loss = 0.0
                    n_batches = 0

                    for batch in loader:
                        x = batch['img'].to(self.device)
                        y = batch['label'].to(self.device)

                        optimizer.zero_grad()
                        logits = model(x)
                        loss = criterion(logits, y)
                        loss.backward()
                        nn.utils.clip_grad_norm_(model.fc.parameters(), 1.0)
                        optimizer.step()

                        epoch_loss += loss.item()
                        n_batches += 1

                    scheduler.step()
                    avg_loss = epoch_loss / max(n_batches, 1)

                    if avg_loss < best_loss:
                        best_loss = avg_loss
                        best_state = {
                            k: v.clone() for k, v in model.state_dict().items()
                        }

                    if (epoch + 1) % 10 == 0:
                        print(f"  [Stage2 {sign}] Epoch {epoch+1}: "
                              f"loss={avg_loss:.4f} (best={best_loss:.4f})")

                # Save best model for this sign
                if best_state:
                    model.load_state_dict(best_state)
                save_path = self.output_dir / f'cas_{sign}_best.pt'
                torch.save({
                    'state_dict': model.state_dict(),
                    'sign': sign,
                    'sign_idx': sign_idx,
                    'roi_type': roi_type,
                    'backbone': self.backbone,
                    'lamda': lamda,
                    'best_loss': best_loss,
                }, save_path)
                print(f"  Saved: {save_path}")

                results[sign] = {'best_loss': best_loss, 'lamda': lamda}

            # Save training summary
            import json
            summary = {
                'backbone': self.backbone,
                'epochs_stage1': self.epochs_stage1,
                'epochs_stage2': self.epochs_stage2,
                'signs': results,
            }
            with open(self.output_dir / 'training_summary.json', 'w') as f:
                json.dump(summary, f, indent=2, default=str)

            print(f"\n{'='*60}")
            print(f"  Training complete. Models saved to {self.output_dir}")
            print(f"{'='*60}")

            return results


    # ─────────────────────────────────────────────────────────
    # 7.  INFERENCE: CAS COMPONENT ESTIMATOR
    # ─────────────────────────────────────────────────────────

    class CASEstimator:
        """Estimate CAS inflammatory sign probabilities from facial image.

        Loads 5 trained sign-specific models and produces:
          - Per-sign probability [0, 1]
          - Per-sign binary prediction (threshold 0.5)
          - Estimated CAS total (0–5, counting positive signs)

        If no trained models are available, returns None to indicate
        that CAS estimation is not yet functional.
        """

        def __init__(
            self,
            model_dir: str,
            device: str = 'cuda',
            backbone: str = 'vit_small',
        ):
            if not _PIL_AVAILABLE:
                raise ImportError(
                    "CASEstimator requires 'Pillow'. Install it with: pip install Pillow"
                )
            if not _TIMM_AVAILABLE:
                raise ImportError(
                    "CASEstimator requires 'timm'. Install it with: pip install timm"
                )

            self.model_dir = Path(model_dir)
            self.device = self._resolve_device(device)
            self.backbone = backbone
            self.models = {}
            self.available = False

            self.val_transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(
                    [0.485, 0.456, 0.406],
                    [0.229, 0.224, 0.225]
                ),
            ])
            self.roi_cfg = ROICropConfig()

            # Attempt to load all 5 sign models
            loaded = 0
            for sign_idx, sign in enumerate(CAS_SIGNS):
                ckpt_path = self.model_dir / f'cas_{sign}_best.pt'
                if ckpt_path.exists():
                    try:
                        ckpt = torch.load(
                            str(ckpt_path),
                            map_location=self.device,
                            weights_only=False,
                        )
                        bb = ckpt.get('backbone', backbone)
                        model = CASSignModel(
                            setting='multi', backbone=bb, num_classes=5,
                        )
                        model.load_state_dict(ckpt['state_dict'])
                        model.to(self.device)
                        model.eval()
                        self.models[sign] = {
                            'model': model,
                            'sign_idx': sign_idx,
                            'roi_type': ckpt.get('roi_type', SIGN_TO_ROI[sign]),
                        }
                        loaded += 1
                    except Exception as e:
                        print(f"[CAS] Failed to load {sign} model: {e}")

            if loaded == 5:
                self.available = True
                print(f"[CAS] All 5 sign models loaded from {model_dir}")
            elif loaded > 0:
                print(f"[CAS] Partial load: {loaded}/5 sign models")
            else:
                print(f"[CAS] No trained models found in {model_dir}")

        @staticmethod
        def _resolve_device(device: str):
            if device == 'cuda' and torch.cuda.is_available():
                return torch.device('cuda')
            elif device == 'mps' and hasattr(torch.backends, 'mps'):
                return torch.device('mps')
            return torch.device('cpu')

        @torch.no_grad()
        def estimate(
            self,
            image: np.ndarray,
            landmarks: dict,
        ) -> Optional[Dict]:
            """Estimate CAS signs from a facial image.

            Args:
                image:     Face image (BGR)
                landmarks: PLN landmark dict

            Returns:
                Dict with per-sign probabilities and total CAS, or None
            """
            if not self.available:
                return None

            if not landmarks.get('success'):
                return None

            # Extract all ROIs
            rois = extract_all_rois(image, landmarks, self.roi_cfg)
            if not rois:
                return None

            sign_results = {}
            total_cas = 0

            for sign in CAS_SIGNS:
                info = self.models.get(sign)
                if not info:
                    continue

                model = info['model']
                sign_idx = info['sign_idx']
                roi_type = info['roi_type']

                # Get ROI for both eyes
                probs = []
                for side in ['left', 'right']:
                    roi_img = rois.get(side, {}).get(roi_type)
                    if roi_img is None:
                        continue

                    # Flip right eye to left orientation
                    if side == 'right':
                        roi_img = cv2.flip(roi_img, 1)

                    # Transform
                    rgb = cv2.cvtColor(roi_img, cv2.COLOR_BGR2RGB)
                    pil_img = Image.fromarray(rgb)
                    tensor = self.val_transform(pil_img).unsqueeze(0)
                    tensor = tensor.to(self.device)

                    logits = model(tensor)
                    prob = torch.sigmoid(logits[0, sign_idx]).item()
                    probs.append(prob)

                # Patient-level: positive if at least one eye positive
                # Use max probability (following TAOD-Net patient-level logic)
                if probs:
                    max_prob = max(probs)
                    is_positive = max_prob >= 0.5
                    if is_positive:
                        total_cas += 1

                    sign_results[sign] = {
                        'probability': round(max_prob, 3),
                        'positive': is_positive,
                        'left_prob': round(probs[0], 3) if len(probs) > 0 else None,
                        'right_prob': round(probs[1], 3) if len(probs) > 1 else None,
                    }

            return {
                'success': True,
                'method': 'cas_taodnet',
                'signs': sign_results,
                'estimated_cas_total': total_cas,
                'cas_active': total_cas >= 3,  # CAS ≥ 3 = active TAO
                'num_signs_detected': len(sign_results),
            }

        @torch.no_grad()
        def estimate_with_seg_rois(
            self,
            seg_rois: Dict[str, Dict[str, np.ndarray]],
        ) -> Optional[Dict]:
            """Estimate CAS signs using segmentation-based structure ROIs.

            Instead of rectangular landmark-based crops, uses anatomically
            precise ROIs from the ocular segmentation model (Han et al.
            Module VI).  This removes background noise and provides
            structure-specific inputs for inflammation classification.

            Segmentation ROI → CAS sign mapping:
              eyelid       → RE (lid redness),  SE (lid swelling)
              conjunctival → RC (conj. redness), CE (conj. edema)
              caruncle     → IC (caruncle inflammation)

            Args:
                seg_rois: {
                    'left':  {'eyelid': img, 'conjunctival': img, 'caruncle': img},
                    'right': {'eyelid': img, 'conjunctival': img, 'caruncle': img},
                }

            Returns:
                Dict with per-sign probabilities and total CAS, or None
            """
            if not self.available:
                return None

            # Map segmentation ROI names to CAS signs
            SEG_ROI_FOR_SIGN = {
                'RE': 'eyelid',
                'RC': 'conjunctival',
                'SE': 'eyelid',
                'IC': 'caruncle',
                'CE': 'conjunctival',
            }

            sign_results = {}
            total_cas = 0

            for sign in CAS_SIGNS:
                info = self.models.get(sign)
                if not info:
                    continue

                model = info['model']
                sign_idx = info['sign_idx']
                seg_roi_name = SEG_ROI_FOR_SIGN[sign]

                probs = []
                for side in ['left', 'right']:
                    roi_img = seg_rois.get(side, {}).get(seg_roi_name)
                    if roi_img is None or roi_img.sum() == 0:
                        continue

                    # Flip right eye to left orientation (match training)
                    if side == 'right':
                        roi_img = cv2.flip(roi_img, 1)

                    rgb = cv2.cvtColor(roi_img, cv2.COLOR_BGR2RGB)
                    pil_img = Image.fromarray(rgb)
                    tensor = self.val_transform(pil_img).unsqueeze(0)
                    tensor = tensor.to(self.device)

                    logits = model(tensor)
                    prob = torch.sigmoid(logits[0, sign_idx]).item()
                    probs.append(prob)

                if probs:
                    max_prob = max(probs)
                    is_positive = max_prob >= 0.5
                    if is_positive:
                        total_cas += 1

                    sign_results[sign] = {
                        'probability': round(max_prob, 3),
                        'positive': is_positive,
                        'left_prob': round(probs[0], 3) if len(probs) > 0 else None,
                        'right_prob': round(probs[1], 3) if len(probs) > 1 else None,
                    }

            return {
                'success': True,
                'method': 'cas_taodnet_seg_roi',
                'signs': sign_results,
                'estimated_cas_total': total_cas,
                'cas_active': total_cas >= 3,
                'num_signs_detected': len(sign_results),
            }


# ─────────────────────────────────────────────────────────────
# 8.  SUMMARY REPORT FORMATTER
# ─────────────────────────────────────────────────────────────

def format_cas_report(result: Optional[Dict]) -> str:
    """Format CAS estimation result as a text report section."""
    if not result or not result.get('success'):
        return "  CAS INFLAMMATORY SIGNS: Not available (no trained model)"

    lines = []
    lines.append("  CAS INFLAMMATORY SIGN ASSESSMENT")
    lines.append("  " + "─" * 52)
    lines.append(f"    {'Sign':35s}  {'Prob':>6s}  {'Status':>8s}")
    lines.append("    " + "─" * 52)

    for sign in CAS_SIGNS:
        info = result['signs'].get(sign, {})
        name = CAS_SIGN_NAMES[sign]
        prob = info.get('probability', 0)
        positive = info.get('positive', False)
        status = "⚠ PRESENT" if positive else "Absent"
        bar = "█" * int(prob * 20)
        lines.append(f"    {name:35s}  {prob:5.1%}  {status:>8s}  {bar}")

    lines.append("    " + "─" * 52)
    total = result.get('estimated_cas_total', 0)
    active = result.get('cas_active', False)
    lines.append(f"    Estimated CAS total:  {total}/5")
    if active:
        lines.append(f"    ⚠ CAS ≥ 3 → ACTIVE TAO (immunosuppressive therapy "
                     f"may be indicated)")
    else:
        lines.append(f"    CAS < 3 → Inactive TAO")

    lines.append("")
    lines.append("    Note: CAS components assessed from facial photograph only.")
    lines.append("    Two subjective symptoms (retrobulbar pain, gaze pain)")
    lines.append("    are NOT captured; full CAS is 0-7 (2 symptoms + 5 signs).")

    return "\n".join(lines)
