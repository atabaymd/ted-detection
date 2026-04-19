"""
Dual-Branch CAS Inflammation Classifier (TBRM-Net Inspired).

Adapted from Han et al. (Front Cell Dev Biol 2025;13:1609231) — TBRM-Net,
which uses a dual-branch MobileViT + CNN feature fusion strategy for
multi-label classification of CAS inflammatory signs.

Key design principles from Han et al.:
  Branch 1 (Global): MobileViT captures global spatial relationships
    → Important for detecting distributed signs like lid swelling
  Branch 2 (Local): CNN residual blocks capture local texture/color
    → Important for focal signs like conjunctival redness

Feature fusion: Multiplicative (element-wise product) rather than
concatenation, to enforce feature agreement between branches.

Adaptations for our TED Detector pipeline:
  - Branch 1: ViT-Tiny (lighter than MobileViT, already in our deps)
  - Branch 2: ResNet-18 first 3 stages (efficient local feature extraction)
  - Supports per-structure classification (eyelid / conjunctival / caruncle)
  - Compatible with both landmark-based and segmentation-based ROIs
  - Integrated with TAOD-Net two-stage training strategy
"""

import numpy as np
from typing import Dict, List, Optional, Tuple

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torchvision.models as models
    import timm
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False


# ─────────────────────────────────────────────────────────────
# CAS SIGN CONFIGURATION
# ─────────────────────────────────────────────────────────────

# Maps CAS signs to their relevant ocular structure
# (following Han et al. Module VII structure-specific classification)
SIGN_STRUCTURE_MAP = {
    'RE': 'eyelid',       # Redness of eyelids → eyelid structure
    'SE': 'eyelid',       # Swelling of eyelids → eyelid structure
    'RC': 'conjunctival', # Redness of conjunctiva → conjunctival structure
    'CE': 'conjunctival', # Conjunctival edema → conjunctival structure
    'IC': 'caruncle',     # Inflammation of caruncle → caruncle/plica
}

# Number of labels per structure group
# (following Han et al.'s structure-specific classification heads)
STRUCTURE_LABELS = {
    'eyelid':       ['RE', 'SE'],       # 2 signs + normal
    'conjunctival': ['RC', 'CE'],       # 2 signs + normal
    'caruncle':     ['IC'],             # 1 sign + normal
}


if _TORCH_AVAILABLE:

    # ─────────────────────────────────────────────────────────
    # 1.  DUAL-BRANCH FEATURE EXTRACTORS
    # ─────────────────────────────────────────────────────────

    class GlobalBranch(nn.Module):
        """Branch 1: Global feature extraction via Vision Transformer.

        Captures spatial relationships across the entire ROI.
        Uses ViT-Tiny for efficiency (5.7M params vs ViT-Small 22M).

        In Han et al., this branch uses MobileViT with max pooling
        and residual connections. We use ViT-Tiny as it's already
        in our dependency chain and provides similar global attention.
        """

        def __init__(self, pretrained: bool = True):
            super().__init__()
            self.backbone = timm.create_model(
                'vit_tiny_patch16_224', pretrained=pretrained
            )
            self.feat_dim = 192  # ViT-Tiny feature dimension
            self.backbone.head = nn.Identity()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """Returns global feature vector (B, 192)."""
            return self.backbone(x)

    class LocalBranch(nn.Module):
        """Branch 2: Local feature extraction via CNN residual blocks.

        Captures local texture, color gradients, and fine details.
        Uses ResNet-18 first 3 stages (avoiding the final stage
        which is too spatially coarse for our 224×224 inputs).

        In Han et al., this uses 3×3 conv blocks with features
        concatenated and fused with the global branch at each layer.
        We simplify to a single-pass CNN with global average pooling.
        """

        def __init__(self, pretrained: bool = True):
            super().__init__()
            resnet = models.resnet18(
                weights=models.ResNet18_Weights.DEFAULT if pretrained else None
            )
            # Use stages 1-3 (skip stage 4 for richer spatial features)
            self.features = nn.Sequential(
                resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool,
                resnet.layer1,  # 64 channels, H/4
                resnet.layer2,  # 128 channels, H/8
                resnet.layer3,  # 256 channels, H/16
            )
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.feat_dim = 256

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """Returns local feature vector (B, 256)."""
            feat = self.features(x)
            return self.pool(feat).flatten(start_dim=1)

    # ─────────────────────────────────────────────────────────
    # 2.  FEATURE FUSION MODULE
    # ─────────────────────────────────────────────────────────

    class FeatureFusion(nn.Module):
        """Multiplicative feature fusion (Han et al. TBRM-Net).

        Projects both branches to a common dimension, then fuses
        via element-wise multiplication. This enforces agreement:
        a feature is strong only if BOTH branches detect it.

        Equation:
          f_fused = proj_global(f_global) ⊙ proj_local(f_local)
          output = conv_reduce(f_fused)
        """

        def __init__(
            self,
            global_dim: int = 192,
            local_dim: int = 256,
            fusion_dim: int = 256,
        ):
            super().__init__()
            # Project to common dimension
            self.proj_global = nn.Sequential(
                nn.Linear(global_dim, fusion_dim),
                nn.BatchNorm1d(fusion_dim),
                nn.ReLU(inplace=True),
            )
            self.proj_local = nn.Sequential(
                nn.Linear(local_dim, fusion_dim),
                nn.BatchNorm1d(fusion_dim),
                nn.ReLU(inplace=True),
            )
            # Reduction after fusion
            self.reduce = nn.Sequential(
                nn.Linear(fusion_dim, fusion_dim // 2),
                nn.BatchNorm1d(fusion_dim // 2),
                nn.ReLU(inplace=True),
            )
            self.out_dim = fusion_dim // 2

        def forward(
            self, global_feat: torch.Tensor, local_feat: torch.Tensor
        ) -> torch.Tensor:
            g = self.proj_global(global_feat)
            l = self.proj_local(local_feat)
            fused = g * l  # Element-wise multiplication
            return self.reduce(fused)

    # ─────────────────────────────────────────────────────────
    # 3.  DUAL-BRANCH CAS CLASSIFIER
    # ─────────────────────────────────────────────────────────

    class DualBranchCASClassifier(nn.Module):
        """Dual-branch CAS inflammation classifier.

        Combines global (ViT) and local (CNN) feature branches with
        multiplicative fusion, following TBRM-Net architecture.

        Can operate in two modes:
          - 'multi':  5-class output for all CAS signs simultaneously
          - 'structure': Structure-specific output (eyelid: 2 signs,
                         conjunctival: 2 signs, caruncle: 1 sign)

        The two-stage training from TAOD-Net applies:
          Stage 1: Pretrain with multi-label loss on all signs
          Stage 2: Fine-tune classification head with combined loss L(C)
        """

        def __init__(
            self,
            mode: str = 'multi',
            structure: Optional[str] = None,
            pretrained: bool = True,
            dropout: float = 0.4,
        ):
            """
            Args:
                mode:       'multi' (all 5 signs) or 'structure' (group-specific)
                structure:  Required if mode='structure': 'eyelid', 'conjunctival',
                           or 'caruncle'
                pretrained: Use ImageNet pretrained weights
                dropout:    Dropout rate in classification head
            """
            super().__init__()
            self.mode = mode
            self.structure = structure

            if mode == 'multi':
                num_outputs = 5
            elif mode == 'structure':
                if structure not in STRUCTURE_LABELS:
                    raise ValueError(f"Unknown structure: {structure}")
                num_outputs = len(STRUCTURE_LABELS[structure])
            else:
                raise ValueError(f"Unknown mode: {mode}")

            # Dual branches
            self.global_branch = GlobalBranch(pretrained=pretrained)
            self.local_branch = LocalBranch(pretrained=pretrained)

            # Feature fusion
            self.fusion = FeatureFusion(
                global_dim=self.global_branch.feat_dim,
                local_dim=self.local_branch.feat_dim,
                fusion_dim=256,
            )

            # Classification head
            self.classifier = nn.Sequential(
                nn.Linear(self.fusion.out_dim, 64),
                nn.BatchNorm1d(64),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(64, num_outputs),
            )

            # Initialize classifier weights
            self._init_classifier()

        def _init_classifier(self):
            for m in self.classifier.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0.01)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """
            Args:
                x: Input ROI image (B, 3, 224, 224)

            Returns:
                Logits (B, num_outputs)
            """
            global_feat = self.global_branch(x)
            local_feat = self.local_branch(x)
            fused = self.fusion(global_feat, local_feat)
            return self.classifier(fused)

        def freeze_branches(self):
            """Freeze feature extraction branches (for Stage 2 fine-tuning)."""
            for param in self.global_branch.parameters():
                param.requires_grad = False
            for param in self.local_branch.parameters():
                param.requires_grad = False
            for param in self.fusion.parameters():
                param.requires_grad = False

        def unfreeze_all(self):
            """Unfreeze all parameters (for Stage 1 pretraining)."""
            for param in self.parameters():
                param.requires_grad = True

    # ─────────────────────────────────────────────────────────
    # 4.  ENSEMBLE CLASSIFIER (COMBINING ARCHITECTURES)
    # ─────────────────────────────────────────────────────────

    class EnsembleCASClassifier(nn.Module):
        """Ensemble of single-branch (TAOD-Net) and dual-branch (TBRM-Net)
        classifiers for CAS inflammatory sign detection.

        Combines predictions from:
          1. CASSignModel (ViT single-branch, TAOD-Net architecture)
          2. DualBranchCASClassifier (ViT+CNN dual-branch, TBRM-Net)

        Ensemble averaging typically improves calibration and reduces
        variance, particularly beneficial for imbalanced classes (IC, CE).
        """

        def __init__(
            self,
            single_branch_model: nn.Module,
            dual_branch_model: nn.Module,
            alpha: float = 0.5,
        ):
            """
            Args:
                single_branch_model: TAOD-Net style classifier
                dual_branch_model:   TBRM-Net style classifier
                alpha: Weight for single-branch (1-alpha for dual-branch)
            """
            super().__init__()
            self.single = single_branch_model
            self.dual = dual_branch_model
            self.alpha = alpha

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            logits_single = self.single(x)
            logits_dual = self.dual(x)
            return self.alpha * logits_single + (1 - self.alpha) * logits_dual

    # ─────────────────────────────────────────────────────────
    # 5.  TRAINING UTILITIES
    # ─────────────────────────────────────────────────────────

    def create_dual_branch_trainer_config(
        sign: str,
        data_dir: str,
        output_dir: str = 'cas_dual_branch_output',
    ) -> Dict:
        """Create training configuration for dual-branch CAS classifier.

        Returns a config dict suitable for training the dual-branch
        model with the TAOD-Net two-stage strategy.
        """
        structure = SIGN_STRUCTURE_MAP[sign]

        return {
            'sign': sign,
            'structure': structure,
            'data_dir': data_dir,
            'output_dir': output_dir,
            # Stage 1: Pretrain with multi-label loss
            'stage1': {
                'mode': 'multi',
                'epochs': 100,
                'lr': 1e-3,
                'loss': 'ce',  # Cross-entropy for pretraining
                'freeze_branches': False,
            },
            # Stage 2: Fine-tune with combined loss
            'stage2': {
                'mode': 'multi',
                'epochs': 100,
                'lr': 1e-4,
                'loss': 'cauc',  # Compositional AUC for fine-tuning
                'freeze_branches': True,  # Only train classifier head
                'lambda': None,  # Use optimal from TAOD-Net Table 7
            },
            # Data
            'batch_size': 64,
            'img_size': 224,
            'augmentation': {
                'resize': 256,
                'random_crop': 224,
                'color_jitter': {
                    'brightness': 0.01,
                    'contrast': 0.01,
                    'saturation': 0.01,
                    'hue': 0.01,
                },
                'horizontal_flip': True,  # Right→Left eye flip
            },
            'cross_validation': {
                'n_iterations': 30,  # Following TAOD-Net
                'train_size': 820,
                'val_size': 100,
                'test_size': 100,
            },
        }

    # ─────────────────────────────────────────────────────────
    # 6.  DATA COLLECTION REQUIREMENTS FOR CAS TRAINING
    # ─────────────────────────────────────────────────────────

    CAS_DATA_REQUIREMENTS = """
    ═══════════════════════════════════════════════════════════════
    DATA COLLECTION REQUIREMENTS FOR CAS SIGN CLASSIFICATION
    ═══════════════════════════════════════════════════════════════

    Based on TAOD-Net (Oh et al. 2025) and TBRM-Net (Han et al. 2025):

    MINIMUM DATASET:
      - 200 TAO patients (400 eye images after bilateral collection)
      - Target: 500+ patients (1,000+ eye images)
      - TAOD-Net validated on 1,020 patients (2,040 images)
      - TBRM-Net used 153 subjects (smaller but with segmentation)

    LABELING:
      - Three ophthalmologists assess each image independently
      - Consensus labels through discussion (agreed truth)
      - Binary labels per eye for each of 5 signs:
        RE, RC, SE, IC, CE
      - Expected prevalences: SE ~83%, RC ~42%, RE ~34%, IC ~12%, CE ~10%

    PHOTOGRAPHY:
      - Standard frontal facial photographs
      - Primary gaze position
      - Consistent lighting and distance (1m with DSLR or 25cm smartphone)
      - Head stabilized (no tilt/chin-up/chin-down)

    OPTIONAL (FOR SEGMENTATION MODEL):
      - Per-pixel annotation of ocular structures
      - Tools: LabelMe, Label Studio
      - Classes: sclera, iris, pupil, upper lid margin,
                 lower lid margin, caruncle/plica
      - Annotation by trained ophthalmologist

    CSV FORMAT (labels.csv):
      filename, RE_left, RE_right, RC_left, RC_right, SE_left,
      SE_right, IC_left, IC_right, CE_left, CE_right

    DIRECTORY STRUCTURE:
      cas_training_data/
      ├── images/          # Facial photographs
      ├── labels.csv       # Per-eye CAS sign labels
      ├── masks/           # (Optional) Segmentation annotations
      └── README.md        # Dataset documentation
    ═══════════════════════════════════════════════════════════════
    """
