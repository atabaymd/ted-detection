from .pln import PeriocularLandmarkNetwork
from .tdn import TEDDetectionNetwork, build_tdn
from .measurements import PeriocularMeasurements
from .proptosis_2d import ProptosisEstimator2D, ProptosisNorms
from .cas_detector import (
    CAS_SIGNS,
    CAS_SIGN_NAMES,
    SIGN_TO_ROI,
    ROICropConfig,
    crop_roi,
    extract_all_rois,
    format_cas_report,
)

# Conditional import — ZoeDepth requires timm
try:
    from .proptosis_zoedepth import (
        DepthEstimator,
        DualStreamHertelRegressor,
        SingleStreamHertelRegressor,
        HertelTrainer,
        ZoeDepthExophthalmometer,
    )
    _ZOEDEPTH_AVAILABLE = True
except ImportError:
    _ZOEDEPTH_AVAILABLE = False

# Conditional import — CAS training/inference requires torch + timm
try:
    from .cas_detector import (
        CASSignModel,
        CombinedCASLoss,
        CASDataset,
        CASTrainer,
        CASEstimator,
    )
    _CAS_DL_AVAILABLE = True
except (ImportError, NameError):
    _CAS_DL_AVAILABLE = False

__all__ = [
    "PeriocularLandmarkNetwork",
    "TEDDetectionNetwork",
    "build_tdn",
    "PeriocularMeasurements",
    "ProptosisEstimator2D",
    "ProptosisNorms",
    "CAS_SIGNS",
    "CAS_SIGN_NAMES",
    "SIGN_TO_ROI",
    "ROICropConfig",
    "crop_roi",
    "extract_all_rois",
    "format_cas_report",
]

if _ZOEDEPTH_AVAILABLE:
    __all__.extend([
        "DepthEstimator",
        "DualStreamHertelRegressor",
        "SingleStreamHertelRegressor",
        "HertelTrainer",
        "ZoeDepthExophthalmometer",
    ])

if _CAS_DL_AVAILABLE:
    __all__.extend([
        "CASSignModel",
        "CombinedCASLoss",
        "CASDataset",
        "CASTrainer",
        "CASEstimator",
    ])

# Conditional import — Compositional AUC loss + advanced losses
try:
    from .cas_losses import (
        CompositionalAUCLoss,
        CompositionalAUCMultiLabel,
        CombinedCASLoss as CombinedCASLossV2,
        SigmoidFocalLoss,
        FocalMultiLabel,
        create_cas_losses,
    )
    _CAS_LOSSES_AVAILABLE = True
except ImportError:
    _CAS_LOSSES_AVAILABLE = False

# Conditional import — Ocular segmentation (requires torch + torchvision)
try:
    from .ocular_seg import (
        OcularSegNet,
        SegmentationMeasurer,
        OcularSegTrainer,
        OcularSegEstimator,
        extract_structure_rois,
        SEG_CLASSES,
        NUM_SEG_CLASSES,
    )
    _OCULAR_SEG_AVAILABLE = True
except (ImportError, NameError):
    _OCULAR_SEG_AVAILABLE = False

# Conditional import — Dual-branch CAS classifier (requires timm)
try:
    from .dual_branch_cas import (
        DualBranchCASClassifier,
        EnsembleCASClassifier,
        GlobalBranch,
        LocalBranch,
        FeatureFusion,
        create_dual_branch_trainer_config,
        SIGN_STRUCTURE_MAP,
        STRUCTURE_LABELS,
    )
    _DUAL_BRANCH_AVAILABLE = True
except ImportError:
    _DUAL_BRANCH_AVAILABLE = False

if _CAS_LOSSES_AVAILABLE:
    __all__.extend([
        "CompositionalAUCLoss",
        "CompositionalAUCMultiLabel",
        "CombinedCASLossV2",
        "SigmoidFocalLoss",
        "FocalMultiLabel",
        "create_cas_losses",
    ])

if _OCULAR_SEG_AVAILABLE:
    __all__.extend([
        "OcularSegNet",
        "SegmentationMeasurer",
        "OcularSegTrainer",
        "OcularSegEstimator",
        "extract_structure_rois",
        "SEG_CLASSES",
        "NUM_SEG_CLASSES",
    ])

if _DUAL_BRANCH_AVAILABLE:
    __all__.extend([
        "DualBranchCASClassifier",
        "EnsembleCASClassifier",
        "GlobalBranch",
        "LocalBranch",
        "FeatureFusion",
        "create_dual_branch_trainer_config",
        "SIGN_STRUCTURE_MAP",
        "STRUCTURE_LABELS",
    ])
