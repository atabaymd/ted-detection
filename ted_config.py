"""
Configuration for TED Detection & Severity Grading System.

Severity classification based on EUGOGO guidelines:
  - Healthy (Class 0): No TED
  - Mild GO (Class 1): Lid retraction <2mm, exophthalmos <3mm above normal
  - Moderate-Severe GO (Class 2): Lid retraction >=2mm OR exophthalmos >=3mm
    OR significant soft tissue involvement

Reference: Bartalena et al. Eur J Endocrinol 2021;185:G43-G67 (EUGOGO 2021)
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple


@dataclass
class CropConfig:
    """Periocular region cropping parameters (Sui et al., Table 3 Row 1)."""
    dtop_multiplier: float = 3.0
    dbottom_multiplier: float = 2.5
    doutside_multiplier: float = 3.5
    dinside_multiplier: float = 3.5
    patch_width: int = 80
    patch_height: int = 60


@dataclass
class SeverityConfig:
    """
    Severity grading thresholds.

    Pixel-to-mm calibration uses the average horizontal visible iris
    diameter (HVID = 11.7 mm) as an anatomical reference ruler.

    Mild GO criteria (ALL of the following):
      - Lid retraction < 2 mm
      - Exophthalmos < 3 mm above ethnic/age normal
      - Minimal soft tissue involvement

    Moderate-Severe GO criteria (ANY of the following):
      - Lid retraction >= 2 mm
      - Exophthalmos >= 3 mm above normal
      - Significant periorbital edema/erythema
      - Diplopia (gaze-evoked or constant)
    """
    num_classes: int = 3
    class_names: Tuple[str, ...] = ("Healthy", "Mild GO", "Moderate-Severe GO")

    # Measurement thresholds (mm)
    lid_retraction_mild_max: float = 2.0
    exophthalmos_mild_max: float = 3.0

    # Anatomical reference for pixel-to-mm calibration
    average_iris_diameter_mm: float = 11.7

    # Normal values (Han Chinese / Turkish population — adjust as needed)
    normal_mrd1_mm: float = 4.0          # Margin-reflex distance 1
    normal_mrd2_mm: float = 5.5          # Margin-reflex distance 2
    normal_pf_height_mm: float = 10.0    # Palpebral fissure height
    normal_lid_crease_mm: float = 8.0    # Upper lid crease height

    severity_confidence_threshold: float = 0.50


@dataclass
class ModelConfig:
    """Network architecture parameters."""
    backbone: str = "resnet50"
    pretrained: bool = True
    feature_dim: int = 2048
    fusion_method: str = "average"
    num_classes: int = 3
    mlp_hidden_dims: List[int] = field(default_factory=lambda: [512, 128])
    dropout_rate: float = 0.3
    binary_threshold: float = 0.50

    # Two-stage approach: Stage 1 = TED vs Healthy, Stage 2 = Mild vs Mod-Severe
    two_stage: bool = False


@dataclass
class TrainConfig:
    """Training hyperparameters."""
    num_folds: int = 3
    epochs: int = 50
    batch_size: int = 8
    learning_rate: float = 1e-5
    optimizer: str = "adam"
    weight_decay: float = 1e-4
    scheduler: str = "cosine"
    warmup_epochs: int = 5
    early_stopping_patience: int = 10
    seed: int = 42

    face_resize: Tuple[int, int] = (450, 450)
    normalize_mean: Tuple[float, ...] = (0.485, 0.456, 0.406)
    normalize_std: Tuple[float, ...] = (0.229, 0.224, 0.225)

    horizontal_flip: bool = True
    random_brightness: float = 0.1
    random_contrast: float = 0.1
    random_rotation: float = 5.0
    use_class_weights: bool = True


@dataclass
class PathConfig:
    """File paths."""
    data_dir: Path = Path("./dataset")
    output_dir: Path = Path("./outputs")
    model_dir: Path = Path("./outputs/models")
    heatmap_dir: Path = Path("./outputs/heatmaps")
    log_dir: Path = Path("./outputs/logs")
    report_dir: Path = Path("./outputs/reports")

    def create_dirs(self):
        for d in [self.output_dir, self.model_dir, self.heatmap_dir,
                  self.log_dir, self.report_dir]:
            try:
                d.mkdir(parents=True, exist_ok=True)
            except (PermissionError, OSError):
                pass  # Will be overridden with writable paths by GUI


@dataclass
class Config:
    """Master configuration."""
    crop: CropConfig = field(default_factory=CropConfig)
    severity: SeverityConfig = field(default_factory=SeverityConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    paths: PathConfig = field(default_factory=PathConfig)

    def __post_init__(self):
        self.paths.create_dirs()
        self.model.num_classes = self.severity.num_classes
