# TED Detection & Severity Grading System

Automated detection of **Thyroid Eye Disease (Graves' Orbitopathy)** from facial photographs with severity grading into **Mild** vs **Moderate-Severe GO**.

Based on: Sui et al., *Am J Ophthalmol* 2025;277:323-334, extended with EUGOGO severity criteria.

---

## How It Works

### Two-Stage Pipeline

| Stage | Method | Output |
|-------|--------|--------|
| **1. TED Detection** | Dual ResNet-50 with shared weights on periocular patches | TED vs Healthy (probability) |
| **2. Severity Grading** | Landmark-based periocular measurements | Mild GO vs Moderate-Severe GO |

### Severity Criteria (EUGOGO)

| Grade | Lid Retraction | Exophthalmos Index | Soft Tissue |
|-------|---------------|-------------------|-------------|
| **Mild GO** | < 2 mm | < 3 mm above normal | Minimal |
| **Moderate-Severe GO** | ≥ 2 mm | ≥ 3 mm above normal | Significant |

### Measurements Computed

- **MRD1** (margin-reflex distance 1): Upper lid margin to pupil center
- **MRD2** (margin-reflex distance 2): Lower lid margin to pupil center
- **Palpebral fissure** height and width
- **Superior/inferior scleral show**
- **Lid retraction** = MRD1 − normal MRD1 (4.0 mm)
- **Exophthalmos index** (composite of PF excess + scleral show + MRD excess)
- **Soft tissue score** (0–3 scale)

Pixel-to-mm calibration uses the horizontal visible iris diameter (HVID ≈ 11.7 mm) as an internal ruler.

---

## Quick Start (macOS)

### 1. Install Dependencies

```bash
cd ~/Downloads/ted_detection    # or wherever you unzipped
pip3 install -r requirements.txt
```

If PyTorch install fails:
```bash
pip3 install torch torchvision   # installs CPU version on Mac
```

### 2. Set Up Dataset from Desktop Folders

```bash
python3 main.py --mode setup \
    --normal_dir ~/Desktop/dataset_normal \
    --ted_dir ~/Desktop/TED_photo
```

This creates symlinks in `./dataset/Normal/` and `./dataset/TED/`.

### 3. Train the Model

```bash
python3 main.py --mode train --data_dir ./dataset --epochs 50
```

Default: 3-fold cross-validation, Adam optimizer, lr=1e-5, batch size=8.

### 4. Predict on a New Patient Photo

```bash
python3 main.py --mode predict \
    --image ~/Desktop/new_patient.jpg \
    --model_path outputs/models/best_fold1.pth
```

Output includes:
- DL classification probability (TED vs Healthy)
- Periocular measurements (MRD1, MRD2, PF, lid retraction, exo index)
- Severity grading (Mild GO / Moderate-Severe GO)
- Heatmap overlays showing discriminative regions
- Full text report

### 5. Batch Predict on Multiple Photos

```bash
python3 main.py --mode batch_predict \
    --image_dir ~/Desktop/new_patients/ \
    --model_path outputs/models/best_fold1.pth
```

---

## Output Example

```
================================================================
  THYROID ORBITOPATHY (GO) — AUTOMATED ASSESSMENT REPORT
================================================================

  FINAL ASSESSMENT: Mild GO
  Confidence:       HIGH
  Note:             Both DL and measurements indicate mild disease.

  ────────────────────────────────────────────────────────
  DEEP LEARNING CLASSIFICATION:
    Healthy               :   8.3%  ██
    Mild GO               :  72.1%  █████████████████████
    Moderate-Severe GO    :  19.6%  █████

  ────────────────────────────────────────────────────────
  PERIOCULAR MEASUREMENTS:
                            Right Eye    Left Eye
    MRD1                       5.2mm       5.4mm
    MRD2                       5.8mm       5.6mm
    Palpebral fissure (H)     11.2mm      11.5mm
    Est. lid retraction        1.2mm       1.4mm

    SEVERITY GRADING (Measurement-based):
      Max lid retraction:  1.4mm  (<2mm → Mild)
      Exophthalmos index:  1.8mm  (<3mm → Mild)
      Classification:      Mild GO
================================================================
```

---

## All Modes

| Mode | Command | Description |
|------|---------|-------------|
| `setup` | `--normal_dir ... --ted_dir ...` | Create dataset from source folders |
| `train` | `--data_dir ./dataset --epochs 50` | Train with k-fold CV |
| `predict` | `--image photo.jpg --model_path ...` | Single image prediction + report |
| `batch_predict` | `--image_dir ./folder --model_path ...` | Process multiple images |
| `evaluate` | `--data_dir ./dataset --model_path ...` | Full evaluation metrics |
| `demo` | *(no args)* | System information |

## Training Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--epochs` | 50 | Number of training epochs |
| `--batch_size` | 8 | Batch size |
| `--lr` | 1e-5 | Learning rate |
| `--folds` | 3 | Number of CV folds |
| `--fusion` | average | Feature fusion: average, concatenate, maxpool |

---

## Advanced: 3-Class Direct Training

If you have severity-labeled data in separate folders:

```bash
python3 main.py --mode setup \
    --normal_dir ~/Desktop/dataset_normal \
    --mild_dir ~/Desktop/Mild_GO \
    --moderate_severe_dir ~/Desktop/Moderate_Severe_GO

python3 main.py --mode train --data_dir ./dataset --epochs 50
```

The system auto-detects 3 folders and trains a 3-class classifier directly.

---

## Photo Requirements

- **Frontal facial photograph** (primary gaze, neutral expression)
- **Both eyes visible** (no glasses, hair covering eyes)
- **Horizontal alignment** (interpupillary line approximately horizontal)
- **Good lighting** (even illumination, no shadows on eyes)
- **Resolution** ≥ 640×480 pixels

Smartphone photos work but standardized clinical photos give better results.

---

## Important Limitations

1. **Exophthalmos is estimated, not measured.** True exophthalmos requires Hertel exophthalmometry. The 2D photo-based "exophthalmos index" is a surrogate using PF height and scleral show.

2. **Lid retraction estimation** is more reliable from photos (based on MRD1 vs population normal of 4.0 mm).

3. **Soft tissue involvement** (periorbital edema, erythema, chemosis) cannot be fully assessed from a single frontal photo.

4. **Population calibration:** Default normal values are set for general population. Adjust `SeverityConfig.normal_mrd1_mm` if your cohort has different baseline values.

5. **Not a diagnostic tool** — designed for screening/triage. Clinical examination remains the gold standard.

---

## Project Structure

```
ted_detection/
├── main.py                    # Entry point
├── config.py                  # All configuration parameters
├── requirements.txt
├── models/
│   ├── pln.py                 # Periocular Landmark Network
│   ├── tdn.py                 # TED Detection Network (3-class)
│   └── measurements.py        # Lid retraction & exophthalmos estimation
├── data/
│   ├── preprocessing.py       # Face detection, cropping, augmentation
│   └── dataset.py             # PyTorch dataset, auto folder detection
├── training/
│   ├── train.py               # K-fold CV training loop
│   └── evaluate.py            # Multi-class metrics, AUC, confusion matrix
├── inference/
│   ├── predict.py             # End-to-end prediction pipeline
│   └── heatmap.py             # Activation & Grad-CAM heatmaps
└── utils/
    └── visualization.py       # ROC curves, training plots
```

---

## References

- Sui et al., "Explainable Deep Learning System for Automatic Detection of Thyroid Eye Disease Using Facial Images," *Am J Ophthalmol* 2025;277:323-334.
- Bartalena et al., "The 2021 European Group on Graves' Orbitopathy (EUGOGO) Clinical Practice Guidelines," *Eur J Endocrinol* 2021;185:G43-G67.
