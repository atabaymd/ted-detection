"""
Data Collection Protocol for Hertel Exophthalmometry Training
==============================================================

PURPOSE
-------
This document describes the standardized protocol for collecting
paired facial photographs and Hertel exophthalmometry measurements
to train the ZoeDepth-based exophthalmometry regression model.

Following the methodology of:
  Park J et al. Ophthalmol Sci. 2025;5(5):100791.

TARGET SAMPLE SIZE
------------------
  Minimum:  200 patients (400 eye-level samples after mirroring)
  Recommended:  500+ patients (1000+ samples)
  Park et al. used:  1108 patients (1610 images) for training
                      171 patients (511 images) for external validation

INCLUSION CRITERIA
------------------
  - Age ≥ 18 years
  - Diagnosed with thyroid eye disease (TED/GO) OR healthy controls
  - Able to maintain primary gaze position
  - Willing to provide informed consent

EXCLUSION CRITERIA
------------------
  - Prior orbital surgery (may alter rim anatomy)
  - Orbital fractures affecting lateral rim
  - Unable to maintain seated upright position
  - Significant ptosis (MRD1 ≤ 0mm) — obscures globe position

PHOTOGRAPHY PROTOCOL
--------------------
  Camera:  Digital SLR or high-resolution smartphone (≥12 MP)
  Distance:  1 meter (standardized, measured)
  Position:  Patient seated, head in primary position
  Gaze:  Primary (straight ahead, both eyes open)
  Head:  No tilting, chin-up, or chin-down
  Lighting:  Well-lit room, diffuse lighting (avoid shadows)
  Background:  Neutral/uniform color

  CRITICAL: Do NOT use flash (causes pupil constriction, corneal reflection)

  File naming convention:
    PATIENTID_VISIT01.jpg
    PATIENTID_VISIT02.jpg  (if follow-up)

HERTEL MEASUREMENT PROTOCOL
----------------------------
  Instrument:  Standardized Hertel exophthalmometer (Oculus Inc.)
  Examiner:  Trained ophthalmologist (ideally same examiner throughout)
  Position:  Patient seated, examiner at same eye level
  Technique:  Record base (inter-orbital rim distance), then bilateral readings
  Record:  Right eye (mm), Left eye (mm), Base (mm)
  Repeat:  Take 3 measurements per eye, record mean

DATA RECORDING (labels.csv)
----------------------------
CSV format with header row:

  filename,right_hertel_mm,left_hertel_mm,base_mm,age,sex,diagnosis,cas_score

Example rows:
  P001_V01.jpg,17.5,18.0,108,42,F,GO_moderate,4
  P002_V01.jpg,15.0,15.5,104,35,M,healthy,0
  P003_V01.jpg,22.0,21.5,110,55,F,GO_severe,6
  P003_V02.jpg,20.5,20.0,110,55,F,GO_severe,3

Optional but valuable columns:
  - cas_score:  Clinical Activity Score (0-7)
  - lid_retraction_mm:  measured lid retraction
  - mrd1_right, mrd1_left:  MRD1 values
  - treatment:  current treatment
  - visit_number:  for longitudinal tracking

DIRECTORY STRUCTURE
-------------------
  hertel_training_data/
  ├── images/
  │   ├── P001_V01.jpg
  │   ├── P002_V01.jpg
  │   └── ...
  └── labels.csv

QUALITY CONTROL
---------------
  1. Check all photos for:
     - Both eyes fully visible
     - Primary gaze maintained
     - No significant head tilt
     - Adequate resolution (face fills >30% of frame)
     - No obstruction (hair, glasses, etc.)

  2. Exclude photos where:
     - One or both eyes are closed
     - Patient is looking away from camera
     - Significant motion blur
     - Extreme lighting (overexposed/underexposed)

  3. Hertel measurement QC:
     - If 3 readings differ by >1mm, take additional measurements
     - Record examiner ID for inter-observer analysis
     - Use same base measurement across visits

TRAINING COMMAND
----------------
Once data is collected:

  from models.proptosis_zoedepth import HertelTrainer

  trainer = HertelTrainer(
      data_dir="hertel_training_data/",
      output_dir="hertel_model_output/",
      use_depth=True,     # Set False for RGB-only comparison
      n_folds=5,
      epochs=100,
      batch_size=16,
      lr=1e-4,
  )
  trainer.train()

EXPECTED BENCHMARKS
-------------------
Based on Park et al. 2025:
  With ZoeDepth (dual-stream):
    MAE:  1.24-1.27 mm
    r:    0.77-0.82
    ICC:  0.73-0.80
    AUC:  0.88-0.91 (for proptosis detection)

  Without depth (RGB-only):
    MAE:  1.35-1.45 mm  (approximately +0.1-0.2mm worse)
    r:    0.71-0.79

  Clinical reference (Hertel inter-observer):
    Agreement within 1mm:  30-80%
    Agreement within 2mm:  74-82%
    ICC:  0.57-0.90

ETHICS
------
  - Obtain IRB/ethics committee approval before data collection
  - Written informed consent from all participants
  - Anonymize all images before model training
  - Store data in accordance with institutional data protection policies
  - If publishing: obtain separate consent for representative images
"""
