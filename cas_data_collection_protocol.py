"""
CAS Inflammatory Sign — Data Collection Protocol
=================================================

Target: Collect labeled facial photographs with per-eye CAS inflammatory
sign annotations for training the TAOD-Net-based CAS detector module.

References:
  - Oh et al. (Comput Ind Eng 2025) — TAOD-Net: 2040 images, 1020 patients
  - Han et al. (Front Cell Dev Biol 2025) — 278 eyes, 153 subjects
  - Moon et al. (Sci Rep 2022) — CAS labeling protocol

MINIMUM SAMPLE SIZE
===================
  - Minimum: 200 patients (400 eye images after mirroring)
  - Recommended: 500+ patients for robust 5-fold cross-validation
  - Note: Oh et al. used 1020 patients; Han et al. used 153 subjects
  - Class imbalance consideration:
      IC (caruncle): ~12% prevalence → need ≥50 positive cases
      CE (edema):    ~10% prevalence → need ≥50 positive cases
      RE (eyelid redness): ~33% → more common
      RC (conjunctival redness): ~42% → most common
      SE (eyelid swelling): ~83% → very common in TED patients

PHOTOGRAPHY PROTOCOL
====================
  1. Equipment:
     - DSLR camera (recommended) or smartphone ≥12MP
     - Oh et al.: Canon EOS 80D, 24.2MP
     - Han et al.: Honor 20 Pro, 48MP (smartphone + fixation stand)
     - If smartphone: 25cm distance with fixation stand (Han et al.)
     - If DSLR: 1 meter distance (Oh et al.)

  2. Patient positioning:
     - Primary gaze position
     - Head stabilized (forehead support + chin rest recommended)
     - No noticeable tilt, chin-up, or chin-down
     - Eyes fully open, relaxed

  3. Lighting:
     - Natural or diffused indoor lighting
     - No direct flash (causes glare on conjunctiva)
     - Consistent lighting across sessions

  4. Image specifications:
     - Resolution: ≥2000×1000 pixels (face region)
     - Both eyes visible in single frame
     - Neutral background preferred

CAS LABELING PROTOCOL
=====================
  Following Moon et al. (2022) and Oh et al. (2025):

  1. Labelers: Minimum 3 ophthalmologists
  2. Method: Independent labeling → discussion → agreed truth
     (Note: "agreed truth" ≠ majority vote — all three must agree)
  3. Labels per eye (LEFT and RIGHT separately):

     RE — Redness of Eyelids
       Look at: Upper and lower lid skin
       Positive: Visible erythema or pinkish discoloration
       ROI: Periocular region

     RC — Redness of Conjunctiva
       Look at: Bulbar and tarsal conjunctiva visible in palpebral fissure
       Positive: Conjunctival hyperemia/injection
       ROI: Palpebral fissure

     SE — Swelling of Eyelids
       Look at: Upper and lower lid fullness
       Positive: Visible edema, increased lid thickness, puffy appearance
       ROI: Periocular region

     IC — Inflammation of Caruncle/Plica
       Look at: Medial canthus area — caruncle and semilunar fold
       Positive: Redness, swelling, or engorgement of caruncle/plica
       ROI: Medial palpebral fissure

     CE — Conjunctival Edema (chemosis)
       Look at: Conjunctival surface in palpebral fissure
       Positive: Fluid accumulation, blister-like swelling of conjunctiva
       ROI: Palpebral fissure

CSV FORMAT
==========
  File: cas_labels.csv
  Columns:
    filename, RE_left, RC_left, SE_left, IC_left, CE_left,
             RE_right, RC_right, SE_right, IC_right, CE_right,
             age, sex, diagnosis, cas_total

  Values: 0 (absent) or 1 (present) for each sign/eye
  cas_total: sum of patient-level positive signs (0-5)

  Example:
    filename,RE_left,RC_left,SE_left,IC_left,CE_left,RE_right,RC_right,SE_right,IC_right,CE_right,age,sex,diagnosis,cas_total
    P001.jpg,1,1,1,0,0,1,1,1,0,0,52,F,GD_active,3
    P002.jpg,0,0,1,0,0,0,0,1,0,0,38,M,GD_inactive,1
    P003.jpg,0,0,0,0,0,0,0,0,0,0,45,F,healthy,0

DIRECTORY STRUCTURE
===================
  cas_training_data/
    images/
      P001.jpg
      P002.jpg
      ...
    cas_labels.csv

LABEL CORRELATIONS (from Oh et al. Table 1)
============================================
  P(RC|RE) = 0.462    P(SE|RE) = 0.956
  P(RE|RC) = 0.386    P(SE|RC) = 0.860
  P(IC|RE) = 0.173    P(CE|RE) = 0.173
  P(IC|RC) = 0.199    P(CE|RC) = 0.220

  Key insight: SE is almost always present when RE or RC is positive.
  IC and CE are relatively independent. The combined loss function
  leverages these correlations during training (λ varies per sign).

QUALITY CONTROL
===============
  □ All images include both eyes in primary gaze
  □ No excessive blur, overexposure, or underexposure
  □ Face occupies ≥50% of image area
  □ No eyeglasses, heavy makeup, or occlusive dressings
  □ Labels from ≥3 ophthalmologists with consensus discussion
  □ Right eye labels correspond to patient's right eye
  □ Minimum 50 positive cases per sign (especially IC and CE)

TRAINING COMMAND
================
  from models.cas_detector import CASTrainer

  trainer = CASTrainer(
      data_dir='cas_training_data/',
      output_dir='cas_model_output/',
      backbone='vit_small',         # or 'resnet18'
      epochs_stage1=50,
      epochs_stage2=50,
      batch_size=64,
      lr_stage1=1e-3,
      lr_stage2=1e-3,
  )
  trainer.train()

EXPECTED BENCHMARKS
===================
  From Oh et al. (TAOD-Net, 1020 patients, ViT backbone):
    Overall WF1: 80.6  AUC: 81.6  (with domain cropping)
    Per-sign AUC:
      RE: 80.3  RC: 87.9  SE: 74.1  IC: 80.5  CE: 85.0

  From Han et al. (TBRM-Net, 153 subjects):
    Per-sign accuracy:
      RE: 81.8%  RC: 90.6%  SE: 78.8%  IC: 83.9%  CE: 73.5%

  Ophthalmologist inter-rater (Oh et al. Table 4):
    Average WF1: 89.3 (range 87.4-91.6)
    Best single ophthalmologist overall: 91.6

ETHICS
======
  □ IRB approval obtained
  □ Informed consent from all participants
  □ All images anonymized before external processing
  □ No identifying features visible (face may be masked)
  □ Data stored on encrypted, access-controlled systems
"""

if __name__ == '__main__':
    print(__doc__)
