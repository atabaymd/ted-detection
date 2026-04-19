"""
Periocular Measurements Module.

Estimates clinically relevant measurements from periocular landmarks to support
severity grading of thyroid orbitopathy. Uses the horizontal visible iris
diameter (HVID ≈ 11.7 mm) as an internal calibration reference to convert
pixel distances to approximate millimeters.

Measurements computed:
  - MRD1: Margin-reflex distance 1 (upper lid margin to pupil center)
  - MRD2: Margin-reflex distance 2 (lower lid margin to pupil center)
  - PFH:  Palpebral fissure height (upper to lower lid margin)
  - Lid retraction: Estimated from MRD1 relative to population normal
  - Upper eyelid crease height (if eyebrow landmarks available)
  - Inter-canthal distance
  - Relative exophthalmos index (estimated from soft tissue features)

IMPORTANT CLINICAL NOTE:
  These are ESTIMATES from 2D frontal photographs. True exophthalmos requires
  Hertel exophthalmometry (3D measurement). Lid retraction can be reasonably
  estimated from frontal photos, but soft tissue involvement assessment is
  limited. These measurements should supplement, not replace, clinical examination.

Severity Classification:
  Mild GO:
    - Lid retraction < 2 mm
    - Exophthalmos < 3 mm above normal (estimated)
    - Minimal soft tissue involvement

  Moderate-Severe GO:
    - Lid retraction >= 2 mm
    - Exophthalmos >= 3 mm above normal (estimated)
    - Significant periorbital edema/erythema
"""

import numpy as np
from typing import Dict, Tuple, Optional
from ted_config import SeverityConfig


class PeriocularMeasurements:
    """
    Computes periocular measurements from landmark positions for
    severity grading of thyroid orbitopathy.
    """

    def __init__(self, severity_config: SeverityConfig = None):
        self.cfg = severity_config or SeverityConfig()

    def compute_all(self, landmarks: dict) -> Dict:
        """
        Compute all periocular measurements from detected landmarks.

        Args:
            landmarks: Output from PLN.detect_landmarks()

        Returns:
            Dictionary with all measurements (in mm) and severity estimation.
        """
        if not landmarks.get('success', False):
            return self._empty_measurements()

        # Compute pixel-to-mm calibration factor
        px_to_mm_right = self._compute_calibration(landmarks['right_iris_width_px'])
        px_to_mm_left = self._compute_calibration(landmarks['left_iris_width_px'])

        # ── Right eye measurements ──
        re = self._measure_single_eye(
            upper_lid=landmarks['right_upper_lid'],
            lower_lid=landmarks['right_lower_lid'],
            pupil=landmarks['right_pupil'],
            eye_contour=landmarks['right_eye_contour'],
            brow_contour=landmarks['right_brow_contour'],
            px_to_mm=px_to_mm_right,
        )

        # ── Left eye measurements ──
        le = self._measure_single_eye(
            upper_lid=landmarks['left_upper_lid'],
            lower_lid=landmarks['left_lower_lid'],
            pupil=landmarks['left_pupil'],
            eye_contour=landmarks['left_eye_contour'],
            brow_contour=landmarks['left_brow_contour'],
            px_to_mm=px_to_mm_left,
        )

        # ── Inter-canthal distance ──
        icd_px = np.linalg.norm(
            landmarks['right_eye'][2] - landmarks['left_eye'][0]
        )
        icd_mm = icd_px * ((px_to_mm_right + px_to_mm_left) / 2)

        # ── Asymmetry metrics (important for GO) ──
        pf_asymmetry = abs(re['pf_height_mm'] - le['pf_height_mm'])
        mrd1_asymmetry = abs(re['mrd1_mm'] - le['mrd1_mm'])
        mrd2_asymmetry = abs(re['mrd2_mm'] - le['mrd2_mm'])

        # ── Lid retraction estimation ──
        # Method 1: Absolute MRD1 deviation from population normal
        re_retraction_abs = self._estimate_lid_retraction(re['mrd1_mm'])
        le_retraction_abs = self._estimate_lid_retraction(le['mrd1_mm'])
        max_retraction_abs = max(re_retraction_abs, le_retraction_abs)

        # Method 2: Inter-eye asymmetry-based lid retraction
        # Rationale: In unilateral or asymmetric GO, the absolute MRD1
        # may remain within normal range in both eyes, but a ≥0.3 mm
        # difference between eyes indicates pathological lid retraction.
        # The total asymmetry-based retraction is defined as
        # |ΔMRD1| + |ΔMRD2|, capturing both upper and lower lid
        # components of the asymmetric palpebral fissure widening.
        ASYMMETRY_THRESHOLD_MM = 0.3
        asymmetry_lid_retraction = 0.0
        has_asymmetric_retraction = False
        if mrd1_asymmetry >= ASYMMETRY_THRESHOLD_MM or mrd2_asymmetry >= ASYMMETRY_THRESHOLD_MM:
            asymmetry_lid_retraction = mrd1_asymmetry + mrd2_asymmetry
            has_asymmetric_retraction = True

        # Use the GREATER of the two methods as the effective lid retraction
        max_retraction = max(max_retraction_abs, asymmetry_lid_retraction)

        # Per-eye retraction: keep absolute method for individual eyes
        re_retraction = re_retraction_abs
        le_retraction = le_retraction_abs

        # ── Inferior scleral show detection (safety-net for GO) ──
        # Even when the DL model classifies as Healthy, the presence of
        # inferior scleral show is a strong clinical indicator of lower
        # lid retraction / proptosis and should flag the case for review.
        re_inf_scleral = re.get('inf_scleral_show_mm', 0.0)
        le_inf_scleral = le.get('inf_scleral_show_mm', 0.0)
        max_inf_scleral_show = max(re_inf_scleral, le_inf_scleral)
        has_inf_scleral_show = max_inf_scleral_show > 0.5  # >0.5mm is clinically relevant

        # ── Exophthalmos index (estimated from 2D features) ──
        re_exo_index = self._estimate_exophthalmos_index(re, landmarks, 'right')
        le_exo_index = self._estimate_exophthalmos_index(le, landmarks, 'left')
        max_exo_index = max(re_exo_index, le_exo_index)

        # ── Soft tissue score (estimated from periorbital features) ──
        soft_tissue_score = self._estimate_soft_tissue_involvement(
            re, le, landmarks
        )

        # ── Severity classification ──
        severity = self._classify_severity(
            max_retraction, max_exo_index, soft_tissue_score,
            has_asymmetric_retraction=has_asymmetric_retraction,
            asymmetry_lid_retraction=asymmetry_lid_retraction,
            has_inf_scleral_show=has_inf_scleral_show,
            max_inf_scleral_show=max_inf_scleral_show,
        )

        return {
            # Per-eye measurements
            'right_eye': re,
            'left_eye': le,

            # Global measurements
            'intercanthal_distance_mm': round(icd_mm, 2),
            'pf_asymmetry_mm': round(pf_asymmetry, 2),
            'mrd1_asymmetry_mm': round(mrd1_asymmetry, 2),
            'mrd2_asymmetry_mm': round(mrd2_asymmetry, 2),

            # TED-specific estimations
            'max_lid_retraction_mm': round(max_retraction, 2),
            'right_lid_retraction_mm': round(re_retraction, 2),
            'left_lid_retraction_mm': round(le_retraction, 2),
            'max_exophthalmos_index': round(max_exo_index, 2),
            'soft_tissue_score': round(soft_tissue_score, 2),

            # Asymmetry-based lid retraction
            'has_asymmetric_retraction': has_asymmetric_retraction,
            'asymmetry_lid_retraction_mm': round(asymmetry_lid_retraction, 2),

            # Inferior scleral show
            'has_inf_scleral_show': has_inf_scleral_show,
            'max_inf_scleral_show_mm': round(max_inf_scleral_show, 2),

            # Severity classification
            'severity_class': severity['class'],
            'severity_label': severity['label'],
            'severity_reasons': severity['reasons'],
            'severity_confidence': severity['confidence'],

            # Calibration info
            'px_to_mm_right': round(px_to_mm_right, 4),
            'px_to_mm_left': round(px_to_mm_left, 4),

            'success': True,
        }

    def _compute_calibration(self, iris_width_px: float) -> float:
        """
        Compute pixel-to-mm conversion factor using iris diameter.

        The average horizontal visible iris diameter (HVID) is ~11.7 mm.
        calibration = HVID_mm / iris_width_pixels
        """
        if iris_width_px <= 0:
            return 0.0
        return self.cfg.average_iris_diameter_mm / iris_width_px

    def _measure_single_eye(
        self,
        upper_lid: np.ndarray,
        lower_lid: np.ndarray,
        pupil: np.ndarray,
        eye_contour: np.ndarray,
        brow_contour: np.ndarray,
        px_to_mm: float,
    ) -> Dict:
        """Compute measurements for a single eye."""

        # MRD1: Upper lid margin to pupil center (vertical distance)
        mrd1_px = abs(pupil[1] - upper_lid[1])
        mrd1_mm = mrd1_px * px_to_mm

        # MRD2: Lower lid margin to pupil center
        mrd2_px = abs(lower_lid[1] - pupil[1])
        mrd2_mm = mrd2_px * px_to_mm

        # Palpebral fissure height
        pf_px = abs(lower_lid[1] - upper_lid[1])
        pf_mm = pf_px * px_to_mm

        # Palpebral fissure width (horizontal)
        if len(eye_contour) >= 4:
            leftmost = eye_contour[np.argmin(eye_contour[:, 0])]
            rightmost = eye_contour[np.argmax(eye_contour[:, 0])]
            pf_width_px = abs(rightmost[0] - leftmost[0])
        else:
            pf_width_px = pf_px * 2.5  # approximate
        pf_width_mm = pf_width_px * px_to_mm

        # Upper lid crease to lid margin (if brow landmarks available)
        if len(brow_contour) >= 4:
            brow_lowest = brow_contour[np.argmax(brow_contour[:, 1])]
            lid_crease_px = abs(upper_lid[1] - brow_lowest[1])
            lid_crease_mm = lid_crease_px * px_to_mm
        else:
            lid_crease_mm = 0.0

        # Scleral show (inferior) — lower lid below limbus
        # Positive value indicates inferior scleral show
        expected_lower_limbus_y = pupil[1] + (self.cfg.average_iris_diameter_mm / 2) / px_to_mm if px_to_mm > 0 else 0
        if px_to_mm > 0:
            inf_scleral_show_px = lower_lid[1] - expected_lower_limbus_y
            inf_scleral_show_mm = max(0, inf_scleral_show_px * px_to_mm)
        else:
            inf_scleral_show_mm = 0.0

        # Superior scleral show
        expected_upper_limbus_y = pupil[1] - (self.cfg.average_iris_diameter_mm / 2) / px_to_mm if px_to_mm > 0 else 0
        if px_to_mm > 0:
            sup_scleral_show_px = expected_upper_limbus_y - upper_lid[1]
            sup_scleral_show_mm = max(0, sup_scleral_show_px * px_to_mm)
        else:
            sup_scleral_show_mm = 0.0

        return {
            'mrd1_mm': round(mrd1_mm, 2),
            'mrd2_mm': round(mrd2_mm, 2),
            'pf_height_mm': round(pf_mm, 2),
            'pf_width_mm': round(pf_width_mm, 2),
            'lid_crease_mm': round(lid_crease_mm, 2),
            'inf_scleral_show_mm': round(inf_scleral_show_mm, 2),
            'sup_scleral_show_mm': round(sup_scleral_show_mm, 2),
            'mrd1_px': round(mrd1_px, 1),
            'mrd2_px': round(mrd2_px, 1),
            'pf_height_px': round(pf_px, 1),
        }

    def _estimate_lid_retraction(self, mrd1_mm: float) -> float:
        """
        Estimate upper lid retraction from MRD1.

        Lid retraction = MRD1 - normal MRD1
        Normal MRD1 ≈ 4.0 mm (varies by ethnicity/age).

        Returns:
            Estimated lid retraction in mm (0 if within normal range).
        """
        retraction = mrd1_mm - self.cfg.normal_mrd1_mm
        return max(0.0, retraction)

    def _estimate_exophthalmos_index(
        self,
        eye_measurements: Dict,
        landmarks: dict,
        side: str,
    ) -> float:
        """
        Estimate relative exophthalmos from 2D photo features.

        True exophthalmos requires Hertel exophthalmometry. From 2D photos,
        we use surrogate markers:
          1. Increased palpebral fissure height
          2. Inferior scleral show
          3. Superior scleral show
          4. Increased MRD1 + MRD2

        The exophthalmos index is a composite score (in estimated mm above normal)
        that correlates with but does NOT replace Hertel measurement.
        """
        # Palpebral fissure excess above normal
        pf_excess = max(0, eye_measurements['pf_height_mm'] - self.cfg.normal_pf_height_mm)

        # Scleral show component
        scleral_component = (
            eye_measurements['inf_scleral_show_mm'] +
            eye_measurements['sup_scleral_show_mm']
        )

        # MRD excess
        mrd_excess = max(0, eye_measurements['mrd1_mm'] - self.cfg.normal_mrd1_mm)

        # Weighted composite — empirically weighted
        # PF excess is the strongest 2D correlate of exophthalmos
        exo_index = (pf_excess * 0.5) + (scleral_component * 0.3) + (mrd_excess * 0.2)

        return exo_index

    def _estimate_soft_tissue_involvement(
        self,
        right_eye: Dict,
        left_eye: Dict,
        landmarks: dict,
    ) -> float:
        """
        Estimate soft tissue involvement score from landmarks.

        Soft tissue signs that can be approximated from photos:
          - Increased lid crease height (edema pushes crease up)
          - Increased PF height (tissue swelling)
          - Asymmetry (unilateral swelling)

        Returns a score from 0 (none) to 3 (severe).
        """
        score = 0.0

        # Lid crease height increase
        for eye in [right_eye, left_eye]:
            if eye['lid_crease_mm'] > self.cfg.normal_lid_crease_mm + 2:
                score += 0.5

        # Significant palpebral fissure asymmetry
        pf_diff = abs(right_eye['pf_height_mm'] - left_eye['pf_height_mm'])
        if pf_diff > 2.0:
            score += 1.0
        elif pf_diff > 1.0:
            score += 0.5

        # Both eyes with enlarged PF
        for eye in [right_eye, left_eye]:
            if eye['pf_height_mm'] > self.cfg.normal_pf_height_mm + 2:
                score += 0.5

        return min(score, 3.0)

    def _classify_severity(
        self,
        max_retraction: float,
        max_exo_index: float,
        soft_tissue_score: float,
        has_asymmetric_retraction: bool = False,
        asymmetry_lid_retraction: float = 0.0,
        has_inf_scleral_show: bool = False,
        max_inf_scleral_show: float = 0.0,
    ) -> Dict:
        """
        Classify GO severity based on measurement thresholds.

        Incorporates three complementary detection strategies:
          1. Absolute MRD1 deviation from population normal
          2. Inter-eye MRD1/MRD2 asymmetry (≥0.3 mm difference)
          3. Inferior scleral show as an independent GO indicator

        Returns dict with class (0/1/2), label, and reasons.
        """
        reasons = []

        # Check if any TED features are present
        has_retraction = max_retraction > 0.5  # >0.5mm is detectable
        has_exo = max_exo_index > 0.5
        has_soft_tissue = soft_tissue_score > 0.5

        # Inferior scleral show alone is a GO sign even if other metrics
        # are borderline — it indicates lower lid retraction or proptosis
        if not (has_retraction or has_exo or has_soft_tissue or
                has_inf_scleral_show or has_asymmetric_retraction):
            return {
                'class': 0,
                'label': 'Healthy',
                'reasons': ['No significant lid retraction, exophthalmos, scleral show, or soft tissue changes detected'],
                'confidence': 0.0,
            }

        # Check moderate-severe criteria (ANY of the following)
        is_moderate_severe = False

        if max_retraction >= self.cfg.lid_retraction_mild_max:
            is_moderate_severe = True
            if has_asymmetric_retraction and asymmetry_lid_retraction >= self.cfg.lid_retraction_mild_max:
                reasons.append(
                    f"Asymmetric lid retraction (|ΔMRD1|+|ΔMRD2|) = {asymmetry_lid_retraction:.1f}mm "
                    f">= {self.cfg.lid_retraction_mild_max}mm threshold"
                )
            else:
                reasons.append(
                    f"Lid retraction {max_retraction:.1f}mm >= {self.cfg.lid_retraction_mild_max}mm threshold"
                )

        if max_exo_index >= self.cfg.exophthalmos_mild_max:
            is_moderate_severe = True
            reasons.append(
                f"Exophthalmos index {max_exo_index:.1f}mm >= {self.cfg.exophthalmos_mild_max}mm threshold"
            )

        if soft_tissue_score >= 2.0:
            is_moderate_severe = True
            reasons.append(
                f"Significant soft tissue involvement (score {soft_tissue_score:.1f}/3.0)"
            )

        # Inferior scleral show ≥1.0mm as a moderate-severe criterion
        if has_inf_scleral_show and max_inf_scleral_show >= 1.0:
            is_moderate_severe = True
            reasons.append(
                f"Inferior scleral show {max_inf_scleral_show:.1f}mm — suggests lower lid retraction or proptosis"
            )

        if is_moderate_severe:
            confidence = min(1.0, (max_retraction / 4.0 + max_exo_index / 6.0 +
                                   soft_tissue_score / 3.0 +
                                   (0.2 if has_inf_scleral_show else 0)) / 2)
            return {
                'class': 2,
                'label': 'Moderate-Severe GO',
                'reasons': reasons,
                'confidence': round(confidence, 3),
            }

        # Mild GO
        reasons = []
        if has_retraction:
            reasons.append(f"Mild lid retraction: {max_retraction:.1f}mm (<{self.cfg.lid_retraction_mild_max}mm)")
        if has_asymmetric_retraction:
            reasons.append(
                f"Asymmetric lid retraction detected (|ΔMRD1|+|ΔMRD2| = {asymmetry_lid_retraction:.1f}mm)"
            )
        if has_exo:
            reasons.append(f"Mild exophthalmos index: {max_exo_index:.1f}mm (<{self.cfg.exophthalmos_mild_max}mm)")
        if has_soft_tissue:
            reasons.append(f"Minimal soft tissue involvement (score {soft_tissue_score:.1f}/3.0)")
        if has_inf_scleral_show and max_inf_scleral_show < 1.0:
            reasons.append(f"Mild inferior scleral show: {max_inf_scleral_show:.1f}mm")

        indicator_count = sum([has_retraction, has_asymmetric_retraction,
                               has_exo, has_soft_tissue, has_inf_scleral_show])
        return {
            'class': 1,
            'label': 'Mild GO',
            'reasons': reasons,
            'confidence': round(min(1.0, indicator_count / 4), 3),
        }

    def _empty_measurements(self) -> Dict:
        empty_eye = {
            'mrd1_mm': 0, 'mrd2_mm': 0, 'pf_height_mm': 0, 'pf_width_mm': 0,
            'lid_crease_mm': 0, 'inf_scleral_show_mm': 0, 'sup_scleral_show_mm': 0,
            'mrd1_px': 0, 'mrd2_px': 0, 'pf_height_px': 0,
        }
        return {
            'right_eye': empty_eye, 'left_eye': empty_eye,
            'intercanthal_distance_mm': 0, 'pf_asymmetry_mm': 0,
            'mrd1_asymmetry_mm': 0, 'mrd2_asymmetry_mm': 0,
            'max_lid_retraction_mm': 0,
            'right_lid_retraction_mm': 0, 'left_lid_retraction_mm': 0,
            'max_exophthalmos_index': 0, 'soft_tissue_score': 0,
            'has_asymmetric_retraction': False, 'asymmetry_lid_retraction_mm': 0,
            'has_inf_scleral_show': False, 'max_inf_scleral_show_mm': 0,
            'severity_class': 0, 'severity_label': 'Unknown',
            'severity_reasons': ['Landmarks not detected'],
            'severity_confidence': 0, 'px_to_mm_right': 0, 'px_to_mm_left': 0,
            'success': False,
        }

    def format_report(self, measurements: Dict) -> str:
        """Generate a formatted clinical measurement report."""
        if not measurements.get('success', False):
            return "Measurements unavailable — landmark detection failed."

        lines = [
            "=" * 60,
            "  PERIOCULAR MEASUREMENTS — THYROID ORBITOPATHY ASSESSMENT",
            "=" * 60,
            "",
            "  RIGHT EYE:",
            f"    MRD1:                    {measurements['right_eye']['mrd1_mm']:.1f} mm",
            f"    MRD2:                    {measurements['right_eye']['mrd2_mm']:.1f} mm",
            f"    Palpebral fissure (H):   {measurements['right_eye']['pf_height_mm']:.1f} mm",
            f"    Palpebral fissure (W):   {measurements['right_eye']['pf_width_mm']:.1f} mm",
            f"    Sup. scleral show:       {measurements['right_eye']['sup_scleral_show_mm']:.1f} mm",
            f"    Inf. scleral show:       {measurements['right_eye']['inf_scleral_show_mm']:.1f} mm",
            f"    Est. lid retraction:     {measurements['right_lid_retraction_mm']:.1f} mm",
            "",
            "  LEFT EYE:",
            f"    MRD1:                    {measurements['left_eye']['mrd1_mm']:.1f} mm",
            f"    MRD2:                    {measurements['left_eye']['mrd2_mm']:.1f} mm",
            f"    Palpebral fissure (H):   {measurements['left_eye']['pf_height_mm']:.1f} mm",
            f"    Palpebral fissure (W):   {measurements['left_eye']['pf_width_mm']:.1f} mm",
            f"    Sup. scleral show:       {measurements['left_eye']['sup_scleral_show_mm']:.1f} mm",
            f"    Inf. scleral show:       {measurements['left_eye']['inf_scleral_show_mm']:.1f} mm",
            f"    Est. lid retraction:     {measurements['left_lid_retraction_mm']:.1f} mm",
            "",
            "  ASYMMETRY:",
            f"    PF height difference:    {measurements['pf_asymmetry_mm']:.1f} mm",
            f"    MRD1 difference:         {measurements['mrd1_asymmetry_mm']:.1f} mm",
            "",
            "  SEVERITY ASSESSMENT:",
            f"    Max lid retraction:      {measurements['max_lid_retraction_mm']:.1f} mm"
            f"  {'(≥2mm → Mod-Severe)' if measurements['max_lid_retraction_mm'] >= 2 else '(<2mm → Mild)'}",
            f"    Exophthalmos index:      {measurements['max_exophthalmos_index']:.1f} mm"
            f"  {'(≥3mm → Mod-Severe)' if measurements['max_exophthalmos_index'] >= 3 else '(<3mm → Mild)'}",
            f"    Soft tissue score:       {measurements['soft_tissue_score']:.1f} / 3.0",
            "",
            f"  ➤ Classification:  {measurements['severity_label']}",
        ]

        for reason in measurements.get('severity_reasons', []):
            lines.append(f"    • {reason}")

        lines.extend([
            "",
            "  NOTE: Measurements estimated from 2D photographs.",
            "  Exophthalmos requires Hertel exophthalmometry for confirmation.",
            "  Pixel-to-mm calibration via iris diameter (HVID = 11.7 mm).",
            "=" * 60,
        ])

        return "\n".join(lines)
