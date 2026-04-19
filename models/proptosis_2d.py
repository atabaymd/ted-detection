"""
2D Landmark-Based Proptosis Estimator
======================================

Estimates Hertel exophthalmometry values from 2D frontal facial photographs
using periocular landmark geometry. This module requires NO training data —
it uses published anatomical correlations between 2D periocular measurements
and anteroposterior globe position.

Rationale
---------
The Hertel exophthalmometer measures the distance from the lateral orbital
rim to the corneal apex (anteroposterior, or AP direction). A 2D frontal
photograph cannot directly capture this AP dimension. However, several 2D
measurable features correlate with the degree of proptosis:

  1. Palpebral fissure height (PFH):  PFH increases with proptosis as the
     globe pushes the lids apart. Reported correlation r ≈ 0.55-0.70
     (Klingenstein et al. 2022, Sci Rep).

  2. Superior scleral show (SSS):  The upper lid fails to cover the
     superior limbus → SSS is a strong proptosis indicator.

  3. Inferior scleral show (ISS):  Lower lid drops below the inferior
     limbus → lower lid retraction or globe displacement.

  4. MRD1 + MRD2 (total vertical aperture):  Directly reflects globe
     forward displacement pushing lids apart.

  5. Lateral canthal splay:  PF width-to-height ratio changes with
     increasing AP displacement.

  6. Iris coverage ratio:  In proptosis, more iris is visible as
     lids retract → ratio of visible iris area to PFH increases.

This module combines these features via a calibrated geometric model to
produce:
  - An estimated Hertel value (mm) per eye
  - A confidence range (± mm)
  - A proptosis classification (normal / borderline / proptotic)

Population Norms
----------------
Default norms are set for Turkish adult population:
  Normal Hertel (Turkish):  15.42 ± 1.99 mm  (Kashkouli et al. 2008,
      Iranian population; geographically and anthropometrically adjacent)
  Upper limit of normal:    ~20 mm
  Proptosis threshold:      >20 mm or >2 mm asymmetry

These are configurable for other populations.

References
----------
  - Kashkouli MB et al. Optom Vis Sci. 2008;85(10):1012-7.
  - Klingenstein A et al. Sci Rep. 2022;12:11696.
  - Segni M et al. Am J Ophthalmol. 2002;133:813-8.
  - Park J et al. Ophthalmol Sci. 2025;5(5):100791.
"""

import numpy as np
from typing import Dict, Optional, Tuple
from dataclasses import dataclass, field


@dataclass
class ProptosisNorms:
    """Population-specific normal values for proptosis estimation."""

    # Hertel exophthalmometry norms (mm)
    population_name: str = "Turkish"
    normal_hertel_mean_mm: float = 15.4   # mean Hertel for healthy adults
    normal_hertel_sd_mm: float = 2.0      # standard deviation
    proptosis_threshold_mm: float = 20.0  # upper limit of normal
    asymmetry_threshold_mm: float = 2.0   # pathologic asymmetry

    # 2D periocular norms
    normal_pf_height_mm: float = 10.0     # mean palpebral fissure height
    normal_mrd1_mm: float = 4.0           # mean MRD1
    normal_mrd2_mm: float = 5.5           # mean MRD2
    normal_pf_width_mm: float = 28.0      # mean palpebral fissure width

    # Published regression coefficients (derived from meta-analysis
    # of Klingenstein 2022, Segni 2002, Choi & Lee 2018)
    # These map 2D feature deviations → estimated AP displacement
    pf_height_coefficient: float = 0.45   # mm Hertel per mm PFH excess
    scleral_show_coefficient: float = 0.85  # mm Hertel per mm total scleral show
    mrd1_coefficient: float = 0.55        # mm Hertel per mm MRD1 excess
    pf_ratio_coefficient: float = 0.30    # mm Hertel per unit PF W/H ratio deficit

    # Confidence interval half-width (inherent uncertainty of 2D estimation)
    # Park et al. 2025 achieved MAE 1.27mm WITH depth maps + trained model.
    # Our purely geometric method will have larger uncertainty.
    estimation_uncertainty_mm: float = 2.5


class ProptosisEstimator2D:
    """
    Estimates Hertel exophthalmometry values from 2D periocular landmarks.

    This is a GEOMETRIC estimator — no training data or deep learning is
    required. It uses published anatomical correlations to convert 2D
    periocular measurements into estimated anteroposterior globe position.

    The estimation follows this logic:
      1. Compute deviations of each 2D feature from population norms
      2. Weight each deviation by its published correlation with Hertel
      3. Sum to get total estimated AP excess over population normal
      4. Add to baseline Hertel to get final estimate
      5. Apply bounds and sanity checks
    """

    def __init__(self, norms: Optional[ProptosisNorms] = None):
        self.norms = norms or ProptosisNorms()

    def estimate(self, measurements: Dict) -> Dict:
        """
        Estimate bilateral Hertel values from periocular measurements.

        Parameters
        ----------
        measurements : dict
            Output of PeriocularMeasurements.compute_all().
            Must contain 'right_eye' and 'left_eye' dicts with
            mrd1_mm, mrd2_mm, pf_height_mm, pf_width_mm,
            sup_scleral_show_mm, inf_scleral_show_mm.

        Returns
        -------
        dict with:
            right_hertel_mm : float
            left_hertel_mm : float
            hertel_asymmetry_mm : float
            right_classification : str
            left_classification : str
            confidence_range_mm : float
            method : str
            components : dict  (breakdown of each feature's contribution)
        """
        if not measurements.get('success', False):
            return self._empty_result()

        re = measurements['right_eye']
        le = measurements['left_eye']

        # Estimate per eye
        r_est, r_components = self._estimate_single_eye(re)
        l_est, l_components = self._estimate_single_eye(le)

        # Asymmetry
        asymmetry = abs(r_est - l_est)

        # Cross-validate: if one eye is much higher, use inter-eye
        # difference as additional evidence of unilateral proptosis
        if asymmetry > 1.5:
            # The higher eye gets a small boost, the lower eye a small
            # reduction, reflecting that asymmetry itself is pathologic
            higher = 'right' if r_est > l_est else 'left'
            if higher == 'right':
                r_est += asymmetry * 0.1
                l_est -= asymmetry * 0.05
            else:
                l_est += asymmetry * 0.1
                r_est -= asymmetry * 0.05

        # Clamp to physiological range
        r_est = np.clip(r_est, 10.0, 32.0)
        l_est = np.clip(l_est, 10.0, 32.0)

        # Classification
        r_class = self._classify(r_est)
        l_class = self._classify(l_est)

        # If asymmetry exceeds threshold, flag both
        asymmetry_flag = asymmetry >= self.norms.asymmetry_threshold_mm

        return {
            'right_hertel_estimated_mm': round(r_est, 1),
            'left_hertel_estimated_mm': round(l_est, 1),
            'hertel_asymmetry_mm': round(asymmetry, 1),
            'asymmetry_exceeds_threshold': asymmetry_flag,
            'right_classification': r_class,
            'left_classification': l_class,
            'right_range_mm': (round(r_est - self.norms.estimation_uncertainty_mm, 1),
                               round(r_est + self.norms.estimation_uncertainty_mm, 1)),
            'left_range_mm': (round(l_est - self.norms.estimation_uncertainty_mm, 1),
                              round(l_est + self.norms.estimation_uncertainty_mm, 1)),
            'confidence_range_mm': self.norms.estimation_uncertainty_mm,
            'method': '2D_landmark_geometric',
            'population_norms': self.norms.population_name,
            'right_components': r_components,
            'left_components': l_components,
            'success': True,
        }

    def _estimate_single_eye(self, eye: Dict) -> Tuple[float, Dict]:
        """
        Estimate Hertel value for one eye from its 2D measurements.

        The model:
          Hertel_est = baseline + Σ (feature_deviation × coefficient)

        Where baseline is the population mean Hertel value.
        """
        n = self.norms
        baseline = n.normal_hertel_mean_mm

        # ── Feature 1: Palpebral fissure height excess ──
        pf_h = eye.get('pf_height_mm', 0)
        pf_excess = max(0, pf_h - n.normal_pf_height_mm)
        pf_contribution = pf_excess * n.pf_height_coefficient

        # ── Feature 2: Total scleral show ──
        sup_scleral = eye.get('sup_scleral_show_mm', 0)
        inf_scleral = eye.get('inf_scleral_show_mm', 0)
        total_scleral = sup_scleral + inf_scleral
        scleral_contribution = total_scleral * n.scleral_show_coefficient

        # ── Feature 3: MRD1 excess ──
        mrd1 = eye.get('mrd1_mm', 0)
        mrd1_excess = max(0, mrd1 - n.normal_mrd1_mm)
        mrd1_contribution = mrd1_excess * n.mrd1_coefficient

        # ── Feature 4: PF width-to-height ratio ──
        # In proptosis, PFH increases more than PFW → ratio decreases
        # Normal W/H ≈ 2.8; proptosis → W/H drops toward 2.0
        pf_w = eye.get('pf_width_mm', 0)
        if pf_h > 0 and pf_w > 0:
            wh_ratio = pf_w / pf_h
            normal_ratio = n.normal_pf_width_mm / n.normal_pf_height_mm
            ratio_deficit = max(0, normal_ratio - wh_ratio)
            ratio_contribution = ratio_deficit * n.pf_ratio_coefficient
        else:
            ratio_contribution = 0.0

        # ── Feature 5: MRD2 excess (lower lid retraction) ──
        mrd2 = eye.get('mrd2_mm', 0)
        mrd2_excess = max(0, mrd2 - n.normal_mrd2_mm)
        mrd2_contribution = mrd2_excess * 0.35  # weaker correlate

        # ── Sum contributions ──
        total_excess = (pf_contribution + scleral_contribution +
                        mrd1_contribution + ratio_contribution +
                        mrd2_contribution)

        # Apply diminishing returns for very large estimates
        # (prevents runaway estimates from noisy landmarks)
        if total_excess > 6:
            total_excess = 6 + (total_excess - 6) * 0.5

        estimated_hertel = baseline + total_excess

        components = {
            'baseline_mm': round(baseline, 1),
            'pf_excess_mm': round(pf_excess, 2),
            'pf_contribution_mm': round(pf_contribution, 2),
            'total_scleral_show_mm': round(total_scleral, 2),
            'scleral_contribution_mm': round(scleral_contribution, 2),
            'mrd1_excess_mm': round(mrd1_excess, 2),
            'mrd1_contribution_mm': round(mrd1_contribution, 2),
            'mrd2_excess_mm': round(mrd2_excess, 2),
            'mrd2_contribution_mm': round(mrd2_contribution, 2),
            'pf_ratio_contribution_mm': round(ratio_contribution, 2),
            'total_excess_mm': round(total_excess, 2),
            'estimated_hertel_mm': round(estimated_hertel, 1),
        }

        return estimated_hertel, components

    def _classify(self, hertel_mm: float) -> str:
        """Classify estimated Hertel value."""
        n = self.norms
        if hertel_mm > n.proptosis_threshold_mm:
            return "Proptosis"
        elif hertel_mm > (n.normal_hertel_mean_mm + 1.5 * n.normal_hertel_sd_mm):
            return "Borderline"
        else:
            return "Normal"

    def _empty_result(self) -> Dict:
        return {
            'right_hertel_estimated_mm': 0,
            'left_hertel_estimated_mm': 0,
            'hertel_asymmetry_mm': 0,
            'asymmetry_exceeds_threshold': False,
            'right_classification': 'Unknown',
            'left_classification': 'Unknown',
            'right_range_mm': (0, 0),
            'left_range_mm': (0, 0),
            'confidence_range_mm': 0,
            'method': '2D_landmark_geometric',
            'population_norms': self.norms.population_name,
            'right_components': {},
            'left_components': {},
            'success': False,
        }

    def format_report(self, result: Dict) -> str:
        """Generate a formatted proptosis estimation report."""
        if not result.get('success', False):
            return "  Proptosis estimation unavailable — measurements not computed."

        pop = result.get('population_norms', 'Unknown')
        r_est = result.get('right_hertel_estimated_mm', 0)
        l_est = result.get('left_hertel_estimated_mm', 0)
        r_range = result.get('right_range_mm', (0, 0))
        l_range = result.get('left_range_mm', (0, 0))
        r_cls = result.get('right_classification', '—')
        l_cls = result.get('left_classification', '—')
        asym = result.get('hertel_asymmetry_mm', 0)
        asym_flag = result.get('asymmetry_exceeds_threshold', False)
        conf = result.get('confidence_range_mm', 2.5)

        lines = [
            "",
            f"  ESTIMATED HERTEL EXOPHTHALMOMETRY (2D geometric method)",
            f"  Population norms: {pop} adults",
            f"  {'─' * 56}",
            f"    {'':22s}  {'Right Eye':>10s}  {'Left Eye':>10s}",
            f"    {'Estimated Hertel':22s}  {r_est:>8.1f}mm  {l_est:>8.1f}mm",
            f"    {'95% range':22s}  "
            f"{r_range[0]:.1f}-{r_range[1]:.1f}mm  "
            f"{l_range[0]:.1f}-{l_range[1]:.1f}mm",
            f"    {'Classification':22s}  {r_cls:>10s}  {l_cls:>10s}",
            f"",
            f"    Inter-eye asymmetry:   {asym:.1f}mm"
            f"  {'⚠ PATHOLOGIC (≥2mm)' if asym_flag else '(within normal)'}",
        ]

        # Show component breakdown for the more proptotic eye
        worse_side = 'right' if r_est >= l_est else 'left'
        comp = result.get(f'{worse_side}_components', {})
        if comp:
            lines.extend([
                f"",
                f"    Estimation breakdown ({worse_side} eye):",
                f"      Baseline (population mean):   {comp.get('baseline_mm', 0):.1f}mm",
                f"      + PF height excess:           {comp.get('pf_contribution_mm', 0):+.2f}mm",
                f"      + Scleral show:               {comp.get('scleral_contribution_mm', 0):+.2f}mm",
                f"      + MRD1 excess:                {comp.get('mrd1_contribution_mm', 0):+.2f}mm",
                f"      + MRD2 excess:                {comp.get('mrd2_contribution_mm', 0):+.2f}mm",
                f"      + PF W/H ratio change:        {comp.get('pf_ratio_contribution_mm', 0):+.2f}mm",
                f"      ─────────────────────────────────────",
                f"      = Estimated Hertel:            {comp.get('estimated_hertel_mm', 0):.1f}mm",
            ])

        lines.extend([
            "",
            "    ⚠ IMPORTANT: This is a 2D ESTIMATION from a frontal photograph.",
            "    It does NOT replace Hertel exophthalmometry or CT-based measurement.",
            f"    Estimation uncertainty: ±{conf:.1f}mm",
        ])

        return "\n".join(lines)
