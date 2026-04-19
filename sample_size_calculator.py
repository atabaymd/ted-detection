#!/usr/bin/env python3
"""
═══════════════════════════════════════════════════════════════════
  Sample Size Calculator — TED Detector Prospective Validation Study
═══════════════════════════════════════════════════════════════════

Purpose:
  Given pilot sensitivity & specificity estimates from the training
  dataset (750 healthy + 92 GO), this script calculates the minimum
  number of subjects needed in a prospective validation study to
  demonstrate that the model works with adequate statistical confidence.

Methodology:
  1. Single-proportion method (Buderer, 1996) for sensitivity and
     specificity separately
  2. Obuchowski (1998) method for AUC-based sample size
  3. Prevalence-adjusted total enrollment

Usage:
  1. Train the model → get cross-validated sensitivity, specificity, AUC
  2. Edit the PILOT RESULTS section below with your actual values
  3. Run:  python3 sample_size_calculator.py

Reference:
  Buderer NMF. Statistical methodology: I. Incorporating the prevalence
  of disease into the sample size calculation for sensitivity and
  specificity. Acad Emerg Med. 1996;3(9):895-900.

  Obuchowski NA. Sample size calculations in studies of test accuracy.
  Stat Methods Med Res. 1998;7(4):371-392.
═══════════════════════════════════════════════════════════════════
"""

import math
from scipy.stats import norm
import numpy as np


# ═════════════════════════════════════════════════════════════════
# ▼▼▼  EDIT THIS SECTION WITH YOUR PILOT RESULTS  ▼▼▼
# ═════════════════════════════════════════════════════════════════

# --- From your 3-fold cross-validation results ---
# Replace these placeholder values with your actual results.

PILOT_SENSITIVITY = 0.85      # e.g., 0.85 means 85% of GO cases detected
PILOT_SPECIFICITY = 0.90      # e.g., 0.90 means 90% of healthy cases correctly classified
PILOT_AUC         = 0.92      # macro-averaged AUC-ROC from cross-validation

# --- Prevalence of GO among newly admitted patients ---
# This is the proportion of GO patients you expect in your
# target population (newly admitted ophthalmology patients).
# If unsure, use your institutional records or estimate.
# A typical range for a general ophthalmology clinic might be 1-5%.
# For a thyroid/endocrine referral clinic, it could be 10-30%.

PREVALENCE = 0.10             # 10% prevalence — adjust to your setting

# ═════════════════════════════════════════════════════════════════
# ▲▲▲  END OF EDITABLE SECTION  ▲▲▲
# ═════════════════════════════════════════════════════════════════


def sample_size_sensitivity_specificity(
    metric_value: float,
    margin_of_error: float,
    alpha: float = 0.05
) -> int:
    """
    Buderer's single-proportion formula for diagnostic test validation.

    This answers: "How many DISEASED (or NON-DISEASED) subjects do I need
    so that the 95% CI for sensitivity (or specificity) has a half-width
    no larger than 'margin_of_error'?"

    Formula:  n = Z²(α/2) × p × (1 − p) / d²

    Parameters:
        metric_value:    anticipated sensitivity or specificity (0-1)
        margin_of_error: desired half-width of the 95% CI (e.g., 0.05 = ±5%)
        alpha:           significance level (default 0.05 for 95% CI)

    Returns:
        Required number of diseased subjects (for sensitivity) or
        non-diseased subjects (for specificity).
    """
    z = norm.ppf(1 - alpha / 2)  # 1.96 for α=0.05
    p = metric_value
    d = margin_of_error

    # Core formula
    n = (z ** 2) * p * (1 - p) / (d ** 2)

    return math.ceil(n)


def sample_size_auc_obuchowski(
    expected_auc: float,
    null_auc: float = 0.50,
    alpha: float = 0.05,
    power: float = 0.80,
    kappa: float = 1.0
) -> dict:
    """
    Obuchowski's method for AUC-based sample size.

    This answers: "How many subjects do I need to demonstrate that
    the AUC is significantly greater than chance (0.50)?"

    Parameters:
        expected_auc: anticipated AUC from pilot data
        null_auc:     AUC under H₀ (0.50 = non-informative)
        alpha:        significance level
        power:        desired statistical power (1 − β)
        kappa:        ratio of non-diseased to diseased (n⁻/n⁺)

    Returns:
        Dictionary with required n_positive, n_negative, n_total
    """
    z_alpha = norm.ppf(1 - alpha / 2)
    z_beta = norm.ppf(power)

    # Variance of AUC under null and alternative (Hanley & McNeil approx)
    def auc_variance(auc, n_pos, n_neg):
        q1 = auc / (2 - auc)
        q2 = 2 * auc ** 2 / (1 + auc)
        return (auc * (1 - auc) + (n_pos - 1) * (q1 - auc ** 2) +
                (n_neg - 1) * (q2 - auc ** 2)) / (n_pos * n_neg)

    # Iterative approach: start with a guess, refine
    # Use simplified formula first
    delta = expected_auc - null_auc

    # Simplified Obuchowski formula for initial estimate
    # V0 = variance under null, V1 = variance under alternative
    # n+ = [(z_α√V0 + z_β√V1) / δ]²

    # For AUC, approximate variances using Hanley-McNeil
    # Under null (AUC=0.5): Var ≈ 1/12 per subject
    # Under alternative: use pilot AUC

    best_n = None
    for n_pos in range(10, 5000):
        n_neg = math.ceil(n_pos * kappa)
        var_alt = auc_variance(expected_auc, n_pos, n_neg)
        var_null = auc_variance(null_auc, n_pos, n_neg)
        se_alt = math.sqrt(var_alt)
        se_null = math.sqrt(var_null)

        # Test statistic threshold
        z_stat = delta / se_alt
        # Power check
        achieved_power = norm.cdf(z_stat - z_alpha)

        if achieved_power >= power:
            best_n = {"n_positive": n_pos, "n_negative": n_neg,
                      "n_total": n_pos + n_neg, "achieved_power": achieved_power}
            break

    if best_n is None:
        best_n = {"n_positive": 5000, "n_negative": math.ceil(5000 * kappa),
                  "n_total": 5000 + math.ceil(5000 * kappa),
                  "achieved_power": 0.0, "note": "Did not converge"}

    return best_n


def total_enrollment(n_diseased: int, n_nondiseased: int, prevalence: float) -> int:
    """
    Calculate total enrollment needed given disease prevalence.

    If you need 50 GO patients and prevalence is 10%, you'd need
    to screen 50/0.10 = 500 patients total to find 50 GO cases.
    But you also need enough healthy controls — check both.
    """
    # Total needed to achieve n_diseased
    total_from_diseased = math.ceil(n_diseased / prevalence)

    # Total needed to achieve n_nondiseased
    total_from_nondiseased = math.ceil(n_nondiseased / (1 - prevalence))

    # Take the larger (binding constraint)
    return max(total_from_diseased, total_from_nondiseased)


def run_calculations():
    """Run complete sample size analysis and print formatted report."""

    print()
    print("═" * 70)
    print("  SAMPLE SIZE CALCULATION — TED Detector Validation Study")
    print("═" * 70)
    print()

    # ── Input Summary ──
    print("┌─ PILOT ESTIMATES (from 3-fold cross-validation) ─────────────┐")
    print(f"│  Sensitivity:  {PILOT_SENSITIVITY:.2%}                                      │")
    print(f"│  Specificity:  {PILOT_SPECIFICITY:.2%}                                      │")
    print(f"│  AUC-ROC:      {PILOT_AUC:.4f}                                    │")
    print(f"│  Prevalence:   {PREVALENCE:.1%} (expected in target population)       │")
    print("└──────────────────────────────────────────────────────────────┘")

    # ══════════════════════════════════════════════════════════════
    # METHOD 1: Buderer's single-proportion method
    # ══════════════════════════════════════════════════════════════

    print()
    print("━" * 70)
    print("  METHOD 1: Single-Proportion (Buderer, 1996)")
    print("━" * 70)
    print()
    print("  This method calculates how many GO-positive and GO-negative")
    print("  subjects are needed so that the 95% confidence intervals")
    print("  for sensitivity and specificity are acceptably narrow.")
    print()

    margins = [0.05, 0.07, 0.10, 0.15]  # ±5%, ±7%, ±10%, ±15%

    print(f"  {'Margin (d)':>12}  {'n(GO+) for Se':>16}  {'n(GO−) for Sp':>16}  {'Total Enrollment':>18}")
    print(f"  {'':>12}  {'(diseased)':>16}  {'(healthy)':>16}  {'(at prev=' + f'{PREVALENCE:.0%})':>18}")
    print("  " + "─" * 66)

    results_table = []
    for d in margins:
        n_diseased = sample_size_sensitivity_specificity(PILOT_SENSITIVITY, d)
        n_healthy = sample_size_sensitivity_specificity(PILOT_SPECIFICITY, d)
        total = total_enrollment(n_diseased, n_healthy, PREVALENCE)

        results_table.append((d, n_diseased, n_healthy, total))

        print(f"  ±{d:.0%} ({d*100:.0f}%)     {n_diseased:>10}        {n_healthy:>10}        {total:>10}")

    # Highlight recommended scenario
    print()
    print("  INTERPRETATION:")
    print("  ─────────────")

    # Find the ±5% row
    d5 = results_table[0]
    d10 = results_table[2]

    print(f"  • For ±5% precision (the standard for regulatory-grade validation):")
    print(f"    You need {d5[1]} GO patients and {d5[2]} healthy controls.")
    print(f"    At {PREVALENCE:.0%} prevalence → total enrollment: {d5[3]} patients.")
    print()
    print(f"  • For ±10% precision (acceptable for pilot/feasibility studies):")
    print(f"    You need {d10[1]} GO patients and {d10[2]} healthy controls.")
    print(f"    At {PREVALENCE:.0%} prevalence → total enrollment: {d10[3]} patients.")

    # ══════════════════════════════════════════════════════════════
    # METHOD 2: AUC-based (Obuchowski)
    # ══════════════════════════════════════════════════════════════

    print()
    print()
    print("━" * 70)
    print("  METHOD 2: AUC-Based (Obuchowski, 1998)")
    print("━" * 70)
    print()
    print("  This method calculates the sample size needed to demonstrate")
    print("  that the model's AUC is significantly better than chance (0.50).")
    print()

    for power in [0.80, 0.90]:
        result = sample_size_auc_obuchowski(
            PILOT_AUC, null_auc=0.50, power=power,
            kappa=(1 - PREVALENCE) / PREVALENCE
        )
        total = total_enrollment(
            result["n_positive"], result["n_negative"], PREVALENCE
        )
        print(f"  Power = {power:.0%}:")
        print(f"    n(GO+) = {result['n_positive']}, n(GO−) = {result['n_negative']}")
        print(f"    Total enrollment (at {PREVALENCE:.0%} prevalence): {total}")
        print(f"    Achieved power: {result['achieved_power']:.3f}")
        print()

    # ══════════════════════════════════════════════════════════════
    # METHOD 3: Practical recommendation
    # ══════════════════════════════════════════════════════════════

    print()
    print("━" * 70)
    print("  PRACTICAL RECOMMENDATION")
    print("━" * 70)
    print()

    # Use ±7% as a practical compromise
    d_rec = 0.07
    n_go = sample_size_sensitivity_specificity(PILOT_SENSITIVITY, d_rec)
    n_healthy = sample_size_sensitivity_specificity(PILOT_SPECIFICITY, d_rec)
    total_rec = total_enrollment(n_go, n_healthy, PREVALENCE)

    # Also consider 20% dropout
    total_with_dropout = math.ceil(total_rec * 1.20)

    print(f"  For a ±7% margin of error (a common compromise between")
    print(f"  statistical rigor and practical feasibility):")
    print()
    print(f"    Minimum GO patients needed:      {n_go}")
    print(f"    Minimum healthy controls needed:  {n_healthy}")
    print(f"    Total enrollment at {PREVALENCE:.0%} prevalence: {total_rec}")
    print(f"    With 20% dropout allowance:       {total_with_dropout}")
    print()
    print(f"  The binding constraint is {'sensitivity (GO patients)' if n_go / PREVALENCE > n_healthy / (1 - PREVALENCE) else 'specificity (healthy subjects)'}.")
    print(f"  At {PREVALENCE:.0%} prevalence, finding enough GO patients is the")
    print(f"  main enrollment challenge.")
    print()

    # ══════════════════════════════════════════════════════════════
    # SENSITIVITY ANALYSIS: varying prevalence
    # ══════════════════════════════════════════════════════════════

    print()
    print("━" * 70)
    print("  SENSITIVITY ANALYSIS: Effect of Prevalence on Total Enrollment")
    print("━" * 70)
    print()
    print(f"  (Using ±7% margin for both sensitivity and specificity)")
    print()
    print(f"  {'Prevalence':>12}  {'n(GO+)':>8}  {'n(GO−)':>8}  {'Total':>8}  {'Setting example':>30}")
    print("  " + "─" * 70)

    prev_scenarios = [
        (0.02, "General population screening"),
        (0.05, "General ophthalmology clinic"),
        (0.10, "Endocrinology referral clinic"),
        (0.15, "Thyroid disease clinic"),
        (0.25, "Graves' disease follow-up"),
        (0.50, "Enriched/case-control design"),
    ]

    for prev, setting in prev_scenarios:
        n_g = sample_size_sensitivity_specificity(PILOT_SENSITIVITY, d_rec)
        n_h = sample_size_sensitivity_specificity(PILOT_SPECIFICITY, d_rec)
        tot = total_enrollment(n_g, n_h, prev)
        print(f"  {prev:>10.0%}    {n_g:>6}    {n_h:>6}    {tot:>6}  {setting:>30}")

    print()
    print("  NOTE: An enriched (case-control) design with 1:1 or 1:2")
    print("  GO-to-healthy ratio is the most efficient strategy, but")
    print("  does not reflect real-world prevalence and may overestimate")
    print("  positive predictive value. A consecutive-enrollment design")
    print("  better reflects clinical deployment conditions.")

    # ══════════════════════════════════════════════════════════════
    # MANUSCRIPT-READY TEXT
    # ══════════════════════════════════════════════════════════════

    print()
    print()
    print("━" * 70)
    print("  MANUSCRIPT-READY SAMPLE SIZE STATEMENT")
    print("━" * 70)
    print()

    rec_d = 0.07
    n_go_rec = sample_size_sensitivity_specificity(PILOT_SENSITIVITY, rec_d)
    n_h_rec = sample_size_sensitivity_specificity(PILOT_SPECIFICITY, rec_d)
    total_final = total_enrollment(n_go_rec, n_h_rec, PREVALENCE)
    total_dropout = math.ceil(total_final * 1.20)

    text = (
        f"  \"Based on the pilot study estimates of sensitivity "
        f"({PILOT_SENSITIVITY:.1%}) and\n"
        f"  specificity ({PILOT_SPECIFICITY:.1%}) obtained from 3-fold "
        f"cross-validation on\n"
        f"  {750 + 92} photographs, the sample size for the prospective "
        f"validation study\n"
        f"  was calculated using the single-proportion method (Buderer, "
        f"1996) with\n"
        f"  a two-sided 95% confidence interval and a margin of error of "
        f"±{rec_d:.0%}.\n"
        f"  A minimum of {n_go_rec} GO-positive and {n_h_rec} GO-negative "
        f"subjects were required.\n"
        f"  Assuming a GO prevalence of {PREVALENCE:.0%} among newly "
        f"admitted patients, a\n"
        f"  minimum of {total_final} consecutive patients must be enrolled. "
        f"Accounting\n"
        f"  for a 20% rate of technical failures or exclusions, the target\n"
        f"  enrollment was set at {total_dropout} patients.\""
    )
    print(text)

    print()
    print("═" * 70)
    print("  END OF REPORT")
    print("═" * 70)
    print()


if __name__ == "__main__":
    run_calculations()
