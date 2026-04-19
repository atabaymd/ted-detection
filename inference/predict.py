"""
Single-Image Prediction Pipeline.

Combines five complementary approaches for GO severity assessment:

  1. DEEP LEARNING CLASSIFICATION:
     - Binary: TED vs Healthy (if trained in binary mode)
     - Multi-class: Healthy / Mild GO / Moderate-Severe GO

  2. MEASUREMENT-BASED SEVERITY GRADING:
     - Uses PLN landmarks to estimate MRD1, MRD2, PF height
     - Lid retraction threshold: <2mm (Mild) vs >=2mm (Moderate-Severe)
     - Exophthalmos index: <3mm (Mild) vs >=3mm (Moderate-Severe)

  3. PROPTOSIS ESTIMATION (Hertel exophthalmometry):
     a) 2D Landmark-Based: Geometric estimation from periocular
        measurements (always available, no training data needed)
     b) ZoeDepth Dual-Stream: Deep learning regression from RGB
        + depth maps (requires trained model from paired data)

  4. OCULAR SEGMENTATION (DSR-Net inspired):
     - 7-class segmentation: sclera, iris, pupil, upper/lower lid, caruncle
     - Segmentation-based MRD1/MRD2/scleral show (more robust than landmarks)
     - Eyelid retraction grading: normal / upper_only / lower_only / both
     - Structure-specific ROI extraction for CAS (Han et al. Module VI)
     - Requires trained segmentation model (seg_model_path parameter)

  5. CAS INFLAMMATORY SIGN DETECTION:
     - Five CAS signs: RE, RC, SE, IC, CE
     - Two-stage trained models (TAOD-Net strategy)
     - ROI source: segmentation-based structure ROIs (preferred) OR
       rectangular landmark-based crops (fallback)
     - Requires trained CAS models (cas_model_dir parameter)

  The final output includes all available assessments, allowing
  clinicians to cross-reference the approaches.
"""

import cv2
import numpy as np
import torch
from torchvision import transforms
from pathlib import Path
from typing import Dict, Optional, Union
import json

from ted_config import Config
from models.pln import PeriocularLandmarkNetwork
from models.tdn import TEDDetectionNetwork
from models.measurements import PeriocularMeasurements
from models.proptosis_2d import ProptosisEstimator2D, ProptosisNorms
from models.cas_detector import (
    CAS_SIGNS, CAS_SIGN_NAMES, extract_all_rois, format_cas_report,
)
from data.preprocessing import FacePreprocessor
from inference.heatmap import HeatmapGenerator

# Conditional import for ZoeDepth-based estimator
try:
    from models.proptosis_zoedepth import ZoeDepthExophthalmometer
    _ZOEDEPTH_AVAILABLE = True
except ImportError:
    _ZOEDEPTH_AVAILABLE = False

# Conditional import for CAS estimator (requires trained models)
try:
    from models.cas_detector import CASEstimator
    _CAS_AVAILABLE = True
except ImportError:
    _CAS_AVAILABLE = False

# Conditional import for ocular segmentation (requires trained model)
try:
    from models.ocular_seg import OcularSegEstimator, extract_structure_rois
    _SEG_AVAILABLE = True
except ImportError:
    _SEG_AVAILABLE = False


class TEDPredictor:
    """
    End-to-end TED detection and severity grading from facial images.
    """

    def __init__(
        self,
        model_path: str,
        config: Config = None,
        device: str = "cuda",
        hertel_model_path: Optional[str] = None,
        cas_model_dir: Optional[str] = None,
        seg_model_path: Optional[str] = None,
    ):
        self.cfg = config or Config()
        self.device = device if torch.cuda.is_available() else "cpu"

        # Components
        self.pln = PeriocularLandmarkNetwork(device=self.device)
        self.preprocessor = FacePreprocessor(self.cfg.crop)
        self.measurer = PeriocularMeasurements(self.cfg.severity)
        self.heatmap_gen = HeatmapGenerator()

        # ── Proptosis estimation ──
        # Module A: 2D geometric (always available)
        self.proptosis_2d = ProptosisEstimator2D(ProptosisNorms())

        # Module B: ZoeDepth dual-stream (only if trained model provided)
        self.proptosis_zoedepth = None
        if hertel_model_path and Path(hertel_model_path).exists():
            if _ZOEDEPTH_AVAILABLE:
                try:
                    self.proptosis_zoedepth = ZoeDepthExophthalmometer(
                        hertel_model_path, device=self.device
                    )
                    print(f"[Predictor] ZoeDepth exophthalmometer loaded")
                except Exception as e:
                    print(f"[Predictor] ZoeDepth model load failed: {e}")
            else:
                print("[Predictor] ZoeDepth module not available (install timm)")

        # ── Ocular segmentation (for lid retraction grading + structure ROIs) ──
        self.seg_estimator = None
        if seg_model_path and Path(seg_model_path).exists():
            if _SEG_AVAILABLE:
                try:
                    self.seg_estimator = OcularSegEstimator(
                        seg_model_path, device=self.device,
                    )
                    if self.seg_estimator.available:
                        print(f"[Predictor] Ocular segmentation model loaded")
                    else:
                        self.seg_estimator = None
                except Exception as e:
                    print(f"[Predictor] Segmentation model load failed: {e}")
            else:
                print("[Predictor] Ocular segmentation module not available")

        # ── CAS inflammatory sign detection ──
        self.cas_estimator = None
        if cas_model_dir and Path(cas_model_dir).exists() and _CAS_AVAILABLE:
            try:
                self.cas_estimator = CASEstimator(
                    cas_model_dir, device=self.device,
                )
                if self.cas_estimator.available:
                    print(f"[Predictor] CAS sign detection loaded")
                else:
                    self.cas_estimator = None
            except Exception as e:
                print(f"[Predictor] CAS model load failed: {e}")

        # Load TED classification model
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        num_classes = checkpoint.get('num_classes', self.cfg.model.num_classes)

        self.model = TEDDetectionNetwork(
            pretrained=False,
            fusion_method=self.cfg.model.fusion_method,
            hidden_dims=self.cfg.model.mlp_hidden_dims,
            dropout_rate=self.cfg.model.dropout_rate,
            num_classes=num_classes,
        ).to(self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        self.num_classes = num_classes

        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                mean=list(self.cfg.train.normalize_mean),
                std=list(self.cfg.train.normalize_std),
            ),
        ])

        print(f"[Predictor] Model loaded ({num_classes}-class) from {model_path}")

    @torch.no_grad()
    def predict(
        self,
        image_input: Union[str, np.ndarray],
        generate_heatmap: bool = True,
        save_dir: Optional[str] = None,
    ) -> Dict:
        """
        Run full TED detection + severity grading pipeline.

        Returns dict with:
          - DL classification (probabilities per class)
          - Measurement-based severity assessment
          - Periocular measurements (MRD1, MRD2, PF, lid retraction, etc.)
          - Heatmaps (if requested)
          - Combined severity recommendation
        """
        # Load image
        if isinstance(image_input, str):
            image = cv2.imread(image_input)
            if image is None:
                return {'error': f"Could not load: {image_input}"}
            image_name = Path(image_input).stem
        else:
            image = image_input
            image_name = "input"

        # Preprocess face
        face = self.preprocessor.preprocess_face(image, self.cfg.train.face_resize)

        # Detect landmarks
        landmarks = self.pln.detect_landmarks(face)
        if not landmarks['success']:
            return {'error': "Landmark detection failed", 'face_image': face}

        # Crop patches
        patches = self.preprocessor.process_image(face, landmarks)
        if patches is None:
            return {'error': "Periocular cropping failed", 'face_image': face}

        # ── DL CLASSIFICATION ──
        left_rgb = cv2.cvtColor(patches['left_eye_patch'], cv2.COLOR_BGR2RGB)
        right_rgb = cv2.cvtColor(patches['pseudo_right_eye_patch'], cv2.COLOR_BGR2RGB)
        left_t = self.transform(left_rgb).unsqueeze(0).to(self.device)
        right_t = self.transform(right_rgb).unsqueeze(0).to(self.device)

        if generate_heatmap:
            self.model.register_heatmap_hooks()

        dl_result = self.model.predict(left_t, right_t)

        # ── MEASUREMENT-BASED ASSESSMENT ──
        measurements = self.measurer.compute_all(landmarks)

        # ── SEGMENTATION-BASED MEASUREMENTS (more robust than landmarks) ──
        seg_result_left = None
        seg_result_right = None
        seg_rois = None
        seg_retraction = None
        if self.seg_estimator is not None:
            try:
                # Calibrate pixel_to_mm from PLN dhalf
                # dhalf ≈ half the palpebral fissure width, typically ~14mm
                # So pixel_to_mm ≈ 14 / dhalf_pixels
                dhalf_px = landmarks.get('left_dhalf', 0)
                pixel_to_mm = 14.0 / dhalf_px if dhalf_px > 0 else 1.0

                # Segment left eye patch
                left_patch = patches.get('left_eye_patch')
                if left_patch is not None:
                    seg_result_left = self.seg_estimator.segment_and_measure(
                        left_patch, pixel_to_mm=pixel_to_mm
                    )

                # Segment right eye patch
                right_patch = patches.get('right_eye_patch_original')
                if right_patch is not None:
                    seg_result_right = self.seg_estimator.segment_and_measure(
                        right_patch, pixel_to_mm=pixel_to_mm
                    )

                # Collect structure-specific ROIs for CAS detection
                if seg_result_left or seg_result_right:
                    seg_rois = {}
                    if seg_result_left and seg_result_left.get('success'):
                        seg_rois['left'] = seg_result_left.get('structure_rois', {})
                    if seg_result_right and seg_result_right.get('success'):
                        seg_rois['right'] = seg_result_right.get('structure_rois', {})

                # Derive bilateral retraction grading
                seg_retraction = self._derive_seg_retraction(
                    seg_result_left, seg_result_right
                )

            except Exception as e:
                print(f"[Predictor] Segmentation failed: {e}")

        # ── PROPTOSIS ESTIMATION (Hertel) ──
        # Method A: 2D geometric (always available)
        proptosis_2d_result = self.proptosis_2d.estimate(measurements)

        # Method B: ZoeDepth dual-stream (if trained model available)
        proptosis_dl_result = None
        if self.proptosis_zoedepth is not None and patches is not None:
            try:
                proptosis_dl_result = self.proptosis_zoedepth.estimate(patches)
            except Exception as e:
                print(f"[Predictor] ZoeDepth estimation failed: {e}")

        # Select best available proptosis estimate
        proptosis_result = proptosis_dl_result if proptosis_dl_result else proptosis_2d_result

        # ── CAS INFLAMMATORY SIGN DETECTION ──
        cas_result = None
        if self.cas_estimator is not None:
            try:
                # Prefer segmentation-based structure ROIs (Han et al. Module VI)
                # over rectangular landmark-based crops when seg model available
                if seg_rois and any(seg_rois.values()):
                    cas_result = self.cas_estimator.estimate_with_seg_rois(seg_rois)
                    if cas_result:
                        cas_result['roi_source'] = 'segmentation'
                # Fallback to landmark-based rectangular ROIs
                if cas_result is None:
                    cas_result = self.cas_estimator.estimate(face, landmarks)
                    if cas_result:
                        cas_result['roi_source'] = 'landmark'
            except Exception as e:
                print(f"[Predictor] CAS estimation failed: {e}")

        # ── HEATMAPS ──
        heatmaps = {}
        if generate_heatmap:
            act_maps = self.model.get_activation_maps()
            if act_maps is not None:
                heatmaps['left'] = self.heatmap_gen.generate(
                    act_maps[0], patches['left_eye_patch'])
                heatmaps['right'] = self.heatmap_gen.generate(
                    act_maps[0], patches['right_eye_patch_original'])
            self.model.remove_heatmap_hooks()

        # ── COMBINED ASSESSMENT ──
        combined = self._combine_assessments(
            dl_result, measurements, proptosis_result, cas_result,
            seg_retraction=seg_retraction,
        )

        result = {
            'dl_classification': dl_result,
            'measurements': measurements,
            'proptosis_estimation': proptosis_result,
            'proptosis_2d': proptosis_2d_result,
            'proptosis_dl': proptosis_dl_result,
            'cas_estimation': cas_result,
            'segmentation_left': seg_result_left,
            'segmentation_right': seg_result_right,
            'seg_retraction': seg_retraction,
            'combined_assessment': combined,
            'heatmaps': heatmaps,
            'landmarks': landmarks,
            'face_image': face,
            'patches': patches,
        }

        # Generate report
        result['report'] = self._generate_report(result)

        # Save
        if save_dir:
            self._save_results(result, save_dir, image_name)

        return result

    def _derive_seg_retraction(self, seg_left, seg_right):
        """Derive bilateral lid retraction grading from segmentation results.

        Synthesises left/right segmentation measurements into a unified
        retraction assessment with clinical grading.
        """
        if not seg_left and not seg_right:
            return None

        result = {
            'available': True,
            'method': 'segmentation',
        }

        for side, seg in [('left', seg_left), ('right', seg_right)]:
            if seg and seg.get('success'):
                m = seg.get('measurements', {})
                result[f'{side}_mrd1_mm'] = m.get('mrd1_mm', 0)
                result[f'{side}_mrd2_mm'] = m.get('mrd2_mm', 0)
                result[f'{side}_pfh_mm'] = m.get('pfh_mm', 0)
                result[f'{side}_sup_scleral_show_mm'] = m.get('sup_scleral_show_mm', 0)
                result[f'{side}_inf_scleral_show_mm'] = m.get('inf_scleral_show_mm', 0)
                result[f'{side}_retraction_grade'] = m.get('retraction_grade', 'unknown')
                result[f'{side}_upper_retraction'] = m.get('upper_retraction', False)
                result[f'{side}_lower_retraction'] = m.get('lower_retraction', False)
            else:
                result[f'{side}_retraction_grade'] = 'unavailable'

        # Overall retraction grading
        any_upper = (result.get('left_upper_retraction', False) or
                     result.get('right_upper_retraction', False))
        any_lower = (result.get('left_lower_retraction', False) or
                     result.get('right_lower_retraction', False))

        if any_upper and any_lower:
            result['overall_grade'] = 'both_upper_lower'
        elif any_upper:
            result['overall_grade'] = 'upper_only'
        elif any_lower:
            result['overall_grade'] = 'lower_only'
        else:
            result['overall_grade'] = 'normal'

        result['any_retraction'] = any_upper or any_lower

        return result

    def _combine_assessments(self, dl_result: Dict, measurements: Dict,
                             proptosis: Optional[Dict] = None,
                             cas: Optional[Dict] = None,
                             seg_retraction: Optional[Dict] = None) -> Dict:
        """
        Combine DL classification with measurement-based severity grading.

        Priority logic:
          1. If DL says Healthy AND measurements say Healthy AND no scleral show → Healthy
          2. If DL says TED (any class) → use measurements for severity grading
          3. If measurements detect abnormalities but DL says Healthy → flag for review
          4. SAFETY NET: If inferior scleral show is present OR asymmetric lid retraction
             is detected, NEVER classify as Healthy — override to flag for review
          5. CAS OVERRIDE: If CAS ≥ 3 detected, indicate active TAO regardless of DL
        """
        # DL detection
        if self.num_classes <= 2:
            dl_is_ted = dl_result.get('label', '') == 'TED'
            dl_confidence = dl_result.get('probability', 0)
        else:
            dl_is_ted = dl_result.get('predicted_class', 0) > 0
            dl_confidence = dl_result.get('confidence', 0)

        # Measurement-based severity
        meas_severity = measurements.get('severity_class', 0)
        meas_label = measurements.get('severity_label', 'Unknown')

        # Safety-net flags from measurements
        has_inf_scleral = measurements.get('has_inf_scleral_show', False)
        max_inf_scleral = measurements.get('max_inf_scleral_show_mm', 0)
        has_asymmetric = measurements.get('has_asymmetric_retraction', False)
        asymmetry_val = measurements.get('asymmetry_lid_retraction_mm', 0)

        # CAS disease activity
        cas_active = False
        cas_total = 0
        cas_note = ""
        if cas and cas.get('success'):
            cas_total = cas.get('estimated_cas_total', 0)
            cas_active = cas.get('cas_active', False)  # CAS >= 3

        # ── Safety net: override DL "Healthy" when clinical signs are present ──
        measurement_flags_go = has_inf_scleral or has_asymmetric

        # Segmentation-based lid retraction (more robust than landmark-based)
        seg_retraction_detected = False
        seg_retraction_note = ""
        if seg_retraction and seg_retraction.get('available'):
            seg_retraction_detected = seg_retraction.get('any_retraction', False)
            if seg_retraction_detected:
                grade = seg_retraction.get('overall_grade', 'unknown')
                seg_retraction_note = (
                    f"Segmentation-based lid retraction: {grade.replace('_', ' ')}."
                )
                # Segmentation retraction is a strong GO indicator
                measurement_flags_go = True

        # Combined logic
        if dl_is_ted and meas_severity >= 2:
            final = "Moderate-Severe GO"
            confidence = "HIGH"
            note = "Both DL and measurements indicate moderate-severe disease."
        elif dl_is_ted and meas_severity == 1:
            final = "Mild GO"
            confidence = "HIGH"
            note = "Both DL and measurements indicate mild disease."
        elif dl_is_ted and meas_severity == 0 and measurement_flags_go:
            final = "Possible GO"
            confidence = "MODERATE"
            reasons = []
            if has_inf_scleral:
                reasons.append(f"inferior scleral show {max_inf_scleral:.1f}mm")
            if has_asymmetric:
                reasons.append(f"asymmetric lid retraction (|ΔMRD1|+|ΔMRD2|={asymmetry_val:.1f}mm)")
            note = (f"DL detects TED features. Although measurements are borderline, "
                    f"{' and '.join(reasons)} detected. Clinical correlation recommended.")
        elif dl_is_ted and meas_severity == 0:
            final = "Possible GO (subclinical)"
            confidence = "MODERATE"
            note = ("DL detects TED features but measurements are within normal range. "
                    "May indicate early/subclinical disease. Clinical correlation recommended.")
        elif not dl_is_ted and meas_severity > 0:
            final = "Borderline — Review recommended"
            confidence = "LOW"
            note = ("Measurements show abnormalities but DL classification is negative. "
                    "Consider repeating with standardized photo or clinical examination.")
        elif not dl_is_ted and measurement_flags_go:
            final = "Possible GO — Measurement override"
            confidence = "MODERATE"
            reasons = []
            if has_inf_scleral:
                reasons.append(f"inferior scleral show detected ({max_inf_scleral:.1f}mm)")
            if has_asymmetric:
                reasons.append(f"inter-eye lid retraction asymmetry detected "
                              f"(|ΔMRD1|+|ΔMRD2| = {asymmetry_val:.1f}mm, threshold ≥0.3mm)")
            note = (f"DL classification is negative, but {' and '.join(reasons)}. "
                    f"These findings are suggestive of GO and should not be disregarded. "
                    f"Clinical examination recommended.")
        else:
            final = "Healthy"
            confidence = "HIGH"
            note = "No TED features detected by either method."

        # ── CAS activity adds evidence for active inflammation ──
        if cas_active:
            cas_note = (f"CAS estimated: {cas_total}/5 signs positive (≥3 = ACTIVE). "
                        f"Immunosuppressive therapy window may be present.")
            if final == "Healthy":
                final = "Possible GO — Active inflammation (CAS ≥ 3)"
                confidence = "MODERATE"
                note += f" However, {cas_note}"
            elif "Mild" in final or "subclinical" in final:
                note += f" Additionally, {cas_note}"
        elif cas_total > 0:
            cas_note = (f"CAS estimated: {cas_total}/5 signs positive (< 3 = inactive).")

        # ── Proptosis estimation adds additional evidence ──
        proptosis_note = ""
        if proptosis and proptosis.get('success'):
            # Handle both 2D keys (right_hertel_estimated_mm) and DL keys (right_hertel_mm)
            r_h = proptosis.get('right_hertel_estimated_mm',
                  proptosis.get('right_hertel_mm', 0))
            l_h = proptosis.get('left_hertel_estimated_mm',
                  proptosis.get('left_hertel_mm', 0))
            max_h = max(r_h, l_h)
            h_asym = proptosis.get('hertel_asymmetry_mm', 0)
            method = proptosis.get('method', '2D')

            if max_h > 20.0:
                proptosis_note = (f"Estimated Hertel ({method}): R={r_h:.1f}mm, "
                                  f"L={l_h:.1f}mm — ABOVE proptosis threshold (>20mm).")
                if final == "Healthy":
                    final = "Possible GO — Proptosis detected"
                    confidence = "MODERATE"
                    note += f" However, {proptosis_note}"
            elif max_h > 18.0:
                proptosis_note = (f"Estimated Hertel ({method}): R={r_h:.1f}mm, "
                                  f"L={l_h:.1f}mm — borderline elevated.")
            elif h_asym >= 2.0:
                proptosis_note = (f"Hertel asymmetry ({method}): {h_asym:.1f}mm — "
                                  f"pathologic (≥2mm threshold).")
                if final == "Healthy":
                    final = "Possible GO — Proptosis asymmetry"
                    confidence = "MODERATE"
                    note += f" However, {proptosis_note}"

        return {
            'final_assessment': final,
            'confidence_level': confidence,
            'note': note,
            'proptosis_note': proptosis_note,
            'cas_note': cas_note,
            'cas_total': cas_total,
            'cas_active': cas_active,
            'seg_retraction_note': seg_retraction_note,
            'seg_retraction_detected': seg_retraction_detected,
            'dl_positive': dl_is_ted,
            'dl_confidence': round(dl_confidence, 3),
            'measurement_severity': meas_label,
            'safety_net_triggered': measurement_flags_go and not dl_is_ted,
            'has_inf_scleral_show': has_inf_scleral,
            'has_asymmetric_retraction': has_asymmetric,
        }

    def _generate_report(self, result: Dict) -> str:
        """Generate comprehensive text report."""
        lines = []
        lines.append("=" * 64)
        lines.append("  THYROID ORBITOPATHY (GO) — AUTOMATED ASSESSMENT REPORT")
        lines.append("=" * 64)

        # Combined assessment
        ca = result['combined_assessment']
        lines.append(f"\n  FINAL ASSESSMENT: {ca['final_assessment']}")
        lines.append(f"  Confidence:       {ca['confidence_level']}")
        lines.append(f"  Note:             {ca['note']}")

        # DL classification
        lines.append(f"\n  {'─'*56}")
        lines.append("  DEEP LEARNING CLASSIFICATION:")
        dl = result['dl_classification']
        if 'probs' in dl and isinstance(dl['probs'], dict):
            for cls_name, prob in dl['probs'].items():
                bar = "█" * int(prob * 30)
                lines.append(f"    {cls_name:22s}: {prob:6.1%}  {bar}")
        elif 'label' in dl:
            lines.append(f"    Prediction: {dl['label']} ({dl.get('probability', 0):.1%})")

        # Measurements
        lines.append(f"\n  {'─'*56}")
        m = result['measurements']
        if m.get('success'):
            lines.append("  PERIOCULAR MEASUREMENTS:")
            lines.append(f"    {'':22s}  {'Right Eye':>10s}  {'Left Eye':>10s}")
            lines.append(f"    {'MRD1':22s}  {m['right_eye']['mrd1_mm']:>8.1f}mm  {m['left_eye']['mrd1_mm']:>8.1f}mm")
            lines.append(f"    {'MRD2':22s}  {m['right_eye']['mrd2_mm']:>8.1f}mm  {m['left_eye']['mrd2_mm']:>8.1f}mm")
            lines.append(f"    {'Palpebral fissure (H)':22s}  {m['right_eye']['pf_height_mm']:>8.1f}mm  {m['left_eye']['pf_height_mm']:>8.1f}mm")
            lines.append(f"    {'Palpebral fissure (W)':22s}  {m['right_eye']['pf_width_mm']:>8.1f}mm  {m['left_eye']['pf_width_mm']:>8.1f}mm")
            lines.append(f"    {'Sup. scleral show':22s}  {m['right_eye']['sup_scleral_show_mm']:>8.1f}mm  {m['left_eye']['sup_scleral_show_mm']:>8.1f}mm")
            lines.append(f"    {'Inf. scleral show':22s}  {m['right_eye']['inf_scleral_show_mm']:>8.1f}mm  {m['left_eye']['inf_scleral_show_mm']:>8.1f}mm")
            lines.append(f"    {'Est. lid retraction':22s}  {m['right_lid_retraction_mm']:>8.1f}mm  {m['left_lid_retraction_mm']:>8.1f}mm")
            lines.append(f"\n    ASYMMETRY ANALYSIS:")
            lines.append(f"      MRD1 asymmetry (|R−L|): {m['mrd1_asymmetry_mm']:.2f}mm"
                        f"  {'⚠ ≥0.3mm' if m.get('has_asymmetric_retraction') else '(normal)'}")
            lines.append(f"      MRD2 asymmetry (|R−L|): {m.get('mrd2_asymmetry_mm', 0):.2f}mm")
            if m.get('has_asymmetric_retraction'):
                lines.append(f"      Asymmetry-based retraction (|ΔMRD1|+|ΔMRD2|): "
                            f"{m.get('asymmetry_lid_retraction_mm', 0):.2f}mm")
            lines.append(f"      Max inf. scleral show:  {m.get('max_inf_scleral_show_mm', 0):.1f}mm"
                        f"  {'⚠ PRESENT' if m.get('has_inf_scleral_show') else '(none)'}")
            lines.append(f"\n    SEVERITY GRADING (Measurement-based):")
            lines.append(f"      Max lid retraction:  {m['max_lid_retraction_mm']:.1f}mm"
                        f"  {'(≥2mm → Moderate-Severe)' if m['max_lid_retraction_mm'] >= 2 else '(<2mm → Mild)'}")
            lines.append(f"      Exophthalmos index:  {m['max_exophthalmos_index']:.1f}mm"
                        f"  {'(≥3mm → Moderate-Severe)' if m['max_exophthalmos_index'] >= 3 else '(<3mm → Mild)'}")
            lines.append(f"      Soft tissue score:   {m['soft_tissue_score']:.1f}/3.0")
            lines.append(f"      Classification:      {m['severity_label']}")
            for reason in m.get('severity_reasons', []):
                lines.append(f"        • {reason}")

        # Segmentation-based measurements (when available)
        seg_retr = result.get('seg_retraction')
        if seg_retr and seg_retr.get('available'):
            lines.append(f"\n  {'─'*56}")
            lines.append("  SEGMENTATION-BASED ASSESSMENT (DSR-Net):")
            lines.append(f"    {'':22s}  {'Right Eye':>10s}  {'Left Eye':>10s}")
            for metric, label in [
                ('mrd1_mm', 'MRD1 (seg)'),
                ('mrd2_mm', 'MRD2 (seg)'),
                ('pfh_mm', 'PF height (seg)'),
                ('sup_scleral_show_mm', 'Sup. scleral show'),
                ('inf_scleral_show_mm', 'Inf. scleral show'),
            ]:
                rv = seg_retr.get(f'right_{metric}', '—')
                lv = seg_retr.get(f'left_{metric}', '—')
                r_str = f"{rv:>8.1f}mm" if isinstance(rv, (int, float)) else f"{rv:>10s}"
                l_str = f"{lv:>8.1f}mm" if isinstance(lv, (int, float)) else f"{lv:>10s}"
                lines.append(f"    {label:22s}  {r_str}  {l_str}")

            # Retraction grading
            r_grade = seg_retr.get('right_retraction_grade', '—')
            l_grade = seg_retr.get('left_retraction_grade', '—')
            lines.append(f"\n    EYELID RETRACTION GRADING (from segmentation mask):")
            lines.append(f"      Right eye: {r_grade.replace('_', ' ')}")
            lines.append(f"      Left eye:  {l_grade.replace('_', ' ')}")
            overall = seg_retr.get('overall_grade', '—')
            lines.append(f"      Overall:   {overall.replace('_', ' ')}")
            if seg_retr.get('any_retraction'):
                lines.append(f"      ⚠ LID RETRACTION DETECTED — supports GO diagnosis")

        # Segmentation retraction note from combined assessment
        seg_note = result.get('combined_assessment', {}).get('seg_retraction_note', '')
        if seg_note:
            lines.append(f"\n    ► {seg_note}")

        # Proptosis estimation
        # Always use 2D result for the detailed report (it has population_norms etc.)
        prop_2d = result.get('proptosis_2d', {})
        if prop_2d and prop_2d.get('success'):
            lines.append(f"\n  {'─'*56}")
            lines.append(self.proptosis_2d.format_report(prop_2d))

            # If ZoeDepth model also available, show comparison
            prop_dl = result.get('proptosis_dl')
            if prop_dl and prop_dl.get('success'):
                lines.append(f"\n    ZoeDepth DL estimate (higher accuracy):")
                lines.append(f"      Right: {prop_dl.get('right_hertel_mm', 0):.1f}mm  "
                            f"Left: {prop_dl.get('left_hertel_mm', 0):.1f}mm  "
                            f"Asymmetry: {prop_dl.get('hertel_asymmetry_mm', 0):.1f}mm")
                if prop_dl.get('bootstrap_trained'):
                    lines.append(f"      ⚠ Bootstrap-trained model (pseudo-labels ±2.5mm)")
                    lines.append(f"        Fine-tune with real Hertel readings for best accuracy")

        # Proptosis note from combined assessment
        prop_note = result.get('combined_assessment', {}).get('proptosis_note', '')
        if prop_note:
            lines.append(f"\n    ► {prop_note}")

        # CAS inflammatory sign assessment
        cas = result.get('cas_estimation')
        if cas and cas.get('success'):
            lines.append(f"\n  {'─'*56}")
            lines.append(format_cas_report(cas))

        # CAS note from combined assessment
        cas_note = result.get('combined_assessment', {}).get('cas_note', '')
        if cas_note:
            lines.append(f"\n    ► {cas_note}")

        lines.append(f"\n  {'─'*56}")
        lines.append("  DISCLAIMER: This is an automated screening tool for research")
        lines.append("  purposes. Not a substitute for clinical examination.")
        lines.append("  Exophthalmos estimation from 2D photos is approximate;")
        lines.append("  Hertel exophthalmometry recommended for confirmation.")
        lines.append("  Segmentation-based retraction grading depends on model quality;")
        lines.append("  clinical lid retraction assessment remains the gold standard.")
        lines.append("  CAS inflammatory signs from photos cover 5/7 components;")
        lines.append("  retrobulbar pain and gaze pain require patient interview.")
        lines.append("=" * 64)

        return "\n".join(lines)

    def _save_results(self, result: Dict, save_dir: str, name: str):
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        # Annotated face
        face = result['face_image'].copy()
        face = self.pln.visualize_landmarks(face, result['landmarks'])
        face = self.preprocessor.visualize_crops(face, result['landmarks'])
        ca = result['combined_assessment']
        color = (0, 0, 255) if ca['final_assessment'] != 'Healthy' else (0, 200, 0)
        cv2.putText(face, ca['final_assessment'], (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.imwrite(str(save_dir / f"{name}_annotated.jpg"), face)

        # Heatmaps
        for side, hm in result.get('heatmaps', {}).items():
            cv2.imwrite(str(save_dir / f"{name}_heatmap_{side}.jpg"), hm)

        # Eye patches
        patches = result.get('patches', {})
        for key in ['left_eye_patch', 'right_eye_patch_original']:
            if key in patches:
                cv2.imwrite(str(save_dir / f"{name}_{key}.jpg"), patches[key])

        # Text report
        with open(save_dir / f"{name}_report.txt", 'w') as f:
            f.write(result.get('report', ''))

        # JSON summary (without numpy arrays)
        summary = {
            'dl_classification': _sanitize(result['dl_classification']),
            'combined_assessment': result['combined_assessment'],
            'measurements_summary': {
                'max_lid_retraction_mm': result['measurements'].get('max_lid_retraction_mm', 0),
                'max_exophthalmos_index': result['measurements'].get('max_exophthalmos_index', 0),
                'soft_tissue_score': result['measurements'].get('soft_tissue_score', 0),
                'severity_label': result['measurements'].get('severity_label', ''),
                'right_mrd1': result['measurements'].get('right_eye', {}).get('mrd1_mm', 0),
                'left_mrd1': result['measurements'].get('left_eye', {}).get('mrd1_mm', 0),
                'right_mrd2': result['measurements'].get('right_eye', {}).get('mrd2_mm', 0),
                'left_mrd2': result['measurements'].get('left_eye', {}).get('mrd2_mm', 0),
                'mrd1_asymmetry_mm': result['measurements'].get('mrd1_asymmetry_mm', 0),
                'mrd2_asymmetry_mm': result['measurements'].get('mrd2_asymmetry_mm', 0),
                'has_asymmetric_retraction': result['measurements'].get('has_asymmetric_retraction', False),
                'asymmetry_lid_retraction_mm': result['measurements'].get('asymmetry_lid_retraction_mm', 0),
                'has_inf_scleral_show': result['measurements'].get('has_inf_scleral_show', False),
                'max_inf_scleral_show_mm': result['measurements'].get('max_inf_scleral_show_mm', 0),
            },
        }

        # Add proptosis estimation to summary
        # Always save 2D estimation (has population norms, classification, etc.)
        prop = result.get('proptosis_2d', {})
        if prop and prop.get('success'):
            summary['proptosis_estimation'] = {
                'method': prop.get('method', ''),
                'right_hertel_estimated_mm': prop.get('right_hertel_estimated_mm', 0),
                'left_hertel_estimated_mm': prop.get('left_hertel_estimated_mm', 0),
                'hertel_asymmetry_mm': prop.get('hertel_asymmetry_mm', 0),
                'right_classification': prop.get('right_classification', ''),
                'left_classification': prop.get('left_classification', ''),
                'asymmetry_exceeds_threshold': prop.get('asymmetry_exceeds_threshold', False),
            }

        # Add ZoeDepth estimate if available
        prop_dl = result.get('proptosis_dl')
        if prop_dl and prop_dl.get('success'):
            summary['proptosis_dl'] = {
                'method': prop_dl.get('method', 'zoedepth_dual_stream'),
                'right_hertel_mm': prop_dl.get('right_hertel_mm', 0),
                'left_hertel_mm': prop_dl.get('left_hertel_mm', 0),
                'hertel_asymmetry_mm': prop_dl.get('hertel_asymmetry_mm', 0),
                'bootstrap_trained': prop_dl.get('bootstrap_trained', False),
            }

        # Add CAS estimation if available
        cas = result.get('cas_estimation')
        if cas and cas.get('success'):
            summary['cas_estimation'] = {
                'method': cas.get('method', 'cas_taodnet'),
                'roi_source': cas.get('roi_source', 'landmark'),
                'estimated_cas_total': cas.get('estimated_cas_total', 0),
                'cas_active': cas.get('cas_active', False),
                'signs': {
                    sign: {
                        'probability': info.get('probability', 0),
                        'positive': info.get('positive', False),
                    }
                    for sign, info in cas.get('signs', {}).items()
                },
            }

        # Add segmentation-based assessment if available
        seg_retr = result.get('seg_retraction')
        if seg_retr and seg_retr.get('available'):
            summary['segmentation_retraction'] = {
                'method': 'dsr_net_segmentation',
                'overall_grade': seg_retr.get('overall_grade', 'unknown'),
                'any_retraction': seg_retr.get('any_retraction', False),
            }
            for side in ['left', 'right']:
                summary['segmentation_retraction'][side] = {
                    'mrd1_mm': seg_retr.get(f'{side}_mrd1_mm', 0),
                    'mrd2_mm': seg_retr.get(f'{side}_mrd2_mm', 0),
                    'pfh_mm': seg_retr.get(f'{side}_pfh_mm', 0),
                    'sup_scleral_show_mm': seg_retr.get(f'{side}_sup_scleral_show_mm', 0),
                    'inf_scleral_show_mm': seg_retr.get(f'{side}_inf_scleral_show_mm', 0),
                    'retraction_grade': seg_retr.get(f'{side}_retraction_grade', 'unknown'),
                }

        with open(save_dir / f"{name}_summary.json", 'w') as f:
            json.dump(summary, f, indent=2)

        print(f"[Saved] {save_dir / name}_*")


def _sanitize(d):
    """Make dict JSON-serializable."""
    if isinstance(d, dict):
        return {k: _sanitize(v) for k, v in d.items()}
    elif isinstance(d, (np.integer,)):
        return int(d)
    elif isinstance(d, (np.floating,)):
        return float(d)
    elif isinstance(d, np.ndarray):
        return d.tolist()
    return d


import numpy as np
