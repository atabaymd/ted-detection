"""
Ocular Structure Segmentation Module.

Inspired by Han et al. (Front Cell Dev Biol 2025;13:1609231) — DSR-Net
for semantic segmentation of ocular structures.

This module provides:
  1. Lightweight ocular segmentation network (SegNet-style encoder-decoder)
     for segmenting: sclera, iris, pupil, lid margins, caruncle/plica
  2. Segmentation-based eyelid retraction quantification (Modules IV–V
     in Han et al.), producing MRD1/MRD2 from segmented structure boundaries
  3. Structure-specific inflammation ROI extraction (Module VI in Han et al.)
     — crops eyelid, conjunctival, and caruncle structures from segmentation
     masks instead of landmark-based rectangular ROIs

Key differences from Han et al.:
  - Uses ResNet-18 encoder (lighter than their ResNet-34) with skip connections
  - No external scale bar needed — our PLN landmarks provide dhalf for scaling
  - Adapted for 224×224 input (consistent with existing ViT pipeline)
  - Produces pixel-level structure masks compatible with our measurement module

Architecture:
  Input (224×224×3) → Encoder (ResNet-18 stages) → SE-enhanced skip connections
  → DAC block (multi-scale features) → Decoder (upsampling + skip fusion)
  → Output (224×224×C) where C = number of segmentation classes

Segmentation classes:
  0: Background
  1: Sclera (visible white of eye)
  2: Iris
  3: Pupil
  4: Upper lid margin zone
  5: Lower lid margin zone
  6: Caruncle / Plica (medial canthus region)
"""

import numpy as np
import cv2
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torchvision.models as models
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False


# ─────────────────────────────────────────────────────────────
# 1.  SEGMENTATION CLASS DEFINITIONS
# ─────────────────────────────────────────────────────────────

SEG_CLASSES = {
    0: 'background',
    1: 'sclera',
    2: 'iris',
    3: 'pupil',
    4: 'upper_lid_margin',
    5: 'lower_lid_margin',
    6: 'caruncle_plica',
}

NUM_SEG_CLASSES = len(SEG_CLASSES)

# Loss weights following Han et al. — emphasize diagnostically
# important structures (caruncle hardest to segment, highest weight)
CLASS_WEIGHTS = [1.0, 1.0, 4.0, 4.0, 6.0, 6.0, 8.0]


# ─────────────────────────────────────────────────────────────
# 2.  NETWORK BUILDING BLOCKS
# ─────────────────────────────────────────────────────────────

if _TORCH_AVAILABLE:

    class SEBlock(nn.Module):
        """Squeeze-and-Excitation block (Hu et al. 2018).

        Recalibrates channel-wise feature responses.
        Used in Han et al. DSR-Net skip connections.

        Equation from paper:
          s = σ(FC2(δ(FC1(z))))
          x_out = s · x
        """

        def __init__(self, channels: int, reduction: int = 16):
            super().__init__()
            self.squeeze = nn.AdaptiveAvgPool2d(1)
            self.excite = nn.Sequential(
                nn.Linear(channels, channels // reduction, bias=False),
                nn.ReLU(inplace=True),
                nn.Linear(channels // reduction, channels, bias=False),
                nn.Sigmoid(),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            b, c, _, _ = x.size()
            z = self.squeeze(x).view(b, c)
            s = self.excite(z).view(b, c, 1, 1)
            return x * s.expand_as(x)

    class DACBlock(nn.Module):
        """Dense Atrous Convolution block (from Han et al. DSR-Net).

        Captures multi-scale features using cascaded dilated convolutions
        with dilation rates 1, 3, 5. Each branch captures features at
        different spatial scales — small dilation for fine structures
        (lid margins), large dilation for broader features (sclera).
        """

        def __init__(self, channels: int):
            super().__init__()
            # Branch 1: dilation=1 (fine detail)
            self.branch1 = nn.Sequential(
                nn.Conv2d(channels, channels, 3, padding=1, dilation=1),
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=True),
            )
            # Branch 2: dilation=3 (medium structures)
            self.branch2 = nn.Sequential(
                nn.Conv2d(channels, channels, 3, padding=3, dilation=3),
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=True),
            )
            # Branch 3: dilation=5 (large structures)
            self.branch3 = nn.Sequential(
                nn.Conv2d(channels, channels, 3, padding=5, dilation=5),
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=True),
            )
            # 1×1 conv to merge
            self.conv1x1 = nn.Conv2d(channels * 3, channels, 1)
            self.bn = nn.BatchNorm2d(channels)
            self.relu = nn.ReLU(inplace=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            b1 = self.branch1(x)
            b2 = self.branch2(x)
            b3 = self.branch3(x)
            out = torch.cat([b1, b2, b3], dim=1)
            out = self.relu(self.bn(self.conv1x1(out)))
            return out + x  # Residual connection

    class RMPBlock(nn.Module):
        """Residual Multi-kernel Pooling block (from Han et al. DSR-Net).

        Encodes global contextual information at multiple scales
        using different pooling kernel sizes.
        """

        def __init__(self, channels: int):
            super().__init__()
            self.pools = nn.ModuleList([
                nn.AdaptiveAvgPool2d(s) for s in [1, 2, 4, 8]
            ])
            self.convs = nn.ModuleList([
                nn.Sequential(
                    nn.Conv2d(channels, channels // 4, 1),
                    nn.BatchNorm2d(channels // 4),
                    nn.ReLU(inplace=True),
                )
                for _ in range(4)
            ])
            self.merge = nn.Sequential(
                nn.Conv2d(channels * 2, channels, 1),
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=True),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h, w = x.shape[2:]
            pooled = []
            for pool, conv in zip(self.pools, self.convs):
                p = pool(x)
                p = conv(p)
                p = F.interpolate(p, size=(h, w), mode='bilinear', align_corners=False)
                pooled.append(p)

            multi_scale = torch.cat(pooled, dim=1)  # channels
            out = self.merge(torch.cat([x, multi_scale], dim=1))
            return out

    # ─────────────────────────────────────────────────────────
    # 3.  OCULAR SEGMENTATION NETWORK
    # ─────────────────────────────────────────────────────────

    class OcularSegNet(nn.Module):
        """Lightweight ocular structure segmentation network.

        Encoder-decoder with SE-enhanced skip connections,
        DAC multi-scale feature extraction, and RMP global context.

        Adapted from Han et al. DSR-Net with lighter ResNet-18 encoder.
        """

        def __init__(
            self,
            num_classes: int = NUM_SEG_CLASSES,
            pretrained: bool = True,
            se_reduction: int = 16,
        ):
            super().__init__()
            self.num_classes = num_classes

            # Encoder: ResNet-18 stages
            resnet = models.resnet18(
                weights=models.ResNet18_Weights.DEFAULT if pretrained else None
            )
            self.enc_conv = nn.Sequential(
                resnet.conv1, resnet.bn1, resnet.relu,
            )  # 64 channels, H/2
            self.enc_pool = resnet.maxpool  # H/4
            self.enc1 = resnet.layer1  # 64 channels, H/4
            self.enc2 = resnet.layer2  # 128 channels, H/8
            self.enc3 = resnet.layer3  # 256 channels, H/16
            self.enc4 = resnet.layer4  # 512 channels, H/32

            # SE blocks on skip connections
            self.se1 = SEBlock(64, se_reduction)
            self.se2 = SEBlock(128, se_reduction)
            self.se3 = SEBlock(256, se_reduction)

            # Bridge: DAC + RMP
            self.dac = DACBlock(512)
            self.rmp = RMPBlock(512)

            # Decoder with skip connections
            self.up4 = self._decoder_block(512, 256)
            self.up3 = self._decoder_block(256 + 256, 128)
            self.up2 = self._decoder_block(128 + 128, 64)
            self.up1 = self._decoder_block(64 + 64, 64)

            # Final classification head
            self.final_up = nn.ConvTranspose2d(64, 32, 2, stride=2)
            self.final_conv = nn.Sequential(
                nn.Conv2d(32, 32, 3, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                nn.Conv2d(32, num_classes, 1),
            )

        @staticmethod
        def _decoder_block(in_ch: int, out_ch: int):
            return nn.Sequential(
                nn.ConvTranspose2d(in_ch, out_ch, 2, stride=2),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_ch, out_ch, 3, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """
            Args:
                x: Input image (B, 3, H, W), H=W=224

            Returns:
                Segmentation logits (B, num_classes, H, W)
            """
            # Encoder
            e0 = self.enc_conv(x)       # (B, 64, 112, 112)
            e0p = self.enc_pool(e0)      # (B, 64, 56, 56)
            e1 = self.enc1(e0p)          # (B, 64, 56, 56)
            e2 = self.enc2(e1)           # (B, 128, 28, 28)
            e3 = self.enc3(e2)           # (B, 256, 14, 14)
            e4 = self.enc4(e3)           # (B, 512, 7, 7)

            # Bridge
            bridge = self.dac(e4)
            bridge = self.rmp(bridge)    # (B, 512, 7, 7)

            # Decoder with SE-enhanced skip connections
            d4 = self.up4(bridge)                                    # (B, 256, 14, 14)
            d3 = self.up3(torch.cat([d4, self.se3(e3)], dim=1))     # (B, 128, 28, 28)
            d2 = self.up2(torch.cat([d3, self.se2(e2)], dim=1))     # (B, 64, 56, 56)
            d1 = self.up1(torch.cat([d2, self.se1(e1)], dim=1))     # (B, 64, 112, 112)

            # Final upsampling to original resolution
            out = self.final_up(d1)      # (B, 32, 224, 224)
            out = self.final_conv(out)   # (B, num_classes, 224, 224)

            return out

        def predict_mask(self, x: torch.Tensor) -> torch.Tensor:
            """Get class predictions (argmax)."""
            with torch.no_grad():
                logits = self.forward(x)
                return logits.argmax(dim=1)


    # ─────────────────────────────────────────────────────────
    # 4.  SEGMENTATION-BASED MEASUREMENTS
    # ─────────────────────────────────────────────────────────

    class SegmentationMeasurer:
        """Quantitative measurements from segmentation masks.

        Implements Han et al. Modules IV and V:
        - MRD1 from segmented upper lid margin to pupil center
        - MRD2 from segmented lower lid margin to pupil center
        - Upper/lower scleral show from sclera visible above/below iris
        - Eyelid retraction grading based on Dup/Ddown

        Uses segmentation boundaries rather than landmarks, which is
        more robust when landmarks are noisy or eyelid morphology
        is abnormal (common in GO patients).
        """

        def __init__(self, pixel_to_mm: float = 1.0):
            """
            Args:
                pixel_to_mm: Conversion factor from pixels to mm.
                             Can be calibrated from PLN dhalf (known anatomical
                             distance) or from external scale bar.
            """
            self.pixel_to_mm = pixel_to_mm

        def measure_from_mask(
            self,
            mask: np.ndarray,
            pixel_to_mm: Optional[float] = None,
        ) -> Dict:
            """Extract measurements from a segmentation mask.

            Args:
                mask: (H, W) integer array with class labels
                pixel_to_mm: Override pixel-to-mm conversion

            Returns:
                Dict with measurement results
            """
            scale = pixel_to_mm or self.pixel_to_mm
            h, w = mask.shape

            result = {
                'success': False,
                'method': 'segmentation',
            }

            # Find pupil center
            pupil_mask = (mask == 3)  # class 3 = pupil
            if pupil_mask.sum() < 10:
                return result

            pupil_ys, pupil_xs = np.where(pupil_mask)
            pupil_cx = pupil_xs.mean()
            pupil_cy = pupil_ys.mean()

            # Find iris boundaries
            iris_mask = (mask == 2) | (mask == 3)  # iris + pupil
            if iris_mask.sum() < 20:
                return result

            iris_ys, iris_xs = np.where(iris_mask)
            iris_top = iris_ys.min()
            iris_bottom = iris_ys.max()

            # Find sclera
            sclera_mask = (mask == 1)

            # Vertical column through pupil center
            col = int(round(pupil_cx))
            col = max(0, min(w - 1, col))

            # Find upper lid margin — topmost non-background pixel in
            # the vertical column (transition from background to sclera/iris)
            vertical_strip = mask[:, max(0, col - 3):min(w, col + 4)]
            eye_in_strip = (vertical_strip > 0) & (vertical_strip <= 6)
            eye_rows = eye_in_strip.any(axis=1)

            if eye_rows.sum() < 5:
                return result

            eye_row_indices = np.where(eye_rows)[0]
            upper_lid_y = eye_row_indices.min()
            lower_lid_y = eye_row_indices.max()

            # MRD1: upper lid margin to pupil center (mm)
            mrd1_px = pupil_cy - upper_lid_y
            mrd1_mm = mrd1_px * scale

            # MRD2: pupil center to lower lid margin (mm)
            mrd2_px = lower_lid_y - pupil_cy
            mrd2_mm = mrd2_px * scale

            # Palpebral fissure height (mm)
            pfh_px = lower_lid_y - upper_lid_y
            pfh_mm = pfh_px * scale

            # Superior scleral show: sclera visible above iris
            # (in the column through pupil center)
            sup_scleral_show_px = max(0, iris_top - upper_lid_y)
            sup_scleral_show_mm = sup_scleral_show_px * scale

            # Inferior scleral show: sclera visible below iris
            inf_scleral_show_px = max(0, lower_lid_y - iris_bottom)
            inf_scleral_show_mm = inf_scleral_show_px * scale

            # Eyelid retraction grading (Han et al. Module V logic):
            # Upper lid retraction: Ddown - Dup > 1mm
            # where Dup = MRD1, Ddown = MRD2
            dup = mrd1_mm
            ddown = mrd2_mm

            upper_retraction = sup_scleral_show_mm > 0.5
            lower_retraction = inf_scleral_show_mm > 0.5

            if upper_retraction and lower_retraction:
                retraction_grade = 'both_upper_lower'
            elif upper_retraction:
                retraction_grade = 'upper_only'
            elif lower_retraction:
                retraction_grade = 'lower_only'
            else:
                retraction_grade = 'normal'

            result.update({
                'success': True,
                'pupil_center': (pupil_cx, pupil_cy),
                'mrd1_mm': round(mrd1_mm, 2),
                'mrd2_mm': round(mrd2_mm, 2),
                'pfh_mm': round(pfh_mm, 2),
                'sup_scleral_show_mm': round(sup_scleral_show_mm, 2),
                'inf_scleral_show_mm': round(inf_scleral_show_mm, 2),
                'dup_mm': round(dup, 2),
                'ddown_mm': round(ddown, 2),
                'retraction_grade': retraction_grade,
                'upper_retraction': upper_retraction,
                'lower_retraction': lower_retraction,
                'pixel_to_mm': scale,
            })

            return result


    # ─────────────────────────────────────────────────────────
    # 5.  STRUCTURE-SPECIFIC INFLAMMATION ROI EXTRACTION
    # ─────────────────────────────────────────────────────────

    def extract_structure_rois(
        image: np.ndarray,
        mask: np.ndarray,
        target_size: Tuple[int, int] = (224, 224),
    ) -> Dict[str, np.ndarray]:
        """Extract structure-specific ROIs using segmentation mask.

        Implements Han et al. Module VI: instead of rectangular
        landmark-based crops, extract the actual anatomical structures
        with background masked out.

        This produces cleaner inputs for inflammation classification
        by removing irrelevant features.

        Args:
            image:       Eye region image (H, W, 3)
            mask:        Segmentation mask (H, W)
            target_size: Output ROI size

        Returns:
            Dict with structure-specific ROI images:
              'eyelid':        Upper + lower lid region (for RE, SE)
              'conjunctival':  Sclera + exposed conjunctiva (for RC, CE)
              'caruncle':      Caruncle/plica region (for IC)
        """
        h, w = mask.shape[:2]
        rois = {}

        # 1. Eyelid structure ROI (for RE: lid redness, SE: lid swelling)
        # Include lid margin zones and surrounding skin
        lid_mask = (mask == 4) | (mask == 5)  # upper + lower lid margins
        eyelid_roi = _extract_masked_region(
            image, lid_mask, expand_pixels=15, target_size=target_size
        )
        rois['eyelid'] = eyelid_roi

        # 2. Conjunctival structure ROI (for RC, CE)
        # Include sclera (visible conjunctiva through sclera)
        conj_mask = (mask == 1)  # sclera
        conj_roi = _extract_masked_region(
            image, conj_mask, expand_pixels=5, target_size=target_size
        )
        rois['conjunctival'] = conj_roi

        # 3. Caruncle/plica ROI (for IC)
        car_mask = (mask == 6)  # caruncle/plica
        car_roi = _extract_masked_region(
            image, car_mask, expand_pixels=10, target_size=target_size
        )
        rois['caruncle'] = car_roi

        return rois


    def _extract_masked_region(
        image: np.ndarray,
        mask: np.ndarray,
        expand_pixels: int = 10,
        target_size: Tuple[int, int] = (224, 224),
    ) -> np.ndarray:
        """Extract and crop a masked region from an image.

        Args:
            image:         Source image (H, W, 3)
            mask:          Binary mask for the structure
            expand_pixels: Pixels to expand bounding box
            target_size:   Output size

        Returns:
            Cropped and resized structure image
        """
        if mask.sum() < 10:
            # Structure not found; return blank
            return np.zeros((*target_size, 3), dtype=np.uint8)

        ys, xs = np.where(mask)
        y1 = max(0, ys.min() - expand_pixels)
        y2 = min(image.shape[0], ys.max() + expand_pixels)
        x1 = max(0, xs.min() - expand_pixels)
        x2 = min(image.shape[1], xs.max() + expand_pixels)

        if y2 <= y1 or x2 <= x1:
            return np.zeros((*target_size, 3), dtype=np.uint8)

        crop = image[y1:y2, x1:x2].copy()

        # Optionally mask background to black (removes noise)
        crop_mask = mask[y1:y2, x1:x2]
        # Expand mask slightly for context
        kernel = np.ones((expand_pixels, expand_pixels), np.uint8)
        crop_mask_expanded = cv2.dilate(
            crop_mask.astype(np.uint8), kernel, iterations=1
        )
        crop[crop_mask_expanded == 0] = 0

        return cv2.resize(crop, target_size)


    # ─────────────────────────────────────────────────────────
    # 6.  SEGMENTATION TRAINER
    # ─────────────────────────────────────────────────────────

    class OcularSegTrainer:
        """Training pipeline for OcularSegNet.

        Expects annotated data with per-pixel class labels for
        ocular structures.

        Data format:
          images/   — Eye region crops (224×224)
          masks/    — Corresponding segmentation masks (224×224, uint8)
                      Class labels: 0=bg, 1=sclera, 2=iris, 3=pupil,
                                    4=upper_lid, 5=lower_lid, 6=caruncle

        Training uses weighted cross-entropy following Han et al.:
          L = -Σ w_c * y_c * log(p_c)
          w = [1, 1, 4, 4, 6, 6, 8] (emphasize harder structures)
        """

        def __init__(
            self,
            data_dir: str,
            output_dir: str = 'seg_model_output',
            epochs: int = 200,
            batch_size: int = 8,
            lr: float = 5e-4,
            class_weights: Optional[List[float]] = None,
        ):
            self.data_dir = data_dir
            self.output_dir = output_dir
            self.epochs = epochs
            self.batch_size = batch_size
            self.lr = lr
            self.class_weights = class_weights or CLASS_WEIGHTS

            import os
            os.makedirs(output_dir, exist_ok=True)

        def train(self):
            """Run training (to be called when annotated data available)."""
            print(f"[OcularSegTrainer] Training not yet started.")
            print(f"  → Data directory: {self.data_dir}")
            print(f"  → Need annotated segmentation masks for ocular structures")
            print(f"  → Expected format: images/ + masks/ directories")
            print(f"  → Classes: {SEG_CLASSES}")
            print(f"  → Class weights: {self.class_weights}")
            print(f"  → See Han et al. (2025) for annotation guidelines")


    # ─────────────────────────────────────────────────────────
    # 7.  INFERENCE WRAPPER
    # ─────────────────────────────────────────────────────────

    class OcularSegEstimator:
        """Inference wrapper for ocular structure segmentation.

        Loads a trained OcularSegNet checkpoint and provides
        segmentation masks for eye images.
        """

        def __init__(
            self,
            model_path: str,
            device: str = 'cuda',
        ):
            self.device = self._resolve_device(device)
            self.available = False
            self.model = None
            self.measurer = SegmentationMeasurer()

            from torchvision import transforms
            self.transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406],
                                     [0.229, 0.224, 0.225]),
            ])

            try:
                ckpt = torch.load(model_path, map_location=self.device,
                                  weights_only=False)
                self.model = OcularSegNet(
                    num_classes=ckpt.get('num_classes', NUM_SEG_CLASSES)
                )
                self.model.load_state_dict(ckpt['state_dict'])
                self.model.to(self.device)
                self.model.eval()
                self.available = True
                print(f"[OcularSeg] Model loaded from {model_path}")
            except FileNotFoundError:
                print(f"[OcularSeg] No model at {model_path} — "
                      f"segmentation not available")
            except Exception as e:
                print(f"[OcularSeg] Load failed: {e}")

        @staticmethod
        def _resolve_device(device: str):
            if device == 'cuda' and torch.cuda.is_available():
                return torch.device('cuda')
            return torch.device('cpu')

        @torch.no_grad()
        def segment(self, eye_image: np.ndarray) -> Optional[np.ndarray]:
            """Segment an eye region image.

            Args:
                eye_image: BGR eye region crop

            Returns:
                Segmentation mask (H, W) with class labels, or None
            """
            if not self.available:
                return None

            rgb = cv2.cvtColor(eye_image, cv2.COLOR_BGR2RGB)
            tensor = self.transform(rgb).unsqueeze(0).to(self.device)
            logits = self.model(tensor)
            mask = logits.argmax(dim=1).squeeze(0).cpu().numpy()

            # Resize mask to match input image size
            h, w = eye_image.shape[:2]
            if mask.shape != (h, w):
                mask = cv2.resize(mask.astype(np.uint8), (w, h),
                                  interpolation=cv2.INTER_NEAREST)

            return mask

        def segment_and_measure(
            self,
            eye_image: np.ndarray,
            pixel_to_mm: float = 1.0,
        ) -> Dict:
            """Segment and extract quantitative measurements.

            Args:
                eye_image:    BGR eye crop
                pixel_to_mm:  Conversion factor

            Returns:
                Dict with segmentation mask + measurements
            """
            mask = self.segment(eye_image)
            if mask is None:
                return {'success': False, 'method': 'segmentation'}

            measurements = self.measurer.measure_from_mask(mask, pixel_to_mm)
            structure_rois = extract_structure_rois(eye_image, mask)

            return {
                'success': measurements.get('success', False),
                'method': 'segmentation',
                'mask': mask,
                'measurements': measurements,
                'structure_rois': structure_rois,
            }
