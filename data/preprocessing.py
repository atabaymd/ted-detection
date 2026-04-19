"""
Image Preprocessing Pipeline.

Steps (Sui et al.):
  1. Crop facial structures → resize to 450×450
  2. Detect 17 periocular landmarks (PLN)
  3. Crop periocular regions using optimized distances
  4. Resize patches to 80(W) × 60(H)
  5. Flip right eye → pseudo-right eye
"""

import numpy as np
import cv2
from typing import Tuple, Optional
from ted_config import CropConfig
from utils.haarcascade_finder import get_haarcascade_path


class FacePreprocessor:

    def __init__(self, crop_config: CropConfig = None):
        self.cfg = crop_config or CropConfig()

    def preprocess_face(
        self, image: np.ndarray, target_size: Tuple[int, int] = (450, 450),
    ) -> np.ndarray:
        face_cascade = cv2.CascadeClassifier(
            get_haarcascade_path("haarcascade_frontalface_default.xml")
        )
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(100, 100))

        if len(faces) > 0:
            x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
            pad = int(max(w, h) * 0.4)
            x1, y1 = max(0, x - pad), max(0, y - pad)
            x2 = min(image.shape[1], x + w + pad)
            y2 = min(image.shape[0], y + h + pad)
            face_crop = image[y1:y2, x1:x2]
        else:
            h, w = image.shape[:2]
            s = min(h, w)
            cy, cx = h // 2, w // 2
            face_crop = image[cy-s//2:cy+s//2, cx-s//2:cx+s//2]

        return self._resize_with_padding(face_crop, target_size)

    def crop_periocular_region(
        self, image: np.ndarray, eye_center: np.ndarray, dhalf: float,
    ) -> np.ndarray:
        cx, cy = eye_center
        h, w = image.shape[:2]

        y1 = max(0, int(cy - self.cfg.dtop_multiplier * dhalf))
        y2 = min(h, int(cy + self.cfg.dbottom_multiplier * dhalf))
        x1 = max(0, int(cx - self.cfg.doutside_multiplier * dhalf))
        x2 = min(w, int(cx + self.cfg.dinside_multiplier * dhalf))

        crop = image[y1:y2, x1:x2]
        if crop.size == 0:
            crop = np.zeros((self.cfg.patch_height, self.cfg.patch_width, 3), dtype=np.uint8)

        return cv2.resize(crop, (self.cfg.patch_width, self.cfg.patch_height))

    def generate_pseudo_right_eye(self, right_eye_patch: np.ndarray) -> np.ndarray:
        return cv2.flip(right_eye_patch, 1)

    def process_image(self, image: np.ndarray, landmarks: dict) -> Optional[dict]:
        if not landmarks['success']:
            return None

        left_patch = self.crop_periocular_region(
            image, landmarks['left_eye_center'], landmarks['left_dhalf'])
        right_patch = self.crop_periocular_region(
            image, landmarks['right_eye_center'], landmarks['right_dhalf'])
        pseudo_right = self.generate_pseudo_right_eye(right_patch)

        return {
            'left_eye_patch': left_patch,
            'pseudo_right_eye_patch': pseudo_right,
            'right_eye_patch_original': right_patch,
        }

    def _resize_with_padding(self, image: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
        th, tw = target_size
        h, w = image.shape[:2]
        scale = min(tw / w, th / h)
        new_w, new_h = int(w * scale), int(h * scale)
        resized = cv2.resize(image, (new_w, new_h))
        canvas = np.zeros((th, tw, 3), dtype=np.uint8)
        y_off, x_off = (th - new_h) // 2, (tw - new_w) // 2
        canvas[y_off:y_off+new_h, x_off:x_off+new_w] = resized
        return canvas

    def visualize_crops(self, image: np.ndarray, landmarks: dict) -> np.ndarray:
        vis = image.copy()
        if not landmarks['success']:
            return vis
        for center_key, dhalf_key, color in [
            ('right_eye_center', 'right_dhalf', (0, 255, 0)),
            ('left_eye_center', 'left_dhalf', (255, 0, 0)),
        ]:
            cx, cy = landmarks[center_key]
            dh = landmarks[dhalf_key]
            pt1 = (int(cx - 3.5 * dh), int(cy - 3.0 * dh))
            pt2 = (int(cx + 3.5 * dh), int(cy + 2.5 * dh))
            cv2.rectangle(vis, pt1, pt2, color, 2)
        return vis
