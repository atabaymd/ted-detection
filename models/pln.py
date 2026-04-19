"""
Periocular Landmarks Localization Network (PLN).

Auto-detects whether face-alignment returns 68-point (dlib/iBUG) or
98-point (WFLW) landmarks and maps accordingly.

68-point indices:
  Right eye: 36-41, Left eye: 42-47
  Right eyebrow: 17-21, Left eyebrow: 22-26
  Nose bridge top: 27

98-point indices:
  Right eye: 60-67, Left eye: 68-75
  Right eyebrow: 0-7, Left eyebrow: 8-15
  Nose: 51
"""

import numpy as np
import cv2
import torch
from utils.haarcascade_finder import get_haarcascade_path

try:
    import face_alignment
    FACE_ALIGNMENT_AVAILABLE = True
except ImportError:
    FACE_ALIGNMENT_AVAILABLE = False


class PeriocularLandmarkNetwork:

    def __init__(self, device: str = "cpu"):
        # Accept any valid device (cuda, mps, cpu).
        # face_alignment only supports cuda/cpu; use cpu for landmark
        # detection (fast enough) and keep MPS/CUDA for training models.
        fa_device = "cpu"
        if device == "cuda" and torch.cuda.is_available():
            fa_device = "cuda"
        self.device = fa_device

        if FACE_ALIGNMENT_AVAILABLE:
            self.fa = face_alignment.FaceAlignment(
                face_alignment.LandmarksType.TWO_D,
                device=self.device,
                face_detector="sfd",
            )
            self.backend = "face_alignment"
        else:
            self.fa = None
            self.backend = "opencv_fallback"
            print("[PLN] face-alignment not installed. Using OpenCV fallback.")

    def detect_landmarks(self, image: np.ndarray) -> dict:
        if self.backend == "face_alignment":
            return self._detect_face_alignment(image)
        else:
            return self._detect_fallback(image)

    def _detect_face_alignment(self, image: np.ndarray) -> dict:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        preds = self.fa.get_landmarks(rgb)

        if preds is None or len(preds) == 0:
            return self._empty_result()

        landmarks = preds[0]
        num_points = landmarks.shape[0]

        if num_points >= 98:
            return self._extract_98(landmarks)
        elif num_points >= 68:
            return self._extract_68(landmarks)
        else:
            print(f"[PLN] Unexpected landmark count: {num_points}")
            return self._empty_result()

    def _extract_68(self, lm: np.ndarray) -> dict:
        """Extract from 68-point dlib/iBUG landmarks."""
        return self._build_result(
            right_eye_pts=lm[36:42],
            left_eye_pts=lm[42:48],
            right_brow_pts=lm[17:22],
            left_brow_pts=lm[22:27],
            nose_top=lm[27],
        )

    def _extract_98(self, lm: np.ndarray) -> dict:
        """Extract from 98-point WFLW landmarks."""
        return self._build_result(
            right_eye_pts=lm[60:68],
            left_eye_pts=lm[68:76],
            right_brow_pts=lm[0:8],
            left_brow_pts=lm[8:16],
            nose_top=lm[51],
        )

    def _build_result(
        self,
        right_eye_pts: np.ndarray,
        left_eye_pts: np.ndarray,
        right_brow_pts: np.ndarray,
        left_brow_pts: np.ndarray,
        nose_top: np.ndarray,
    ) -> dict:
        """Build standardized result dict from any landmark format."""

        def get_borders(pts):
            return np.array([
                pts[np.argmin(pts[:, 0])],   # leftmost
                pts[np.argmax(pts[:, 1])],   # bottommost
                pts[np.argmax(pts[:, 0])],   # rightmost
                pts[np.argmin(pts[:, 1])],   # topmost
            ])

        re_borders = get_borders(right_eye_pts)
        re_brow = get_borders(right_brow_pts)
        le_borders = get_borders(left_eye_pts)
        le_brow = get_borders(left_brow_pts)

        all_17 = np.vstack([
            re_borders, re_brow,
            nose_top.reshape(1, 2),
            le_borders, le_brow,
        ])

        re_center = right_eye_pts.mean(axis=0)
        le_center = left_eye_pts.mean(axis=0)

        re_dhalf = max(
            abs(re_center[1] - re_borders[1, 1]),
            abs(re_center[1] - re_borders[3, 1]),
        )
        le_dhalf = max(
            abs(le_center[1] - le_borders[1, 1]),
            abs(le_center[1] - le_borders[3, 1]),
        )

        re_upper_lid = re_borders[3]
        re_lower_lid = re_borders[1]
        le_upper_lid = le_borders[3]
        le_lower_lid = le_borders[1]

        re_pupil = re_center.copy()
        le_pupil = le_center.copy()

        re_iris_width = abs(re_borders[2, 0] - re_borders[0, 0])
        le_iris_width = abs(le_borders[2, 0] - le_borders[0, 0])

        return {
            'all_landmarks': all_17,
            'right_eye': re_borders,
            'right_eyebrow': re_brow,
            'nose_top': nose_top,
            'left_eye': le_borders,
            'left_eyebrow': le_brow,
            'right_eye_center': re_center,
            'left_eye_center': le_center,
            'right_dhalf': max(re_dhalf, 1.0),
            'left_dhalf': max(le_dhalf, 1.0),
            'right_upper_lid': re_upper_lid,
            'right_lower_lid': re_lower_lid,
            'left_upper_lid': le_upper_lid,
            'left_lower_lid': le_lower_lid,
            'right_pupil': re_pupil,
            'left_pupil': le_pupil,
            'right_iris_width_px': re_iris_width,
            'left_iris_width_px': le_iris_width,
            'right_eye_contour': right_eye_pts,
            'left_eye_contour': left_eye_pts,
            'right_brow_contour': right_brow_pts,
            'left_brow_contour': left_brow_pts,
            'success': True,
        }

    def _detect_fallback(self, image: np.ndarray) -> dict:
        """Fallback using OpenCV Haar cascades."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        face_cascade = cv2.CascadeClassifier(
            get_haarcascade_path("haarcascade_frontalface_default.xml")
        )
        eye_cascade = cv2.CascadeClassifier(
            get_haarcascade_path("haarcascade_eye.xml")
        )

        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        if len(faces) == 0:
            return self._empty_result()

        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        face_roi = gray[y:y+h, x:x+w]
        eyes = eye_cascade.detectMultiScale(face_roi)

        if len(eyes) < 2:
            eye_y = y + int(h * 0.35)
            re_center = np.array([x + int(w * 0.35), eye_y], dtype=float)
            le_center = np.array([x + int(w * 0.65), eye_y], dtype=float)
            dhalf = w * 0.06
            iris_w = w * 0.12
        else:
            eyes = sorted(eyes, key=lambda e: e[0])
            ex1, ey1, ew1, eh1 = eyes[0]
            ex2, ey2, ew2, eh2 = eyes[1]
            re_center = np.array([x + ex1 + ew1/2, y + ey1 + eh1/2], dtype=float)
            le_center = np.array([x + ex2 + ew2/2, y + ey2 + eh2/2], dtype=float)
            dhalf = max(eh1, eh2) / 2
            iris_w = max(ew1, ew2) * 0.7

        def make_borders(center, dh):
            return np.array([
                [center[0] - dh*2, center[1]],
                [center[0], center[1] + dh],
                [center[0] + dh*2, center[1]],
                [center[0], center[1] - dh],
            ])

        re_borders = make_borders(re_center, dhalf)
        le_borders = make_borders(le_center, dhalf)
        re_brow = re_borders.copy(); re_brow[:, 1] -= dhalf * 2.5
        le_brow = le_borders.copy(); le_brow[:, 1] -= dhalf * 2.5
        nose_top = (re_center + le_center) / 2; nose_top[1] += dhalf

        return {
            'all_landmarks': np.vstack([re_borders, re_brow, nose_top.reshape(1, 2),
                                        le_borders, le_brow]),
            'right_eye': re_borders, 'right_eyebrow': re_brow,
            'nose_top': nose_top,
            'left_eye': le_borders, 'left_eyebrow': le_brow,
            'right_eye_center': re_center, 'left_eye_center': le_center,
            'right_dhalf': max(dhalf, 1.0), 'left_dhalf': max(dhalf, 1.0),
            'right_upper_lid': re_borders[3], 'right_lower_lid': re_borders[1],
            'left_upper_lid': le_borders[3], 'left_lower_lid': le_borders[1],
            'right_pupil': re_center, 'left_pupil': le_center,
            'right_iris_width_px': iris_w, 'left_iris_width_px': iris_w,
            'right_eye_contour': re_borders, 'left_eye_contour': le_borders,
            'right_brow_contour': re_brow, 'left_brow_contour': le_brow,
            'success': True,
        }

    def _empty_result(self) -> dict:
        z2 = np.zeros(2)
        z42 = np.zeros((4, 2))
        return {
            'all_landmarks': np.zeros((17, 2)), 'success': False,
            'right_eye': z42, 'right_eyebrow': z42,
            'nose_top': z2, 'left_eye': z42, 'left_eyebrow': z42,
            'right_eye_center': z2, 'left_eye_center': z2,
            'right_dhalf': 0.0, 'left_dhalf': 0.0,
            'right_upper_lid': z2, 'right_lower_lid': z2,
            'left_upper_lid': z2, 'left_lower_lid': z2,
            'right_pupil': z2, 'left_pupil': z2,
            'right_iris_width_px': 0.0, 'left_iris_width_px': 0.0,
            'right_eye_contour': z42, 'left_eye_contour': z42,
            'right_brow_contour': z42, 'left_brow_contour': z42,
        }

    def visualize_landmarks(self, image: np.ndarray, landmarks: dict) -> np.ndarray:
        vis = image.copy()
        if not landmarks['success']:
            return vis
        for key, color in [('right_eye', (0,255,0)), ('right_eyebrow', (255,0,0)),
                           ('left_eye', (0,255,0)), ('left_eyebrow', (255,0,0))]:
            for pt in landmarks[key]:
                cv2.circle(vis, (int(pt[0]), int(pt[1])), 3, color, -1)
        nt = landmarks['nose_top']
        cv2.circle(vis, (int(nt[0]), int(nt[1])), 3, (0, 0, 255), -1)
        for key in ['right_eye_center', 'left_eye_center']:
            c = landmarks[key]
            cv2.circle(vis, (int(c[0]), int(c[1])), 4, (0, 255, 255), -1)
        return vis
