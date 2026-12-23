"""Face preprocessing (detection, cropping, CLAHE, eye-line alignment) and
clinically valid bilateral facial asymmetry analysis.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

try:
    import dlib
except ImportError:  # pragma: no cover - optional dependency
    dlib = None


# Standard iBUG 68-landmark bilateral anatomical pairs (left_idx, right_idx).
BILATERAL_REGION_PAIRS: dict[str, tuple[tuple[int, int], ...]] = {
    "eyebrows": ((17, 26), (18, 25), (19, 24), (20, 23), (21, 22)),
    "eyes": ((36, 45), (37, 44), (38, 43), (39, 42), (40, 47), (41, 46)),
    "nose": ((31, 35), (32, 34)),
    "mouth": (
        (48, 54),
        (49, 53),
        (50, 52),
        (59, 55),
        (58, 56),
        (60, 64),
        (61, 63),
        (67, 65),
    ),
    "jaw": ((0, 16), (1, 15), (2, 14), (3, 13), (4, 12), (5, 11), (6, 10), (7, 9)),
}

DEFAULT_REGION_WEIGHTS: dict[str, float] = {
    "eyebrows": 0.15,
    "eyes": 0.25,
    "nose": 0.10,
    "mouth": 0.30,
    "jaw": 0.20,
}


def flip_landmarks_horizontally(landmarks: np.ndarray, image_width: int) -> np.ndarray:
    """Mirror 68 facial landmarks horizontally and swap bilateral anatomical indices."""
    if landmarks is None or landmarks.shape != (68, 2) or np.allclose(landmarks, 0.0):
        return landmarks

    flipped = landmarks.astype(np.float32).copy()
    flipped[:, 0] = (float(image_width) - 1.0) - flipped[:, 0]
    for pairs in BILATERAL_REGION_PAIRS.values():
        for left_idx, right_idx in pairs:
            tmp = flipped[left_idx].copy()
            flipped[left_idx] = flipped[right_idx]
            flipped[right_idx] = tmp
    return flipped


class FacePreprocessor:
    """Preprocess face images with optional detection, cropping, CLAHE, and alignment."""

    def __init__(self, img_size: int = 224, use_clahe: bool = True) -> None:
        self.img_size = img_size
        self.use_clahe = use_clahe
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

        self._dlib_detector = dlib.get_frontal_face_detector() if dlib is not None else None
        cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        self._haar_detector = (
            cv2.CascadeClassifier(str(cascade_path)) if cascade_path.exists() else None
        )

    def detect_face(self, image: np.ndarray | Image.Image) -> tuple[int, int, int, int] | None:
        """Detect the largest face and return ``(x1, y1, x2, y2)`` or ``None``."""
        if isinstance(image, Image.Image):
            rgb = np.asarray(image.convert("RGB"))
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        elif image.ndim == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image

        if self._dlib_detector is not None:
            faces = self._dlib_detector(gray, 1)
            if len(faces) > 0:
                rect = max(faces, key=lambda r: r.width() * r.height())
                return (int(rect.left()), int(rect.top()), int(rect.right()), int(rect.bottom()))

        if self._haar_detector is not None and not self._haar_detector.empty():
            boxes = self._haar_detector.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=4, minSize=(30, 30)
            )
            if len(boxes) > 0:
                x, y, w, h = max(boxes, key=lambda b: int(b[2]) * int(b[3]))
                return (int(x), int(y), int(x + w), int(y + h))

        return None

    def crop_face(
        self,
        image: np.ndarray,
        bbox: tuple[int, int, int, int],
        margin: float = 0.2,
        landmarks: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Crop the detected face box with relative margin and shift landmarks accordingly."""
        h, w = image.shape[:2]
        x1, y1, x2, y2 = bbox
        bw, bh = x2 - x1, y2 - y1
        pad_x = int(bw * margin)
        pad_y = int(bh * margin)

        cx1 = max(0, x1 - pad_x)
        cy1 = max(0, y1 - pad_y)
        cx2 = min(w, x2 + pad_x)
        cy2 = min(h, y2 + pad_y)

        if cx2 <= cx1 or cy2 <= cy1:
            return image, landmarks

        cropped = image[cy1:cy2, cx1:cx2]
        shifted_lm = None
        if landmarks is not None:
            shifted_lm = landmarks.astype(np.float32).copy()
            shifted_lm[:, 0] -= cx1
            shifted_lm[:, 1] -= cy1
        return cropped, shifted_lm

    def align_face(
        self,
        image: np.ndarray | Image.Image,
        landmarks: np.ndarray | None,
        return_landmarks: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray | None]:
        """Rotate face image so the eye line is horizontal.

        Optionally returns the rotated landmark array so downstream geometry
        stays synchronized with the aligned image.
        """
        img_arr = np.asarray(image.convert("RGB")) if isinstance(image, Image.Image) else image

        if landmarks is None or len(landmarks) < 68 or np.allclose(landmarks, 0.0):
            return (img_arr, landmarks) if return_landmarks else img_arr

        left_eye = landmarks[36:42].mean(axis=0)
        right_eye = landmarks[42:48].mean(axis=0)

        dy = float(right_eye[1] - left_eye[1])
        dx = float(right_eye[0] - left_eye[0])
        if abs(dx) < 1e-6 and abs(dy) < 1e-6:
            return (img_arr, landmarks) if return_landmarks else img_arr

        angle = float(np.degrees(np.arctan2(dy, dx)))
        center = (
            float((left_eye[0] + right_eye[0]) * 0.5),
            float((left_eye[1] + right_eye[1]) * 0.5),
        )
        rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
        aligned = cv2.warpAffine(
            img_arr,
            rot_mat,
            (img_arr.shape[1], img_arr.shape[0]),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )

        if not return_landmarks:
            return aligned

        ones = np.ones((landmarks.shape[0], 1), dtype=np.float32)
        homog = np.hstack([landmarks.astype(np.float32), ones])
        rotated_lm = (homog @ rot_mat.T).astype(np.float32)
        return aligned, rotated_lm

    def apply_clahe(self, image: np.ndarray) -> np.ndarray:
        """Apply CLAHE contrast enhancement on the LAB lightness channel."""
        if not self.use_clahe:
            return image
        if image.ndim == 2:
            return self.clahe.apply(image)

        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        lab[:, :, 0] = self.clahe.apply(lab[:, :, 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

    def preprocess(
        self,
        image_or_path: str | Path | np.ndarray | Image.Image,
        landmarks: np.ndarray | None = None,
        detect_and_crop: bool = False,
        align: bool = True,
        normalize: bool = True,
    ) -> np.ndarray:
        """Run full preprocessing pipeline returning an RGB ``(H, W, 3)`` array."""
        if isinstance(image_or_path, (str, Path)):
            bgr = cv2.imread(str(image_or_path))
            if bgr is None:
                raise FileNotFoundError(f"Could not read image: {image_or_path}")
            image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        elif isinstance(image_or_path, Image.Image):
            image = np.asarray(image_or_path.convert("RGB"))
        else:
            image = image_or_path.copy()

        lm = landmarks.copy() if landmarks is not None else None

        if align and lm is not None:
            image, lm = self.align_face(image, lm, return_landmarks=True)

        if detect_and_crop:
            bbox = self.detect_face(image)
            if bbox is not None:
                image, lm = self.crop_face(image, bbox, landmarks=lm)

        image = self.apply_clahe(image)
        image = cv2.resize(image, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)

        if normalize:
            return image.astype(np.float32) / 255.0
        return image


class AsymmetryAnalyzer:
    """Compute a scale-, rotation-, and translation-invariant facial asymmetry index.

    For each anatomical region, landmarks are projected into a face-centered
    coordinate frame defined by the eye line (horizontal axis) and its
    perpendicular facial midline (vertical axis), normalized by the inter-ocular
    distance (IOD). Left-side landmarks are mirrored across the midline and
    compared directly against their corresponding right-side anatomical partners.

    A perfectly symmetric face scores ``0.0`` regardless of image scale, position,
    or head roll; unilateral droop (e.g. mouth corner or eyelid ptosis) yields a
    positive, bounded score proportional to the clinical displacement.
    """

    def __init__(
        self,
        region_pairs: dict[str, tuple[tuple[int, int], ...]] | None = None,
        region_weights: dict[str, float] | None = None,
    ) -> None:
        self.region_pairs = region_pairs or BILATERAL_REGION_PAIRS
        self.region_weights = region_weights or DEFAULT_REGION_WEIGHTS

    def _zero_result(self) -> tuple[float, dict[str, float]]:
        return 0.0, {region: 0.0 for region in self.region_pairs}

    def calculate_asymmetry_index(
        self, landmarks: np.ndarray | None
    ) -> tuple[float, dict[str, float]]:
        """Return ``(total_asymmetry, per_region_scores)`` for 68 facial landmarks."""
        if landmarks is None:
            return self._zero_result()

        lm = np.asarray(landmarks, dtype=np.float64)
        if lm.shape != (68, 2) or not np.isfinite(lm).all():
            return self._zero_result()

        left_eye = lm[36:42].mean(axis=0)
        right_eye = lm[42:48].mean(axis=0)
        eye_vec = right_eye - left_eye
        iod = float(np.linalg.norm(eye_vec))

        if iod < 1e-6:
            return self._zero_result()

        # Orthonormal face-aligned basis (u_x along eye line, u_y perpendicular).
        u_x = eye_vec / iod
        u_y = np.array([-u_x[1], u_x[0]], dtype=np.float64)
        origin = 0.5 * (left_eye + right_eye)

        centered = lm - origin
        local_x = (centered @ u_x) / iod
        local_y = (centered @ u_y) / iod

        region_scores: dict[str, float] = {}
        for region_name, pairs in self.region_pairs.items():
            pair_errors: list[float] = []
            for left_idx, right_idx in pairs:
                # Mirror left point across the facial midline (x -> -x, y unchanged).
                dx = (-local_x[left_idx]) - local_x[right_idx]
                dy = local_y[left_idx] - local_y[right_idx]
                pair_errors.append(float(np.hypot(dx, dy)))
            region_scores[region_name] = float(np.mean(pair_errors)) if pair_errors else 0.0

        weight_sum = sum(self.region_weights.get(r, 0.0) for r in self.region_pairs)
        if weight_sum <= 0.0:
            return self._zero_result()

        total_asymmetry = sum(
            region_scores[r] * self.region_weights.get(r, 0.0) for r in self.region_pairs
        ) / weight_sum

        return float(total_asymmetry), region_scores


def get_train_augmentation(img_size: int = 224) -> Any:
    """Build Albumentations training augmentation pipeline."""
    import albumentations as A
    from albumentations.pytorch import ToTensorV2

    return A.Compose(
        [
            A.Resize(img_size, img_size),
            A.HorizontalFlip(p=0.5),
            A.Affine(
                scale=(0.9, 1.1),
                translate_percent=(-0.05, 0.05),
                rotate=(-15, 15),
                p=0.5,
            ),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
            A.GaussNoise(p=0.3),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ]
    )


def get_val_augmentation(img_size: int = 224) -> Any:
    """Build Albumentations validation/test normalization pipeline."""
    import albumentations as A
    from albumentations.pytorch import ToTensorV2

    return A.Compose(
        [
            A.Resize(img_size, img_size),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ]
    )
