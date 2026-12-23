"""Facial 68-point landmark detection backed by dlib."""

from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

try:
    import dlib
except ImportError:  # pragma: no cover - optional dependency
    dlib = None


def landmark_cache_path(image_path: str | Path, save_dir: str | Path) -> Path:
    """Build a collision-free cache filename for an image's landmarks.

    Using only ``Path(img_path).stem`` causes collisions when different class
    directories contain identically named images (e.g. ``Stroke/001.jpg`` and
    ``NonStroke/001.jpg``). Including the parent directory name and a short path
    hash prevents cross-class cache corruption.
    """
    src = Path(image_path).resolve()
    digest = hashlib.sha1(str(src).encode("utf-8")).hexdigest()[:8]
    parent = src.parent.name or "root"
    return Path(save_dir) / f"{parent}__{src.stem}_{digest}.npy"


class LandmarkDetector:
    """Detect 68 iBUG facial landmarks using dlib's shape predictor."""

    def __init__(self, predictor_path: str | Path | None = None) -> None:
        if dlib is None:
            raise ImportError(
                "dlib is required for LandmarkDetector. Install it with "
                "`pip install dlib` (requires cmake and a C++ compiler)."
            )

        resolved_path = self._resolve_predictor_path(predictor_path)
        self.predictor_path = resolved_path
        self.detector = dlib.get_frontal_face_detector()
        self.predictor = dlib.shape_predictor(str(resolved_path))
        logger.info("Loaded dlib shape predictor from %s", resolved_path)

    @staticmethod
    def _resolve_predictor_path(predictor_path: str | Path | None) -> Path:
        env_path = os.environ.get("DLIB_PREDICTOR_PATH")
        default_name = "shape_predictor_68_face_landmarks.dat"

        candidates: list[Path] = []
        if predictor_path is not None:
            candidates.append(Path(predictor_path))
        if env_path:
            candidates.append(Path(env_path))
        candidates.extend(
            [
                Path.cwd() / default_name,
                Path.cwd() / "weights" / default_name,
            ]
        )

        for candidate in candidates:
            if candidate.exists() and candidate.is_file():
                size_mb = candidate.stat().st_size / (1024 * 1024)
                if size_mb > 10.0:
                    return candidate.resolve()
                logger.warning(
                    "Ignoring %s (%.2f MB); expected ~95 MB extracted .dat file.",
                    candidate,
                    size_mb,
                )

        searched = "\n".join(f"  - {p.resolve()}" for p in candidates)
        raise FileNotFoundError(
            "dlib 68-landmark predictor file not found or invalid.\n"
            f"Searched:\n{searched}\n\n"
            "Download and extract:\n"
            "  http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2\n"
            "Then pass --predictor-path or set DLIB_PREDICTOR_PATH."
        )

    @staticmethod
    def _to_grayscale(image: str | Path | np.ndarray | Image.Image) -> np.ndarray | None:
        if isinstance(image, (str, Path)):
            bgr = cv2.imread(str(image))
            if bgr is None:
                return None
            return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

        if isinstance(image, Image.Image):
            rgb = np.asarray(image.convert("RGB"))
            return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

        if isinstance(image, np.ndarray):
            if image.ndim == 2:
                return image
            if image.ndim == 3 and image.shape[2] == 4:
                return cv2.cvtColor(image, cv2.COLOR_RGBA2GRAY)
            if image.ndim == 3 and image.shape[2] == 3:
                return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

        raise ValueError("Unsupported image type or channel layout for landmark detection.")

    def detect(self, image: str | Path | np.ndarray | Image.Image) -> np.ndarray | None:
        """Detect 68 facial landmarks as a ``(68, 2)`` float32 array, or ``None``."""
        gray = self._to_grayscale(image)
        if gray is None:
            return None

        faces = self.detector(gray, 1)
        if len(faces) == 0:
            return None

        # Pick the largest detected face when multiple faces appear.
        face = max(faces, key=lambda rect: rect.width() * rect.height())
        shape = self.predictor(gray, face)

        coords = np.empty((68, 2), dtype=np.float32)
        for i in range(68):
            coords[i, 0] = shape.part(i).x
            coords[i, 1] = shape.part(i).y
        return coords

    def detect_batch(
        self,
        image_paths: Iterable[str | Path],
        save_dir: str | Path,
        overwrite: bool = False,
    ) -> dict[Path, Path]:
        """Extract and cache landmarks for a collection of image paths."""
        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        results: dict[Path, Path] = {}
        for img_path in image_paths:
            src = Path(img_path)
            cache_file = landmark_cache_path(src, out_dir)
            results[src] = cache_file

            if overwrite or not cache_file.exists():
                landmarks = self.detect(src)
                if landmarks is None:
                    landmarks = np.zeros((68, 2), dtype=np.float32)
                np.save(cache_file, landmarks)

        return results
