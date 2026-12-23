"""PyTorch datasets, transforms, class-balanced samplers, and multimodal collation."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset, WeightedRandomSampler
from torch_geometric.data import Batch, Data
from torchvision import transforms

from .graph_builder import GraphBuilder
from .landmark_detector import LandmarkDetector, landmark_cache_path
from .preprocessing import FacePreprocessor, flip_landmarks_horizontally

VALID_IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp")
CLASS_NAMES = ("NonStroke", "Stroke")


def discover_image_dataset(
    root_dir: str | Path,
    class_names: Sequence[str] = CLASS_NAMES,
    verify_images: bool = True,
) -> tuple[list[Path], list[int]]:
    """Scan ``root_dir/<class_name>`` folders and return sorted valid paths & integer labels."""
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"Dataset root directory not found: {root}")

    paths: list[Path] = []
    labels: list[int] = []

    for class_idx, class_name in enumerate(class_names):
        class_dir = root / class_name
        if not class_dir.exists():
            raise FileNotFoundError(f"Expected class directory not found: {class_dir}")

        for file_path in sorted(class_dir.iterdir()):
            if not file_path.is_file():
                continue
            if file_path.suffix.lower() not in VALID_IMAGE_EXTENSIONS:
                continue

            if verify_images:
                try:
                    with Image.open(file_path) as img:
                        img.verify()
                except Exception:
                    continue

            paths.append(file_path)
            labels.append(class_idx)

    return paths, labels


def get_transforms(
    train: bool = True,
    img_size: int = 224,
    include_horizontal_flip: bool = True,
) -> transforms.Compose:
    """Standard ImageNet-normalized torchvision transforms."""
    if train:
        ops: list[Any] = [transforms.Resize((img_size, img_size))]
        if include_horizontal_flip:
            ops.append(transforms.RandomHorizontalFlip(p=0.5))
        ops.extend(
            [
                transforms.RandomRotation(degrees=15),
                transforms.RandomAffine(degrees=0, translate=(0.08, 0.08), scale=(0.92, 1.08)),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
        return transforms.Compose(ops)
    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


class FacialParalysisImageDataset(Dataset):
    """Image-only dataset for CNN / ResNet baseline training and evaluation."""

    def __init__(
        self,
        image_paths: Sequence[str | Path],
        labels: Sequence[int],
        transform: Callable[[Image.Image], torch.Tensor] | None = None,
    ) -> None:
        if len(image_paths) != len(labels):
            raise ValueError("image_paths and labels must have the same length.")
        self.image_paths = [Path(p) for p in image_paths]
        self.targets = [int(y) for y in labels]
        self.transform = transform

    @classmethod
    def from_directory(
        cls,
        root_dir: str | Path,
        transform: Callable[[Image.Image], torch.Tensor] | None = None,
        verify_images: bool = True,
    ) -> "FacialParalysisImageDataset":
        paths, labels = discover_image_dataset(root_dir, verify_images=verify_images)
        return cls(paths, labels, transform=transform)

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        img_path = self.image_paths[idx]
        with Image.open(img_path) as img:
            rgb = ImageOps.exif_transpose(img).convert("RGB")
            tensor = self.transform(rgb) if self.transform is not None else transforms.ToTensor()(rgb)
        return tensor, torch.tensor(self.targets[idx], dtype=torch.long)


class FacialParalysisMultimodalDataset(Dataset):
    """Multimodal dataset returning ``(image, graph, label, landmarks[, path])``."""

    def __init__(
        self,
        image_paths: Sequence[str | Path],
        labels: Sequence[int],
        landmarks_dir: str | Path | None = None,
        landmark_detector: LandmarkDetector | None = None,
        preprocessor: FacePreprocessor | None = None,
        graph_builder: GraphBuilder | None = None,
        transform: Callable[[Image.Image], torch.Tensor] | None = None,
        img_size: int = 224,
        align_faces: bool = True,
        detect_and_crop: bool = False,
        random_horizontal_flip: bool = False,
        return_paths: bool = False,
    ) -> None:
        if len(image_paths) != len(labels):
            raise ValueError("image_paths and labels must have the same length.")
        self.image_paths = [Path(p) for p in image_paths]
        self.targets = [int(y) for y in labels]
        self.landmarks_dir = Path(landmarks_dir) if landmarks_dir is not None else None
        self.landmark_detector = landmark_detector
        self.preprocessor = preprocessor or FacePreprocessor(img_size=img_size)
        self.graph_builder = graph_builder or GraphBuilder()
        self.transform = transform or get_transforms(train=False, img_size=img_size)
        self.align_faces = align_faces
        self.detect_and_crop = detect_and_crop
        self.random_horizontal_flip = random_horizontal_flip
        self.return_paths = return_paths

    def _load_landmarks(self, img_path: Path, rgb: np.ndarray) -> np.ndarray:
        if self.landmarks_dir is not None:
            cache_file = landmark_cache_path(img_path, self.landmarks_dir)
            if cache_file.exists():
                loaded = np.load(cache_file).astype(np.float32)
                if loaded.shape == (68, 2):
                    return loaded

        if self.landmark_detector is not None:
            detected = self.landmark_detector.detect(rgb)
            if detected is not None:
                if self.landmarks_dir is not None:
                    self.landmarks_dir.mkdir(parents=True, exist_ok=True)
                    np.save(landmark_cache_path(img_path, self.landmarks_dir), detected)
                return detected

        return np.zeros((68, 2), dtype=np.float32)

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> tuple[Any, ...]:
        img_path = self.image_paths[idx]
        label = self.targets[idx]

        with Image.open(img_path) as pil_img:
            rgb = np.asarray(ImageOps.exif_transpose(pil_img).convert("RGB"))

        landmarks = self._load_landmarks(img_path, rgb)

        if self.align_faces and not np.allclose(landmarks, 0.0):
            rgb, aligned_lm = self.preprocessor.align_face(rgb, landmarks, return_landmarks=True)
            if aligned_lm is not None:
                landmarks = aligned_lm

        if self.detect_and_crop:
            bbox = self.preprocessor.detect_face(rgb)
            if bbox is not None:
                rgb, shifted_lm = self.preprocessor.crop_face(rgb, bbox, landmarks=landmarks)
                if shifted_lm is not None:
                    landmarks = shifted_lm

        if self.random_horizontal_flip and float(torch.rand(1).item()) < 0.5:
            rgb = np.ascontiguousarray(rgb[:, ::-1, :])
            landmarks = flip_landmarks_horizontally(landmarks, image_width=rgb.shape[1])

        rgb = self.preprocessor.apply_clahe(rgb)
        pil_processed = Image.fromarray(rgb)
        image_tensor = self.transform(pil_processed)

        graph = self.graph_builder.build_graph(landmarks)
        landmarks_tensor = torch.from_numpy(landmarks.astype(np.float32))
        label_tensor = torch.tensor(label, dtype=torch.long)

        if self.return_paths:
            return image_tensor, graph, label_tensor, landmarks_tensor, str(img_path)
        return image_tensor, graph, label_tensor, landmarks_tensor


def multimodal_collate_fn(batch: list[tuple[Any, ...]]) -> tuple[Any, ...]:
    """Collate multimodal samples into batched tensors and a PyG ``Batch`` graph."""
    has_paths = len(batch[0]) == 5
    images = torch.stack([item[0] for item in batch], dim=0)
    graphs: Data = Batch.from_data_list([item[1] for item in batch])
    labels = torch.stack([item[2] for item in batch], dim=0)
    landmarks = torch.stack([item[3] for item in batch], dim=0)
    if has_paths:
        paths = [item[4] for item in batch]
        return images, graphs, labels, landmarks, paths
    return images, graphs, labels, landmarks


def get_weighted_sampler(dataset_or_targets: Any) -> WeightedRandomSampler:
    """Create an inverse-frequency ``WeightedRandomSampler`` for imbalanced training splits."""
    if hasattr(dataset_or_targets, "indices") and hasattr(dataset_or_targets, "dataset"):
        targets = [int(dataset_or_targets.dataset.targets[i]) for i in dataset_or_targets.indices]
    elif hasattr(dataset_or_targets, "targets"):
        targets = [int(t) for t in dataset_or_targets.targets]
    else:
        targets = [int(t) for t in dataset_or_targets]

    class_counts = Counter(targets)
    class_weights = {cls: 1.0 / count for cls, count in class_counts.items()}
    sample_weights = torch.tensor([class_weights[y] for y in targets], dtype=torch.double)

    return WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
    )
