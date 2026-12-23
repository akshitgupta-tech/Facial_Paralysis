"""Configuration loading, defaults, and reproducibility helpers."""

from __future__ import annotations

import copy
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml

DEFAULT_CONFIG: dict[str, Any] = {
    "seed": 42,
    "paths": {
        "data_dir": "data/raw",
        "landmarks_dir": "data/landmarks",
        "results": "outputs/hybrid",
        "dlib_predictor": "weights/shape_predictor_68_face_landmarks.dat",
    },
    "data": {
        "img_size": 224,
        "batch_size": 16,
        "num_workers": 2,
        "test_size": 0.1,
        "val_size": 0.15,
        "use_clahe": True,
        "align_faces": True,
        "detect_and_crop": False,
        "graph_topology": "anatomical",
        "use_edge_attr": False,
    },
    "model": {
        "mobilenetv3": {
            "feature_dim": 256,
            "pretrained": True,
        },
        "attention": {
            "use_spatial_attention": True,
            "cross_modal_hidden_dim": 128,
            "cross_modal_heads": 4,
            "dropout": 0.1,
        },
        "gcn": {
            "input_dim": 2,
            "hidden_dim": 128,
            "output_dim": 256,
            "num_layers": 2,
            "dropout": 0.3,
            "use_edge_attr": False,
        },
        "ensemble": {
            "classifier_hidden": 256,
            "dropout": 0.3,
        },
    },
    "training": {
        "epochs": 20,
        "learning_rate": 1e-3,
        "weight_decay": 1e-4,
        "scheduler": "cosine",
        "grad_clip": 1.0,
        "mixed_precision": True,
        "early_stopping_patience": 5,
        "loss": {
            "alpha": 1.0,
            "beta": 0.1,
            "base_loss": "focal",
            "focal_alpha": 0.5,
            "focal_gamma": 2.0,
            "asymmetry_weight": 0.5,
        },
    },
    "cross_validation": {
        "n_folds": 5,
        "stratified": True,
        "shuffle": True,
    },
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into a deep copy of ``base``."""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML configuration and merge with ``DEFAULT_CONFIG``."""
    if config_path is None:
        return copy.deepcopy(DEFAULT_CONFIG)

    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        user_cfg = yaml.safe_load(handle) or {}

    if not isinstance(user_cfg, dict):
        raise ValueError(f"Configuration file must define a YAML mapping: {path}")

    return _deep_merge(DEFAULT_CONFIG, user_cfg)


def seed_everything(seed: int = 42) -> None:
    """Set deterministic seeds for Python, NumPy, and PyTorch (when installed)."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
