"""Tests for config loading, Streamlit app inference helpers, and leak-free baseline runner."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import app
from facial_paralysis.config import load_config
from facial_paralysis.data.dataset import discover_image_dataset
from facial_paralysis.training.baseline_trainer import BaselineConfig, run_baseline_experiment


class _DummyKerasModel:
    def __init__(self, prob: float) -> None:
        self.prob = prob

    def predict(self, x: np.ndarray, verbose: int = 0) -> np.ndarray:
        assert x.shape == (1, 224, 224, 3)
        return np.array([[self.prob]], dtype=np.float32)


def test_load_repo_yaml_config() -> None:
    cfg = load_config("configs/config.yaml")
    assert cfg["data"]["img_size"] == 224
    assert cfg["model"]["mobilenetv3"]["feature_dim"] == 256
    assert cfg["cross_validation"]["n_folds"] == 5


def test_app_preprocess_matches_caffe_resnet50_normalization() -> None:
    # Pure red image in RGB: (255, 0, 0) -> BGR (0, 0, 255) - [103.939, 116.779, 123.68]
    red_img = Image.fromarray(np.full((64, 64, 3), [255, 0, 0], dtype=np.uint8))
    tensor = app.preprocess_for_resnet50(red_img)

    assert tensor.shape == (1, 224, 224, 3)
    assert tensor.dtype == np.float32
    assert float(tensor[0, 0, 0, 0]) == pytest.approx(0.0 - 103.939, abs=1e-2)
    assert float(tensor[0, 0, 0, 1]) == pytest.approx(0.0 - 116.779, abs=1e-2)
    assert float(tensor[0, 0, 0, 2]) == pytest.approx(255.0 - 123.68, abs=1e-2)


def test_app_predict_image_and_resolve_model_path(tmp_path: Path) -> None:
    img = Image.fromarray(np.zeros((100, 100, 3), dtype=np.uint8))

    idx_s, conf_s, prob_s = app.predict_image(_DummyKerasModel(0.85), img, threshold=0.5)
    assert idx_s == 1
    assert conf_s == pytest.approx(0.85)
    assert prob_s == pytest.approx(0.85)

    idx_n, conf_n, prob_n = app.predict_image(_DummyKerasModel(0.20), img, threshold=0.5)
    assert idx_n == 0
    assert conf_n == pytest.approx(0.80)
    assert prob_n == pytest.approx(0.20)

    fake_model = tmp_path / "model.keras"
    fake_model.write_bytes(b"placeholder")
    assert app.resolve_model_path(explicit_path=fake_model, cache_path=tmp_path / "none.keras") == fake_model


def test_baseline_experiment_writes_to_output_dir_without_polluting_data_dir(tmp_path: Path) -> None:
    data_dir = tmp_path / "raw"
    rng = np.random.default_rng(7)
    for cls_name in ("NonStroke", "Stroke"):
        cls_dir = data_dir / cls_name
        cls_dir.mkdir(parents=True)
        for i in range(10):
            arr = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
            Image.fromarray(arr).save(cls_dir / f"img_{i:02d}.png")

    paths, labels = discover_image_dataset(data_dir)
    assert len(paths) == 20

    out_dir = tmp_path / "outputs"
    cfg = BaselineConfig(
        model_type="cnn",
        img_size=64,
        batch_size=4,
        epochs=1,
        patience=2,
        k_folds=2,
        test_size=0.2,
        val_size=0.25,
        pretrained=False,
        balance_strategy="class_weights",
    )
    results = run_baseline_experiment(paths, labels, output_dir=out_dir, cfg=cfg, device="cpu")

    assert (out_dir / "facial_paralysis_cnn.pt").exists()
    assert (out_dir / "training_results_cnn.json").exists()
    # Ensure raw data directory was never polluted with checkpoints or reports.
    assert list(data_dir.glob("*.pt")) == []
    assert list(data_dir.glob("*.pth")) == []
    assert list(data_dir.glob("*.json")) == []
    assert results["dataset"]["total"] == 20
    assert results["dataset"]["test"] == 4
