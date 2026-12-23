"""Tests for EarlyStopping deep copy, losses, MetricsCalculator, Trainer, CrossValidator, and Evaluator."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

from facial_paralysis.config import DEFAULT_CONFIG
from facial_paralysis.data.dataset import (
    FacialParalysisMultimodalDataset,
    get_transforms,
    multimodal_collate_fn,
)
from facial_paralysis.data.landmark_detector import landmark_cache_path
from facial_paralysis.evaluation.evaluate import run_evaluation_only
from facial_paralysis.models.ensemble import FacialParalysisEnsemble
from facial_paralysis.training.cross_validation import CrossValidator, FoldTrainer
from facial_paralysis.training.early_stopping import EarlyStopping
from facial_paralysis.training.losses import AsymmetryAwareLoss, CombinedLoss, FocalLoss
from facial_paralysis.training.metrics import MetricsCalculator
from facial_paralysis.training.trainer import Trainer
from tests.test_asymmetry_and_graph import make_symmetric_landmarks


def _create_synthetic_dataset(root: Path, n_per_class: int = 4) -> tuple[list[Path], list[int], Path]:
    lm_dir = root / "landmarks"
    lm_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    labels: list[int] = []

    rng = np.random.default_rng(42)
    for cls_idx, cls_name in enumerate(("NonStroke", "Stroke")):
        cls_dir = root / "raw" / cls_name
        cls_dir.mkdir(parents=True, exist_ok=True)
        for i in range(n_per_class):
            img_path = cls_dir / f"sample_{i:02d}.png"
            arr = rng.integers(0, 255, size=(128, 128, 3), dtype=np.uint8)
            Image.fromarray(arr).save(img_path)

            lm = make_symmetric_landmarks(center=(64.0, 64.0), scale=0.6)
            if cls_idx == 1:
                lm[54, 1] += 8.0
            np.save(landmark_cache_path(img_path, lm_dir), lm)

            paths.append(img_path)
            labels.append(cls_idx)

    return paths, labels, lm_dir


def _lightweight_config(results_dir: Path) -> dict:
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    cfg["paths"]["results"] = str(results_dir)
    cfg["data"]["batch_size"] = 2
    cfg["data"]["img_size"] = 128
    cfg["model"]["mobilenetv3"] = {"feature_dim": 32, "pretrained": False}
    cfg["model"]["gcn"] = {
        "input_dim": 2,
        "hidden_dim": 16,
        "output_dim": 32,
        "num_layers": 2,
        "dropout": 0.1,
        "use_edge_attr": False,
    }
    cfg["model"]["attention"] = {
        "use_spatial_attention": True,
        "cross_modal_hidden_dim": 16,
        "cross_modal_heads": 4,
        "dropout": 0.0,
    }
    cfg["model"]["ensemble"] = {"classifier_hidden": 32, "dropout": 0.1}
    cfg["training"]["epochs"] = 2
    cfg["training"]["early_stopping_patience"] = 2
    cfg["training"]["mixed_precision"] = False
    return cfg


def test_early_stopping_deep_copies_weights_and_tracks_best_epoch() -> None:
    model = torch.nn.Linear(4, 1)
    es = EarlyStopping(patience=2, min_delta=0.01, mode="min")

    with torch.no_grad():
        model.weight.fill_(1.0)
        model.bias.fill_(0.5)
    assert es(0.8, model, epoch=0) is False

    with torch.no_grad():
        model.weight.fill_(2.0)
        model.bias.fill_(0.25)
    assert es(0.4, model, epoch=1) is False
    assert es.best_epoch == 1

    # Mutate weights in-place (simulating further degrading epochs).
    with torch.no_grad():
        model.weight.fill_(99.0)
        model.bias.fill_(-50.0)
    assert es(0.5, model, epoch=2) is False
    assert es(0.6, model, epoch=3) is True
    assert es.best_epoch == 1

    assert es.restore_best_model(model) is True
    assert torch.allclose(model.weight, torch.full_like(model.weight, 2.0))
    assert torch.allclose(model.bias, torch.full_like(model.bias, 0.25))


def test_losses_work_for_batch_size_one_and_batch_independence() -> None:
    focal = FocalLoss(alpha=0.5, gamma=2.0, reduction="mean")
    assert torch.isfinite(focal(torch.tensor([[0.3]]), torch.tensor([[1.0]])))

    asym_loss = AsymmetryAwareLoss(base_loss="focal", asymmetry_weight=0.5)
    l_single = asym_loss(torch.tensor([[0.4]]), torch.tensor([[1.0]]), torch.tensor([0.2]))
    assert torch.isfinite(l_single)

    # Batch independence: sample 0's weighted loss must not change when sample 1 changes.
    asym_none = AsymmetryAwareLoss(base_loss="bce", asymmetry_weight=0.5)
    l1 = asym_none(torch.tensor([[0.4], [0.4]]), torch.tensor([[1.0], [1.0]]), torch.tensor([0.2, 0.2]))
    l2 = asym_none(torch.tensor([[0.4], [0.4]]), torch.tensor([[1.0], [1.0]]), torch.tensor([0.2, 0.9]))
    assert float(l2) > float(l1)

    combined = CombinedLoss(alpha=1.0, beta=0.1)
    total, cls_l, reg_l = combined(
        torch.tensor([[0.2]]), torch.tensor([[0.1]]), torch.tensor([[1.0]]), None
    )
    assert isinstance(reg_l, torch.Tensor)
    assert float(reg_l.item()) == 0.0
    assert torch.isclose(total, cls_l)


def test_metrics_calculator_saves_valid_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calc = MetricsCalculator(num_classes=2)
    calc.update(
        preds=torch.tensor([0, 1, 1, 0]),
        labels=torch.tensor([0, 1, 0, 0]),
        probs=torch.tensor([0.1, 0.9, 0.6, 0.2]),
        loss=0.35,
    )
    monkeypatch.chdir(tmp_path)
    out = calc.save_metrics("metrics.json", fold=1)
    assert "timestamp" in out
    loaded = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    assert loaded["metrics"]["accuracy"] == pytest.approx(0.75)


def test_trainer_and_evaluator_end_to_end_metric_consistency(tmp_path: Path) -> None:
    paths, labels, lm_dir = _create_synthetic_dataset(tmp_path, n_per_class=4)
    cfg = _lightweight_config(tmp_path / "runs")

    ds = FacialParalysisMultimodalDataset(
        image_paths=paths,
        labels=labels,
        landmarks_dir=lm_dir,
        transform=get_transforms(train=False, img_size=128),
        img_size=128,
        return_paths=True,
    )
    loader = DataLoader(ds, batch_size=2, shuffle=False, collate_fn=multimodal_collate_fn)

    model = FacialParalysisEnsemble(cfg)
    trainer = Trainer(
        model,
        cfg,
        device="cpu",
        run_dir=tmp_path / "runs" / "smoke",
        enable_tensorboard=False,
        show_progress=False,
    )
    run_dir = trainer.train(loader, loader)
    test_metrics = trainer.evaluate_test_set(loader, val_loader=loader)

    # Verify reported scalar metrics match the reported confusion matrix exactly.
    cm = np.asarray(test_metrics["confusion_matrix"], dtype=int)
    tn, fp, fn, tp = cm.ravel()
    total = tn + fp + fn + tp
    assert test_metrics["accuracy"] == pytest.approx((tp + tn) / total)
    expected_spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    expected_rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    assert test_metrics["specificity"] == pytest.approx(expected_spec)
    assert test_metrics["recall"] == pytest.approx(expected_rec)
    assert (run_dir / "metrics" / "test_metrics.json").exists()
    assert (run_dir / "figures" / "loss_curves.png").exists()

    # Verify evaluation_only script helper + visualizations.
    eval_metrics = run_evaluation_only(
        model_path=run_dir / "checkpoints" / "best_model.pt",
        test_loader=loader,
        device="cpu",
        save_dir=tmp_path / "eval_out",
    )
    assert (tmp_path / "eval_out" / "evaluation_metrics.json").exists()
    assert len(list((tmp_path / "eval_out" / "visualizations").glob("*.png"))) == len(paths)
    assert eval_metrics["accuracy"] == pytest.approx(test_metrics["accuracy"])


def test_cross_validator_and_fold_trainer_end_to_end(tmp_path: Path) -> None:
    paths, labels, lm_dir = _create_synthetic_dataset(tmp_path, n_per_class=4)
    cfg = _lightweight_config(tmp_path / "cv_runs")
    cfg["training"]["epochs"] = 1

    cv = CrossValidator(n_folds=2, stratified=True, shuffle=True, random_state=42)
    folds = cv.split_data(list(range(len(paths))), labels)
    assert len(folds) == 2

    fold_models = []
    for fold in folds:
        tr_ds = FacialParalysisMultimodalDataset(
            [paths[i] for i in fold["train_indices"]],
            fold["train_labels"],
            landmarks_dir=lm_dir,
            transform=get_transforms(train=False, img_size=128),
            img_size=128,
        )
        va_ds = FacialParalysisMultimodalDataset(
            [paths[i] for i in fold["val_indices"]],
            fold["val_labels"],
            landmarks_dir=lm_dir,
            transform=get_transforms(train=False, img_size=128),
            img_size=128,
        )
        tr_loader = DataLoader(tr_ds, batch_size=2, shuffle=True, collate_fn=multimodal_collate_fn)
        va_loader = DataLoader(va_ds, batch_size=2, shuffle=False, collate_fn=multimodal_collate_fn)

        model = FacialParalysisEnsemble(cfg)
        ft = FoldTrainer(model, cfg, device="cpu", fold_idx=fold["fold"])
        best_metrics, history = ft.train(tr_loader, va_loader, epochs=1, patience=2)
        assert "f1" in best_metrics
        assert len(history["train_loss"]) == 1
        cv.fold_results[fold["fold"]] = best_metrics
        fold_models.append(ft.model)

    summary = cv.aggregate_fold_results(tmp_path / "cv_out")
    assert "f1" in summary
    assert (tmp_path / "cv_out" / "fold_results_detailed.json").exists()

    full_ds = FacialParalysisMultimodalDataset(
        paths, labels, landmarks_dir=lm_dir, transform=get_transforms(train=False, img_size=128), img_size=128
    )
    full_loader = DataLoader(full_ds, batch_size=2, shuffle=False, collate_fn=multimodal_collate_fn)
    for method in ("averaging", "voting", "weighted"):
        preds, probs, mat = cv.create_ensemble_prediction(fold_models, full_loader, "cpu", method=method)
        assert preds.shape == (len(paths),)
        assert probs.shape == (len(paths),)
        assert mat.shape == (2, len(paths))
