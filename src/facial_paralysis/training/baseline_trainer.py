"""Leak-free K-Fold CV and holdout trainer for image-only baseline models (CNN / ResNet50)."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader

from facial_paralysis.data.dataset import (
    FacialParalysisImageDataset,
    get_transforms,
    get_weighted_sampler,
)
from facial_paralysis.models.baseline_cnn import create_baseline_model
from facial_paralysis.training.early_stopping import EarlyStopping
from facial_paralysis.training.losses import LabelSmoothingCrossEntropy
from facial_paralysis.training.metrics import MetricsCalculator, to_json_serializable

logger = logging.getLogger(__name__)


@dataclass
class BaselineConfig:
    """Hyperparameters for baseline image-only training."""

    model_type: str = "resnet50"
    img_size: int = 224
    batch_size: int = 32
    epochs: int = 25
    patience: int = 5
    k_folds: int = 5
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    dropout: float = 0.5
    label_smoothing: float = 0.1
    freeze_ratio: float = 0.5
    pretrained: bool = True
    test_size: float = 0.1
    val_size: float = 0.15
    balance_strategy: str = "class_weights"  # "class_weights", "sampler", or "none"
    num_workers: int = 0
    seed: int = 42


def compute_class_weights(labels: Sequence[int] | np.ndarray, device: torch.device) -> torch.Tensor:
    """Compute normalized inverse-frequency class weights strictly from a training split."""
    arr = np.asarray(labels, dtype=int)
    counts = np.bincount(arr, minlength=2).astype(np.float64)
    if np.any(counts == 0):
        return torch.ones(len(counts), dtype=torch.float32, device=device)
    weights = len(arr) / (len(counts) * counts)
    weights = weights / weights.sum() * len(counts)
    return torch.tensor(weights, dtype=torch.float32, device=device)


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    scaler: GradScaler | None = None,
) -> tuple[float, float]:
    """Run one training epoch and return ``(avg_loss, accuracy_fraction)``."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, labels in dataloader:
        inputs = inputs.to(device)
        labels = labels.to(device)
        optimizer.zero_grad(set_to_none=True)

        if scaler is not None:
            with autocast(device_type="cuda"):
                outputs = model(inputs)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

        running_loss += float(loss.item())
        preds = outputs.argmax(dim=1)
        total += int(labels.size(0))
        correct += int((preds == labels).sum().item())

    avg_loss = running_loss / max(1, len(dataloader))
    acc = correct / max(1, total)
    return avg_loss, acc


def evaluate_loader(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, dict[str, Any]]:
    """Evaluate a 2-class image model and return ``(avg_loss, metrics_dict)``."""
    model.eval()
    running_loss = 0.0
    calc = MetricsCalculator(num_classes=2, class_names=["NonStroke", "Stroke"])

    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            running_loss += float(loss.item())

            probs = torch.softmax(outputs, dim=1)
            preds = outputs.argmax(dim=1)
            calc.update(preds=preds, labels=labels, probs=probs, loss=float(loss.item()))

    avg_loss = running_loss / max(1, len(dataloader))
    metrics = calc.compute()
    metrics["loss"] = avg_loss
    return avg_loss, metrics


def _build_train_loader_and_criterion(
    train_paths: Sequence[Path],
    train_labels: Sequence[int],
    cfg: BaselineConfig,
    device: torch.device,
) -> tuple[DataLoader, nn.Module]:
    """Build DataLoader and loss with at most ONE class-balancing strategy (no double weighting)."""
    if cfg.balance_strategy not in {"class_weights", "sampler", "none"}:
        raise ValueError(f"Invalid balance_strategy: {cfg.balance_strategy!r}")

    train_ds = FacialParalysisImageDataset(
        train_paths,
        train_labels,
        transform=get_transforms(train=True, img_size=cfg.img_size),
    )

    if cfg.balance_strategy == "sampler":
        sampler = get_weighted_sampler(train_ds)
        loader = DataLoader(
            train_ds, batch_size=cfg.batch_size, sampler=sampler, num_workers=cfg.num_workers
        )
        criterion = LabelSmoothingCrossEntropy(weight=None, smoothing=cfg.label_smoothing)
    elif cfg.balance_strategy == "class_weights":
        loader = DataLoader(
            train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers
        )
        weights = compute_class_weights(train_labels, device=device)
        criterion = LabelSmoothingCrossEntropy(weight=weights, smoothing=cfg.label_smoothing)
    else:
        loader = DataLoader(
            train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers
        )
        criterion = LabelSmoothingCrossEntropy(weight=None, smoothing=cfg.label_smoothing)

    return loader, criterion


def _fit_single_split(
    train_paths: Sequence[Path],
    train_labels: Sequence[int],
    val_paths: Sequence[Path],
    val_labels: Sequence[int],
    cfg: BaselineConfig,
    device: torch.device,
) -> tuple[nn.Module, dict[str, Any], dict[str, list[float]]]:
    """Train a fresh baseline model using ``val`` strictly for scheduling & early stopping."""
    train_loader, criterion = _build_train_loader_and_criterion(
        train_paths, train_labels, cfg, device
    )
    val_ds = FacialParalysisImageDataset(
        val_paths, val_labels, transform=get_transforms(train=False, img_size=cfg.img_size)
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers
    )

    model = create_baseline_model(
        model_type=cfg.model_type,
        num_classes=2,
        dropout=cfg.dropout,
        pretrained=cfg.pretrained,
        freeze_ratio=cfg.freeze_ratio,
    ).to(device)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.AdamW(
        trainable_params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    early_stopping = EarlyStopping(patience=cfg.patience, min_delta=1e-3, mode="min")
    scaler = GradScaler("cuda") if device.type == "cuda" else None

    history: dict[str, list[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }

    for epoch in range(cfg.epochs):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, scaler
        )
        val_loss, val_metrics = evaluate_loader(model, val_loader, criterion, device)
        scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_metrics["accuracy"])

        if early_stopping(val_loss, model, epoch=epoch):
            break

    early_stopping.restore_best_model(model)
    _, best_val_metrics = evaluate_loader(model, val_loader, criterion, device)
    return model, best_val_metrics, history


def run_baseline_experiment(
    image_paths: Sequence[Path],
    labels: Sequence[int],
    output_dir: str | Path,
    cfg: BaselineConfig,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Run stratified K-Fold CV + leak-free holdout evaluation and save artifacts to ``output_dir``."""
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    paths_arr = np.asarray(image_paths, dtype=object)
    labels_arr = np.asarray(labels, dtype=int)

    # 1. Hold out a strictly untouched test set BEFORE any CV or weight computation.
    train_val_paths, test_paths, train_val_labels, test_labels = train_test_split(
        paths_arr,
        labels_arr,
        test_size=cfg.test_size,
        random_state=cfg.seed,
        stratify=labels_arr,
    )

    # 2. Stratified K-Fold CV strictly inside train_val.
    cv_fold_metrics: list[dict[str, Any]] = []
    if cfg.k_folds >= 2:
        skf = StratifiedKFold(n_splits=cfg.k_folds, shuffle=True, random_state=cfg.seed)
        for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(train_val_paths, train_val_labels)):
            _, fold_val_metrics, _ = _fit_single_split(
                train_val_paths[tr_idx].tolist(),
                train_val_labels[tr_idx].tolist(),
                train_val_paths[va_idx].tolist(),
                train_val_labels[va_idx].tolist(),
                cfg,
                dev,
            )
            fold_val_metrics["fold"] = fold_idx + 1
            cv_fold_metrics.append(fold_val_metrics)

    cv_summary: dict[str, dict[str, float]] = {}
    for metric_key in ("accuracy", "precision", "recall", "f1", "specificity", "roc_auc"):
        vals = [float(m[metric_key]) for m in cv_fold_metrics if metric_key in m]
        if vals:
            cv_summary[metric_key] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
            }

    # 3. Final model trained on train_sub, validated on val_sub (NOT test_paths!).
    tr_final_paths, va_final_paths, tr_final_labels, va_final_labels = train_test_split(
        train_val_paths,
        train_val_labels,
        test_size=cfg.val_size,
        random_state=cfg.seed,
        stratify=train_val_labels,
    )
    final_model, final_val_metrics, final_history = _fit_single_split(
        tr_final_paths.tolist(),
        tr_final_labels.tolist(),
        va_final_paths.tolist(),
        va_final_labels.tolist(),
        cfg,
        dev,
    )

    # 4. One-shot unbiased evaluation on the untouched holdout test set.
    test_ds = FacialParalysisImageDataset(
        test_paths.tolist(),
        test_labels.tolist(),
        transform=get_transforms(train=False, img_size=cfg.img_size),
    )
    test_loader = DataLoader(
        test_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers
    )
    eval_criterion = nn.CrossEntropyLoss()
    _, test_metrics = evaluate_loader(final_model, test_loader, eval_criterion, dev)

    checkpoint_path = out_dir / f"facial_paralysis_{cfg.model_type}.pt"
    torch.save(
        {
            "model_state_dict": final_model.state_dict(),
            "config": asdict(cfg),
            "val_metrics": to_json_serializable(final_val_metrics),
            "test_metrics": to_json_serializable(test_metrics),
        },
        checkpoint_path,
    )

    results = to_json_serializable(
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "config": asdict(cfg),
            "device": str(dev),
            "dataset": {
                "total": int(len(labels_arr)),
                "train_val": int(len(train_val_labels)),
                "test": int(len(test_labels)),
            },
            "cross_validation": {
                "folds": cv_fold_metrics,
                "summary": cv_summary,
            },
            "final_validation": final_val_metrics,
            "final_test": test_metrics,
            "history": final_history,
            "checkpoint_path": str(checkpoint_path),
        }
    )

    results_path = out_dir / f"training_results_{cfg.model_type}.json"
    with results_path.open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)

    return results
