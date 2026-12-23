"""Stratified K-Fold cross-validation, per-fold training, and fold-ensemble inference."""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.model_selection import KFold, StratifiedKFold
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader

from facial_paralysis.data.preprocessing import AsymmetryAnalyzer

from .early_stopping import EarlyStopping
from .losses import CombinedLoss
from .metrics import compute_binary_metrics, to_json_serializable

logger = logging.getLogger(__name__)


class CrossValidator:
    """Manage Stratified/Standard K-Fold splitting, aggregation, plots, and ensemble inference."""

    def __init__(
        self,
        n_folds: int = 5,
        stratified: bool = True,
        shuffle: bool = True,
        random_state: int = 42,
    ) -> None:
        self.n_folds = n_folds
        self.stratified = stratified
        self.shuffle = shuffle
        self.random_state = random_state
        self.fold_results: dict[int, dict[str, Any]] = {}
        self.fold_histories: dict[int, dict[str, list[float]]] = {}

    def get_splitter(self) -> StratifiedKFold | KFold:
        rs = self.random_state if self.shuffle else None
        if self.stratified:
            return StratifiedKFold(n_splits=self.n_folds, shuffle=self.shuffle, random_state=rs)
        return KFold(n_splits=self.n_folds, shuffle=self.shuffle, random_state=rs)

    def split_data(
        self, data_indices: Sequence[int], labels: Sequence[int]
    ) -> list[dict[str, Any]]:
        splitter = self.get_splitter()
        folds: list[dict[str, Any]] = []
        for fold_idx, (train_pos, val_pos) in enumerate(splitter.split(data_indices, labels)):
            folds.append(
                {
                    "fold": fold_idx,
                    "train_indices": [data_indices[i] for i in train_pos],
                    "val_indices": [data_indices[i] for i in val_pos],
                    "train_labels": [int(labels[i]) for i in train_pos],
                    "val_labels": [int(labels[i]) for i in val_pos],
                }
            )
        return folds

    def aggregate_fold_results(self, save_dir: str | Path) -> dict[str, dict[str, Any]]:
        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        metrics_by_fold: dict[str, list[float]] = defaultdict(list)
        for results in self.fold_results.values():
            for metric_name, value in results.items():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    metrics_by_fold[metric_name].append(float(value))

        summary: dict[str, dict[str, Any]] = {}
        for metric_name, values in metrics_by_fold.items():
            summary[metric_name] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
                "min": float(np.min(values)),
                "max": float(np.max(values)),
                "median": float(np.median(values)),
                "values": values,
            }

        with (out_dir / "fold_results_detailed.json").open("w", encoding="utf-8") as handle:
            json.dump(to_json_serializable(summary), handle, indent=2)

        self._plot_fold_comparison(summary, out_dir)
        self._plot_fold_distributions(summary, out_dir)
        return summary

    def _plot_fold_comparison(
        self, summary: dict[str, dict[str, Any]], save_dir: Path
    ) -> None:
        metrics = [m for m in ("accuracy", "precision", "recall", "f1", "auc") if m in summary]
        if not metrics:
            return

        fig, axes = plt.subplots(1, len(metrics), figsize=(4 * len(metrics), 4))
        if len(metrics) == 1:
            axes = [axes]

        for idx, metric in enumerate(metrics):
            values = summary[metric]["values"]
            mean_val = summary[metric]["mean"]
            std_val = summary[metric]["std"]
            x_axis = range(1, len(values) + 1)

            axes[idx].bar(x_axis, values, alpha=0.7, color="steelblue")
            axes[idx].axhline(y=mean_val, color="r", linestyle="--", label=f"Mean: {mean_val:.3f}")
            axes[idx].fill_between(
                x_axis,
                max(0.0, mean_val - std_val),
                min(1.0, mean_val + std_val),
                alpha=0.2,
                color="r",
                label=f"Std: {std_val:.3f}",
            )
            axes[idx].set_xlabel("Fold")
            axes[idx].set_ylabel(metric.capitalize())
            axes[idx].set_title(f"{metric.capitalize()} across Folds")
            axes[idx].set_ylim([0, 1.05])
            axes[idx].legend(fontsize=8)
            axes[idx].grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig(save_dir / "fold_comparison.png", dpi=200, bbox_inches="tight")
        plt.close()

    def _plot_fold_distributions(
        self, summary: dict[str, dict[str, Any]], save_dir: Path
    ) -> None:
        metrics = [m for m in ("accuracy", "precision", "recall", "f1", "auc") if m in summary]
        if not metrics:
            return

        data = [summary[m]["values"] for m in metrics]
        plt.figure(figsize=(10, 6))
        bp = plt.boxplot(data, tick_labels=[m.capitalize() for m in metrics], patch_artist=True)
        colors = plt.cm.Set3(np.linspace(0, 1, len(metrics)))
        for patch, color in zip(bp["boxes"], colors, strict=True):
            patch.set_facecolor(color)

        plt.ylabel("Score")
        plt.title("Metric Distribution across K-Folds", fontsize=14, fontweight="bold")
        plt.grid(alpha=0.3, axis="y")
        plt.ylim([0, 1.05])

        for idx, metric in enumerate(metrics):
            mean_val = summary[metric]["mean"]
            plt.text(
                idx + 1, min(1.02, mean_val + 0.02), f"{mean_val:.3f}", ha="center", va="bottom"
            )

        plt.tight_layout()
        plt.savefig(save_dir / "fold_distributions.png", dpi=200, bbox_inches="tight")
        plt.close()

    def create_ensemble_prediction(
        self,
        models: Sequence[torch.nn.Module],
        test_loader: DataLoader,
        device: torch.device | str,
        method: str = "averaging",
        threshold: float = 0.5,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Combine predictions from all fold models into an ensemble prediction."""
        if method not in {"averaging", "voting", "weighted"}:
            raise ValueError(f"Unsupported ensemble method: {method!r}")
        if not models:
            raise ValueError("models sequence must be non-empty.")

        dev = torch.device(device)
        all_probabilities: list[list[float]] = []

        for model in models:
            model.eval()
            fold_probs: list[float] = []
            with torch.no_grad():
                for batch in test_loader:
                    images, graphs = batch[0].to(dev), batch[1].to(dev)
                    logits, _, _, _ = model(images, graphs)
                    probs = torch.sigmoid(logits).detach().cpu().numpy().reshape(-1)
                    fold_probs.extend(probs.tolist())
            all_probabilities.append(fold_probs)

        prob_matrix = np.asarray(all_probabilities, dtype=np.float64)  # [n_folds, n_samples]

        if method == "averaging":
            final_probs = np.mean(prob_matrix, axis=0)
            final_preds = (final_probs >= threshold).astype(int)
        elif method == "voting":
            fold_preds = (prob_matrix >= threshold).astype(int)
            final_probs = np.mean(prob_matrix, axis=0)
            final_preds = (np.mean(fold_preds, axis=0) >= 0.5).astype(int)
        else:
            raw_weights = np.array(
                [float(self.fold_results.get(i, {}).get("f1", 1.0)) for i in range(len(models))],
                dtype=np.float64,
            )
            total_w = float(raw_weights.sum())
            weights = raw_weights / total_w if total_w > 0 else np.ones_like(raw_weights) / len(models)
            final_probs = np.average(prob_matrix, axis=0, weights=weights)
            final_preds = (final_probs >= threshold).astype(int)

        return final_preds, final_probs, prob_matrix


class FoldTrainer:
    """Single-fold trainer with proper state initialization and best-weight restoration."""

    def __init__(
        self,
        model: torch.nn.Module,
        config: dict[str, Any],
        device: torch.device | str,
        fold_idx: int,
    ) -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.config = config
        self.fold_idx = fold_idx

        train_cfg = config["training"]
        loss_cfg = train_cfg.get("loss", {})

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=float(train_cfg["learning_rate"]),
            weight_decay=float(train_cfg["weight_decay"]),
        )

        if train_cfg.get("scheduler", "cosine") == "cosine":
            self.scheduler: Any = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                self.optimizer, T_0=10, T_mult=2
            )
        else:
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode="max", patience=5
            )

        self.criterion = CombinedLoss(
            alpha=float(loss_cfg.get("alpha", 1.0)),
            beta=float(loss_cfg.get("beta", 0.1)),
            base_loss=str(loss_cfg.get("base_loss", "focal")),
            focal_alpha=float(loss_cfg.get("focal_alpha", 0.5)),
            focal_gamma=float(loss_cfg.get("focal_gamma", 2.0)),
            asymmetry_weight=float(loss_cfg.get("asymmetry_weight", 0.5)),
        )
        self.use_amp = bool(train_cfg.get("mixed_precision", False)) and self.device.type == "cuda"
        self.scaler = GradScaler("cuda") if self.use_amp else None
        self.grad_clip = float(train_cfg.get("grad_clip", 1.0))
        self.asymmetry_analyzer = AsymmetryAnalyzer()

        self.best_val_f1 = -1.0
        self.best_metrics: dict[str, Any] = {}
        self.history: dict[str, list[float]] = {
            "train_loss": [],
            "val_loss": [],
            "val_f1": [],
            "val_acc": [],
        }

    def _batch_asymmetry(self, landmarks: torch.Tensor) -> torch.Tensor:
        scores = [
            self.asymmetry_analyzer.calculate_asymmetry_index(lm.detach().cpu().numpy())[0]
            for lm in landmarks
        ]
        return torch.tensor(scores, dtype=torch.float32, device=self.device)

    def train_epoch(self, train_loader: DataLoader) -> float:
        self.model.train()
        total_loss = 0.0

        for batch in train_loader:
            images, graphs, targets, landmarks = batch[:4]
            images = images.to(self.device)
            graphs = graphs.to(self.device)
            targets_f = targets.float().reshape(-1, 1).to(self.device)
            asym_scores = self._batch_asymmetry(landmarks)

            self.optimizer.zero_grad(set_to_none=True)

            if self.scaler is not None:
                with autocast(device_type="cuda"):
                    logits, asym_pred, _, _ = self.model(images, graphs)
                    loss, _, _ = self.criterion(logits, asym_pred, targets_f, asym_scores)
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                logits, asym_pred, _, _ = self.model(images, graphs)
                loss, _, _ = self.criterion(logits, asym_pred, targets_f, asym_scores)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.optimizer.step()

            total_loss += float(loss.item())

        return total_loss / max(1, len(train_loader))

    def validate(self, val_loader: DataLoader) -> dict[str, Any]:
        self.model.eval()
        total_loss = 0.0
        all_targets: list[float] = []
        all_probs: list[float] = []

        with torch.no_grad():
            for batch in val_loader:
                images, graphs, targets, landmarks = batch[:4]
                images = images.to(self.device)
                graphs = graphs.to(self.device)
                targets_f = targets.float().reshape(-1, 1).to(self.device)
                asym_scores = self._batch_asymmetry(landmarks)

                if self.use_amp:
                    with autocast(device_type="cuda"):
                        logits, asym_pred, _, _ = self.model(images, graphs)
                        loss, _, _ = self.criterion(logits, asym_pred, targets_f, asym_scores)
                else:
                    logits, asym_pred, _, _ = self.model(images, graphs)
                    loss, _, _ = self.criterion(logits, asym_pred, targets_f, asym_scores)

                total_loss += float(loss.item())
                probs = torch.sigmoid(logits).detach().cpu().numpy().reshape(-1)
                all_probs.extend(probs.tolist())
                all_targets.extend(targets_f.detach().cpu().numpy().reshape(-1).tolist())

        metrics = compute_binary_metrics(all_targets, all_probs, threshold=0.5)
        metrics["loss"] = total_loss / max(1, len(val_loader))
        return metrics

    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int,
        patience: int,
    ) -> tuple[dict[str, Any], dict[str, list[float]]]:
        early_stopping = EarlyStopping(patience=patience, min_delta=1e-4, mode="max")

        for epoch in range(epochs):
            train_loss = self.train_epoch(train_loader)
            val_metrics = self.validate(val_loader)

            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_metrics["loss"])
            self.history["val_f1"].append(val_metrics["f1"])
            self.history["val_acc"].append(val_metrics["accuracy"])

            if val_metrics["f1"] > self.best_val_f1:
                self.best_val_f1 = float(val_metrics["f1"])
                self.best_metrics = val_metrics

            if early_stopping(val_metrics["f1"], self.model, epoch=epoch):
                logger.info("Fold %d early stopping at epoch %d", self.fold_idx + 1, epoch + 1)
                break

            if isinstance(self.scheduler, torch.optim.lr_scheduler.CosineAnnealingWarmRestarts):
                self.scheduler.step()
            else:
                self.scheduler.step(val_metrics["f1"])

        early_stopping.restore_best_model(self.model)
        return self.best_metrics, self.history
