"""Trainer, metrics persistence, and headless plotting for the hybrid model."""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_recall_curve,
    roc_curve,
)
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from tqdm import tqdm

from facial_paralysis.data.preprocessing import AsymmetryAnalyzer

from .early_stopping import EarlyStopping
from .losses import CombinedLoss
from .metrics import compute_binary_metrics, to_json_serializable

logger = logging.getLogger(__name__)

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:  # pragma: no cover - optional dependency
    SummaryWriter = None


class MetricsTracker:
    """Track per-epoch training/validation metrics and persist them cleanly to disk."""

    TRACKED_KEYS = ("loss", "accuracy", "precision", "recall", "f1", "auc", "pos_rate")

    def __init__(self, save_dir: str | Path) -> None:
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.history: dict[str, dict[str, list[float]]] = {
            "train": {k: [] for k in self.TRACKED_KEYS},
            "val": {k: [] for k in self.TRACKED_KEYS},
        }
        self.best_metrics: dict[str, Any] = {}
        self.test_metrics: dict[str, Any] = {}

    def update(self, phase: str, metrics: dict[str, Any]) -> None:
        for key in self.TRACKED_KEYS:
            if key in metrics:
                self.history[phase][key].append(float(metrics[key]))

    def save_history(self) -> None:
        num_epochs = len(self.history["train"]["loss"])
        if num_epochs > 0:
            cols: dict[str, Any] = {"epoch": list(range(1, num_epochs + 1))}
            for phase in ("train", "val"):
                for key in self.TRACKED_KEYS:
                    if len(self.history[phase][key]) == num_epochs:
                        cols[f"{phase}_{key}"] = self.history[phase][key]
            pd.DataFrame(cols).to_csv(self.save_dir / "training_history.csv", index=False)

        with (self.save_dir / "training_history.json").open("w", encoding="utf-8") as handle:
            json.dump(to_json_serializable(self.history), handle, indent=2)

    def save_best_metrics(self, metrics: dict[str, Any]) -> None:
        self.best_metrics = to_json_serializable(metrics)
        with (self.save_dir / "best_val_metrics.json").open("w", encoding="utf-8") as handle:
            json.dump(self.best_metrics, handle, indent=2)

    def save_test_metrics(self, metrics: dict[str, Any]) -> None:
        self.test_metrics = to_json_serializable(metrics)
        with (self.save_dir / "test_metrics.json").open("w", encoding="utf-8") as handle:
            json.dump(self.test_metrics, handle, indent=2)

        with (self.save_dir / "test_report.txt").open("w", encoding="utf-8") as handle:
            for key, value in self.test_metrics.items():
                handle.write(f"{key}: {value}\n")


class GraphPlotter:
    """Save training curves, confusion matrix, ROC, PR, and asymmetry plots."""

    def __init__(self, save_dir: str | Path) -> None:
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        try:
            plt.style.use("seaborn-v0_8-darkgrid")
        except OSError:
            plt.style.use("default")

    def plot_training_curves(self, history: dict[str, dict[str, list[float]]]) -> None:
        num_epochs = len(history["train"]["loss"])
        if num_epochs == 0:
            return
        epochs = list(range(1, num_epochs + 1))

        for metric, title, fname in (
            ("loss", "Training and Validation Loss", "loss_curves.png"),
            ("accuracy", "Training and Validation Accuracy", "accuracy_curves.png"),
            ("f1", "Training and Validation F1 Score", "f1_curves.png"),
        ):
            plt.figure(figsize=(10, 6))
            plt.plot(epochs, history["train"][metric], "b-", label=f"Train {metric}", linewidth=2)
            plt.plot(epochs, history["val"][metric], "r-", label=f"Val {metric}", linewidth=2)
            plt.title(title, fontsize=14, fontweight="bold")
            plt.xlabel("Epoch")
            plt.ylabel(metric.capitalize())
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(self.save_dir / fname, dpi=200, bbox_inches="tight")
            plt.close()

        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        panels = (
            ("loss", "Loss"),
            ("accuracy", "Accuracy"),
            ("precision", "Precision"),
            ("recall", "Recall"),
            ("f1", "F1 Score"),
            ("auc", "AUC"),
        )
        for idx, (metric, title) in enumerate(panels):
            ax = axes[idx // 3, idx % 3]
            if len(history["train"][metric]) == num_epochs:
                ax.plot(epochs, history["train"][metric], "b-", label="Training", linewidth=2)
            if len(history["val"][metric]) == num_epochs:
                ax.plot(epochs, history["val"][metric], "r-", label="Validation", linewidth=2)
            ax.set_title(title, fontweight="bold")
            ax.set_xlabel("Epoch")
            ax.set_ylabel(title)
            ax.legend()
            ax.grid(True, alpha=0.3)

        plt.suptitle("Training Metrics Overview", fontsize=16, fontweight="bold")
        plt.tight_layout()
        plt.savefig(self.save_dir / "all_metrics.png", dpi=200, bbox_inches="tight")
        plt.close()

    def plot_confusion_matrix(
        self, cm: np.ndarray, classes: list[str], title: str, filename: str
    ) -> None:
        plt.figure(figsize=(7, 5))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=classes,
            yticklabels=classes,
            annot_kws={"size": 14},
        )
        plt.title(title, fontsize=14, fontweight="bold")
        plt.ylabel("True Label")
        plt.xlabel("Predicted Label")
        plt.tight_layout()
        plt.savefig(self.save_dir / filename, dpi=200, bbox_inches="tight")
        plt.close()

    def plot_roc_curve(
        self, fpr: np.ndarray, tpr: np.ndarray, auc_score: float, filename: str
    ) -> None:
        plt.figure(figsize=(7, 5))
        plt.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC (AUC = {auc_score:.3f})")
        plt.plot([0, 1], [0, 1], color="navy", lw=1.5, linestyle="--", label="Random")
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC Curve", fontsize=14, fontweight="bold")
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(self.save_dir / filename, dpi=200, bbox_inches="tight")
        plt.close()

    def plot_precision_recall_curve(
        self, precision: np.ndarray, recall: np.ndarray, filename: str
    ) -> None:
        plt.figure(figsize=(7, 5))
        plt.plot(recall, precision, color="blue", lw=2)
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.title("Precision-Recall Curve", fontsize=14, fontweight="bold")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(self.save_dir / filename, dpi=200, bbox_inches="tight")
        plt.close()

    def plot_asymmetry_distribution(
        self, asymmetry_scores: list[float], labels: list[int], filename: str
    ) -> None:
        no_stroke = [s for s, y in zip(asymmetry_scores, labels, strict=True) if int(y) == 0]
        stroke = [s for s, y in zip(asymmetry_scores, labels, strict=True) if int(y) == 1]

        plt.figure(figsize=(9, 5))
        if no_stroke:
            plt.hist(no_stroke, bins=20, alpha=0.6, label="Non-Stroke", color="green", density=True)
        if stroke:
            plt.hist(stroke, bins=20, alpha=0.6, label="Stroke", color="red", density=True)
        plt.xlabel("Normalized Facial Asymmetry Index")
        plt.ylabel("Density")
        plt.title("Asymmetry Index Distribution", fontsize=14, fontweight="bold")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(self.save_dir / filename, dpi=200, bbox_inches="tight")
        plt.close()


class Trainer:
    """End-to-end training and threshold-consistent evaluation for ``FacialParalysisEnsemble``."""

    def __init__(
        self,
        model: torch.nn.Module,
        config: dict[str, Any],
        device: torch.device | str,
        run_dir: str | Path | None = None,
        enable_tensorboard: bool = True,
        show_progress: bool = True,
    ) -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.config = config
        self.show_progress = show_progress

        train_cfg = config["training"]
        loss_cfg = train_cfg.get("loss", {})

        if run_dir is None:
            run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.run_dir = Path(config["paths"]["results"]) / f"run_{run_id}"
        else:
            self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)

        self.metrics_tracker = MetricsTracker(self.run_dir / "metrics")
        self.graph_plotter = GraphPlotter(self.run_dir / "figures")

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
        self.early_stopping = EarlyStopping(
            patience=int(train_cfg.get("early_stopping_patience", 5)),
            min_delta=1e-4,
            mode="max",
        )
        self.writer = (
            SummaryWriter(self.run_dir / "logs")
            if enable_tensorboard and SummaryWriter is not None
            else None
        )

        self.best_val_f1 = -1.0
        self.best_threshold = 0.5
        self.val_loader: DataLoader | None = None

    def _compute_batch_asymmetry(self, landmarks: torch.Tensor) -> tuple[torch.Tensor, list[float]]:
        scores: list[float] = []
        for lm in landmarks:
            score, _ = self.asymmetry_analyzer.calculate_asymmetry_index(lm.detach().cpu().numpy())
            scores.append(score)
        tensor = torch.tensor(scores, dtype=torch.float32, device=self.device)
        return tensor, scores

    @staticmethod
    def _unpack_batch(batch: tuple[Any, ...]) -> tuple[torch.Tensor, Any, torch.Tensor, torch.Tensor]:
        images, graphs, targets, landmarks = batch[:4]
        return images, graphs, targets, landmarks

    def train_epoch(self, train_loader: DataLoader) -> dict[str, Any]:
        self.model.train()
        total_loss = 0.0
        all_targets: list[float] = []
        all_probs: list[float] = []

        iterator = tqdm(train_loader, desc="Training", disable=not self.show_progress)
        for batch in iterator:
            images, graphs, targets, landmarks = self._unpack_batch(batch)
            images = images.to(self.device, non_blocking=self.device.type == "cuda")
            graphs = graphs.to(self.device)
            targets_f = targets.float().reshape(-1, 1).to(self.device)
            asym_tensor, _ = self._compute_batch_asymmetry(landmarks)

            self.optimizer.zero_grad(set_to_none=True)

            if self.scaler is not None:
                with autocast(device_type="cuda"):
                    logits, asym_pred, _, _ = self.model(images, graphs)
                    loss, cls_loss, reg_loss = self.criterion(
                        logits, asym_pred, targets_f, asym_tensor
                    )
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                logits, asym_pred, _, _ = self.model(images, graphs)
                loss, cls_loss, reg_loss = self.criterion(
                    logits, asym_pred, targets_f, asym_tensor
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.optimizer.step()

            total_loss += float(loss.item())
            probs = torch.sigmoid(logits).detach().cpu().numpy().reshape(-1)
            all_probs.extend(probs.tolist())
            all_targets.extend(targets_f.detach().cpu().numpy().reshape(-1).tolist())

            if self.show_progress:
                iterator.set_postfix(
                    loss=f"{loss.item():.4f}",
                    cls=f"{cls_loss.item():.4f}",
                    reg=f"{reg_loss.item():.4f}",
                )

        metrics = compute_binary_metrics(all_targets, all_probs, threshold=0.5)
        metrics["loss"] = total_loss / max(1, len(train_loader))
        return metrics

    def validate(
        self, val_loader: DataLoader, phase: str = "val", threshold: float = 0.5
    ) -> dict[str, Any]:
        self.model.eval()
        total_loss = 0.0
        all_targets: list[float] = []
        all_probs: list[float] = []
        all_asym_scores: list[float] = []

        iterator = tqdm(val_loader, desc=phase.capitalize(), disable=not self.show_progress)
        with torch.no_grad():
            for batch in iterator:
                images, graphs, targets, landmarks = self._unpack_batch(batch)
                images = images.to(self.device, non_blocking=self.device.type == "cuda")
                graphs = graphs.to(self.device)
                targets_f = targets.float().reshape(-1, 1).to(self.device)
                asym_tensor, asym_list = self._compute_batch_asymmetry(landmarks)

                if self.use_amp:
                    with autocast(device_type="cuda"):
                        logits, asym_pred, _, _ = self.model(images, graphs)
                        loss, _, _ = self.criterion(logits, asym_pred, targets_f, asym_tensor)
                else:
                    logits, asym_pred, _, _ = self.model(images, graphs)
                    loss, _, _ = self.criterion(logits, asym_pred, targets_f, asym_tensor)

                total_loss += float(loss.item())
                probs = torch.sigmoid(logits).detach().cpu().numpy().reshape(-1)
                all_probs.extend(probs.tolist())
                all_targets.extend(targets_f.detach().cpu().numpy().reshape(-1).tolist())
                all_asym_scores.extend(asym_list)

        metrics = compute_binary_metrics(all_targets, all_probs, threshold=threshold)
        metrics["loss"] = total_loss / max(1, len(val_loader))
        metrics["_probs"] = all_probs
        metrics["_targets"] = [int(y) for y in all_targets]
        if phase == "test":
            metrics["asymmetry_scores"] = all_asym_scores
            metrics["labels"] = [int(y) for y in all_targets]
        return metrics

    def save_checkpoint(
        self, epoch: int, metrics: dict[str, Any], is_best: bool = False
    ) -> Path:
        ckpt_dir = self.run_dir / "checkpoints"
        ckpt_dir.mkdir(exist_ok=True)
        clean_metrics = {k: v for k, v in metrics.items() if not k.startswith("_")}
        payload = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "metrics": to_json_serializable(clean_metrics),
            "best_threshold": float(self.best_threshold),
            "config": self.config,
            "pytorch_version": torch.__version__,
        }
        target_path = ckpt_dir / ("best_model.pt" if is_best else "last_model.pt")
        torch.save(payload, target_path)
        return target_path

    def log_metrics(self, metrics: dict[str, Any], epoch: int, prefix: str = "") -> None:
        if self.writer is None:
            return
        for key, value in metrics.items():
            if not key.startswith("_") and isinstance(value, (int, float)):
                self.writer.add_scalar(f"{prefix}/{key}", value, epoch)

    def _find_best_threshold(self, loader: DataLoader) -> tuple[float, float, float]:
        """Tune the binary probability threshold on a validation loader (never the test set)."""
        val_out = self.validate(loader, phase="val", threshold=0.5)
        targets = np.asarray(val_out["_targets"], dtype=int)
        probs = np.asarray(val_out["_probs"], dtype=float)

        best_thresh = 0.5
        best_f1 = -1.0
        best_acc = -1.0
        for thresh in np.linspace(0.05, 0.95, 91):
            preds = (probs >= thresh).astype(int)
            f1 = float(f1_score(targets, preds, zero_division=0))
            acc = float(accuracy_score(targets, preds))
            if f1 > best_f1 or (f1 == best_f1 and acc > best_acc):
                best_f1 = f1
                best_acc = acc
                best_thresh = float(thresh)
        return best_thresh, best_f1, best_acc

    def train(self, train_loader: DataLoader, val_loader: DataLoader) -> Path:
        self.val_loader = val_loader
        epochs = int(self.config["training"]["epochs"])

        for epoch in range(epochs):
            train_metrics = self.train_epoch(train_loader)
            val_metrics = self.validate(val_loader, phase="val", threshold=0.5)

            self.metrics_tracker.update("train", train_metrics)
            self.metrics_tracker.update("val", val_metrics)
            self.log_metrics(train_metrics, epoch, "train")
            self.log_metrics(val_metrics, epoch, "val")

            if val_metrics["f1"] > self.best_val_f1:
                self.best_val_f1 = float(val_metrics["f1"])
                clean_val = {k: v for k, v in val_metrics.items() if not k.startswith("_")}
                self.metrics_tracker.save_best_metrics(clean_val)
                self.save_checkpoint(epoch, val_metrics, is_best=True)

            if self.early_stopping(val_metrics["f1"], self.model, epoch=epoch):
                logger.info("Early stopping triggered at epoch %d", epoch + 1)
                break

            if isinstance(self.scheduler, torch.optim.lr_scheduler.CosineAnnealingWarmRestarts):
                self.scheduler.step()
            else:
                self.scheduler.step(val_metrics["f1"])

        self.early_stopping.restore_best_model(self.model)
        self.best_threshold, _, _ = self._find_best_threshold(val_loader)
        # Re-save best checkpoint with the validation-tuned threshold recorded.
        best_ckpt = self.run_dir / "checkpoints" / "best_model.pt"
        if best_ckpt.exists():
            ckpt = torch.load(best_ckpt, map_location="cpu", weights_only=False)
            ckpt["best_threshold"] = float(self.best_threshold)
            torch.save(ckpt, best_ckpt)

        self.metrics_tracker.save_history()
        self.graph_plotter.plot_training_curves(self.metrics_tracker.history)
        if self.writer is not None:
            self.writer.close()

        return self.run_dir

    def evaluate_test_set(
        self,
        test_loader: DataLoader,
        val_loader: DataLoader | None = None,
        threshold: float | None = None,
    ) -> dict[str, Any]:
        """Evaluate the best checkpoint on ``test_loader`` using a single consistent threshold."""
        checkpoint_path = self.run_dir / "checkpoints" / "best_model.pt"
        if checkpoint_path.exists():
            checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
            self.model.load_state_dict(checkpoint["model_state_dict"])
            if threshold is None and "best_threshold" in checkpoint:
                self.best_threshold = float(checkpoint["best_threshold"])

        if threshold is not None:
            self.best_threshold = float(threshold)
        elif val_loader is not None:
            self.best_threshold, _, _ = self._find_best_threshold(val_loader)
        elif self.val_loader is not None:
            self.best_threshold, _, _ = self._find_best_threshold(self.val_loader)
        # Note: if neither val_loader nor explicit threshold is supplied, keep 0.5 / checkpoint
        # threshold — NEVER tune threshold on test_loader.

        test_out = self.validate(test_loader, phase="test", threshold=self.best_threshold)
        all_targets = np.asarray(test_out["_targets"], dtype=int)
        all_probs = np.asarray(test_out["_probs"], dtype=float)
        all_preds = (all_probs >= self.best_threshold).astype(int)
        cm = np.asarray(test_out["confusion_matrix"], dtype=int)

        self.graph_plotter.plot_confusion_matrix(
            cm, ["Non-Stroke", "Stroke"], "Test Set Confusion Matrix", "test_confusion_matrix.png"
        )

        if len(np.unique(all_targets)) > 1:
            fpr, tpr, _ = roc_curve(all_targets, all_probs)
            self.graph_plotter.plot_roc_curve(fpr, tpr, test_out["auc"], "test_roc_curve.png")
            prec_curve, rec_curve, _ = precision_recall_curve(all_targets, all_probs)
            self.graph_plotter.plot_precision_recall_curve(
                prec_curve, rec_curve, "test_precision_recall_curve.png"
            )

        if "asymmetry_scores" in test_out:
            self.graph_plotter.plot_asymmetry_distribution(
                test_out["asymmetry_scores"], test_out["labels"], "test_asymmetry_distribution.png"
            )

        report = classification_report(
            all_targets,
            all_preds,
            labels=[0, 1],
            target_names=["Non-Stroke", "Stroke"],
            output_dict=True,
            zero_division=0,
        )

        detailed_metrics: dict[str, Any] = {
            "loss": test_out["loss"],
            "accuracy": test_out["accuracy"],
            "balanced_accuracy": test_out["balanced_accuracy"],
            "precision": test_out["precision"],
            "recall": test_out["recall"],
            "f1_score": test_out["f1"],
            "auc_roc": test_out["auc"],
            "specificity": test_out["specificity"],
            "sensitivity": test_out["sensitivity"],
            "threshold": float(self.best_threshold),
            "confusion_matrix": cm.tolist(),
            "classification_report": report,
            "total_samples": int(len(all_targets)),
            "stroke_samples": int(np.sum(all_targets == 1)),
            "no_stroke_samples": int(np.sum(all_targets == 0)),
        }
        self.metrics_tracker.save_test_metrics(detailed_metrics)
        return detailed_metrics
