"""Classification metric helpers and JSON-safe serialization utilities."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


def to_json_serializable(obj: Any) -> Any:
    """Recursively convert NumPy and Path objects to JSON-serializable Python primitives."""
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): to_json_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_json_serializable(v) for v in obj]
    return obj


def compute_binary_metrics(
    y_true: Sequence[float] | np.ndarray,
    y_probs: Sequence[float] | np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute a consistent set of binary classification metrics at ``threshold``."""
    targets = np.asarray(y_true).reshape(-1).astype(int)
    probs = np.asarray(y_probs).reshape(-1).astype(float)
    preds = (probs >= threshold).astype(int)

    unique_targets = np.unique(targets)
    if unique_targets.size > 1:
        auc_score = float(roc_auc_score(targets, probs))
        avg_precision = float(average_precision_score(targets, probs))
    else:
        auc_score = 0.0
        avg_precision = 0.0

    cm = confusion_matrix(targets, preds, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    return {
        "accuracy": float(accuracy_score(targets, preds)),
        "balanced_accuracy": float(balanced_accuracy_score(targets, preds)),
        "precision": float(precision_score(targets, preds, zero_division=0)),
        "recall": float(recall_score(targets, preds, zero_division=0)),
        "f1": float(f1_score(targets, preds, zero_division=0)),
        "auc": auc_score,
        "average_precision": avg_precision,
        "specificity": float(specificity),
        "sensitivity": float(sensitivity),
        "mcc": float(matthews_corrcoef(targets, preds)) if unique_targets.size > 1 else 0.0,
        "cohen_kappa": float(cohen_kappa_score(targets, preds)) if unique_targets.size > 1 else 0.0,
        "pos_rate": float(preds.mean()) if preds.size > 0 else 0.0,
        "threshold": float(threshold),
        "confusion_matrix": cm.tolist(),
    }


class MetricsCalculator:
    """Accumulate predictions across batches and compute full classification metrics."""

    def __init__(
        self,
        num_classes: int = 2,
        class_names: Sequence[str] | None = None,
    ) -> None:
        self.num_classes = num_classes
        self.class_names = list(class_names) if class_names is not None else ["NonStroke", "Stroke"]
        self.reset()

    def reset(self) -> None:
        self.all_preds: list[int] = []
        self.all_labels: list[int] = []
        self.all_probs: list[Any] = []
        self.all_losses: list[float] = []

    @staticmethod
    def _to_numpy(value: torch.Tensor | np.ndarray | Sequence[Any]) -> np.ndarray:
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().numpy()
        return np.asarray(value)

    def update(
        self,
        preds: torch.Tensor | np.ndarray | Sequence[int],
        labels: torch.Tensor | np.ndarray | Sequence[int],
        probs: torch.Tensor | np.ndarray | Sequence[float] | None = None,
        loss: float | None = None,
    ) -> None:
        self.all_preds.extend(self._to_numpy(preds).reshape(-1).astype(int).tolist())
        self.all_labels.extend(self._to_numpy(labels).reshape(-1).astype(int).tolist())
        if probs is not None:
            prob_arr = self._to_numpy(probs)
            if self.num_classes == 2 and prob_arr.ndim == 2 and prob_arr.shape[1] == 2:
                prob_arr = prob_arr[:, 1]
            elif self.num_classes == 2:
                prob_arr = prob_arr.reshape(-1)
            self.all_probs.extend(prob_arr.tolist())
        if loss is not None:
            self.all_losses.append(float(loss))

    def compute(self) -> dict[str, Any]:
        y_true = np.asarray(self.all_labels, dtype=int)
        y_pred = np.asarray(self.all_preds, dtype=int)
        labels_list = list(range(self.num_classes))

        metrics: dict[str, Any] = {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
            "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
            "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
            "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
            "precision_weighted": float(
                precision_score(y_true, y_pred, average="weighted", zero_division=0)
            ),
            "recall_weighted": float(
                recall_score(y_true, y_pred, average="weighted", zero_division=0)
            ),
            "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
            "cohen_kappa": float(cohen_kappa_score(y_true, y_pred)) if len(np.unique(y_true)) > 1 else 0.0,
            "matthews_cc": float(matthews_corrcoef(y_true, y_pred)) if len(np.unique(y_true)) > 1 else 0.0,
        }

        if self.num_classes == 2:
            metrics["precision"] = float(precision_score(y_true, y_pred, average="binary", zero_division=0))
            metrics["recall"] = float(recall_score(y_true, y_pred, average="binary", zero_division=0))
            metrics["f1"] = float(f1_score(y_true, y_pred, average="binary", zero_division=0))

        prec_pc = precision_score(y_true, y_pred, labels=labels_list, average=None, zero_division=0)
        rec_pc = recall_score(y_true, y_pred, labels=labels_list, average=None, zero_division=0)
        f1_pc = f1_score(y_true, y_pred, labels=labels_list, average=None, zero_division=0)

        for idx, name in enumerate(self.class_names):
            metrics[f"precision_{name}"] = float(prec_pc[idx])
            metrics[f"recall_{name}"] = float(rec_pc[idx])
            metrics[f"f1_{name}"] = float(f1_pc[idx])

        cm = confusion_matrix(y_true, y_pred, labels=labels_list)
        metrics["confusion_matrix"] = cm.tolist()

        if self.num_classes == 2:
            tn, fp, fn, tp = (int(v) for v in cm.ravel())
            metrics["specificity"] = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
            metrics["sensitivity"] = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0

        if self.all_probs:
            y_probs = np.asarray(self.all_probs, dtype=float)
            if len(np.unique(y_true)) > 1:
                if self.num_classes == 2:
                    metrics["roc_auc"] = float(roc_auc_score(y_true, y_probs))
                    metrics["average_precision"] = float(average_precision_score(y_true, y_probs))
                else:
                    metrics["roc_auc"] = float(
                        roc_auc_score(y_true, y_probs, multi_class="ovr", average="macro")
                    )
            else:
                metrics["roc_auc"] = 0.0
                metrics["average_precision"] = 0.0

        if self.all_losses:
            metrics["avg_loss"] = float(np.mean(self.all_losses))

        return metrics

    def get_classification_report(self) -> dict[str, Any]:
        return classification_report(
            self.all_labels,
            self.all_preds,
            labels=list(range(self.num_classes)),
            target_names=self.class_names,
            output_dict=True,
            zero_division=0,
        )

    def save_metrics(self, save_path: str | Path, fold: int | None = None) -> dict[str, Any]:
        path = Path(save_path)
        if path.parent and str(path.parent) != "":
            path.parent.mkdir(parents=True, exist_ok=True)

        output = to_json_serializable(
            {
                "fold": fold,
                "metrics": self.compute(),
                "classification_report": self.get_classification_report(),
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        )
        with path.open("w", encoding="utf-8") as handle:
            json.dump(output, handle, indent=2)
        return output
