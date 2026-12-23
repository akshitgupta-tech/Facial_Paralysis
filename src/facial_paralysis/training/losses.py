"""Loss functions for binary classification, asymmetry weighting, and multi-task training."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Binary focal loss on raw logits."""

    def __init__(self, alpha: float = 0.5, gamma: float = 2.0, reduction: str = "none") -> None:
        super().__init__()
        if reduction not in {"none", "mean", "sum"}:
            raise ValueError(f"Unsupported reduction: {reduction!r}")
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits = inputs.reshape(-1)
        y = targets.reshape(-1).to(dtype=logits.dtype)

        bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
        pt = torch.exp(-bce)
        alpha_t = self.alpha * y + (1.0 - self.alpha) * (1.0 - y)
        loss = alpha_t * ((1.0 - pt) ** self.gamma) * bce

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


class LabelSmoothingCrossEntropy(nn.Module):
    """Multi-class cross-entropy with optional class weights and label smoothing."""

    def __init__(self, weight: torch.Tensor | None = None, smoothing: float = 0.1) -> None:
        super().__init__()
        if not 0.0 <= smoothing < 1.0:
            raise ValueError("smoothing must be in [0.0, 1.0).")
        self.register_buffer("weight", weight if weight is not None else None)
        self.smoothing = smoothing

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        weight = self.weight.to(device=logits.device, dtype=logits.dtype) if self.weight is not None else None
        return F.cross_entropy(logits, target, weight=weight, label_smoothing=self.smoothing)


class AsymmetryAwareLoss(nn.Module):
    """Classification loss that upweights clinically asymmetric positive samples.

    Unlike batch-level min-max scaling (which distorts weights based on other
    samples in the mini-batch), this loss expects scale-invariant normalized
    asymmetry indices from ``AsymmetryAnalyzer`` and clamps them to ``[0, max_score]``
    so each sample's weight is completely independent of the batch.
    """

    def __init__(
        self,
        base_loss: str = "focal",
        asymmetry_weight: float = 0.5,
        focal_alpha: float = 0.5,
        focal_gamma: float = 2.0,
        max_asymmetry_score: float = 1.0,
    ) -> None:
        super().__init__()
        self.asymmetry_weight = asymmetry_weight
        self.max_asymmetry_score = max_asymmetry_score

        if base_loss == "focal":
            self.base_criterion: nn.Module = FocalLoss(
                alpha=focal_alpha, gamma=focal_gamma, reduction="none"
            )
        elif base_loss == "bce":
            self.base_criterion = nn.BCEWithLogitsLoss(reduction="none")
        else:
            raise ValueError(f"Unsupported base_loss: {base_loss!r}")

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        asymmetry_scores: torch.Tensor | None = None,
    ) -> torch.Tensor:
        logits_1d = logits.reshape(-1)
        targets_1d = targets.reshape(-1).to(dtype=logits_1d.dtype)
        base_loss = self.base_criterion(logits_1d, targets_1d).reshape(-1)

        if asymmetry_scores is not None:
            scores = asymmetry_scores.reshape(-1).to(device=logits_1d.device, dtype=logits_1d.dtype)
            clamped = torch.clamp(scores, min=0.0, max=self.max_asymmetry_score)
            pos_weight = 1.0 + self.asymmetry_weight * clamped
            sample_weights = pos_weight * targets_1d + (1.0 - targets_1d)
            base_loss = base_loss * sample_weights

        return base_loss.mean()


class CombinedLoss(nn.Module):
    """Multi-task loss combining asymmetry-aware classification and asymmetry regression."""

    def __init__(
        self,
        alpha: float = 1.0,
        beta: float = 0.1,
        base_loss: str = "focal",
        focal_alpha: float = 0.5,
        focal_gamma: float = 2.0,
        asymmetry_weight: float = 0.5,
    ) -> None:
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.class_criterion = AsymmetryAwareLoss(
            base_loss=base_loss,
            asymmetry_weight=asymmetry_weight,
            focal_alpha=focal_alpha,
            focal_gamma=focal_gamma,
        )
        self.reg_criterion = nn.MSELoss()

    def forward(
        self,
        logits: torch.Tensor,
        asymmetry_pred: torch.Tensor,
        targets: torch.Tensor,
        true_asymmetry: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cls_loss = self.class_criterion(logits, targets, true_asymmetry)

        if true_asymmetry is not None:
            pred_1d = asymmetry_pred.reshape(-1)
            true_1d = true_asymmetry.reshape(-1).to(device=pred_1d.device, dtype=pred_1d.dtype)
            reg_loss = self.reg_criterion(pred_1d, true_1d)
        else:
            reg_loss = logits.new_zeros(())

        total_loss = self.alpha * cls_loss + self.beta * reg_loss
        return total_loss, cls_loss, reg_loss
