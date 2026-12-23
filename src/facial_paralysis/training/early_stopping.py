"""Early stopping with true deep-copied CPU model checkpoints."""

from __future__ import annotations

import logging
from typing import Any

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class EarlyStopping:
    """Stop training when a monitored metric stops improving and retain best weights."""

    def __init__(
        self,
        patience: int = 10,
        min_delta: float = 1e-4,
        mode: str = "min",
        verbose: bool = False,
    ) -> None:
        if mode not in {"min", "max"}:
            raise ValueError(f"mode must be 'min' or 'max', got {mode!r}")

        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.verbose = verbose

        self.counter = 0
        self.num_calls = 0
        self.best_score: float | None = None
        self.best_epoch: int = -1
        self.early_stop = False
        self.best_model_state: dict[str, torch.Tensor] | None = None

    def _is_improvement(self, score: float) -> bool:
        if self.best_score is None:
            return True
        if self.mode == "min":
            return score < (self.best_score - self.min_delta)
        return score > (self.best_score + self.min_delta)

    def __call__(self, score: float, model: nn.Module, epoch: int | None = None) -> bool:
        current_epoch = self.num_calls if epoch is None else epoch
        self.num_calls += 1

        if self._is_improvement(float(score)):
            self.best_score = float(score)
            self.best_epoch = current_epoch
            self.counter = 0
            self.save_checkpoint(model)
        else:
            self.counter += 1
            if self.verbose:
                logger.info("EarlyStopping counter: %d/%d", self.counter, self.patience)
            if self.counter >= self.patience:
                self.early_stop = True

        return self.early_stop

    def save_checkpoint(self, model: nn.Module) -> None:
        """Clone all parameter/buffer tensors onto CPU so later optimizer steps cannot mutate them."""
        self.best_model_state = {
            key: value.detach().cpu().clone() for key, value in model.state_dict().items()
        }

    def restore_best_model(self, model: nn.Module) -> bool:
        """Load the saved best weights back into ``model`` on its current device."""
        if self.best_model_state is None:
            return False
        model.load_state_dict(self.best_model_state)
        if self.verbose:
            logger.info("Restored best model from epoch %d", self.best_epoch)
        return True

    def state_dict(self) -> dict[str, Any]:
        return {
            "counter": self.counter,
            "best_score": self.best_score,
            "best_epoch": self.best_epoch,
            "early_stop": self.early_stop,
        }
