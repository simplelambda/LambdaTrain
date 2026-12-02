"""Regression losses with NaN-safe masking and explicit reduction semantics."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from lambdatrain.core.errors import ContractError
from lambdatrain.losses.base import Loss, Reduction, observed_values, reduce_observations


class MeanSquaredErrorLoss(Loss):
    """Differentiable MSE loss with NaN-safe masking and explicit reduction."""

    def __init__(
        self,
        *,
        reduction: Reduction | str = Reduction.MEAN,
        empty: str = "error",
        name: str = "mse",
    ) -> None:
        super().__init__(name=name, reduction=reduction, empty=empty)

    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        *,
        mask: torch.Tensor | None = None,
        weights: torch.Tensor | None = None,
        group_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        target_f = targets.to(dtype=predictions.dtype)
        safe_pred, safe_target, bool_mask = observed_values(predictions, target_f, mask)
        elem = F.mse_loss(safe_pred, safe_target, reduction="none")
        out, stats = reduce_observations(
            elem,
            mask=bool_mask,
            weights=weights,
            group_ids=group_ids,
            reduction=self.reduction,
            empty=self.empty,
        )
        self.last_stats = stats
        return out


class MeanAbsoluteErrorLoss(Loss):
    """Differentiable L1 / MAE loss with NaN-safe masking and explicit reduction."""

    def __init__(
        self,
        *,
        reduction: Reduction | str = Reduction.MEAN,
        empty: str = "error",
        name: str = "mae",
    ) -> None:
        super().__init__(name=name, reduction=reduction, empty=empty)

    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        *,
        mask: torch.Tensor | None = None,
        weights: torch.Tensor | None = None,
        group_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        target_f = targets.to(dtype=predictions.dtype)
        safe_pred, safe_target, bool_mask = observed_values(predictions, target_f, mask)
        elem = F.l1_loss(safe_pred, safe_target, reduction="none")
        out, stats = reduce_observations(
            elem,
            mask=bool_mask,
            weights=weights,
            group_ids=group_ids,
            reduction=self.reduction,
            empty=self.empty,
        )
        self.last_stats = stats
        return out


class HuberLoss(Loss):
    """Differentiable Huber loss with configurable delta and masking."""

    def __init__(
        self,
        *,
        delta: float = 1.0,
        reduction: Reduction | str = Reduction.MEAN,
        empty: str = "error",
        name: str = "huber",
    ) -> None:
        super().__init__(name=name, reduction=reduction, empty=empty)
        if delta <= 0.0:
            raise ContractError("HuberLoss delta must be > 0")
        self.delta = float(delta)

    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        *,
        mask: torch.Tensor | None = None,
        weights: torch.Tensor | None = None,
        group_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        target_f = targets.to(dtype=predictions.dtype)
        safe_pred, safe_target, bool_mask = observed_values(predictions, target_f, mask)
        elem = F.huber_loss(safe_pred, safe_target, delta=self.delta, reduction="none")
        out, stats = reduce_observations(
            elem,
            mask=bool_mask,
            weights=weights,
            group_ids=group_ids,
            reduction=self.reduction,
            empty=self.empty,
        )
        self.last_stats = stats
        return out


class SmoothL1Loss(Loss):
    """Differentiable Smooth L1 loss with configurable beta and masking."""

    def __init__(
        self,
        *,
        beta: float = 1.0,
        reduction: Reduction | str = Reduction.MEAN,
        empty: str = "error",
        name: str = "smooth_l1",
    ) -> None:
        super().__init__(name=name, reduction=reduction, empty=empty)
        if beta < 0.0:
            raise ContractError("SmoothL1Loss beta must be >= 0")
        self.beta = float(beta)

    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        *,
        mask: torch.Tensor | None = None,
        weights: torch.Tensor | None = None,
        group_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        target_f = targets.to(dtype=predictions.dtype)
        safe_pred, safe_target, bool_mask = observed_values(predictions, target_f, mask)
        elem = F.smooth_l1_loss(safe_pred, safe_target, beta=self.beta, reduction="none")
        out, stats = reduce_observations(
            elem,
            mask=bool_mask,
            weights=weights,
            group_ids=group_ids,
            reduction=self.reduction,
            empty=self.empty,
        )
        self.last_stats = stats
        return out
