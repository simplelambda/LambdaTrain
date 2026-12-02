"""Base Loss abstraction, explicit Reduction semantics, and NaN-safe masked observations."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Any

import torch
import torch.nn as nn

from lambdatrain.core.errors import ContractError


class Reduction(str, Enum):
    """Scientifically explicit loss reduction policies."""

    NONE = "none"
    SUM = "sum"
    MEAN = "mean"
    WEIGHTED_MEAN = "weighted_mean"
    PER_SAMPLE = "per_sample"
    PER_GROUP = "per_group"
    MEAN_OVER_GROUPS = "mean_over_groups"

    @classmethod
    def from_value(cls, value: str | Reduction) -> Reduction:
        if isinstance(value, cls):
            return value
        try:
            return cls(str(value).lower())
        except ValueError as exc:
            raise ContractError(
                f"Unsupported loss reduction {value!r}; expected one of {[r.value for r in cls]}",
                code="INVALID_REDUCTION",
            ) from exc


@dataclass(frozen=True)
class ReductionStats:
    """Exact numerator/denominator statistics for gradient accumulation and epoch aggregation."""

    numerator: float
    denominator: float
    valid_count: int
    total_count: int
    reduction: str = "mean"


def _upcast_reduced_floats(obj: Any, dtype: torch.dtype) -> Any:
    if isinstance(obj, torch.Tensor):
        if obj.is_floating_point() and obj.dtype in (torch.float16, torch.bfloat16):
            return obj.to(dtype=dtype)
        return obj
    if isinstance(obj, dict):
        return {k: _upcast_reduced_floats(v, dtype) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return tuple(_upcast_reduced_floats(v, dtype) for v in obj)
    if isinstance(obj, list):
        return [_upcast_reduced_floats(v, dtype) for v in obj]
    return obj


def _has_reduced_float(obj: Any) -> bool:
    if isinstance(obj, torch.Tensor):
        return obj.is_floating_point() and obj.dtype in (torch.float16, torch.bfloat16)
    if isinstance(obj, dict):
        return any(_has_reduced_float(v) for v in obj.values())
    if isinstance(obj, (tuple, list)):
        return any(_has_reduced_float(v) for v in obj)
    return False


def observed_values(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mask predictions and targets BEFORE evaluating loss kernels to guarantee 0 gradient on NaNs.

    Preserves the exact Forge guarantee: absent targets (even containing NaN/sentinels) never
    produce ``0 * NaN = NaN`` gradients.
    """
    if predictions.shape != targets.shape:
        raise ContractError(
            f"Predictions shape {tuple(predictions.shape)} != targets shape {tuple(targets.shape)}; "
            "implicit broadcasting is forbidden.",
            code="SHAPE_MISMATCH",
        )
    if mask is None:
        bool_mask = torch.ones_like(predictions, dtype=torch.bool)
    else:
        bool_mask = mask.to(device=predictions.device, dtype=torch.bool)
        if bool_mask.shape != predictions.shape:
            # Allow leading-dimension broadcast only if trailing dims match (e.g. [N] -> [N, C] when mask is [N, 1])
            if bool_mask.ndim == predictions.ndim - 1 and bool_mask.shape == predictions.shape[:-1]:
                bool_mask = bool_mask.unsqueeze(-1).expand_as(predictions)
            elif bool_mask.ndim == 1 and bool_mask.shape[0] == predictions.shape[0]:
                view_shape = (predictions.shape[0],) + (1,) * (predictions.ndim - 1)
                bool_mask = bool_mask.view(view_shape).expand_as(predictions)
            else:
                raise ContractError(
                    f"Mask shape {tuple(bool_mask.shape)} incompatible with predictions shape {tuple(predictions.shape)}",
                    code="MASK_SHAPE_MISMATCH",
                )

    safe_pred = torch.where(bool_mask, predictions, torch.zeros_like(predictions))
    safe_target = torch.where(bool_mask, targets, torch.zeros_like(targets))
    return safe_pred, safe_target, bool_mask


def reduce_observations(
    element_losses: torch.Tensor,
    *,
    mask: torch.Tensor | None = None,
    weights: torch.Tensor | None = None,
    group_ids: torch.Tensor | None = None,
    reduction: Reduction | str = Reduction.MEAN,
    empty: str = "error",
) -> tuple[torch.Tensor, ReductionStats]:
    """Reduce elementwise losses with explicit masks, weights, groups, and empty-batch policy."""
    if empty not in {"error", "zero"}:
        raise ContractError(f"empty policy must be 'error' or 'zero', got {empty!r}", code="INVALID_EMPTY_POLICY")
    red = Reduction.from_value(reduction)

    if mask is None:
        bool_mask = torch.ones_like(element_losses, dtype=torch.bool)
    else:
        bool_mask = mask.to(device=element_losses.device, dtype=torch.bool)
        if bool_mask.shape != element_losses.shape:
            if bool_mask.ndim == 1 and bool_mask.shape[0] == element_losses.shape[0]:
                view_shape = (element_losses.shape[0],) + (1,) * (element_losses.ndim - 1)
                bool_mask = bool_mask.view(view_shape).expand_as(element_losses)
            else:
                raise ContractError(
                    f"Mask shape {tuple(bool_mask.shape)} incompatible with losses shape {tuple(element_losses.shape)}",
                    code="MASK_SHAPE_MISMATCH",
                )

    masked_losses = torch.where(bool_mask, element_losses, torch.zeros_like(element_losses))
    valid_count = int(bool_mask.sum().item())
    total_count = int(bool_mask.numel())

    if weights is not None:
        w = weights.to(device=element_losses.device, dtype=element_losses.dtype)
        if not torch.all(torch.isfinite(w)) or bool((w < 0).any().item()):
            raise ContractError("Observation/sample weights must be finite and non-negative", code="INVALID_WEIGHTS")
        if w.shape != element_losses.shape:
            if w.ndim == 1 and w.shape[0] == element_losses.shape[0]:
                view_shape = (element_losses.shape[0],) + (1,) * (element_losses.ndim - 1)
                w = w.view(view_shape).expand_as(element_losses)
            else:
                raise ContractError(
                    f"Weights shape {tuple(w.shape)} incompatible with losses shape {tuple(element_losses.shape)}",
                    code="WEIGHT_SHAPE_MISMATCH",
                )
        w_masked = torch.where(bool_mask, w, torch.zeros_like(w))
        weighted_losses = masked_losses * w_masked
    else:
        w_masked = bool_mask.to(dtype=element_losses.dtype)
        weighted_losses = masked_losses

    if valid_count == 0:
        if empty == "error":
            raise ContractError("No valid supervised observations in batch", code="EMPTY_SUPERVISION")
        zero = (element_losses * 0.0).sum()
        return zero, ReductionStats(numerator=0.0, denominator=0.0, valid_count=0, total_count=total_count, reduction=red.value)

    if red == Reduction.NONE:
        return weighted_losses, ReductionStats(
            numerator=float(weighted_losses.detach().sum().item()),
            denominator=float(valid_count),
            valid_count=valid_count,
            total_count=total_count,
            reduction=red.value,
        )
    if red == Reduction.SUM:
        val = weighted_losses.sum()
        return val, ReductionStats(
            numerator=float(val.detach().item()),
            denominator=1.0,
            valid_count=valid_count,
            total_count=total_count,
            reduction=red.value,
        )
    if red == Reduction.MEAN:
        # Preserves Forge guarantee: mean over observed elements (weights scale contributions)
        denom = bool_mask.to(dtype=element_losses.dtype).sum().clamp_min(1.0)
        val = weighted_losses.sum() / denom
        return val, ReductionStats(
            numerator=float(weighted_losses.detach().sum().item()),
            denominator=float(denom.detach().item()),
            valid_count=valid_count,
            total_count=total_count,
            reduction=red.value,
        )
    if red == Reduction.WEIGHTED_MEAN:
        denom = w_masked.sum()
        if float(denom.detach().item()) <= 0.0:
            if empty == "error":
                raise ContractError("Sum of observation weights over valid elements is zero", code="EMPTY_SUPERVISION")
            zero = (element_losses * 0.0).sum()
            return zero, ReductionStats(numerator=0.0, denominator=0.0, valid_count=valid_count, total_count=total_count, reduction=red.value)
        val = weighted_losses.sum() / denom
        return val, ReductionStats(
            numerator=float(weighted_losses.detach().sum().item()),
            denominator=float(denom.detach().item()),
            valid_count=valid_count,
            total_count=total_count,
            reduction=red.value,
        )
    if red == Reduction.PER_SAMPLE:
        if element_losses.ndim == 1:
            return weighted_losses, ReductionStats(
                numerator=float(weighted_losses.detach().sum().item()),
                denominator=float(valid_count),
                valid_count=valid_count,
                total_count=total_count,
                reduction=red.value,
            )
        dims = tuple(range(1, element_losses.ndim))
        sample_counts = bool_mask.to(dtype=element_losses.dtype).sum(dim=dims).clamp_min(1.0)
        per_sample = weighted_losses.sum(dim=dims) / sample_counts
        return per_sample, ReductionStats(
            numerator=float(per_sample.detach().sum().item()),
            denominator=float(per_sample.numel()),
            valid_count=valid_count,
            total_count=total_count,
            reduction=red.value,
        )
    if red in (Reduction.PER_GROUP, Reduction.MEAN_OVER_GROUPS):
        if group_ids is None:
            raise ContractError(f"Reduction {red.value!r} requires 'group_ids'", code="MISSING_GROUP_IDS")
        g_ids = group_ids.to(device=element_losses.device).reshape(-1)
        flat_losses = weighted_losses.reshape(g_ids.shape[0], -1).sum(dim=-1)
        flat_counts = bool_mask.to(dtype=element_losses.dtype).reshape(g_ids.shape[0], -1).sum(dim=-1)
        unique_groups = torch.unique(g_ids)
        group_means = []
        for g in unique_groups:
            sel = g_ids == g
            g_count = flat_counts[sel].sum()
            if float(g_count.detach().item()) > 0.0:
                group_means.append(flat_losses[sel].sum() / g_count)
        if not group_means:
            if empty == "error":
                raise ContractError("No valid groups with supervised observations", code="EMPTY_SUPERVISION")
            zero = (element_losses * 0.0).sum()
            return zero, ReductionStats(numerator=0.0, denominator=0.0, valid_count=0, total_count=total_count, reduction=red.value)
        stacked = torch.stack(group_means)
        if red == Reduction.PER_GROUP:
            return stacked, ReductionStats(
                numerator=float(stacked.detach().sum().item()),
                denominator=float(stacked.numel()),
                valid_count=valid_count,
                total_count=total_count,
                reduction=red.value,
            )
        val = stacked.mean()
        return val, ReductionStats(
            numerator=float(stacked.detach().sum().item()),
            denominator=float(stacked.numel()),
            valid_count=valid_count,
            total_count=total_count,
            reduction=red.value,
        )
    raise ContractError(f"Unhandled reduction: {red!r}")


class Loss(nn.Module, ABC):
    """Base class for AMP-safe differentiable LambdaTrain losses."""

    supports_reduced_precision: bool = False

    def __init__(
        self,
        *,
        name: str | None = None,
        reduction: Reduction | str = Reduction.MEAN,
        empty: str = "error",
    ) -> None:
        super().__init__()
        self.name = name or self.__class__.__name__
        self.reduction = Reduction.from_value(reduction)
        if empty not in {"error", "zero"}:
            raise ContractError(f"empty must be 'error' or 'zero', got {empty!r}")
        self.empty = empty
        self.last_stats: ReductionStats | None = None

    def compute_dtype(self) -> torch.dtype:
        return torch.float32

    def __call__(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        if not self.supports_reduced_precision:
            try:
                in_autocast = torch.is_autocast_enabled("cuda") or torch.is_autocast_enabled("cpu")
            except TypeError:
                in_autocast = torch.is_autocast_enabled()
            needs_upcast = in_autocast or _has_reduced_float(args) or _has_reduced_float(kwargs)
            if needs_upcast:
                dtype = self.compute_dtype()
                up_args = _upcast_reduced_floats(args, dtype)
                up_kwargs = _upcast_reduced_floats(kwargs, dtype)
                device_type = "cuda" if torch.cuda.is_available() else "cpu"
                with torch.amp.autocast(device_type=device_type, enabled=False):
                    return super().__call__(*up_args, **up_kwargs)
        return super().__call__(*args, **kwargs)

    @abstractmethod
    def forward(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        """Compute loss tensor."""
