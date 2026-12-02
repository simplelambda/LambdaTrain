"""Classification losses migrated and generalized from LambdaForge."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F

from lambdatrain.core.errors import ContractError
from lambdatrain.losses.base import Loss, Reduction, observed_values, reduce_observations


class BinaryCrossEntropyWithLogitsLoss(Loss):
    """Domain-agnostic binary cross-entropy over logits with NaN-safe masking and weighting."""

    def __init__(
        self,
        *,
        reduction: Reduction | str = Reduction.MEAN,
        pos_weight: float | Sequence[float] | torch.Tensor | None = None,
        empty: str = "error",
        name: str = "bce_with_logits",
    ) -> None:
        super().__init__(name=name, reduction=reduction, empty=empty)
        if pos_weight is not None:
            pw = torch.as_tensor(pos_weight, dtype=torch.float32)
            self.register_buffer("pos_weight", pw)
        else:
            self.pos_weight: torch.Tensor | None = None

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
        elem = F.binary_cross_entropy_with_logits(
            safe_pred,
            safe_target,
            pos_weight=self.pos_weight,
            reduction="none",
        )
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


class CrossEntropyLoss(Loss):
    """Multiclass cross-entropy over logits with optional class weights, ignore_index, and mask."""

    def __init__(
        self,
        *,
        reduction: Reduction | str = Reduction.MEAN,
        class_weight: Sequence[float] | torch.Tensor | None = None,
        ignore_index: int = -100,
        label_smoothing: float = 0.0,
        empty: str = "error",
        name: str = "cross_entropy",
    ) -> None:
        super().__init__(name=name, reduction=reduction, empty=empty)
        if not 0.0 <= label_smoothing < 1.0:
            raise ContractError("label_smoothing must be in [0.0, 1.0)")
        self.ignore_index = int(ignore_index)
        self.label_smoothing = float(label_smoothing)
        if class_weight is not None:
            self.register_buffer("class_weight", torch.as_tensor(class_weight, dtype=torch.float32))
        else:
            self.class_weight: torch.Tensor | None = None

    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        *,
        mask: torch.Tensor | None = None,
        weights: torch.Tensor | None = None,
        group_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if predictions.ndim < 2:
            raise ContractError(f"CrossEntropyLoss expects logits with ndim >= 2, got {tuple(predictions.shape)}")
        tgt = targets.long()
        valid_mask = tgt != self.ignore_index
        if mask is not None:
            valid_mask = valid_mask & mask.to(device=tgt.device, dtype=torch.bool)
        safe_tgt = torch.where(valid_mask, tgt, torch.zeros_like(tgt))
        elem = F.cross_entropy(
            predictions,
            safe_tgt,
            weight=self.class_weight,
            reduction="none",
            label_smoothing=self.label_smoothing,
        )
        out, stats = reduce_observations(
            elem,
            mask=valid_mask,
            weights=weights,
            group_ids=group_ids,
            reduction=self.reduction,
            empty=self.empty,
        )
        self.last_stats = stats
        return out


class BinaryFocalLoss(Loss):
    """Binary focal loss over logits supporting soft targets in [0, 1] and masking."""

    def __init__(
        self,
        *,
        alpha: float | None = 0.25,
        gamma: float = 2.0,
        reduction: Reduction | str = Reduction.MEAN,
        empty: str = "error",
        name: str = "binary_focal",
    ) -> None:
        super().__init__(name=name, reduction=reduction, empty=empty)
        if alpha is not None and not 0.0 <= alpha <= 1.0:
            raise ContractError("BinaryFocalLoss alpha must be in [0, 1] or None")
        if gamma < 0.0:
            raise ContractError("BinaryFocalLoss gamma must be >= 0")
        self.alpha = alpha
        self.gamma = float(gamma)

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
        bce = F.binary_cross_entropy_with_logits(safe_pred, safe_target, reduction="none")
        probs = torch.sigmoid(safe_pred)
        p_t = probs * safe_target + (1.0 - probs) * (1.0 - safe_target)
        modulating = (1.0 - p_t).clamp_min(0.0).pow(self.gamma)
        elem = modulating * bce
        if self.alpha is not None:
            alpha_t = self.alpha * safe_target + (1.0 - self.alpha) * (1.0 - safe_target)
            elem = alpha_t * elem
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


class MulticlassFocalLoss(Loss):
    """Multiclass focal loss over logits with class weights and ignore_index."""

    def __init__(
        self,
        *,
        gamma: float = 2.0,
        class_weight: Sequence[float] | torch.Tensor | None = None,
        ignore_index: int = -100,
        reduction: Reduction | str = Reduction.MEAN,
        empty: str = "zero",
        name: str = "multiclass_focal",
    ) -> None:
        super().__init__(name=name, reduction=reduction, empty=empty)
        if gamma < 0.0:
            raise ContractError("MulticlassFocalLoss gamma must be >= 0")
        self.gamma = float(gamma)
        self.ignore_index = int(ignore_index)
        if class_weight is not None:
            self.register_buffer("class_weight", torch.as_tensor(class_weight, dtype=torch.float32))
        else:
            self.class_weight: torch.Tensor | None = None

    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        *,
        mask: torch.Tensor | None = None,
        weights: torch.Tensor | None = None,
        group_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        tgt = targets.long()
        valid_mask = tgt != self.ignore_index
        if mask is not None:
            valid_mask = valid_mask & mask.to(device=tgt.device, dtype=torch.bool)
        safe_tgt = torch.where(valid_mask, tgt, torch.zeros_like(tgt))
        log_probs = F.log_softmax(predictions, dim=1)
        probs = log_probs.exp()
        # Gather along class dim=1
        gather_idx = safe_tgt.unsqueeze(1)
        log_pt = log_probs.gather(1, gather_idx).squeeze(1)
        pt = probs.gather(1, gather_idx).squeeze(1)
        elem = -(1.0 - pt).clamp_min(0.0).pow(self.gamma) * log_pt
        if self.class_weight is not None:
            elem = elem * self.class_weight[safe_tgt]
        out, stats = reduce_observations(
            elem,
            mask=valid_mask,
            weights=weights,
            group_ids=group_ids,
            reduction=self.reduction,
            empty=self.empty,
        )
        self.last_stats = stats
        return out
