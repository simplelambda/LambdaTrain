"""Dense segmentation losses (Dice and Tversky) with explicit masking."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F

from lambdatrain.core.errors import ContractError
from lambdatrain.losses.base import Loss, Reduction


class TverskyLoss(Loss):
    """Differentiable Tversky loss for binary, multiclass, and multilabel dense prediction."""

    def __init__(
        self,
        *,
        mode: str = "binary",
        from_logits: bool = True,
        alpha: float = 0.5,
        beta: float = 0.5,
        smooth: float = 0.0,
        eps: float = 1e-7,
        include_background: bool = True,
        class_weight: Sequence[float] | torch.Tensor | None = None,
        reduction: Reduction | str = Reduction.MEAN,
        name: str = "tversky",
    ) -> None:
        super().__init__(name=name, reduction=reduction)
        if mode not in {"binary", "multiclass", "multilabel"}:
            raise ContractError(f"Unsupported mode {mode!r}; expected binary, multiclass, or multilabel")
        if alpha < 0 or beta < 0:
            raise ContractError("alpha and beta must be >= 0")
        self.mode = mode
        self.from_logits = bool(from_logits)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.smooth = float(smooth)
        self.eps = float(eps)
        self.include_background = bool(include_background)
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
    ) -> torch.Tensor:
        if self.mode == "multiclass":
            probs = F.softmax(predictions, dim=1) if self.from_logits else predictions
            num_classes = probs.shape[1]
            if targets.ndim == probs.ndim - 1:
                tgt_one_hot = F.one_hot(targets.long().clamp(0, num_classes - 1), num_classes=num_classes)
                # Move class dim to axis 1
                perm = (0, tgt_one_hot.ndim - 1, *range(1, tgt_one_hot.ndim - 1))
                tgt = tgt_one_hot.permute(perm).to(dtype=probs.dtype)
            else:
                tgt = targets.to(dtype=probs.dtype)
            if not self.include_background and num_classes > 1:
                probs = probs[:, 1:]
                tgt = tgt[:, 1:]
        else:
            probs = torch.sigmoid(predictions) if self.from_logits else predictions
            tgt = targets.to(dtype=probs.dtype)
            if probs.ndim == tgt.ndim and probs.ndim >= 2:
                pass
            elif probs.ndim == tgt.ndim + 1 and probs.shape[1] == 1:
                tgt = tgt.unsqueeze(1)
            else:
                raise ContractError(
                    f"Shape mismatch in {self.name}: predictions {tuple(probs.shape)} vs targets {tuple(tgt.shape)}"
                )

        if mask is not None:
            m = mask.to(device=probs.device, dtype=probs.dtype)
            while m.ndim < probs.ndim:
                m = m.unsqueeze(1)
            probs = probs * m
            tgt = tgt * m

        # Reduce over spatial dims (all dims except batch and class/channel)
        if probs.ndim >= 3:
            reduce_dims = tuple(range(2, probs.ndim))
        else:
            reduce_dims = (1,) if probs.ndim == 2 else (0,)

        tp = (probs * tgt).sum(dim=reduce_dims)
        fp = (probs * (1.0 - tgt)).sum(dim=reduce_dims)
        fn = ((1.0 - probs) * tgt).sum(dim=reduce_dims)
        score = (tp + self.smooth) / (tp + self.alpha * fp + self.beta * fn + self.smooth + self.eps)
        loss_per = 1.0 - score

        if self.class_weight is not None and loss_per.ndim >= 2:
            cw = self.class_weight
            if self.mode == "multiclass" and not self.include_background and cw.numel() == loss_per.shape[1] + 1:
                cw = cw[1:]
            loss_per = loss_per * cw.view(1, -1)

        if self.reduction == Reduction.SUM:
            return loss_per.sum()
        if self.reduction == Reduction.NONE:
            return loss_per
        return loss_per.mean()


class DiceLoss(TverskyLoss):
    """Soft Dice loss (TverskyLoss with alpha=0.5, beta=0.5)."""

    def __init__(
        self,
        *,
        mode: str = "binary",
        from_logits: bool = True,
        smooth: float = 0.0,
        eps: float = 1e-7,
        include_background: bool = True,
        class_weight: Sequence[float] | torch.Tensor | None = None,
        reduction: Reduction | str = Reduction.MEAN,
        name: str = "dice",
    ) -> None:
        super().__init__(
            mode=mode,
            from_logits=from_logits,
            alpha=0.5,
            beta=0.5,
            smooth=smooth,
            eps=eps,
            include_background=include_background,
            class_weight=class_weight,
            reduction=reduction,
            name=name,
        )
