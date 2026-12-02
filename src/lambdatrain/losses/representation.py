"""Representation, contrastive, metric-learning, and generative losses."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from lambdatrain.core.errors import ContractError
from lambdatrain.losses.base import Loss, Reduction


class ContrastiveLoss(Loss):
    """Pairwise margin contrastive loss over embedding pairs."""

    def __init__(
        self,
        *,
        margin: float = 1.0,
        p: float = 2.0,
        eps: float = 1e-6,
        reduction: Reduction | str = Reduction.MEAN,
        name: str = "contrastive",
    ) -> None:
        super().__init__(name=name, reduction=reduction)
        if margin <= 0.0:
            raise ContractError("ContrastiveLoss margin must be > 0")
        self.margin = float(margin)
        self.p = float(p)
        self.eps = float(eps)

    def forward(self, first: torch.Tensor, second: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        dist = torch.norm(first - second + self.eps, p=self.p, dim=-1)
        y = targets.to(dtype=dist.dtype)
        elem = y * dist.pow(2) + (1.0 - y) * F.relu(self.margin - dist).pow(2)
        if self.reduction == Reduction.SUM:
            return elem.sum()
        if self.reduction == Reduction.NONE:
            return elem
        return elem.mean()


class TripletMarginLoss(Loss):
    """Triplet margin loss over (anchor, positive, negative) embeddings."""

    def __init__(
        self,
        *,
        margin: float = 1.0,
        p: float = 2.0,
        eps: float = 1e-6,
        swap: bool = False,
        reduction: Reduction | str = Reduction.MEAN,
        name: str = "triplet_margin",
    ) -> None:
        super().__init__(name=name, reduction=reduction)
        self.margin = float(margin)
        self.p = float(p)
        self.eps = float(eps)
        self.swap = bool(swap)

    def forward(self, anchor: torch.Tensor, positive: torch.Tensor, negative: torch.Tensor) -> torch.Tensor:
        red = self.reduction.value if self.reduction in (Reduction.MEAN, Reduction.SUM, Reduction.NONE) else "mean"
        return F.triplet_margin_loss(
            anchor,
            positive,
            negative,
            margin=self.margin,
            p=self.p,
            eps=self.eps,
            swap=self.swap,
            reduction=red,
        )


class InfoNCELoss(Loss):
    """Local-batch InfoNCE contrastive loss with optional learnable temperature.

    Deliberately uses local-batch negatives only (no hidden DDP all-gather).
    """

    def __init__(
        self,
        *,
        temperature: float = 0.07,
        learnable_temperature: bool = False,
        min_temperature: float = 1e-4,
        normalize: bool = True,
        symmetric: bool = True,
        reduction: Reduction | str = Reduction.MEAN,
        name: str = "infonce",
    ) -> None:
        super().__init__(name=name, reduction=reduction)
        if temperature <= min_temperature:
            raise ContractError("temperature must be > min_temperature")
        self.min_temperature = float(min_temperature)
        self.normalize = bool(normalize)
        self.symmetric = bool(symmetric)
        # Inverse softplus initialization so softplus(raw) + min_temp == temperature
        init_raw = math.log(math.expm1(temperature - min_temperature))
        raw_tensor = torch.tensor(init_raw, dtype=torch.float32)
        if learnable_temperature:
            self.raw_temperature: torch.Tensor = nn.Parameter(raw_tensor)
        else:
            self.register_buffer("raw_temperature", raw_tensor)

    @property
    def temperature(self) -> torch.Tensor:
        return F.softplus(self.raw_temperature) + self.min_temperature

    def forward(self, first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
        if first.shape != second.shape or first.ndim != 2:
            raise ContractError(
                f"InfoNCELoss expects matching [N, D] tensors, got {tuple(first.shape)} and {tuple(second.shape)}"
            )
        z1 = F.normalize(first, dim=-1) if self.normalize else first
        z2 = F.normalize(second, dim=-1) if self.normalize else second
        logits = (z1 @ z2.t()) / self.temperature
        labels = torch.arange(z1.shape[0], device=z1.device)
        red = self.reduction.value if self.reduction in (Reduction.MEAN, Reduction.SUM, Reduction.NONE) else "mean"
        loss_12 = F.cross_entropy(logits, labels, reduction=red)
        if self.symmetric:
            loss_21 = F.cross_entropy(logits.t(), labels, reduction=red)
            return 0.5 * (loss_12 + loss_21)
        return loss_12


class VariationalAutoEncoderLoss(Loss):
    """VAE loss combining reconstruction error and beta-weighted KL divergence with optional free bits."""

    def __init__(
        self,
        *,
        reconstruction: str = "mse",
        beta: float = 1.0,
        free_bits: float = 0.0,
        reduction: Reduction | str = Reduction.MEAN,
        name: str = "vae",
    ) -> None:
        super().__init__(name=name, reduction=reduction)
        if reconstruction not in {"mse", "l1", "binary_cross_entropy"}:
            raise ContractError(f"Unsupported VAE reconstruction mode: {reconstruction!r}")
        if beta < 0.0 or free_bits < 0.0:
            raise ContractError("beta and free_bits must be >= 0")
        self.reconstruction = reconstruction
        self.beta = float(beta)
        self.free_bits = float(free_bits)

    def forward(
        self,
        reconstruction: torch.Tensor,
        targets: torch.Tensor,
        *,
        kl_divergence: torch.Tensor | None = None,
        mean: torch.Tensor | None = None,
        log_variance: torch.Tensor | None = None,
    ) -> torch.Tensor:
        tgt = targets.to(dtype=reconstruction.dtype)
        if self.reconstruction == "mse":
            rec = F.mse_loss(reconstruction, tgt, reduction="none")
        elif self.reconstruction == "l1":
            rec = F.l1_loss(reconstruction, tgt, reduction="none")
        else:
            rec = F.binary_cross_entropy_with_logits(reconstruction, tgt, reduction="none")

        rec_per_sample = rec.reshape(rec.shape[0], -1).mean(dim=-1)

        if kl_divergence is not None:
            kl_per_sample = kl_divergence.reshape(rec.shape[0], -1).sum(dim=-1)
        elif mean is not None and log_variance is not None:
            kl_elem = -0.5 * (1.0 + log_variance - mean.pow(2) - log_variance.exp())
            if self.free_bits > 0.0:
                kl_elem = torch.clamp(kl_elem, min=self.free_bits)
            kl_per_sample = kl_elem.reshape(rec.shape[0], -1).sum(dim=-1)
        else:
            raise ContractError("VariationalAutoEncoderLoss requires 'kl_divergence' or ('mean' and 'log_variance')")

        total = rec_per_sample + self.beta * kl_per_sample
        if self.reduction == Reduction.SUM:
            return total.sum()
        if self.reduction == Reduction.NONE:
            return total
        return total.mean()
