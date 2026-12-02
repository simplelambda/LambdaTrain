"""Ranking (Precision@k, Recall@k, NDCG, MRR) and calibration (Brier, LogLoss, ECE) metrics."""

from __future__ import annotations

from typing import Any

import numpy as np

from lambdatrain.core.errors import ContractError
from lambdatrain.metrics.base import Metric, MetricResult, apply_mask_1d, sigmoid_np, to_numpy


class PrecisionAtK(Metric):
    def __init__(self, *, k: int = 10, name: str = "ranking.precision_at_k") -> None:
        super().__init__(name=name, higher_is_better=True)
        if k < 1:
            raise ContractError("k must be >= 1")
        self.k = int(k)
        self._scores: list[float] = []

    def reset(self) -> None:
        self._scores.clear()

    def update(self, predictions: Any, targets: Any, **_: Any) -> None:
        p = to_numpy(predictions).astype(np.float64)
        t = to_numpy(targets).astype(np.float64)
        if p.ndim == 1:
            p = p[None, :]
            t = t[None, :]
        for row_p, row_t in zip(p, t, strict=False):
            k_eff = min(self.k, row_p.size)
            top = np.argsort(-row_p, kind="mergesort")[:k_eff]
            self._scores.append(float(np.sum(row_t[top] > 0) / k_eff))

    def compute(self) -> MetricResult:
        if not self._scores:
            return MetricResult.undefined(self.name, "empty", higher_is_better=True)
        return MetricResult.computed_scalar(self.name, float(np.mean(self._scores)), higher_is_better=True, valid_support=len(self._scores), total_support=len(self._scores))


class RecallAtK(Metric):
    def __init__(self, *, k: int = 10, name: str = "ranking.recall_at_k") -> None:
        super().__init__(name=name, higher_is_better=True)
        if k < 1:
            raise ContractError("k must be >= 1")
        self.k = int(k)
        self._scores: list[float] = []

    def reset(self) -> None:
        self._scores.clear()

    def update(self, predictions: Any, targets: Any, **_: Any) -> None:
        p = to_numpy(predictions).astype(np.float64)
        t = to_numpy(targets).astype(np.float64)
        if p.ndim == 1:
            p = p[None, :]
            t = t[None, :]
        for row_p, row_t in zip(p, t, strict=False):
            rel = float(np.sum(row_t > 0))
            if rel == 0:
                continue
            k_eff = min(self.k, row_p.size)
            top = np.argsort(-row_p, kind="mergesort")[:k_eff]
            self._scores.append(float(np.sum(row_t[top] > 0) / rel))

    def compute(self) -> MetricResult:
        if not self._scores:
            return MetricResult.undefined(self.name, "no_relevant_queries", higher_is_better=True)
        return MetricResult.computed_scalar(self.name, float(np.mean(self._scores)), higher_is_better=True, valid_support=len(self._scores), total_support=len(self._scores))


class NDCG(Metric):
    def __init__(self, *, k: int | None = None, name: str = "ranking.ndcg") -> None:
        super().__init__(name=name, higher_is_better=True)
        if k is not None and k < 1:
            raise ContractError("k must be >= 1")
        self.k = k
        self._scores: list[float] = []

    def reset(self) -> None:
        self._scores.clear()

    def update(self, predictions: Any, targets: Any, **_: Any) -> None:
        p = to_numpy(predictions).astype(np.float64)
        t = to_numpy(targets).astype(np.float64)
        if p.ndim == 1:
            p = p[None, :]
            t = t[None, :]
        for row_p, row_t in zip(p, t, strict=False):
            k_eff = row_p.size if self.k is None else min(self.k, row_p.size)
            discounts = np.log2(np.arange(2, k_eff + 2, dtype=np.float64))
            order = np.argsort(-row_p, kind="mergesort")[:k_eff]
            dcg = float(np.sum((2.0 ** row_t[order] - 1.0) / discounts))
            ideal_order = np.argsort(-row_t, kind="mergesort")[:k_eff]
            idcg = float(np.sum((2.0 ** row_t[ideal_order] - 1.0) / discounts))
            if idcg > 0:
                self._scores.append(dcg / idcg)

    def compute(self) -> MetricResult:
        if not self._scores:
            return MetricResult.undefined(self.name, "no_relevant_queries", higher_is_better=True)
        return MetricResult.computed_scalar(self.name, float(np.mean(self._scores)), higher_is_better=True, valid_support=len(self._scores), total_support=len(self._scores))


class MRR(Metric):
    def __init__(self, *, name: str = "ranking.mrr") -> None:
        super().__init__(name=name, higher_is_better=True)
        self._scores: list[float] = []

    def reset(self) -> None:
        self._scores.clear()

    def update(self, predictions: Any, targets: Any, **_: Any) -> None:
        p = to_numpy(predictions).astype(np.float64)
        t = to_numpy(targets).astype(np.float64)
        if p.ndim == 1:
            p = p[None, :]
            t = t[None, :]
        for row_p, row_t in zip(p, t, strict=False):
            order = np.argsort(-row_p, kind="mergesort")
            hits = np.flatnonzero(row_t[order] > 0)
            self._scores.append(float(1.0 / (hits[0] + 1)) if hits.size > 0 else 0.0)

    def compute(self) -> MetricResult:
        if not self._scores:
            return MetricResult.undefined(self.name, "empty", higher_is_better=True)
        return MetricResult.computed_scalar(self.name, float(np.mean(self._scores)), higher_is_better=True, valid_support=len(self._scores), total_support=len(self._scores))


class BrierScore(Metric):
    def __init__(self, *, from_logits: bool = True, name: str = "calibration.brier") -> None:
        super().__init__(name=name, higher_is_better=False)
        self.from_logits = bool(from_logits)
        self._sq = 0.0
        self._valid = 0
        self._total = 0

    def reset(self) -> None:
        self._sq = 0.0
        self._valid = self._total = 0

    def update(self, predictions: Any, targets: Any, *, mask: Any = None, **_: Any) -> None:
        p, t, valid, total = apply_mask_1d(to_numpy(predictions).astype(np.float64), to_numpy(targets).astype(np.float64), None if mask is None else to_numpy(mask))
        self._total += total
        if valid > 0:
            probs = sigmoid_np(p) if self.from_logits else p
            self._sq += float(np.sum((probs - t) ** 2))
            self._valid += valid

    def compute(self) -> MetricResult:
        if self._valid == 0:
            return MetricResult.undefined(self.name, "empty", higher_is_better=False)
        return MetricResult.computed_scalar(self.name, self._sq / self._valid, higher_is_better=False, valid_support=self._valid, total_support=self._total)


class LogLoss(Metric):
    def __init__(self, *, from_logits: bool = True, eps: float = 1e-15, name: str = "calibration.log_loss") -> None:
        super().__init__(name=name, higher_is_better=False)
        self.from_logits = bool(from_logits)
        self.eps = float(eps)
        self._sum = 0.0
        self._valid = 0
        self._total = 0

    def reset(self) -> None:
        self._sum = 0.0
        self._valid = self._total = 0

    def update(self, predictions: Any, targets: Any, *, mask: Any = None, **_: Any) -> None:
        p, t, valid, total = apply_mask_1d(to_numpy(predictions).astype(np.float64), to_numpy(targets).astype(np.float64), None if mask is None else to_numpy(mask))
        self._total += total
        if valid > 0:
            probs = np.clip(sigmoid_np(p) if self.from_logits else p, self.eps, 1.0 - self.eps)
            self._sum += float(-np.sum(t * np.log(probs) + (1.0 - t) * np.log(1.0 - probs)))
            self._valid += valid

    def compute(self) -> MetricResult:
        if self._valid == 0:
            return MetricResult.undefined(self.name, "empty", higher_is_better=False)
        return MetricResult.computed_scalar(self.name, self._sum / self._valid, higher_is_better=False, valid_support=self._valid, total_support=self._total)


class ExpectedCalibrationError(Metric):
    """Uniform-width binned Expected Calibration Error over [0, 1].

    Binning semantics: ``n_bins`` equal-width intervals partitioning [0, 1];
    rightmost bin includes 1.0. ECE = sum_b (|B_b| / N) * |acc(B_b) - conf(B_b)|.
    """

    def __init__(self, *, n_bins: int = 10, from_logits: bool = True, name: str = "calibration.ece") -> None:
        super().__init__(name=name, higher_is_better=False)
        if n_bins < 2:
            raise ContractError("n_bins must be >= 2")
        self.n_bins = int(n_bins)
        self.from_logits = bool(from_logits)
        self._probs: list[np.ndarray] = []
        self._targets: list[np.ndarray] = []
        self._total = 0

    def reset(self) -> None:
        self._probs.clear()
        self._targets.clear()
        self._total = 0

    def update(self, predictions: Any, targets: Any, *, mask: Any = None, **_: Any) -> None:
        p, t, valid, total = apply_mask_1d(to_numpy(predictions).astype(np.float64), to_numpy(targets).astype(np.float64), None if mask is None else to_numpy(mask))
        self._total += total
        if valid > 0:
            probs = np.clip(sigmoid_np(p) if self.from_logits else p, 0.0, 1.0)
            self._probs.append(probs)
            self._targets.append(t)

    def compute(self) -> MetricResult:
        if not self._probs:
            return MetricResult.undefined(self.name, "empty", higher_is_better=False)
        probs = np.concatenate(self._probs)
        targets = np.concatenate(self._targets)
        n = probs.size
        edges = np.linspace(0.0, 1.0, self.n_bins + 1)
        ece = 0.0
        for i in range(self.n_bins):
            lo, hi = edges[i], edges[i + 1]
            in_bin = (probs >= lo) & (probs <= hi if i == self.n_bins - 1 else probs < hi)
            cnt = int(in_bin.sum())
            if cnt > 0:
                acc = float(np.mean(targets[in_bin]))
                conf = float(np.mean(probs[in_bin]))
                ece += (cnt / n) * abs(acc - conf)
        return MetricResult.computed_scalar(
            self.name, ece, higher_is_better=False, valid_support=n, total_support=self._total, metadata={"n_bins": self.n_bins, "binning": "uniform_width"}
        )
