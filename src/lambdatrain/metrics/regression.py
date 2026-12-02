"""Regression metrics: MAE, MSE, RMSE, R², Pearson, Spearman, and MeanMetric."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from lambdatrain.metrics.base import Metric, MetricResult, apply_mask_1d, to_numpy


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """Compute exact average ranks for ties using stable argsort."""
    n = values.size
    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


class MeanMetric(Metric):
    """Exact O(1)-memory running mean metric."""

    def __init__(self, *, name: str = "mean", higher_is_better: bool | None = None) -> None:
        super().__init__(name=name, higher_is_better=higher_is_better)
        self._sum = 0.0
        self._count = 0

    def reset(self) -> None:
        self._sum = 0.0
        self._count = 0

    def update(self, values: Any, *, weights: Any = None, **_: Any) -> None:
        arr = to_numpy(values).astype(np.float64).reshape(-1)
        if weights is not None:
            w = to_numpy(weights).astype(np.float64).reshape(-1)
            self._sum += float(np.sum(arr * w))
            self._count += int(np.sum(w))
        else:
            self._sum += float(np.sum(arr))
            self._count += int(arr.size)

    def compute(self) -> MetricResult:
        if self._count == 0:
            return MetricResult.undefined(self.name, "empty", higher_is_better=self.higher_is_better)
        return MetricResult.computed_scalar(
            self.name, self._sum / self._count, higher_is_better=self.higher_is_better, valid_support=self._count, total_support=self._count
        )


class MAE(Metric):
    def __init__(self, *, name: str = "regression.mae") -> None:
        super().__init__(name=name, higher_is_better=False)
        self._abs_sum = 0.0
        self._valid = 0
        self._total = 0

    def reset(self) -> None:
        self._abs_sum = 0.0
        self._valid = self._total = 0

    def update(self, predictions: Any, targets: Any, *, mask: Any = None, **_: Any) -> None:
        p, t, valid, total = apply_mask_1d(to_numpy(predictions).astype(np.float64), to_numpy(targets).astype(np.float64), None if mask is None else to_numpy(mask))
        self._total += total
        if valid > 0:
            self._abs_sum += float(np.sum(np.abs(p - t)))
            self._valid += valid

    def state_dict(self) -> dict[str, Any]:
        return {"abs_sum": self._abs_sum, "valid": self._valid, "total": self._total}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self._abs_sum = float(state["abs_sum"])
        self._valid = int(state["valid"])
        self._total = int(state["total"])

    def merge_distributed_state(self, states: Sequence[Mapping[str, Any]]) -> None:
        self._abs_sum = sum(float(s["abs_sum"]) for s in states)
        self._valid = sum(int(s["valid"]) for s in states)
        self._total = sum(int(s["total"]) for s in states)

    def compute(self) -> MetricResult:
        if self._valid == 0:
            return MetricResult.undefined(self.name, "empty", higher_is_better=False)
        return MetricResult.computed_scalar(self.name, self._abs_sum / self._valid, higher_is_better=False, valid_support=self._valid, total_support=self._total)


class MSE(Metric):
    def __init__(self, *, name: str = "regression.mse") -> None:
        super().__init__(name=name, higher_is_better=False)
        self._sq_sum = 0.0
        self._valid = 0
        self._total = 0

    def reset(self) -> None:
        self._sq_sum = 0.0
        self._valid = self._total = 0

    def update(self, predictions: Any, targets: Any, *, mask: Any = None, **_: Any) -> None:
        p, t, valid, total = apply_mask_1d(to_numpy(predictions).astype(np.float64), to_numpy(targets).astype(np.float64), None if mask is None else to_numpy(mask))
        self._total += total
        if valid > 0:
            diff = p - t
            self._sq_sum += float(np.sum(diff * diff))
            self._valid += valid

    def state_dict(self) -> dict[str, Any]:
        return {"sq_sum": self._sq_sum, "valid": self._valid, "total": self._total}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self._sq_sum = float(state["sq_sum"])
        self._valid = int(state["valid"])
        self._total = int(state["total"])

    def merge_distributed_state(self, states: Sequence[Mapping[str, Any]]) -> None:
        self._sq_sum = sum(float(s["sq_sum"]) for s in states)
        self._valid = sum(int(s["valid"]) for s in states)
        self._total = sum(int(s["total"]) for s in states)

    def compute(self) -> MetricResult:
        if self._valid == 0:
            return MetricResult.undefined(self.name, "empty", higher_is_better=False)
        return MetricResult.computed_scalar(self.name, self._sq_sum / self._valid, higher_is_better=False, valid_support=self._valid, total_support=self._total)


class RMSE(MSE):
    def __init__(self, *, name: str = "regression.rmse") -> None:
        super().__init__(name=name)

    def compute(self) -> MetricResult:
        if self._valid == 0:
            return MetricResult.undefined(self.name, "empty", higher_is_better=False)
        return MetricResult.computed_scalar(self.name, math.sqrt(self._sq_sum / self._valid), higher_is_better=False, valid_support=self._valid, total_support=self._total)


class R2Score(Metric):
    def __init__(self, *, name: str = "regression.r2") -> None:
        super().__init__(name=name, higher_is_better=True)
        self._sse = 0.0
        self._y_sum = 0.0
        self._y_sq_sum = 0.0
        self._valid = 0
        self._total = 0

    def reset(self) -> None:
        self._sse = self._y_sum = self._y_sq_sum = 0.0
        self._valid = self._total = 0

    def update(self, predictions: Any, targets: Any, *, mask: Any = None, **_: Any) -> None:
        p, t, valid, total = apply_mask_1d(to_numpy(predictions).astype(np.float64), to_numpy(targets).astype(np.float64), None if mask is None else to_numpy(mask))
        self._total += total
        if valid > 0:
            diff = p - t
            self._sse += float(np.sum(diff * diff))
            self._y_sum += float(np.sum(t))
            self._y_sq_sum += float(np.sum(t * t))
            self._valid += valid

    def compute(self) -> MetricResult:
        if self._valid < 2:
            return MetricResult.undefined(self.name, "insufficient_support", higher_is_better=True, valid_support=self._valid, total_support=self._total)
        sst = self._y_sq_sum - (self._y_sum * self._y_sum) / self._valid
        if sst <= 1e-15:
            return MetricResult.undefined(self.name, "zero_target_variance", higher_is_better=True, valid_support=self._valid, total_support=self._total)
        return MetricResult.computed_scalar(self.name, 1.0 - self._sse / sst, higher_is_better=True, valid_support=self._valid, total_support=self._total)


class _VectorRegressionMetric(Metric):
    def __init__(self, *, name: str) -> None:
        super().__init__(name=name, higher_is_better=True)
        self._preds: list[np.ndarray] = []
        self._targets: list[np.ndarray] = []
        self._total = 0

    def reset(self) -> None:
        self._preds.clear()
        self._targets.clear()
        self._total = 0

    def update(self, predictions: Any, targets: Any, *, mask: Any = None, **_: Any) -> None:
        p, t, valid, total = apply_mask_1d(to_numpy(predictions).astype(np.float64), to_numpy(targets).astype(np.float64), None if mask is None else to_numpy(mask))
        self._total += total
        if valid > 0:
            self._preds.append(p)
            self._targets.append(t)

    def _concat(self) -> tuple[np.ndarray, np.ndarray]:
        if not self._preds:
            return np.zeros(0), np.zeros(0)
        return np.concatenate(self._preds), np.concatenate(self._targets)


class PearsonCorrelation(_VectorRegressionMetric):
    def __init__(self, *, name: str = "regression.pearson") -> None:
        super().__init__(name=name)

    def compute(self) -> MetricResult:
        p, t = self._concat()
        if p.size < 2:
            return MetricResult.undefined(self.name, "insufficient_support", higher_is_better=True, valid_support=int(p.size), total_support=self._total)
        dp = p - p.mean()
        dt = t - t.mean()
        denom = math.sqrt(float(np.sum(dp * dp) * np.sum(dt * dt)))
        if denom <= 1e-15:
            return MetricResult.undefined(self.name, "constant_input", higher_is_better=True, valid_support=int(p.size), total_support=self._total)
        val = float(np.sum(dp * dt) / denom)
        return MetricResult.computed_scalar(self.name, val, higher_is_better=True, valid_support=int(p.size), total_support=self._total)


class SpearmanCorrelation(_VectorRegressionMetric):
    """Exact Spearman rank correlation with average ranks for ties."""

    def __init__(self, *, name: str = "regression.spearman") -> None:
        super().__init__(name=name)

    def compute(self) -> MetricResult:
        p, t = self._concat()
        if p.size < 2:
            return MetricResult.undefined(self.name, "insufficient_support", higher_is_better=True, valid_support=int(p.size), total_support=self._total)
        rp = _average_ranks(p)
        rt = _average_ranks(t)
        dp = rp - rp.mean()
        dt = rt - rt.mean()
        denom = math.sqrt(float(np.sum(dp * dp) * np.sum(dt * dt)))
        if denom <= 1e-15:
            return MetricResult.undefined(self.name, "constant_input", higher_is_better=True, valid_support=int(p.size), total_support=self._total)
        val = float(np.sum(dp * dt) / denom)
        return MetricResult.computed_scalar(self.name, val, higher_is_better=True, valid_support=int(p.size), total_support=self._total)
