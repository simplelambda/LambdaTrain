"""Binary classification metrics: exact O(1) confusion, exact curve, and bounded-memory streaming."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from lambdatrain.core.errors import ContractError
from lambdatrain.core.types import MetricStatus
from lambdatrain.metrics.base import Metric, MetricResult, apply_mask_1d, sigmoid_np, to_numpy


def _binary_scores(
    predictions: Any,
    targets: Any,
    *,
    mask: Any = None,
    from_logits: bool = True,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    p_raw = to_numpy(predictions).astype(np.float64)
    t_raw = to_numpy(targets).astype(np.float64)
    p, t, valid, total = apply_mask_1d(p_raw, t_raw, None if mask is None else to_numpy(mask))
    if valid > 0:
        if not np.all(np.isfinite(p)):
            raise ContractError("Predictions contain non-finite values (NaN/inf)", code="NON_FINITE_PREDICTIONS")
        if not np.all(np.isin(t, (0.0, 1.0))):
            raise ContractError("Binary targets must be in {0, 1}", code="INVALID_BINARY_TARGETS")
        if from_logits:
            probs = sigmoid_np(p)
        else:
            if np.any(p < -1e-6) or np.any(p > 1.0 + 1e-6):
                raise ContractError(
                    "Probabilities must lie in [0, 1] when from_logits=False",
                    code="INVALID_PROBABILITIES",
                )
            probs = np.clip(p, 0.0, 1.0)
    else:
        probs = p
    return probs, t.astype(np.int64), valid, total


class BinaryConfusionMetric(Metric):
    """Exact O(1)-memory binary confusion counter base class."""

    def __init__(
        self,
        *,
        name: str | None = None,
        threshold: float = 0.5,
        from_logits: bool = True,
        higher_is_better: bool | None = True,
    ) -> None:
        super().__init__(name=name, higher_is_better=higher_is_better)
        if not 0.0 <= threshold <= 1.0:
            raise ContractError("threshold must be in [0, 1]")
        self.threshold = float(threshold)
        self.from_logits = bool(from_logits)
        self.tp = 0
        self.fp = 0
        self.tn = 0
        self.fn = 0
        self._total = 0

    def reset(self) -> None:
        self.tp = self.fp = self.tn = self.fn = self._total = 0

    def update(self, predictions: Any, targets: Any, *, mask: Any = None, **_: Any) -> None:
        probs, y, valid, total = _binary_scores(
            predictions, targets, mask=mask, from_logits=self.from_logits
        )
        self._total += total
        if valid == 0:
            return
        pred_pos = probs >= self.threshold
        true_pos = y == 1
        self.tp += int(np.sum(pred_pos & true_pos))
        self.fp += int(np.sum(pred_pos & ~true_pos))
        self.tn += int(np.sum(~pred_pos & ~true_pos))
        self.fn += int(np.sum(~pred_pos & true_pos))

    def state_dict(self) -> dict[str, Any]:
        return {"tp": self.tp, "fp": self.fp, "tn": self.tn, "fn": self.fn, "total": self._total}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.tp = int(state["tp"])
        self.fp = int(state["fp"])
        self.tn = int(state["tn"])
        self.fn = int(state["fn"])
        self._total = int(state.get("total", self.tp + self.fp + self.tn + self.fn))

    def merge_distributed_state(self, states: Sequence[Mapping[str, Any]]) -> None:
        self.tp = sum(int(s["tp"]) for s in states)
        self.fp = sum(int(s["fp"]) for s in states)
        self.tn = sum(int(s["tn"]) for s in states)
        self.fn = sum(int(s["fn"]) for s in states)
        self._total = sum(int(s.get("total", 0)) for s in states)

    @property
    def valid_support(self) -> int:
        return self.tp + self.fp + self.tn + self.fn


class BinaryConfusionCounts(BinaryConfusionMetric):
    """Structured TP/FP/TN/FN confusion counts."""

    def __init__(self, *, threshold: float = 0.5, from_logits: bool = True, name: str = "binary.confusion_counts") -> None:
        super().__init__(name=name, threshold=threshold, from_logits=from_logits, higher_is_better=None)

    def compute(self) -> MetricResult:
        if self.valid_support == 0:
            return MetricResult.undefined(self.name, "empty", higher_is_better=None)
        return MetricResult(
            name=self.name,
            status=MetricStatus.COMPUTED,
            value={"tp": self.tp, "fp": self.fp, "tn": self.tn, "fn": self.fn},
            scalar=None,
            higher_is_better=None,
            valid_support=self.valid_support,
            total_support=self._total,
        )


class BinaryAccuracy(BinaryConfusionMetric):
    def __init__(self, *, threshold: float = 0.5, from_logits: bool = True, name: str = "binary.accuracy") -> None:
        super().__init__(name=name, threshold=threshold, from_logits=from_logits, higher_is_better=True)

    def compute(self) -> MetricResult:
        n = self.valid_support
        if n == 0:
            return MetricResult.undefined(self.name, "empty", higher_is_better=True)
        return MetricResult.computed_scalar(
            self.name, (self.tp + self.tn) / n, higher_is_better=True, valid_support=n, total_support=self._total
        )


class BinaryPrecision(BinaryConfusionMetric):
    def __init__(self, *, threshold: float = 0.5, from_logits: bool = True, name: str = "binary.precision") -> None:
        super().__init__(name=name, threshold=threshold, from_logits=from_logits, higher_is_better=True)

    def compute(self) -> MetricResult:
        denom = self.tp + self.fp
        if denom == 0:
            return MetricResult.undefined(self.name, "no_positive_predictions", higher_is_better=True, valid_support=self.valid_support, total_support=self._total)
        return MetricResult.computed_scalar(
            self.name, self.tp / denom, higher_is_better=True, valid_support=self.valid_support, total_support=self._total
        )


class BinaryRecall(BinaryConfusionMetric):
    def __init__(self, *, threshold: float = 0.5, from_logits: bool = True, name: str = "binary.recall") -> None:
        super().__init__(name=name, threshold=threshold, from_logits=from_logits, higher_is_better=True)

    def compute(self) -> MetricResult:
        denom = self.tp + self.fn
        if denom == 0:
            return MetricResult.undefined(self.name, "no_positive_targets", higher_is_better=True, valid_support=self.valid_support, total_support=self._total)
        return MetricResult.computed_scalar(
            self.name, self.tp / denom, higher_is_better=True, valid_support=self.valid_support, total_support=self._total
        )


class BinarySpecificity(BinaryConfusionMetric):
    def __init__(self, *, threshold: float = 0.5, from_logits: bool = True, name: str = "binary.specificity") -> None:
        super().__init__(name=name, threshold=threshold, from_logits=from_logits, higher_is_better=True)

    def compute(self) -> MetricResult:
        denom = self.tn + self.fp
        if denom == 0:
            return MetricResult.undefined(self.name, "no_negative_targets", higher_is_better=True, valid_support=self.valid_support, total_support=self._total)
        return MetricResult.computed_scalar(
            self.name, self.tn / denom, higher_is_better=True, valid_support=self.valid_support, total_support=self._total
        )


class BinaryBalancedAccuracy(BinaryConfusionMetric):
    def __init__(self, *, threshold: float = 0.5, from_logits: bool = True, name: str = "binary.balanced_accuracy") -> None:
        super().__init__(name=name, threshold=threshold, from_logits=from_logits, higher_is_better=True)

    def compute(self) -> MetricResult:
        pos = self.tp + self.fn
        neg = self.tn + self.fp
        if pos == 0 or neg == 0:
            return MetricResult.undefined(self.name, "single_class", higher_is_better=True, valid_support=self.valid_support, total_support=self._total)
        return MetricResult.computed_scalar(
            self.name, 0.5 * (self.tp / pos + self.tn / neg), higher_is_better=True, valid_support=self.valid_support, total_support=self._total
        )


class BinaryF1(BinaryConfusionMetric):
    def __init__(self, *, threshold: float = 0.5, from_logits: bool = True, name: str = "binary.f1") -> None:
        super().__init__(name=name, threshold=threshold, from_logits=from_logits, higher_is_better=True)

    def compute(self) -> MetricResult:
        denom = 2 * self.tp + self.fp + self.fn
        if denom == 0:
            return MetricResult.undefined(self.name, "no_positive_support", higher_is_better=True, valid_support=self.valid_support, total_support=self._total)
        return MetricResult.computed_scalar(
            self.name, (2 * self.tp) / denom, higher_is_better=True, valid_support=self.valid_support, total_support=self._total
        )


class BinaryMCC(BinaryConfusionMetric):
    def __init__(self, *, threshold: float = 0.5, from_logits: bool = True, name: str = "binary.mcc") -> None:
        super().__init__(name=name, threshold=threshold, from_logits=from_logits, higher_is_better=True)

    def compute(self) -> MetricResult:
        denom_sq = (self.tp + self.fp) * (self.tp + self.fn) * (self.tn + self.fp) * (self.tn + self.fn)
        if denom_sq == 0:
            return MetricResult.undefined(self.name, "zero_denominator", higher_is_better=True, valid_support=self.valid_support, total_support=self._total)
        val = (self.tp * self.tn - self.fp * self.fn) / math.sqrt(denom_sq)
        return MetricResult.computed_scalar(
            self.name, val, higher_is_better=True, valid_support=self.valid_support, total_support=self._total
        )


class BinaryCohenKappa(BinaryConfusionMetric):
    def __init__(self, *, threshold: float = 0.5, from_logits: bool = True, name: str = "binary.cohen_kappa") -> None:
        super().__init__(name=name, threshold=threshold, from_logits=from_logits, higher_is_better=True)

    def compute(self) -> MetricResult:
        n = self.valid_support
        if n == 0:
            return MetricResult.undefined(self.name, "empty", higher_is_better=True)
        po = (self.tp + self.tn) / n
        pe = ((self.tp + self.fp) * (self.tp + self.fn) + (self.fn + self.tn) * (self.fp + self.tn)) / (n * n)
        if abs(1.0 - pe) < 1e-15:
            return MetricResult.undefined(self.name, "degenerate_expected_agreement", higher_is_better=True, valid_support=n, total_support=self._total)
        return MetricResult.computed_scalar(
            self.name, (po - pe) / (1.0 - pe), higher_is_better=True, valid_support=n, total_support=self._total
        )


def exact_binary_auroc(scores: np.ndarray, targets: np.ndarray) -> float | None:
    """Exact AUROC with proper tie grouping (identical to Forge evaluation/multilabel.py)."""
    n_pos = int(np.sum(targets == 1))
    n_neg = int(np.sum(targets == 0))
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(-scores, kind="mergesort")
    ordered_scores = scores[order]
    ordered_targets = targets[order]
    ends = np.flatnonzero(ordered_scores[1:] != ordered_scores[:-1])
    group_ends = np.concatenate([ends, np.array([ordered_scores.size - 1], dtype=np.int64)])
    cum_tp = np.cumsum(ordered_targets == 1)[group_ends]
    cum_fp = np.cumsum(ordered_targets == 0)[group_ends]
    tpr = np.concatenate([[0.0], cum_tp / n_pos])
    fpr = np.concatenate([[0.0], cum_fp / n_neg])
    return float(np.sum((fpr[1:] - fpr[:-1]) * 0.5 * (tpr[1:] + tpr[:-1])))


def exact_binary_average_precision(scores: np.ndarray, targets: np.ndarray) -> float | None:
    """Exact stepwise (non-trapezoidal) Average Precision with proper tie grouping."""
    n_pos = int(np.sum(targets == 1))
    if n_pos == 0:
        return None
    order = np.argsort(-scores, kind="mergesort")
    ordered_scores = scores[order]
    ordered_targets = targets[order]
    ends = np.flatnonzero(ordered_scores[1:] != ordered_scores[:-1])
    group_ends = np.concatenate([ends, np.array([ordered_scores.size - 1], dtype=np.int64)])
    cum_tp = np.cumsum(ordered_targets == 1)[group_ends]
    cum_total = group_ends + 1
    precision = cum_tp / cum_total
    recall = cum_tp / n_pos
    prev_recall = np.concatenate([[0.0], recall[:-1]])
    return float(np.sum((recall - prev_recall) * precision))


def exact_binary_pr_auc(scores: np.ndarray, targets: np.ndarray) -> float | None:
    """Exact trapezoidal area under the precision-recall curve (distinct from Average Precision)."""
    n_pos = int(np.sum(targets == 1))
    if n_pos == 0:
        return None
    order = np.argsort(-scores, kind="mergesort")
    ordered_scores = scores[order]
    ordered_targets = targets[order]
    ends = np.flatnonzero(ordered_scores[1:] != ordered_scores[:-1])
    group_ends = np.concatenate([ends, np.array([ordered_scores.size - 1], dtype=np.int64)])
    cum_tp = np.cumsum(ordered_targets == 1)[group_ends]
    cum_total = group_ends + 1
    precision = np.concatenate([[1.0], cum_tp / cum_total])
    recall = np.concatenate([[0.0], cum_tp / n_pos])
    return float(np.sum((recall[1:] - recall[:-1]) * 0.5 * (precision[1:] + precision[:-1])))


class _ExactBinaryCurveMetric(Metric):
    def __init__(self, *, name: str, from_logits: bool = True) -> None:
        super().__init__(name=name, higher_is_better=True)
        self.from_logits = bool(from_logits)
        self._scores: list[np.ndarray] = []
        self._targets: list[np.ndarray] = []
        self._total = 0

    def reset(self) -> None:
        self._scores.clear()
        self._targets.clear()
        self._total = 0

    def update(self, predictions: Any, targets: Any, *, mask: Any = None, **_: Any) -> None:
        probs, y, valid, total = _binary_scores(
            predictions, targets, mask=mask, from_logits=self.from_logits
        )
        self._total += total
        if valid > 0:
            self._scores.append(probs)
            self._targets.append(y)

    def state_dict(self) -> dict[str, Any]:
        if not self._scores:
            return {"scores": [], "targets": [], "total": self._total}
        return {
            "scores": np.concatenate(self._scores).tolist(),
            "targets": np.concatenate(self._targets).tolist(),
            "total": self._total,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.reset()
        self._total = int(state.get("total", 0))
        if state.get("scores"):
            self._scores.append(np.asarray(state["scores"], dtype=np.float64))
            self._targets.append(np.asarray(state["targets"], dtype=np.int64))

    def merge_distributed_state(self, states: Sequence[Mapping[str, Any]]) -> None:
        self.reset()
        for s in states:
            self._total += int(s.get("total", 0))
            if s.get("scores"):
                self._scores.append(np.asarray(s["scores"], dtype=np.float64))
                self._targets.append(np.asarray(s["targets"], dtype=np.int64))

    def _concat(self) -> tuple[np.ndarray, np.ndarray]:
        if not self._scores:
            return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.int64)
        return np.concatenate(self._scores), np.concatenate(self._targets)


class BinaryAUROC(_ExactBinaryCurveMetric):
    def __init__(self, *, from_logits: bool = True, name: str = "binary.auroc") -> None:
        super().__init__(name=name, from_logits=from_logits)

    def compute(self) -> MetricResult:
        s, y = self._concat()
        if s.size == 0:
            return MetricResult.undefined(self.name, "empty", higher_is_better=True)
        val = exact_binary_auroc(s, y)
        if val is None:
            return MetricResult.undefined(self.name, "single_class", higher_is_better=True, valid_support=int(s.size), total_support=self._total)
        return MetricResult.computed_scalar(self.name, val, higher_is_better=True, valid_support=int(s.size), total_support=self._total)


class BinaryAveragePrecision(_ExactBinaryCurveMetric):
    """Exact stepwise Average Precision (non-trapezoidal)."""

    def __init__(self, *, from_logits: bool = True, name: str = "binary.average_precision") -> None:
        super().__init__(name=name, from_logits=from_logits)

    def compute(self) -> MetricResult:
        s, y = self._concat()
        if s.size == 0:
            return MetricResult.undefined(self.name, "empty", higher_is_better=True)
        val = exact_binary_average_precision(s, y)
        if val is None:
            return MetricResult.undefined(self.name, "no_positive_targets", higher_is_better=True, valid_support=int(s.size), total_support=self._total)
        return MetricResult.computed_scalar(self.name, val, higher_is_better=True, valid_support=int(s.size), total_support=self._total)


class BinaryPRAUC(_ExactBinaryCurveMetric):
    """Exact trapezoidal area under the precision-recall curve (distinct from Average Precision)."""

    def __init__(self, *, from_logits: bool = True, name: str = "binary.pr_auc") -> None:
        super().__init__(name=name, from_logits=from_logits)

    def compute(self) -> MetricResult:
        s, y = self._concat()
        if s.size == 0:
            return MetricResult.undefined(self.name, "empty", higher_is_better=True)
        val = exact_binary_pr_auc(s, y)
        if val is None:
            return MetricResult.undefined(self.name, "no_positive_targets", higher_is_better=True, valid_support=int(s.size), total_support=self._total)
        return MetricResult.computed_scalar(self.name, val, higher_is_better=True, valid_support=int(s.size), total_support=self._total)


class _StreamingBinaryCurveMetric(Metric):
    """Fixed-memory histogram binary curve metric (16 * num_bins bytes, migrated from Forge).

    Explicit ``from_logits`` avoids per-batch auto-detection drift.
    """

    def __init__(
        self,
        *,
        name: str,
        num_bins: int = 4096,
        from_logits: bool = True,
    ) -> None:
        super().__init__(name=name, higher_is_better=True)
        if num_bins < 2:
            raise ContractError("num_bins must be >= 2")
        self.num_bins = int(num_bins)
        self.from_logits = bool(from_logits)
        self._pos = np.zeros(self.num_bins, dtype=np.int64)
        self._neg = np.zeros(self.num_bins, dtype=np.int64)
        self._total = 0
        self._synchronized = False

    def reset(self) -> None:
        self._pos.fill(0)
        self._neg.fill(0)
        self._total = 0
        self._synchronized = False

    def update(self, predictions: Any, targets: Any, *, mask: Any = None, **_: Any) -> None:
        if self._synchronized:
            raise ContractError("Cannot update synchronized streaming metric before reset()", code="METRIC_SYNCHRONIZED")
        probs, y, valid, total = _binary_scores(
            predictions, targets, mask=mask, from_logits=self.from_logits
        )
        # Atomic: validation above succeeded before mutating state
        self._total += total
        if valid == 0:
            return
        bins = np.clip((probs * (self.num_bins - 1) + 0.5).astype(np.int64), 0, self.num_bins - 1)
        pos_bins = bins[y == 1]
        neg_bins = bins[y == 0]
        if pos_bins.size > 0:
            self._pos += np.bincount(pos_bins, minlength=self.num_bins)
        if neg_bins.size > 0:
            self._neg += np.bincount(neg_bins, minlength=self.num_bins)

    def state_dict(self) -> dict[str, Any]:
        return {
            "num_bins": self.num_bins,
            "pos": self._pos.tolist(),
            "neg": self._neg.tolist(),
            "total": self._total,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if int(state["num_bins"]) != self.num_bins:
            raise ContractError("Histogram num_bins mismatch in state_dict")
        pos = np.asarray(state["pos"], dtype=np.int64)
        neg = np.asarray(state["neg"], dtype=np.int64)
        if pos.shape != (self.num_bins,) or neg.shape != (self.num_bins,) or np.any(pos < 0) or np.any(neg < 0):
            raise ContractError("Invalid histogram counts in state_dict")
        self._pos = pos.copy()
        self._neg = neg.copy()
        self._total = int(state.get("total", int(pos.sum() + neg.sum())))
        self._synchronized = False

    def merge_distributed_state(self, states: Sequence[Mapping[str, Any]]) -> None:
        if self._synchronized:
            raise ContractError("Cannot merge into already synchronized metric before reset()", code="METRIC_SYNCHRONIZED")
        acc_pos = np.zeros(self.num_bins, dtype=np.int64)
        acc_neg = np.zeros(self.num_bins, dtype=np.int64)
        acc_total = 0
        for s in states:
            if int(s["num_bins"]) != self.num_bins:
                raise ContractError("Histogram num_bins mismatch during distributed merge")
            p = np.asarray(s["pos"], dtype=np.int64)
            n = np.asarray(s["neg"], dtype=np.int64)
            if p.shape != (self.num_bins,) or n.shape != (self.num_bins,) or np.any(p < 0) or np.any(n < 0):
                raise ContractError("Invalid histogram state during distributed merge")
            acc_pos += p
            acc_neg += n
            acc_total += int(s.get("total", 0))
        self._pos = acc_pos
        self._neg = acc_neg
        self._total = acc_total
        self._synchronized = True


class StreamingBinaryAUROC(_StreamingBinaryCurveMetric):
    """Fixed-memory histogram AUROC with exact Mann-Whitney 0.5 in-bin tie credit."""

    def __init__(self, *, num_bins: int = 4096, from_logits: bool = True, name: str = "binary.streaming_auroc") -> None:
        super().__init__(name=name, num_bins=num_bins, from_logits=from_logits)

    def compute(self) -> MetricResult:
        n_pos = int(self._pos.sum())
        n_neg = int(self._neg.sum())
        valid = n_pos + n_neg
        if valid == 0:
            return MetricResult.undefined(self.name, "empty", higher_is_better=True)
        if n_pos == 0 or n_neg == 0:
            return MetricResult.undefined(self.name, "single_class", higher_is_better=True, valid_support=valid, total_support=self._total)
        # Negatives strictly below each bin + 0.5 * in-bin ties
        neg_below = np.cumsum(self._neg) - self._neg
        concordant = np.sum(self._pos * (neg_below + 0.5 * self._neg))
        val = float(concordant / (n_pos * n_neg))
        return MetricResult.computed_scalar(
            self.name,
            val,
            higher_is_better=True,
            valid_support=valid,
            total_support=self._total,
            metadata={"approximate": True, "num_bins": self.num_bins, "memory_bytes": 16 * self.num_bins},
        )


class StreamingBinaryAveragePrecision(_StreamingBinaryCurveMetric):
    """Fixed-memory histogram stepwise Average Precision (non-trapezoidal)."""

    def __init__(
        self,
        *,
        num_bins: int = 4096,
        from_logits: bool = True,
        name: str = "binary.streaming_average_precision",
    ) -> None:
        super().__init__(name=name, num_bins=num_bins, from_logits=from_logits)

    def compute(self) -> MetricResult:
        n_pos = int(self._pos.sum())
        n_neg = int(self._neg.sum())
        valid = n_pos + n_neg
        if valid == 0:
            return MetricResult.undefined(self.name, "empty", higher_is_better=True)
        if n_pos == 0:
            return MetricResult.undefined(self.name, "no_positive_targets", higher_is_better=True, valid_support=valid, total_support=self._total)
        pos_desc = self._pos[::-1]
        neg_desc = self._neg[::-1]
        cum_pos = np.cumsum(pos_desc)
        cum_all = cum_pos + np.cumsum(neg_desc)
        nz = pos_desc > 0
        precision = cum_pos[nz] / cum_all[nz]
        recall_inc = pos_desc[nz] / n_pos
        val = float(np.sum(precision * recall_inc))
        return MetricResult.computed_scalar(
            self.name,
            val,
            higher_is_better=True,
            valid_support=valid,
            total_support=self._total,
            metadata={"approximate": True, "num_bins": self.num_bins, "memory_bytes": 16 * self.num_bins},
        )
