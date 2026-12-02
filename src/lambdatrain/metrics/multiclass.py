"""Multiclass classification metrics: confusion, top-k, exact OvR curves, and streaming."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from enum import Enum
from typing import Any

import numpy as np

from lambdatrain.core.errors import ContractError
from lambdatrain.core.types import MetricStatus
from lambdatrain.metrics.base import Metric, MetricResult, softmax_np, to_numpy
from lambdatrain.metrics.binary import exact_binary_auroc, exact_binary_average_precision


class MulticlassCurveAverage(str, Enum):
    MACRO = "macro"
    WEIGHTED = "weighted"
    MICRO = "micro"


class UndefinedClassPolicy(str, Enum):
    IGNORE = "ignore"
    NAN = "nan"
    ZERO = "zero"


def _multiclass_probs_and_targets(
    predictions: Any,
    targets: Any,
    *,
    num_classes: int,
    mask: Any = None,
    from_logits: bool = True,
    probability_tolerance: float = 1e-3,
    validate_probability_sum: bool = True,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    p = to_numpy(predictions).astype(np.float64)
    t = to_numpy(targets).astype(np.int64).reshape(-1)
    if p.ndim == 1:
        raise ContractError("Multiclass predictions must be 2D [N, C] logits/probabilities")
    p = p.reshape(-1, p.shape[-1])
    if p.shape[1] != num_classes:
        raise ContractError(f"Expected {num_classes} classes, got predictions with shape {p.shape}")
    if p.shape[0] != t.shape[0]:
        raise ContractError(f"Predictions count ({p.shape[0]}) != targets count ({t.shape[0]})")
    total = int(t.shape[0])
    if mask is not None:
        m = to_numpy(mask).astype(bool).reshape(-1)
        if m.shape[0] != total:
            raise ContractError("Mask length mismatch")
        p = p[m]
        t = t[m]
    valid = int(t.shape[0])
    if valid > 0:
        if not np.all(np.isfinite(p)):
            raise ContractError("Predictions contain non-finite values")
        if int(t.min()) < 0 or int(t.max()) >= num_classes:
            raise ContractError(f"Multiclass targets must be in [0, {num_classes - 1}]")
        if from_logits:
            probs = softmax_np(p, axis=-1)
        else:
            if np.any(p < -probability_tolerance) or np.any(p > 1.0 + probability_tolerance):
                raise ContractError("Probabilities outside [0, 1] when from_logits=False")
            if validate_probability_sum and np.any(np.abs(p.sum(axis=-1) - 1.0) > probability_tolerance):
                raise ContractError("Multiclass probability rows must sum to 1.0")
            probs = np.clip(p, 0.0, 1.0)
    else:
        probs = p
    return probs, t, valid, total


class _MulticlassConfusionBase(Metric):
    def __init__(self, *, num_classes: int, name: str, higher_is_better: bool | None = True) -> None:
        super().__init__(name=name, higher_is_better=higher_is_better)
        if num_classes < 2:
            raise ContractError("num_classes must be >= 2")
        self.num_classes = int(num_classes)
        self._cm = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)
        self._total = 0

    def reset(self) -> None:
        self._cm.fill(0)
        self._total = 0

    def update(self, predictions: Any, targets: Any, *, mask: Any = None, **_: Any) -> None:
        p = to_numpy(predictions)
        t = to_numpy(targets).astype(np.int64).reshape(-1)
        if p.ndim >= 2 and p.shape[-1] == self.num_classes:
            pred_cls = np.argmax(p.reshape(-1, self.num_classes), axis=-1)
        else:
            pred_cls = p.astype(np.int64).reshape(-1)
        if pred_cls.shape[0] != t.shape[0]:
            raise ContractError("Predictions and targets length mismatch")
        self._total += int(t.shape[0])
        if mask is not None:
            m = to_numpy(mask).astype(bool).reshape(-1)
            pred_cls = pred_cls[m]
            t = t[m]
        if t.size == 0:
            return
        if int(t.min()) < 0 or int(t.max()) >= self.num_classes:
            raise ContractError(f"Targets out of range [0, {self.num_classes - 1}]")
        idx = t * self.num_classes + pred_cls
        counts = np.bincount(idx, minlength=self.num_classes * self.num_classes)
        self._cm += counts.reshape(self.num_classes, self.num_classes)

    def state_dict(self) -> dict[str, Any]:
        return {"cm": self._cm.tolist(), "total": self._total}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self._cm = np.asarray(state["cm"], dtype=np.int64)
        self._total = int(state.get("total", int(self._cm.sum())))

    def merge_distributed_state(self, states: Sequence[Mapping[str, Any]]) -> None:
        self._cm = sum((np.asarray(s["cm"], dtype=np.int64) for s in states), np.zeros_like(self._cm))
        self._total = sum(int(s.get("total", 0)) for s in states)


class MulticlassConfusionMatrix(_MulticlassConfusionBase):
    def __init__(self, *, num_classes: int, name: str = "multiclass.confusion_matrix") -> None:
        super().__init__(num_classes=num_classes, name=name, higher_is_better=None)

    def compute(self) -> MetricResult:
        valid = int(self._cm.sum())
        if valid == 0:
            return MetricResult.undefined(self.name, "empty", higher_is_better=None)
        return MetricResult(
            name=self.name,
            status=MetricStatus.COMPUTED,
            value=self._cm.copy(),
            scalar=None,
            higher_is_better=None,
            valid_support=valid,
            total_support=self._total,
        )


class MulticlassAccuracy(_MulticlassConfusionBase):
    def __init__(self, *, num_classes: int, name: str = "multiclass.accuracy") -> None:
        super().__init__(num_classes=num_classes, name=name, higher_is_better=True)

    def compute(self) -> MetricResult:
        valid = int(self._cm.sum())
        if valid == 0:
            return MetricResult.undefined(self.name, "empty", higher_is_better=True)
        return MetricResult.computed_scalar(
            self.name, float(np.trace(self._cm) / valid), higher_is_better=True, valid_support=valid, total_support=self._total
        )


class MulticlassBalancedAccuracy(_MulticlassConfusionBase):
    def __init__(self, *, num_classes: int, name: str = "multiclass.balanced_accuracy") -> None:
        super().__init__(num_classes=num_classes, name=name, higher_is_better=True)

    def compute(self) -> MetricResult:
        valid = int(self._cm.sum())
        if valid == 0:
            return MetricResult.undefined(self.name, "empty", higher_is_better=True)
        support = self._cm.sum(axis=1)
        present = support > 0
        recalls = np.diag(self._cm)[present] / support[present]
        return MetricResult.computed_scalar(
            self.name, float(recalls.mean()), higher_is_better=True, valid_support=valid, total_support=self._total
        )


class _MulticlassPRF(_MulticlassConfusionBase):
    def __init__(self, *, num_classes: int, average: str = "macro", name: str) -> None:
        super().__init__(num_classes=num_classes, name=name, higher_is_better=True)
        if average not in {"macro", "micro", "weighted", "none"}:
            raise ContractError(f"Unsupported average={average!r}")
        self.average = average

    def _aggregate_class_scores(self, per_class: np.ndarray, defined: np.ndarray) -> MetricResult:
        valid = int(self._cm.sum())
        if valid == 0:
            return MetricResult.undefined(self.name, "empty", higher_is_better=True)
        if self.average == "none":
            return MetricResult(
                name=self.name,
                status=MetricStatus.COMPUTED,
                value=per_class.tolist(),
                scalar=None,
                higher_is_better=True,
                valid_support=valid,
                total_support=self._total,
                aggregation="per_class",
            )
        if self.average == "micro":
            acc = float(np.trace(self._cm) / valid)
            return MetricResult.computed_scalar(self.name, acc, higher_is_better=True, valid_support=valid, total_support=self._total, aggregation="micro")
        if not np.any(defined):
            return MetricResult.undefined(self.name, "no_defined_classes", higher_is_better=True, valid_support=valid, total_support=self._total)
        if self.average == "macro":
            val = float(per_class[defined].mean())
        else:
            weights = self._cm.sum(axis=1)[defined]
            val = float(np.sum(per_class[defined] * weights) / np.sum(weights))
        return MetricResult.computed_scalar(
            self.name, val, higher_is_better=True, valid_support=valid, total_support=self._total, aggregation=self.average
        )


class MulticlassPrecision(_MulticlassPRF):
    def __init__(self, *, num_classes: int, average: str = "macro", name: str = "multiclass.precision") -> None:
        super().__init__(num_classes=num_classes, average=average, name=name)

    def compute(self) -> MetricResult:
        tp = np.diag(self._cm).astype(np.float64)
        pred_pos = self._cm.sum(axis=0).astype(np.float64)
        defined = pred_pos > 0
        per_cls = np.where(defined, tp / np.where(defined, pred_pos, 1.0), 0.0)
        return self._aggregate_class_scores(per_cls, defined)


class MulticlassRecall(_MulticlassPRF):
    def __init__(self, *, num_classes: int, average: str = "macro", name: str = "multiclass.recall") -> None:
        super().__init__(num_classes=num_classes, average=average, name=name)

    def compute(self) -> MetricResult:
        tp = np.diag(self._cm).astype(np.float64)
        true_pos = self._cm.sum(axis=1).astype(np.float64)
        defined = true_pos > 0
        per_cls = np.where(defined, tp / np.where(defined, true_pos, 1.0), 0.0)
        return self._aggregate_class_scores(per_cls, defined)


class MulticlassF1(_MulticlassPRF):
    def __init__(self, *, num_classes: int, average: str = "macro", name: str = "multiclass.f1") -> None:
        super().__init__(num_classes=num_classes, average=average, name=name)

    def compute(self) -> MetricResult:
        tp = np.diag(self._cm).astype(np.float64)
        denom = (self._cm.sum(axis=0) + self._cm.sum(axis=1)).astype(np.float64)
        defined = denom > 0
        per_cls = np.where(defined, 2.0 * tp / np.where(defined, denom, 1.0), 0.0)
        return self._aggregate_class_scores(per_cls, defined)


class MulticlassTopKAccuracy(Metric):
    def __init__(self, *, num_classes: int, k: int = 5, name: str = "multiclass.top_k_accuracy") -> None:
        super().__init__(name=name, higher_is_better=True)
        if k < 1 or k > num_classes:
            raise ContractError(f"k={k} must be in [1, {num_classes}]")
        self.num_classes = int(num_classes)
        self.k = int(k)
        self._hits = 0
        self._valid = 0
        self._total = 0

    def reset(self) -> None:
        self._hits = self._valid = self._total = 0

    def update(self, predictions: Any, targets: Any, *, mask: Any = None, **_: Any) -> None:
        p = to_numpy(predictions).reshape(-1, self.num_classes)
        t = to_numpy(targets).astype(np.int64).reshape(-1)
        self._total += int(t.shape[0])
        if mask is not None:
            m = to_numpy(mask).astype(bool).reshape(-1)
            p = p[m]
            t = t[m]
        if t.size == 0:
            return
        topk = np.argpartition(-p, kth=self.k - 1, axis=-1)[:, : self.k]
        hits = np.any(topk == t[:, None], axis=-1)
        self._hits += int(hits.sum())
        self._valid += int(t.size)

    def compute(self) -> MetricResult:
        if self._valid == 0:
            return MetricResult.undefined(self.name, "empty", higher_is_better=True)
        return MetricResult.computed_scalar(
            self.name, self._hits / self._valid, higher_is_better=True, valid_support=self._valid, total_support=self._total
        )


class _ExactMulticlassCurveMetric(Metric):
    def __init__(
        self,
        *,
        num_classes: int,
        average: MulticlassCurveAverage | str = MulticlassCurveAverage.MACRO,
        undefined_class_policy: UndefinedClassPolicy | str = UndefinedClassPolicy.IGNORE,
        from_logits: bool = True,
        name: str,
    ) -> None:
        super().__init__(name=name, higher_is_better=True)
        self.num_classes = int(num_classes)
        self.average = MulticlassCurveAverage(average)
        self.undefined_policy = UndefinedClassPolicy(undefined_class_policy)
        self.from_logits = bool(from_logits)
        self._probs: list[np.ndarray] = []
        self._targets: list[np.ndarray] = []
        self._total = 0

    def reset(self) -> None:
        self._probs.clear()
        self._targets.clear()
        self._total = 0

    def update(self, predictions: Any, targets: Any, *, mask: Any = None, **_: Any) -> None:
        probs, y, valid, total = _multiclass_probs_and_targets(
            predictions, targets, num_classes=self.num_classes, mask=mask, from_logits=self.from_logits
        )
        self._total += total
        if valid > 0:
            self._probs.append(probs)
            self._targets.append(y)

    def _compute_curve(self, binary_fn: Any) -> MetricResult:
        if not self._probs:
            return MetricResult.undefined(self.name, "empty", higher_is_better=True)
        probs = np.concatenate(self._probs, axis=0)
        y = np.concatenate(self._targets, axis=0)
        valid = int(y.size)
        if self.average == MulticlassCurveAverage.MICRO:
            y_oh = np.eye(self.num_classes, dtype=np.int64)[y].reshape(-1)
            val = binary_fn(probs.reshape(-1), y_oh)
            if val is None:
                return MetricResult.undefined(self.name, "single_class", higher_is_better=True, valid_support=valid, total_support=self._total)
            return MetricResult.computed_scalar(self.name, val, higher_is_better=True, valid_support=valid, total_support=self._total, aggregation="micro")

        per_cls: list[float] = []
        weights: list[float] = []
        for c in range(self.num_classes):
            yc = (y == c).astype(np.int64)
            v = binary_fn(probs[:, c], yc)
            if v is None:
                if self.undefined_policy == UndefinedClassPolicy.NAN:
                    return MetricResult.undefined(self.name, f"undefined_class_{c}", higher_is_better=True, valid_support=valid, total_support=self._total)
                if self.undefined_policy == UndefinedClassPolicy.ZERO:
                    per_cls.append(0.0)
                    weights.append(float(yc.sum()))
                continue
            per_cls.append(v)
            weights.append(float(yc.sum()))

        if not per_cls:
            return MetricResult.undefined(self.name, "no_defined_classes", higher_is_better=True, valid_support=valid, total_support=self._total)
        if self.average == MulticlassCurveAverage.WEIGHTED:
            w_sum = sum(weights)
            val = float(sum(v * w for v, w in zip(per_cls, weights, strict=False)) / w_sum) if w_sum > 0 else float(np.mean(per_cls))
        else:
            val = float(np.mean(per_cls))
        return MetricResult.computed_scalar(
            self.name, val, higher_is_better=True, valid_support=valid, total_support=self._total, aggregation=self.average.value
        )


class MulticlassAUROC(_ExactMulticlassCurveMetric):
    def __init__(self, *, num_classes: int, average: str = "macro", undefined_class_policy: str = "ignore", from_logits: bool = True, name: str = "multiclass.auroc") -> None:
        super().__init__(num_classes=num_classes, average=average, undefined_class_policy=undefined_class_policy, from_logits=from_logits, name=name)

    def compute(self) -> MetricResult:
        return self._compute_curve(exact_binary_auroc)


class MulticlassAveragePrecision(_ExactMulticlassCurveMetric):
    def __init__(self, *, num_classes: int, average: str = "macro", undefined_class_policy: str = "ignore", from_logits: bool = True, name: str = "multiclass.average_precision") -> None:
        super().__init__(num_classes=num_classes, average=average, undefined_class_policy=undefined_class_policy, from_logits=from_logits, name=name)

    def compute(self) -> MetricResult:
        return self._compute_curve(exact_binary_average_precision)


class _StreamingMulticlassCurveMetric(Metric):
    """Fixed-memory one-vs-rest histogram multiclass curve metric (16 * C * B bytes)."""

    def __init__(
        self,
        *,
        num_classes: int,
        num_bins: int = 2048,
        average: MulticlassCurveAverage | str = MulticlassCurveAverage.MACRO,
        undefined_class_policy: UndefinedClassPolicy | str = UndefinedClassPolicy.IGNORE,
        from_logits: bool = True,
        name: str,
    ) -> None:
        super().__init__(name=name, higher_is_better=True)
        if num_classes < 2 or num_bins < 2:
            raise ContractError("num_classes and num_bins must be >= 2")
        self.num_classes = int(num_classes)
        self.num_bins = int(num_bins)
        self.average = MulticlassCurveAverage(average)
        self.undefined_policy = UndefinedClassPolicy(undefined_class_policy)
        self.from_logits = bool(from_logits)
        self._pos = np.zeros((self.num_classes, self.num_bins), dtype=np.int64)
        self._neg = np.zeros((self.num_classes, self.num_bins), dtype=np.int64)
        self._total = 0

    def reset(self) -> None:
        self._pos.fill(0)
        self._neg.fill(0)
        self._total = 0

    def update(self, predictions: Any, targets: Any, *, mask: Any = None, **_: Any) -> None:
        probs, y, valid, total = _multiclass_probs_and_targets(
            predictions, targets, num_classes=self.num_classes, mask=mask, from_logits=self.from_logits
        )
        self._total += total
        if valid == 0:
            return
        bins = np.clip((probs * (self.num_bins - 1) + 0.5).astype(np.int64), 0, self.num_bins - 1)
        for c in range(self.num_classes):
            is_pos = y == c
            if np.any(is_pos):
                self._pos[c] += np.bincount(bins[is_pos, c], minlength=self.num_bins)
            if np.any(~is_pos):
                self._neg[c] += np.bincount(bins[~is_pos, c], minlength=self.num_bins)

    def state_dict(self) -> dict[str, Any]:
        return {
            "num_classes": self.num_classes,
            "num_bins": self.num_bins,
            "pos": self._pos.tolist(),
            "neg": self._neg.tolist(),
            "total": self._total,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self._pos = np.asarray(state["pos"], dtype=np.int64)
        self._neg = np.asarray(state["neg"], dtype=np.int64)
        self._total = int(state.get("total", 0))

    def merge_distributed_state(self, states: Sequence[Mapping[str, Any]]) -> None:
        self._pos = sum((np.asarray(s["pos"], dtype=np.int64) for s in states), np.zeros_like(self._pos))
        self._neg = sum((np.asarray(s["neg"], dtype=np.int64) for s in states), np.zeros_like(self._neg))
        self._total = sum(int(s.get("total", 0)) for s in states)


class StreamingMulticlassAUROC(_StreamingMulticlassCurveMetric):
    def __init__(self, *, num_classes: int, num_bins: int = 2048, average: str = "macro", undefined_class_policy: str = "ignore", from_logits: bool = True, name: str = "multiclass.streaming_auroc") -> None:
        super().__init__(num_classes=num_classes, num_bins=num_bins, average=average, undefined_class_policy=undefined_class_policy, from_logits=from_logits, name=name)

    def compute(self) -> MetricResult:
        valid = int(self._pos.sum())
        if valid == 0:
            return MetricResult.undefined(self.name, "empty", higher_is_better=True)
        if self.average == MulticlassCurveAverage.MICRO:
            p = self._pos.sum(axis=0)
            n = self._neg.sum(axis=0)
            np_tot, nn_tot = int(p.sum()), int(n.sum())
            if np_tot == 0 or nn_tot == 0:
                return MetricResult.undefined(self.name, "single_class", higher_is_better=True, valid_support=valid, total_support=self._total)
            neg_below = np.cumsum(n) - n
            val = float(np.sum(p * (neg_below + 0.5 * n)) / (np_tot * nn_tot))
            return MetricResult.computed_scalar(self.name, val, higher_is_better=True, valid_support=valid, total_support=self._total, aggregation="micro", metadata={"approximate": True, "memory_bytes": 16 * self.num_classes * self.num_bins})

        vals, weights = [], []
        for c in range(self.num_classes):
            np_c, nn_c = int(self._pos[c].sum()), int(self._neg[c].sum())
            if np_c == 0 or nn_c == 0:
                if self.undefined_policy == UndefinedClassPolicy.NAN:
                    return MetricResult.undefined(self.name, f"undefined_class_{c}", higher_is_better=True, valid_support=valid, total_support=self._total)
                if self.undefined_policy == UndefinedClassPolicy.ZERO:
                    vals.append(0.0)
                    weights.append(float(np_c))
                continue
            neg_below = np.cumsum(self._neg[c]) - self._neg[c]
            vals.append(float(np.sum(self._pos[c] * (neg_below + 0.5 * self._neg[c])) / (np_c * nn_c)))
            weights.append(float(np_c))
        if not vals:
            return MetricResult.undefined(self.name, "no_defined_classes", higher_is_better=True, valid_support=valid, total_support=self._total)
        val = float(sum(v * w for v, w in zip(vals, weights, strict=False)) / sum(weights)) if self.average == MulticlassCurveAverage.WEIGHTED and sum(weights) > 0 else float(np.mean(vals))
        return MetricResult.computed_scalar(self.name, val, higher_is_better=True, valid_support=valid, total_support=self._total, aggregation=self.average.value, metadata={"approximate": True, "memory_bytes": 16 * self.num_classes * self.num_bins})


class StreamingMulticlassAveragePrecision(_StreamingMulticlassCurveMetric):
    def __init__(self, *, num_classes: int, num_bins: int = 2048, average: str = "macro", undefined_class_policy: str = "ignore", from_logits: bool = True, name: str = "multiclass.streaming_average_precision") -> None:
        super().__init__(num_classes=num_classes, num_bins=num_bins, average=average, undefined_class_policy=undefined_class_policy, from_logits=from_logits, name=name)

    def compute(self) -> MetricResult:
        valid = int(self._pos.sum())
        if valid == 0:
            return MetricResult.undefined(self.name, "empty", higher_is_better=True)

        def _ap_from_hist(p: np.ndarray, n: np.ndarray) -> float | None:
            np_tot = int(p.sum())
            if np_tot == 0:
                return None
            pd = p[::-1]
            nd = n[::-1]
            cp = np.cumsum(pd)
            ca = cp + np.cumsum(nd)
            nz = pd > 0
            return float(np.sum((cp[nz] / ca[nz]) * (pd[nz] / np_tot)))

        if self.average == MulticlassCurveAverage.MICRO:
            val = _ap_from_hist(self._pos.sum(axis=0), self._neg.sum(axis=0))
            if val is None:
                return MetricResult.undefined(self.name, "no_positive_targets", higher_is_better=True, valid_support=valid, total_support=self._total)
            return MetricResult.computed_scalar(self.name, val, higher_is_better=True, valid_support=valid, total_support=self._total, aggregation="micro", metadata={"approximate": True, "memory_bytes": 16 * self.num_classes * self.num_bins})

        vals, weights = [], []
        for c in range(self.num_classes):
            v = _ap_from_hist(self._pos[c], self._neg[c])
            np_c = int(self._pos[c].sum())
            if v is None:
                if self.undefined_policy == UndefinedClassPolicy.NAN:
                    return MetricResult.undefined(self.name, f"undefined_class_{c}", higher_is_better=True, valid_support=valid, total_support=self._total)
                if self.undefined_policy == UndefinedClassPolicy.ZERO:
                    vals.append(0.0)
                    weights.append(float(np_c))
                continue
            vals.append(v)
            weights.append(float(np_c))
        if not vals:
            return MetricResult.undefined(self.name, "no_defined_classes", higher_is_better=True, valid_support=valid, total_support=self._total)
        val = float(sum(v * w for v, w in zip(vals, weights, strict=False)) / sum(weights)) if self.average == MulticlassCurveAverage.WEIGHTED and sum(weights) > 0 else float(np.mean(vals))
        return MetricResult.computed_scalar(self.name, val, higher_is_better=True, valid_support=valid, total_support=self._total, aggregation=self.average.value, metadata={"approximate": True, "memory_bytes": 16 * self.num_classes * self.num_bins})
