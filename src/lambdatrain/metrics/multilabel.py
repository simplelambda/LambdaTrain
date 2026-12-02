"""Multilabel classification metrics and exact masked evaluation (migrated from Forge)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from lambdatrain.core.errors import ContractError
from lambdatrain.core.types import MetricStatus
from lambdatrain.metrics.base import Metric, MetricResult, sigmoid_np, to_numpy
from lambdatrain.metrics.binary import exact_binary_auroc, exact_binary_average_precision


def multilabel_metrics(
    targets: Any,
    scores: Any,
    *,
    mask: Any = None,
    threshold: float = 0.5,
    from_logits: bool = False,
    label_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Exact masked multilabel evaluation over [N, C] targets and scores (migrated from Forge).

    Masked entries may hold NaN or sentinel values without contaminating metrics.
    """
    y = to_numpy(targets).astype(np.float64)
    s = to_numpy(scores).astype(np.float64)
    if y.ndim != 2 or s.shape != y.shape:
        raise ContractError(f"Expected matching 2D [N, C] arrays, got targets {y.shape} and scores {s.shape}")
    n_samples, n_labels = y.shape
    if mask is None:
        m = np.ones((n_samples, n_labels), dtype=bool)
    else:
        m = to_numpy(mask).astype(bool)
        if m.shape != y.shape:
            raise ContractError(f"Mask shape {m.shape} != targets shape {y.shape}")

    probs = sigmoid_np(s) if from_logits else s
    if np.any(m):
        if not np.all(np.isfinite(probs[m])):
            raise ContractError("Observed scores contain non-finite values")
        if not np.all(np.isin(y[m], (0.0, 1.0))):
            raise ContractError("Observed multilabel targets must be in {0, 1}")

    names = list(label_names) if label_names is not None else [f"label_{i}" for i in range(n_labels)]
    if len(names) != n_labels:
        raise ContractError("label_names length must match number of columns")

    per_label: dict[str, dict[str, Any]] = {}
    aurocs: list[float] = []
    aps: list[float] = []
    f1s: list[float] = []

    tp_tot = fp_tot = fn_tot = tn_tot = 0
    for c, lname in enumerate(names):
        mc = m[:, c]
        yc = y[mc, c].astype(np.int64)
        pc = probs[mc, c]
        pred = pc >= threshold
        tp = int(np.sum(pred & (yc == 1)))
        fp = int(np.sum(pred & (yc == 0)))
        fn = int(np.sum((~pred) & (yc == 1)))
        tn = int(np.sum((~pred) & (yc == 0)))
        tp_tot += tp
        fp_tot += fp
        fn_tot += fn
        tn_tot += tn

        auroc = exact_binary_auroc(pc, yc) if yc.size > 0 else None
        ap = exact_binary_average_precision(pc, yc) if yc.size > 0 else None
        f1 = (2.0 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else None
        if auroc is not None:
            aurocs.append(auroc)
        if ap is not None:
            aps.append(ap)
        if f1 is not None:
            f1s.append(f1)
        per_label[lname] = {
            "support": int(yc.size),
            "positives": int(yc.sum()),
            "auroc": auroc,
            "average_precision": ap,
            "f1": f1,
        }

    # Exact match ratio over fully observed samples only
    fully_obs = np.all(m, axis=1)
    if np.any(fully_obs):
        exact_match = float(np.mean(np.all((probs[fully_obs] >= threshold) == (y[fully_obs] == 1), axis=1)))
    else:
        exact_match = None

    observed_total = tp_tot + fp_tot + fn_tot + tn_tot
    hamming = float((fp_tot + fn_tot) / observed_total) if observed_total > 0 else None
    micro_f1 = float(2.0 * tp_tot / (2 * tp_tot + fp_tot + fn_tot)) if (2 * tp_tot + fp_tot + fn_tot) > 0 else None

    return {
        "per_label": per_label,
        "macro_auroc": {"value": float(np.mean(aurocs)) if aurocs else None, "labels": len(aurocs)},
        "macro_average_precision": {"value": float(np.mean(aps)) if aps else None, "labels": len(aps)},
        "macro_f1": {"value": float(np.mean(f1s)) if f1s else None, "labels": len(f1s)},
        "micro_f1": micro_f1,
        "hamming_loss": hamming,
        "exact_match_ratio": exact_match,
        "observed_entries": observed_total,
        "fully_observed_samples": int(fully_obs.sum()),
    }


class _MultilabelBase(Metric):
    def __init__(self, *, name: str, threshold: float = 0.5, from_logits: bool = True, higher_is_better: bool = True) -> None:
        super().__init__(name=name, higher_is_better=higher_is_better)
        self.threshold = float(threshold)
        self.from_logits = bool(from_logits)
        self._preds: list[np.ndarray] = []
        self._targets: list[np.ndarray] = []
        self._masks: list[np.ndarray] = []

    def reset(self) -> None:
        self._preds.clear()
        self._targets.clear()
        self._masks.clear()

    def update(self, predictions: Any, targets: Any, *, mask: Any = None, **_: Any) -> None:
        p = to_numpy(predictions).astype(np.float64)
        t = to_numpy(targets).astype(np.float64)
        m = np.ones_like(t, dtype=bool) if mask is None else to_numpy(mask).astype(bool)
        self._preds.append(p)
        self._targets.append(t)
        self._masks.append(m)

    def _report(self) -> dict[str, Any] | None:
        if not self._preds:
            return None
        return multilabel_metrics(
            np.concatenate(self._targets, axis=0),
            np.concatenate(self._preds, axis=0),
            mask=np.concatenate(self._masks, axis=0),
            threshold=self.threshold,
            from_logits=self.from_logits,
        )


class MultilabelHammingLoss(_MultilabelBase):
    def __init__(self, *, threshold: float = 0.5, from_logits: bool = True, name: str = "multilabel.hamming_loss") -> None:
        super().__init__(name=name, threshold=threshold, from_logits=from_logits, higher_is_better=False)

    def compute(self) -> MetricResult:
        rep = self._report()
        if rep is None or rep["hamming_loss"] is None:
            return MetricResult.undefined(self.name, "empty", higher_is_better=False)
        return MetricResult.computed_scalar(self.name, rep["hamming_loss"], higher_is_better=False, valid_support=rep["observed_entries"], total_support=rep["observed_entries"])


class MultilabelSubsetAccuracy(_MultilabelBase):
    def __init__(self, *, threshold: float = 0.5, from_logits: bool = True, name: str = "multilabel.subset_accuracy") -> None:
        super().__init__(name=name, threshold=threshold, from_logits=from_logits, higher_is_better=True)

    def compute(self) -> MetricResult:
        rep = self._report()
        if rep is None or rep["exact_match_ratio"] is None:
            return MetricResult.undefined(self.name, "no_fully_observed_samples", higher_is_better=True)
        return MetricResult.computed_scalar(self.name, rep["exact_match_ratio"], higher_is_better=True, valid_support=rep["fully_observed_samples"], total_support=rep["fully_observed_samples"])


class MultilabelF1(_MultilabelBase):
    def __init__(self, *, average: str = "macro", threshold: float = 0.5, from_logits: bool = True, name: str = "multilabel.f1") -> None:
        super().__init__(name=name, threshold=threshold, from_logits=from_logits, higher_is_better=True)
        self.average = average

    def compute(self) -> MetricResult:
        rep = self._report()
        if rep is None:
            return MetricResult.undefined(self.name, "empty", higher_is_better=True)
        if self.average == "micro":
            val = rep["micro_f1"]
        elif self.average == "none":
            vals = {k: v["f1"] for k, v in rep["per_label"].items()}
            return MetricResult(name=self.name, status=MetricStatus.COMPUTED, value=vals, scalar=None, higher_is_better=True, valid_support=rep["observed_entries"], aggregation="per_label")
        else:
            val = rep["macro_f1"]["value"]
        if val is None:
            return MetricResult.undefined(self.name, "undefined", higher_is_better=True)
        return MetricResult.computed_scalar(self.name, val, higher_is_better=True, valid_support=rep["observed_entries"], aggregation=self.average)


class MultilabelAveragePrecision(_MultilabelBase):
    def __init__(self, *, average: str = "macro", from_logits: bool = True, name: str = "multilabel.average_precision") -> None:
        super().__init__(name=name, threshold=0.5, from_logits=from_logits, higher_is_better=True)
        self.average = average

    def compute(self) -> MetricResult:
        rep = self._report()
        if rep is None:
            return MetricResult.undefined(self.name, "empty", higher_is_better=True)
        if self.average == "none":
            vals = {k: v["average_precision"] for k, v in rep["per_label"].items()}
            return MetricResult(name=self.name, status=MetricStatus.COMPUTED, value=vals, scalar=None, higher_is_better=True, valid_support=rep["observed_entries"], aggregation="per_label")
        val = rep["macro_average_precision"]["value"]
        if val is None:
            return MetricResult.undefined(self.name, "undefined", higher_is_better=True)
        return MetricResult.computed_scalar(self.name, val, higher_is_better=True, valid_support=rep["observed_entries"], aggregation="macro")
