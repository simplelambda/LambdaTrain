"""Segmentation and dense prediction metrics (Dice and IoU)."""

from __future__ import annotations

from typing import Any

import numpy as np

from lambdatrain.metrics.base import Metric, MetricResult, apply_mask_1d, sigmoid_np, to_numpy


class _BinaryOverlapMetric(Metric):
    def __init__(self, *, name: str, threshold: float = 0.5, from_logits: bool = True) -> None:
        super().__init__(name=name, higher_is_better=True)
        self.threshold = float(threshold)
        self.from_logits = bool(from_logits)
        self._tp = 0
        self._fp = 0
        self._fn = 0
        self._valid = 0
        self._total = 0

    def reset(self) -> None:
        self._tp = self._fp = self._fn = self._valid = self._total = 0

    def update(self, predictions: Any, targets: Any, *, mask: Any = None, **_: Any) -> None:
        p_raw = to_numpy(predictions).astype(np.float64)
        t_raw = to_numpy(targets).astype(np.float64)
        p, t, valid, total = apply_mask_1d(p_raw, t_raw, None if mask is None else to_numpy(mask))
        self._total += total
        self._valid += valid
        if valid == 0:
            return
        probs = sigmoid_np(p) if self.from_logits else p
        pred = probs >= self.threshold
        true = t >= 0.5
        self._tp += int(np.sum(pred & true))
        self._fp += int(np.sum(pred & ~true))
        self._fn += int(np.sum(~pred & true))


class SegmentationDice(_BinaryOverlapMetric):
    def __init__(self, *, threshold: float = 0.5, from_logits: bool = True, name: str = "segmentation.dice") -> None:
        super().__init__(name=name, threshold=threshold, from_logits=from_logits)

    def compute(self) -> MetricResult:
        denom = 2 * self._tp + self._fp + self._fn
        if self._valid == 0:
            return MetricResult.undefined(self.name, "empty", higher_is_better=True)
        if denom == 0:
            return MetricResult.undefined(self.name, "no_positive_support", higher_is_better=True, valid_support=self._valid, total_support=self._total)
        return MetricResult.computed_scalar(self.name, (2.0 * self._tp) / denom, higher_is_better=True, valid_support=self._valid, total_support=self._total)


class SegmentationIoU(_BinaryOverlapMetric):
    def __init__(self, *, threshold: float = 0.5, from_logits: bool = True, name: str = "segmentation.iou") -> None:
        super().__init__(name=name, threshold=threshold, from_logits=from_logits)

    def compute(self) -> MetricResult:
        denom = self._tp + self._fp + self._fn
        if self._valid == 0:
            return MetricResult.undefined(self.name, "empty", higher_is_better=True)
        if denom == 0:
            return MetricResult.undefined(self.name, "no_positive_support", higher_is_better=True, valid_support=self._valid, total_support=self._total)
        return MetricResult.computed_scalar(self.name, self._tp / denom, higher_is_better=True, valid_support=self._valid, total_support=self._total)
