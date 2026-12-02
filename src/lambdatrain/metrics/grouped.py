"""Grouped metric aggregation (per-group, macro, weighted, worst-group) and group diagnostics."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from lambdatrain.core.errors import ContractError
from lambdatrain.core.types import MetricStatus
from lambdatrain.metrics.base import AggregationMode, Metric, MetricResult, to_numpy


class GroupedMetric(Metric):
    """Wrap any Metric factory to compute scientifically explicit grouped aggregations.

    Preserves global group identities across batches (never confuses local batch indices
    with global group IDs), reports valid vs excluded groups and undefined reasons.
    """

    def __init__(
        self,
        *,
        name: str,
        metric_factory: Callable[[], Metric],
        aggregation: AggregationMode | str = AggregationMode.MACRO_GROUP,
        higher_is_better: bool | None = None,
    ) -> None:
        agg = AggregationMode(aggregation)
        if agg not in {
            AggregationMode.PER_GROUP,
            AggregationMode.MACRO_GROUP,
            AggregationMode.WEIGHTED_GROUP,
            AggregationMode.WORST_GROUP,
            AggregationMode.PER_SAMPLE,
        }:
            raise ContractError(f"Unsupported grouped aggregation mode: {agg.value!r}")
        probe = metric_factory()
        super().__init__(
            name=name,
            higher_is_better=probe.higher_is_better if higher_is_better is None else higher_is_better,
        )
        self._factory = metric_factory
        self.aggregation = agg
        self._group_metrics: dict[Any, Metric] = {}
        self._group_counts: dict[Any, int] = {}

    def reset(self) -> None:
        self._group_metrics.clear()
        self._group_counts.clear()

    def update(
        self,
        predictions: Any,
        targets: Any,
        *,
        group_ids: Any,
        mask: Any = None,
        **extra: Any,
    ) -> None:
        if group_ids is None:
            raise ContractError("GroupedMetric requires explicit 'group_ids'")
        g_arr = to_numpy(group_ids) if not isinstance(group_ids, (list, tuple)) else np.asarray(group_ids, dtype=object)
        g_flat = g_arr.reshape(-1)
        p_arr = to_numpy(predictions)
        t_arr = to_numpy(targets)
        m_arr = None if mask is None else to_numpy(mask)
        if p_arr.shape[0] != g_flat.shape[0] or t_arr.shape[0] != g_flat.shape[0]:
            raise ContractError(
                f"group_ids length ({g_flat.shape[0]}) must match predictions ({p_arr.shape[0]}) and targets ({t_arr.shape[0]})"
            )

        unique_groups: list[Any] = []
        seen: set[Any] = set()
        for g in g_flat.tolist():
            if g not in seen:
                seen.add(g)
                unique_groups.append(g)

        for g in unique_groups:
            idx = np.flatnonzero(g_flat == g)
            metric = self._group_metrics.get(g)
            if metric is None:
                metric = self._factory()
                self._group_metrics[g] = metric
                self._group_counts[g] = 0
            sub_mask = None if m_arr is None else m_arr[idx]
            metric.update(p_arr[idx], t_arr[idx], mask=sub_mask, **extra)
            self._group_counts[g] += int(idx.size)

    def compute(self) -> MetricResult:
        if not self._group_metrics:
            return MetricResult.undefined(self.name, "empty", higher_is_better=self.higher_is_better, aggregation=self.aggregation.value)

        per_group_values: dict[Any, float] = {}
        per_group_support: dict[Any, int] = {}
        excluded: dict[Any, str] = {}

        for g, m in self._group_metrics.items():
            res = m.compute()
            if res.status == MetricStatus.COMPUTED and res.scalar is not None:
                per_group_values[g] = res.scalar
                per_group_support[g] = res.valid_support
            else:
                excluded[g] = res.undefined_reason or res.status.value

        total_obs = sum(self._group_counts.values())
        valid_obs = sum(per_group_support.values())
        meta = {
            "valid_groups": len(per_group_values),
            "excluded_groups": len(excluded),
            "excluded_reasons": excluded,
            "per_group": per_group_values,
            "per_group_support": per_group_support,
        }

        if not per_group_values:
            return MetricResult.undefined(
                self.name,
                "no_defined_groups",
                higher_is_better=self.higher_is_better,
                valid_support=valid_obs,
                total_support=total_obs,
                aggregation=self.aggregation.value,
                metadata=meta,
            )

        if self.aggregation == AggregationMode.PER_GROUP:
            return MetricResult(
                name=self.name,
                status=MetricStatus.COMPUTED,
                value=per_group_values,
                scalar=None,
                higher_is_better=self.higher_is_better,
                valid_support=valid_obs,
                total_support=total_obs,
                aggregation=self.aggregation.value,
                metadata=meta,
            )

        vals = list(per_group_values.values())
        if self.aggregation in (AggregationMode.MACRO_GROUP, AggregationMode.PER_SAMPLE):
            agg_val = float(np.mean(vals))
        elif self.aggregation == AggregationMode.WEIGHTED_GROUP:
            weights = [per_group_support[g] for g in per_group_values]
            w_sum = sum(weights)
            agg_val = float(sum(per_group_values[g] * per_group_support[g] for g in per_group_values) / w_sum) if w_sum > 0 else float(np.mean(vals))
        else:  # WORST_GROUP
            agg_val = float(min(vals)) if (self.higher_is_better is not False) else float(max(vals))

        return MetricResult.computed_scalar(
            self.name,
            agg_val,
            higher_is_better=self.higher_is_better,
            valid_support=valid_obs,
            total_support=total_obs,
            aggregation=self.aggregation.value,
            metadata=meta,
        )


@dataclass(frozen=True)
class GroupAssignment:
    """Immutable external group assignment (migrated from Forge evaluation/groups.py)."""

    status: str  # "assigned" | "noise" | "weak" | "missing"
    group: Any = None
    strength: float | None = None

    def __post_init__(self) -> None:
        if self.status not in {"assigned", "noise", "weak", "missing"}:
            raise ContractError(f"Invalid GroupAssignment status: {self.status!r}")
        if self.status == "assigned" and self.group is None:
            raise ContractError("status='assigned' requires a non-None group identifier")


def group_diagnostics(
    assignments: Mapping[Any, GroupAssignment],
    predictions: Mapping[Any, Any],
    targets: Mapping[Any, Any],
    score_fn: Callable[[Sequence[Any], Sequence[Any]], float | None],
) -> dict[str, Any]:
    """Compute group-level diagnostics preserving noise/weak/missing buckets separately."""
    excluded: dict[str, list[Any]] = {"noise": [], "weak": [], "missing": []}
    by_group: dict[Any, list[Any]] = {}

    for sample_id, assign in assignments.items():
        if assign.status != "assigned":
            excluded[assign.status].append(sample_id)
        else:
            by_group.setdefault(assign.group, []).append(sample_id)

    group_scores: dict[Any, float | None] = {}
    group_support: dict[Any, int] = {}
    missing_labels = 0
    missing_preds_on_labeled = 0

    for g, member_ids in by_group.items():
        g_preds, g_targets = [], []
        for sid in member_ids:
            has_t = sid in targets and targets[sid] is not None
            has_p = sid in predictions and predictions[sid] is not None
            if not has_t:
                missing_labels += 1
                continue
            if not has_p:
                missing_preds_on_labeled += 1
                continue
            g_preds.append(predictions[sid])
            g_targets.append(targets[sid])
        group_support[g] = len(g_targets)
        group_scores[g] = score_fn(g_preds, g_targets) if g_targets else None

    defined = [v for v in group_scores.values() if v is not None]
    quantiles = None
    if defined:
        arr = np.asarray(defined, dtype=np.float64)
        quantiles = {
            "min": float(np.min(arr)),
            "q25": float(np.percentile(arr, 25)),
            "median": float(np.median(arr)),
            "q75": float(np.percentile(arr, 75)),
            "max": float(np.max(arr)),
        }

    return {
        "groups": group_scores,
        "support": group_support,
        "excluded": {k: len(v) for k, v in excluded.items()},
        "missing_labels": missing_labels,
        "missing_predictions_on_labeled_entries": missing_preds_on_labeled,
        "quantiles": quantiles,
    }
