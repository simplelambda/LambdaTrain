"""Core stateful Metric contracts, typed MetricResult, adapters, and MetricSpec."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np

from lambdatrain.bindings import resolve_bindings
from lambdatrain.config.schema import MetricScheduleConfig
from lambdatrain.core.errors import ContractError
from lambdatrain.core.types import MetricStatus, PredictionFormat


class AggregationMode(str, Enum):
    """Explicit mathematical aggregation policies for metrics."""

    POOLED = "pooled"
    PER_SAMPLE = "per_sample"
    PER_GROUP = "per_group"
    MACRO_GROUP = "macro_group"
    WEIGHTED_GROUP = "weighted_group"
    WORST_GROUP = "worst_group"
    PER_CLASS = "per_class"
    MACRO = "macro"
    MICRO = "micro"
    WEIGHTED = "weighted"


def to_numpy(value: Any) -> np.ndarray:
    """Convert a PyTorch tensor (including bfloat16), NumPy array, or sequence to CPU NumPy."""
    if isinstance(value, np.ndarray):
        return value
    if type(value).__module__.startswith("torch") and hasattr(value, "detach"):
        t = value.detach().cpu()
        if str(t.dtype) == "torch.bfloat16":
            t = t.float()
        return t.numpy()
    return np.asarray(value)


def apply_mask_1d(
    predictions: np.ndarray,
    targets: np.ndarray,
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Flatten predictions/targets and filter by boolean mask, returning (p, t, valid, total)."""
    p = predictions.reshape(-1)
    t = targets.reshape(-1)
    if p.shape != t.shape:
        raise ContractError(
            f"Prediction count ({p.shape[0]}) != target count ({t.shape[0]})",
            code="SHAPE_MISMATCH",
        )
    total = int(p.shape[0])
    if mask is None:
        return p, t, total, total
    m = to_numpy(mask).astype(bool).reshape(-1)
    if m.shape != p.shape:
        raise ContractError(
            f"Mask length ({m.shape[0]}) != prediction length ({p.shape[0]})",
            code="MASK_SHAPE_MISMATCH",
        )
    return p[m], t[m], int(m.sum()), total


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid in float64."""
    x64 = np.asarray(x, dtype=np.float64)
    return np.where(x64 >= 0, 1.0 / (1.0 + np.exp(-x64)), np.exp(x64) / (1.0 + np.exp(x64)))


def softmax_np(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax in float64."""
    x64 = np.asarray(x, dtype=np.float64)
    shifted = x64 - np.max(x64, axis=axis, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=axis, keepdims=True)


@dataclass(frozen=True)
class MetricResult:
    """Scientifically interpretable typed metric outcome.

    Separates monitorable scalar values from structured outputs (vectors, matrices,
    curves, per-group dicts, reports) and distinguishes COMPUTED / NOT_SCHEDULED /
    UNDEFINED / UNAVAILABLE / FAILED.
    """

    name: str
    status: MetricStatus
    value: Any = None
    scalar: float | None = None
    higher_is_better: bool | None = None
    valid_support: int = 0
    total_support: int = 0
    undefined_reason: str | None = None
    aggregation: str = AggregationMode.POOLED.value
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def computed_scalar(
        cls,
        name: str,
        value: float,
        *,
        higher_is_better: bool | None = None,
        valid_support: int = 0,
        total_support: int = 0,
        aggregation: str = AggregationMode.POOLED.value,
        metadata: dict[str, Any] | None = None,
    ) -> MetricResult:
        if not math.isfinite(value):
            return cls(
                name=name,
                status=MetricStatus.UNDEFINED,
                value=None,
                scalar=None,
                higher_is_better=higher_is_better,
                valid_support=valid_support,
                total_support=total_support,
                undefined_reason="non_finite_value",
                aggregation=aggregation,
                metadata=dict(metadata or {}),
            )
        return cls(
            name=name,
            status=MetricStatus.COMPUTED,
            value=float(value),
            scalar=float(value),
            higher_is_better=higher_is_better,
            valid_support=valid_support,
            total_support=total_support,
            aggregation=aggregation,
            metadata=dict(metadata or {}),
        )

    @classmethod
    def undefined(
        cls,
        name: str,
        reason: str,
        *,
        higher_is_better: bool | None = None,
        valid_support: int = 0,
        total_support: int = 0,
        aggregation: str = AggregationMode.POOLED.value,
        metadata: dict[str, Any] | None = None,
    ) -> MetricResult:
        return cls(
            name=name,
            status=MetricStatus.UNDEFINED,
            value=None,
            scalar=None,
            higher_is_better=higher_is_better,
            valid_support=valid_support,
            total_support=total_support,
            undefined_reason=reason,
            aggregation=aggregation,
            metadata=dict(metadata or {}),
        )

    @classmethod
    def not_scheduled(cls, name: str, *, higher_is_better: bool | None = None) -> MetricResult:
        return cls(
            name=name,
            status=MetricStatus.NOT_SCHEDULED,
            value=None,
            scalar=None,
            higher_is_better=higher_is_better,
        )


class Metric(ABC):
    """Stateful scientific metric base class."""

    higher_is_better: bool | None = True

    def __init__(self, *, name: str | None = None, higher_is_better: bool | None = None) -> None:
        self._name = name or self.__class__.__name__
        if higher_is_better is not None:
            self.higher_is_better = higher_is_better

    @property
    def name(self) -> str:
        return self._name

    @property
    def direction(self) -> str | None:
        if self.higher_is_better is None:
            return None
        return "max" if self.higher_is_better else "min"

    @abstractmethod
    def update(self, *args: Any, **kwargs: Any) -> None:
        """Accumulate observations from a batch."""

    @abstractmethod
    def compute(self) -> MetricResult:
        """Compute typed MetricResult from accumulated state."""

    @abstractmethod
    def reset(self) -> None:
        """Reset all accumulated state."""

    def state_dict(self) -> dict[str, Any]:
        return {}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:  # noqa: B027
        """Optionally restore metric state from a serialized dictionary."""

    def distributed_state(self) -> dict[str, Any]:
        return self.state_dict()

    def merge_distributed_state(self, states: Sequence[Mapping[str, Any]]) -> None:
        raise NotImplementedError(f"{self.__class__.__name__} does not implement merge_distributed_state")

    def synchronize(self) -> None:
        """Synchronize metric state across torch.distributed ranks if initialized."""
        try:
            import torch.distributed as dist

            if not dist.is_available() or not dist.is_initialized():
                return
            world_size = dist.get_world_size()
            if world_size <= 1:
                return
            local_state = self.distributed_state()
            gathered: list[Any] = [None] * world_size
            dist.all_gather_object(gathered, local_state)
            self.merge_distributed_state(gathered)
        except ModuleNotFoundError:
            return


class MetricAlias(Metric):
    """Wraps a Metric under an alternative name while delegating all operations including synchronize()."""

    def __init__(self, name: str, metric: Metric) -> None:
        super().__init__(name=name, higher_is_better=metric.higher_is_better)
        self._metric = metric

    def update(self, *args: Any, **kwargs: Any) -> None:
        self._metric.update(*args, **kwargs)

    def compute(self) -> MetricResult:
        res = self._metric.compute()
        return MetricResult(
            name=self.name,
            status=res.status,
            value=res.value,
            scalar=res.scalar,
            higher_is_better=res.higher_is_better,
            valid_support=res.valid_support,
            total_support=res.total_support,
            undefined_reason=res.undefined_reason,
            aggregation=res.aggregation,
            metadata=dict(res.metadata),
        )

    def reset(self) -> None:
        self._metric.reset()

    def state_dict(self) -> dict[str, Any]:
        return self._metric.state_dict()

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self._metric.load_state_dict(state)

    def distributed_state(self) -> dict[str, Any]:
        return self._metric.distributed_state()

    def merge_distributed_state(self, states: Sequence[Mapping[str, Any]]) -> None:
        self._metric.merge_distributed_state(states)

    def synchronize(self) -> None:
        self._metric.synchronize()


class FunctionalMetricAdapter(Metric):
    """Adapt a stateless Python function ``fn(predictions, targets, **extra) -> float | MetricResult``."""

    def __init__(
        self,
        name: str,
        fn: Callable[..., Any],
        *,
        higher_is_better: bool | None = True,
    ) -> None:
        super().__init__(name=name, higher_is_better=higher_is_better)
        self._fn = fn
        self._buffers: dict[str, list[np.ndarray]] = {}
        self._total = 0

    def reset(self) -> None:
        self._buffers.clear()
        self._total = 0

    def update(self, **kwargs: Any) -> None:
        for k, v in kwargs.items():
            if v is None:
                continue
            arr = to_numpy(v)
            self._buffers.setdefault(k, []).append(arr)
        if "predictions" in kwargs:
            self._total += int(to_numpy(kwargs["predictions"]).shape[0])

    def compute(self) -> MetricResult:
        if not self._buffers:
            return MetricResult.undefined(self.name, "empty", higher_is_better=self.higher_is_better)
        merged = {k: np.concatenate(vs, axis=0) for k, vs in self._buffers.items()}
        out = self._fn(**merged)
        if isinstance(out, MetricResult):
            return out
        if isinstance(out, (int, float, np.number)):
            return MetricResult.computed_scalar(
                self.name,
                float(out),
                higher_is_better=self.higher_is_better,
                valid_support=self._total,
                total_support=self._total,
            )
        return MetricResult(
            name=self.name,
            status=MetricStatus.COMPUTED,
            value=out,
            scalar=None,
            higher_is_better=self.higher_is_better,
            valid_support=self._total,
            total_support=self._total,
        )


class SklearnMetricAdapter(FunctionalMetricAdapter):
    """Adapt a scikit-learn metric function ``fn(y_true, y_pred, **kwargs)``."""

    def __init__(
        self,
        name: str,
        sklearn_fn: Callable[..., Any],
        *,
        higher_is_better: bool | None = True,
        fn_kwargs: Mapping[str, Any] | None = None,
    ) -> None:
        kw = dict(fn_kwargs or {})

        def _wrapped(predictions: np.ndarray, targets: np.ndarray, mask: np.ndarray | None = None) -> float:
            if mask is not None:
                m = mask.astype(bool)
                predictions = predictions[m]
                targets = targets[m]
            return float(sklearn_fn(targets, predictions, **kw))

        super().__init__(name=name, fn=_wrapped, higher_is_better=higher_is_better)


class TorchMetricsAdapter(Metric):
    """Adapt any native TorchMetrics Metric instance into a LambdaTrain Metric."""

    def __init__(self, name: str, tm_metric: Any, *, higher_is_better: bool | None = True) -> None:
        super().__init__(name=name, higher_is_better=higher_is_better)
        self._tm = tm_metric
        self._count = 0

    def reset(self) -> None:
        self._tm.reset()
        self._count = 0

    def update(self, predictions: Any, targets: Any, **kwargs: Any) -> None:
        import torch

        p = predictions if isinstance(predictions, torch.Tensor) else torch.as_tensor(predictions)
        t = targets if isinstance(targets, torch.Tensor) else torch.as_tensor(targets)
        self._tm.update(p, t, **kwargs)
        self._count += int(p.shape[0])

    def compute(self) -> MetricResult:
        if self._count == 0:
            return MetricResult.undefined(self.name, "empty", higher_is_better=self.higher_is_better)
        val = self._tm.compute()
        if hasattr(val, "numel") and val.numel() == 1:
            return MetricResult.computed_scalar(
                self.name,
                float(val.detach().cpu().item()),
                higher_is_better=self.higher_is_better,
                valid_support=self._count,
                total_support=self._count,
            )
        return MetricResult(
            name=self.name,
            status=MetricStatus.COMPUTED,
            value=to_numpy(val),
            scalar=None,
            higher_is_better=self.higher_is_better,
            valid_support=self._count,
            total_support=self._count,
        )


@dataclass(frozen=True)
class MetricSpec:
    """Binds a reusable mathematical Metric (or factory) to observation paths and a schedule."""

    name: str
    metric: Metric | Callable[[], Metric]
    inputs: dict[str, str] = field(
        default_factory=lambda: {"predictions": "predictions", "targets": "targets"}
    )
    optional_inputs: tuple[str, ...] = ("mask", "weights", "group_ids")
    schedule: MetricScheduleConfig = field(default_factory=MetricScheduleConfig)
    prediction_format: PredictionFormat | None = None
    population: str = "validation"  # "train" | "validation" | "test" | "any"

    def instantiate(self) -> Metric:
        """Create an independent Metric instance (prefers explicit factories)."""
        if callable(self.metric) and not isinstance(self.metric, Metric):
            inst = self.metric()
        else:
            import copy

            inst = copy.deepcopy(self.metric)
        if isinstance(inst, Metric) and inst.name != self.name:
            return MetricAlias(self.name, inst)
        return inst

    def extract_inputs(self, observations: Mapping[str, Any]) -> dict[str, Any]:
        return resolve_bindings(observations, self.inputs, optional=self.optional_inputs)
