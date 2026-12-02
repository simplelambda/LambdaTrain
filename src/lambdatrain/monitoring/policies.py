"""Observation-driven monitoring, early stopping, and best-checkpoint selection policies."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from lambdatrain.config.schema import EarlyStoppingConfig
from lambdatrain.core.errors import ContractError
from lambdatrain.core.types import MetricStatus, StopReason
from lambdatrain.metrics.base import MetricResult


@dataclass(frozen=True)
class MonitorDecision:
    """Outcome of feeding an epoch/step's metrics into a monitoring policy."""

    eligible_observation: bool
    improved: bool = False
    should_stop: bool = False
    stop_reason: StopReason | None = None
    observed_value: float | None = None
    best_value: float | None = None
    best_epoch: int | None = None
    bad_observations: int = 0
    eligible_count: int = 0


def _extract_observation(
    monitor: str,
    metric_results: Mapping[str, MetricResult] | None,
    scalars: Mapping[str, float] | None,
) -> tuple[MetricStatus, float | None]:
    if metric_results is not None and monitor in metric_results:
        res = metric_results[monitor]
        return res.status, res.scalar
    if scalars is not None and monitor in scalars:
        return MetricStatus.COMPUTED, float(scalars[monitor])
    return MetricStatus.NOT_SCHEDULED, None


class EarlyStoppingPolicy:
    """Observation-driven early stopping policy.

    Guarantees:
    - Patience counts *fresh eligible* observations, never epochs where the
      monitored metric was not scheduled (``MetricStatus.NOT_SCHEDULED``).
    - Explicitly handles undefined and non-finite metric values.
    - Supports full state serialization for exact checkpoint resume.
    """

    def __init__(self, config: EarlyStoppingConfig) -> None:
        self.config = config
        self.best_value: float | None = None
        self.best_epoch: int | None = None
        self.bad_observations: int = 0
        self.eligible_count: int = 0

    def _is_improvement(self, value: float) -> bool:
        if self.best_value is None:
            return True
        if self.config.mode == "min":
            return value < (self.best_value - self.config.min_delta)
        return value > (self.best_value + self.config.min_delta)

    def _reached_target(self, value: float) -> bool:
        if self.config.target_threshold is None:
            return False
        if self.config.mode == "min":
            return value <= self.config.target_threshold
        return value >= self.config.target_threshold

    def observe(
        self,
        *,
        epoch: int,
        metric_results: Mapping[str, MetricResult] | None = None,
        scalars: Mapping[str, float] | None = None,
    ) -> MonitorDecision:
        status, val = _extract_observation(self.config.monitor, metric_results, scalars)
        if status == MetricStatus.NOT_SCHEDULED:
            return MonitorDecision(
                eligible_observation=False,
                improved=False,
                should_stop=False,
                best_value=self.best_value,
                best_epoch=self.best_epoch,
                bad_observations=self.bad_observations,
                eligible_count=self.eligible_count,
            )

        if status != MetricStatus.COMPUTED or val is None:
            pol = self.config.undefined_policy
            if pol == "error":
                raise ContractError(
                    f"Monitored metric {self.config.monitor!r} is undefined at epoch {epoch}",
                    code="UNDEFINED_MONITORED_METRIC",
                )
            if pol == "stop":
                return MonitorDecision(
                    eligible_observation=True,
                    should_stop=True,
                    stop_reason=StopReason.EARLY_STOPPING,
                    best_value=self.best_value,
                    best_epoch=self.best_epoch,
                    bad_observations=self.bad_observations,
                    eligible_count=self.eligible_count,
                )
            return MonitorDecision(
                eligible_observation=False,
                best_value=self.best_value,
                best_epoch=self.best_epoch,
                bad_observations=self.bad_observations,
                eligible_count=self.eligible_count,
            )

        if not math.isfinite(val):
            pol = self.config.non_finite_policy
            if pol == "error":
                raise ContractError(
                    f"Monitored metric {self.config.monitor!r} produced non-finite value {val} at epoch {epoch}",
                    code="NON_FINITE_MONITORED_METRIC",
                )
            if pol == "stop":
                return MonitorDecision(
                    eligible_observation=True,
                    should_stop=True,
                    stop_reason=StopReason.EARLY_STOPPING,
                    best_value=self.best_value,
                    best_epoch=self.best_epoch,
                    bad_observations=self.bad_observations,
                    eligible_count=self.eligible_count,
                )
            return MonitorDecision(
                eligible_observation=False,
                best_value=self.best_value,
                best_epoch=self.best_epoch,
                bad_observations=self.bad_observations,
                eligible_count=self.eligible_count,
            )

        self.eligible_count += 1
        improved = self._is_improvement(val)
        if improved:
            self.best_value = val
            self.best_epoch = epoch
            self.bad_observations = 0
        elif self.eligible_count > self.config.warmup_observations:
            self.bad_observations += 1

        if self._reached_target(val) and self.eligible_count >= self.config.min_observations:
            return MonitorDecision(
                eligible_observation=True,
                improved=improved,
                should_stop=True,
                stop_reason=StopReason.TARGET_REACHED,
                observed_value=val,
                best_value=self.best_value,
                best_epoch=self.best_epoch,
                bad_observations=self.bad_observations,
                eligible_count=self.eligible_count,
            )

        should_stop = (
            self.eligible_count >= self.config.min_observations
            and self.eligible_count > self.config.warmup_observations
            and self.bad_observations >= self.config.patience
        )
        return MonitorDecision(
            eligible_observation=True,
            improved=improved,
            should_stop=should_stop,
            stop_reason=StopReason.EARLY_STOPPING if should_stop else None,
            observed_value=val,
            best_value=self.best_value,
            best_epoch=self.best_epoch,
            bad_observations=self.bad_observations,
            eligible_count=self.eligible_count,
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "best_value": self.best_value,
            "best_epoch": self.best_epoch,
            "bad_observations": self.bad_observations,
            "eligible_count": self.eligible_count,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.best_value = state.get("best_value")
        self.best_epoch = state.get("best_epoch")
        self.bad_observations = int(state.get("bad_observations", 0))
        self.eligible_count = int(state.get("eligible_count", 0))


class CheckpointSelectionPolicy:
    """Independent best-checkpoint selection policy (separate from early stopping)."""

    def __init__(self, *, monitor: str, mode: str = "min", min_delta: float = 0.0) -> None:
        if mode not in {"min", "max"}:
            raise ContractError(f"mode must be 'min' or 'max', got {mode!r}")
        self.monitor = monitor
        self.mode = mode
        self.min_delta = float(min_delta)
        self.best_value: float | None = None
        self.best_epoch: int | None = None

    def observe(
        self,
        *,
        epoch: int,
        metric_results: Mapping[str, MetricResult] | None = None,
        scalars: Mapping[str, float] | None = None,
    ) -> bool:
        status, val = _extract_observation(self.monitor, metric_results, scalars)
        if status != MetricStatus.COMPUTED or val is None or not math.isfinite(val):
            return False
        improved = (
            self.best_value is None
            or (val < self.best_value - self.min_delta if self.mode == "min" else val > self.best_value + self.min_delta)
        )
        if improved:
            self.best_value = val
            self.best_epoch = epoch
        return improved

    def state_dict(self) -> dict[str, Any]:
        return {"best_value": self.best_value, "best_epoch": self.best_epoch}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.best_value = state.get("best_value")
        self.best_epoch = state.get("best_epoch")
