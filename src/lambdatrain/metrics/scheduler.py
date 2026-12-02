"""Independent per-metric scheduling, shared inference routing, and recoverable counters."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from lambdatrain.config.schema import MetricScheduleConfig
from lambdatrain.core.types import MetricStatus
from lambdatrain.metrics.base import Metric, MetricResult, MetricSpec


@dataclass
class _ScheduledEntry:
    spec: MetricSpec
    instance: Metric
    compute_count: int = 0


def is_schedule_due(
    schedule: MetricScheduleConfig,
    *,
    epoch: int | None = None,
    step: int | None = None,
    validation_index: int | None = None,
    on_fit_end: bool = False,
    on_stage_end: bool = False,
    on_procedure_end: bool = False,
    on_final_evaluation: bool = False,
) -> bool:
    """Return True if a metric schedule triggers for the current lifecycle event."""
    if on_fit_end and schedule.on_fit_end:
        return True
    if on_stage_end and schedule.on_stage_end:
        return True
    if on_procedure_end and schedule.on_procedure_end:
        return True
    if on_final_evaluation:
        return bool(
            schedule.on_final_evaluation
            or schedule.every_n_epochs is not None
            or schedule.on_fit_end
        )
    if epoch is not None and schedule.every_n_epochs is not None and epoch > 0:
        if epoch % schedule.every_n_epochs == 0:
            return True
    if step is not None and schedule.every_n_steps is not None and step > 0:
        if step % schedule.every_n_steps == 0:
            return True
    if validation_index is not None and schedule.every_n_validations is not None and validation_index > 0:
        if validation_index % schedule.every_n_validations == 0:
            return True
    return False


class MetricScheduler:
    """Coordinates independently scheduled metrics over a shared inference or training pass.

    Guarantees:
    - Strict population filtering: never selects metrics configured for unrelated populations.
    - Never accumulates expensive metric state when a metric is not scheduled.
    - Never reuses stale values as if they were fresh observations.
    - Reports ``MetricStatus.NOT_SCHEDULED`` for skipped metrics.
    - Serializes and restores schedule counters across checkpoint recovery.
    """

    def __init__(self, specs: Sequence[MetricSpec | Metric], *, population: str = "validation") -> None:
        self.population = population
        self._entries: list[_ScheduledEntry] = []
        for item in specs:
            if isinstance(item, MetricSpec):
                if item.population == population or item.population == "any":
                    self._entries.append(_ScheduledEntry(spec=item, instance=item.instantiate()))
            elif isinstance(item, Metric):
                # Bare Metric instances passed directly apply to the scheduler's population
                # unless explicitly wrapped in a MetricSpec with a different population.
                if population in ("validation", "evaluation", "test"):
                    spec = MetricSpec(name=item.name, metric=item, population=population)
                    self._entries.append(_ScheduledEntry(spec=spec, instance=spec.instantiate()))
        self._active: list[_ScheduledEntry] = []
        self._pass_count = 0

    @property
    def names(self) -> list[str]:
        return [e.spec.name for e in self._entries]

    @property
    def compute_counts(self) -> dict[str, int]:
        return {e.spec.name: e.compute_count for e in self._entries}

    @property
    def pass_count(self) -> int:
        return self._pass_count

    def has_step_scheduled_metrics(self) -> bool:
        return any(e.spec.schedule.every_n_steps is not None for e in self._entries)

    def has_fit_end_metrics(self) -> bool:
        return any(e.spec.schedule.on_fit_end for e in self._entries)

    def has_lifecycle_end_metrics(
        self,
        *,
        on_fit_end: bool = False,
        on_stage_end: bool = False,
        on_procedure_end: bool = False,
    ) -> bool:
        return any(
            (on_fit_end and e.spec.schedule.on_fit_end)
            or (on_stage_end and e.spec.schedule.on_stage_end)
            or (on_procedure_end and e.spec.schedule.on_procedure_end)
            for e in self._entries
        )

    def begin_pass(
        self,
        *,
        epoch: int | None = None,
        step: int | None = None,
        on_fit_end: bool = False,
        on_stage_end: bool = False,
        on_procedure_end: bool = False,
        on_final_evaluation: bool = False,
        count_pass: bool = True,
    ) -> list[str]:
        """Determine which metrics are active for this pass and reset only those metrics."""
        if count_pass:
            self._pass_count += 1
        self._active = []
        for entry in self._entries:
            due = is_schedule_due(
                entry.spec.schedule,
                epoch=epoch,
                step=step,
                validation_index=self._pass_count if count_pass else None,
                on_fit_end=on_fit_end,
                on_stage_end=on_stage_end,
                on_procedure_end=on_procedure_end,
                on_final_evaluation=on_final_evaluation,
            )
            if due:
                entry.instance.reset()
                self._active.append(entry)
        return [e.spec.name for e in self._active]

    def activate_for_names(self, names: Sequence[str], *, keep_existing: bool = False) -> list[str]:
        """Reset and activate a specific subset of metrics (optionally unioned with currently active)."""
        name_set = set(names)
        existing_ids = {id(e) for e in self._active} if keep_existing else set()
        new_active: list[_ScheduledEntry] = list(self._active) if keep_existing else []
        for entry in self._entries:
            if entry.spec.name in name_set and id(entry) not in existing_ids:
                entry.instance.reset()
                new_active.append(entry)
                existing_ids.add(id(entry))
        self._active = new_active
        return [e.spec.name for e in self._active]

    def step_due_names(self, step: int) -> list[str]:
        """Return names of metrics whose ``every_n_steps`` schedule triggers at ``step``."""
        if step <= 0:
            return []
        return [
            e.spec.name
            for e in self._entries
            if e.spec.schedule.every_n_steps is not None and step % e.spec.schedule.every_n_steps == 0
        ]

    def compute_subset(
        self,
        names: Sequence[str],
        *,
        synchronize: bool = True,
        reset_after: bool = True,
    ) -> tuple[dict[str, MetricResult], dict[str, float]]:
        """Compute a specific subset of active metrics (e.g. step-window metrics) without disturbing others."""
        name_set = set(names)
        results: dict[str, MetricResult] = {}
        scalars: dict[str, float] = {}
        for entry in self._active:
            if entry.spec.name not in name_set:
                continue
            if synchronize:
                entry.instance.synchronize()
            res = entry.instance.compute()
            entry.compute_count += 1
            results[entry.spec.name] = res
            if res.status == MetricStatus.COMPUTED and res.scalar is not None:
                scalars[entry.spec.name] = res.scalar
            if reset_after:
                entry.instance.reset()
        return results, scalars

    def has_active_metrics(self) -> bool:
        return len(self._active) > 0

    def update(self, observations: Mapping[str, Any]) -> None:
        """Distribute one shared batch's observations to all currently active metrics."""
        for entry in self._active:
            kwargs = entry.spec.extract_inputs(observations)
            entry.instance.update(**kwargs)

    def compute(
        self,
        *,
        synchronize: bool = True,
        exclude_names: Sequence[str] = (),
    ) -> tuple[dict[str, MetricResult], dict[str, float]]:
        """Compute active metrics and mark inactive ones explicitly as NOT_SCHEDULED."""
        excluded = set(exclude_names)
        active_ids = {id(e) for e in self._active if e.spec.name not in excluded}
        results: dict[str, MetricResult] = {}
        scalars: dict[str, float] = {}
        for entry in self._entries:
            if id(entry) not in active_ids:
                results[entry.spec.name] = MetricResult.not_scheduled(
                    entry.spec.name,
                    higher_is_better=entry.instance.higher_is_better,
                )
                continue
            if synchronize:
                entry.instance.synchronize()
            res = entry.instance.compute()
            entry.compute_count += 1
            results[entry.spec.name] = res
            if res.status == MetricStatus.COMPUTED and res.scalar is not None:
                scalars[entry.spec.name] = res.scalar
        self._active = []
        return results, scalars

    def state_dict(self) -> dict[str, Any]:
        return {
            "population": self.population,
            "pass_count": self._pass_count,
            "compute_counts": {e.spec.name: e.compute_count for e in self._entries},
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self._pass_count = int(state.get("pass_count", 0))
        counts = state.get("compute_counts", {})
        for entry in self._entries:
            if entry.spec.name in counts:
                entry.compute_count = int(counts[entry.spec.name])
