"""Structured learning events and neutral telemetry sinks."""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any


class EventKind(str, Enum):
    FIT_STARTED = "fit_started"
    FIT_COMPLETED = "fit_completed"
    EPOCH_COMPLETED = "epoch_completed"
    STEP_COMPLETED = "step_completed"
    METRIC_OBSERVED = "metric_observed"
    EVALUATION_COMPLETED = "evaluation_completed"
    CHECKPOINT_PUBLISHED = "checkpoint_published"
    STAGE_STARTED = "stage_started"
    STAGE_COMPLETED = "stage_completed"
    CANDIDATE_EVALUATED = "candidate_evaluated"
    CANDIDATE_DECIDED = "candidate_decided"
    RESOURCE_OBSERVATION = "resource_observation"
    STOP_REQUESTED = "stop_requested"
    STOPPED = "stopped"
    FAILED = "failed"


@dataclass(frozen=True)
class LearningEvent:
    """Structured telemetry event consumable by local tools or external research frameworks."""

    kind: EventKind
    operation_id: str = "default"
    timestamp: float = field(default_factory=time.time)
    procedure_id: str | None = None
    stage_id: str | None = None
    iteration: int | None = None
    fold: int | None = None
    seed: int | None = None
    population: str | None = None
    epoch: int | None = None
    step: int | None = None
    payload: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["kind"] = self.kind.value
        return d


class InMemoryTelemetrySink:
    """Captures LearningEvent instances in memory."""

    def __init__(self) -> None:
        self.events: list[LearningEvent] = []

    def emit(self, event: LearningEvent) -> None:
        self.events.append(event)

    def by_kind(self, kind: EventKind) -> list[LearningEvent]:
        return [e for e in self.events if e.kind == kind]


class JsonlTelemetrySink:
    """Appends structured JSONL events to a local file."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def emit(self, event: LearningEvent) -> None:
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(event.to_dict(), sort_keys=True, default=str) + "\n")


class CompositeTelemetrySink:
    """Broadcasts LearningEvent instances to multiple sinks."""

    def __init__(self, sinks: Sequence[Any]) -> None:
        self._sinks = list(sinks)

    def emit(self, event: LearningEvent) -> None:
        for sink in self._sinks:
            sink.emit(event)


def emit_event(sink: Any, event: LearningEvent) -> None:
    """Emit an event safely when a telemetry sink is attached."""
    if sink is not None and hasattr(sink, "emit"):
        sink.emit(event)
