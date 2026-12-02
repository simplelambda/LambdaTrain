"""Structured learning telemetry events and sinks."""

from lambdatrain.telemetry.events import (
    CompositeTelemetrySink,
    EventKind,
    InMemoryTelemetrySink,
    JsonlTelemetrySink,
    LearningEvent,
    emit_event,
)

__all__ = [
    "CompositeTelemetrySink",
    "EventKind",
    "InMemoryTelemetrySink",
    "JsonlTelemetrySink",
    "LearningEvent",
    "emit_event",
]
