"""Typed configuration and declarative specification utilities."""

from lambdatrain.config.builder import (
    build_metric_spec_from_mapping,
    build_objective_from_mapping,
    build_procedure_from_mapping,
)
from lambdatrain.config.loader import dump_config, parse_config, validate_against_schema
from lambdatrain.config.schema import (
    CheckpointConfig,
    ComponentSpec,
    EarlyStoppingConfig,
    MetricScheduleConfig,
    OptimizerConfig,
    SchedulerConfig,
    TrainerConfig,
    schema_from_callable,
    schema_from_dataclass,
)

__all__ = [
    "CheckpointConfig",
    "ComponentSpec",
    "EarlyStoppingConfig",
    "MetricScheduleConfig",
    "OptimizerConfig",
    "SchedulerConfig",
    "TrainerConfig",
    "build_metric_spec_from_mapping",
    "build_objective_from_mapping",
    "build_procedure_from_mapping",
    "dump_config",
    "parse_config",
    "schema_from_callable",
    "schema_from_dataclass",
    "validate_against_schema",
]
