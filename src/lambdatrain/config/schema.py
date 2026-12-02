"""Typed configuration dataclasses, mapping validation, and JSON Schema helpers."""

from __future__ import annotations

import dataclasses
import inspect
import types
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, is_dataclass
from enum import Enum
from typing import Any, Literal, Union, get_args, get_origin, get_type_hints

from lambdatrain.core.errors import ConfigurationError


def _check_strict_int(name: str, value: Any, *, min_value: int | None = None, allow_none: bool = False) -> None:
    if value is None:
        if allow_none:
            return
        raise ConfigurationError(f"{name} must be an integer, got None", code="INVALID_CONFIG_TYPE")
    if type(value) is not int:
        raise ConfigurationError(
            f"{name} must be an exact int (booleans/floats/strings forbidden), got {type(value).__name__} ({value!r})",
            code="INVALID_CONFIG_TYPE",
        )
    if min_value is not None and value < min_value:
        raise ConfigurationError(f"{name} must be >= {min_value}, got {value}", code="INVALID_CONFIG_VALUE")


def _check_strict_float(name: str, value: Any, *, min_value: float | None = None, gt_zero: bool = False, allow_none: bool = False) -> None:
    if value is None:
        if allow_none:
            return
        raise ConfigurationError(f"{name} must be a finite number, got None", code="INVALID_CONFIG_TYPE")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigurationError(
            f"{name} must be a real number (booleans/strings forbidden), got {type(value).__name__} ({value!r})",
            code="INVALID_CONFIG_TYPE",
        )
    import math

    if not math.isfinite(float(value)):
        raise ConfigurationError(f"{name} must be finite, got {value!r}", code="INVALID_CONFIG_VALUE")
    if gt_zero and value <= 0:
        raise ConfigurationError(f"{name} must be > 0, got {value}", code="INVALID_CONFIG_VALUE")
    if min_value is not None and value < min_value:
        raise ConfigurationError(f"{name} must be >= {min_value}, got {value}", code="INVALID_CONFIG_VALUE")


def _check_strict_bool(name: str, value: Any) -> None:
    if type(value) is not bool:
        raise ConfigurationError(
            f"{name} must be an exact bool (strings/ints forbidden), got {type(value).__name__} ({value!r})",
            code="INVALID_CONFIG_TYPE",
        )


def _check_strict_str(name: str, value: Any, *, allow_none: bool = False, non_empty: bool = False) -> None:
    if value is None:
        if allow_none:
            return
        raise ConfigurationError(f"{name} must be a string, got None", code="INVALID_CONFIG_TYPE")
    if not isinstance(value, str):
        raise ConfigurationError(
            f"{name} must be a string, got {type(value).__name__} ({value!r})",
            code="INVALID_CONFIG_TYPE",
        )
    if non_empty and not value.strip():
        raise ConfigurationError(f"{name} must be non-empty", code="INVALID_CONFIG_VALUE")


def _dataclass_from_mapping(cls: type[Any], data: Mapping[str, Any]) -> Any:
    if not isinstance(data, Mapping):
        raise ConfigurationError(f"Expected mapping for {cls.__name__}, got {type(data).__name__}")
    allowed = {f.name: f for f in fields(cls)}
    unknown = sorted(set(data.keys()) - set(allowed.keys()))
    if unknown:
        raise ConfigurationError(
            f"Unknown configuration parameters for {cls.__name__}: {unknown}",
            code="UNKNOWN_CONFIG_FIELD",
            details={"config_class": cls.__name__, "unknown_fields": unknown},
        )
    hints = get_type_hints(cls)
    kwargs: dict[str, Any] = {}
    for name, value in data.items():
        target_type = hints.get(name)
        kwargs[name] = _coerce_value(target_type, value)
    return cls(**kwargs)


def _coerce_value(target_type: Any, value: Any) -> Any:
    if value is None or target_type is None:
        return value
    origin = get_origin(target_type)
    args = get_args(target_type)
    if origin in (Union, types.UnionType):
        non_none = [a for a in args if a is not type(None)]
        if len(non_none) == 1:
            return _coerce_value(non_none[0], value)
    if isinstance(target_type, type) and is_dataclass(target_type) and isinstance(value, Mapping):
        return _dataclass_from_mapping(target_type, value)
    if isinstance(target_type, type) and issubclass(target_type, Enum) and not isinstance(value, target_type):
        try:
            return target_type(value)
        except ValueError as exc:
            raise ConfigurationError(str(exc), code="INVALID_ENUM_VALUE") from exc
    if origin is tuple and isinstance(value, list):
        return tuple(value)
    return value


def _python_type_to_schema(annotation: Any) -> dict[str, Any]:
    if annotation is Any or annotation is inspect.Parameter.empty:
        return {}
    origin = get_origin(annotation)
    args = get_args(annotation)
    if origin in (Union, types.UnionType):
        non_none = [a for a in args if a is not type(None)]
        nullable = len(non_none) < len(args)
        if len(non_none) == 1:
            sub = _python_type_to_schema(non_none[0])
            if nullable and "type" in sub:
                t = sub["type"]
                sub = dict(sub)
                sub["type"] = [t, "null"] if isinstance(t, str) else list(dict.fromkeys([*t, "null"]))
            return sub
        variants = [_python_type_to_schema(a) for a in non_none]
        if nullable:
            variants.append({"type": "null"})
        return {"anyOf": variants}
    if origin is Literal:
        return {"enum": list(args)}
    if annotation is bool:
        return {"type": "boolean"}
    if annotation is int:
        return {"type": "integer"}
    if annotation is float:
        return {"type": "number"}
    if annotation is str:
        return {"type": "string"}
    if origin in (list, tuple) or annotation in (list, tuple):
        schema: dict[str, Any] = {"type": "array"}
        if args and args[0] is not Ellipsis:
            schema["items"] = _python_type_to_schema(args[0])
        return schema
    if origin in (dict, Mapping) or annotation in (dict, Mapping):
        return {"type": "object"}
    if isinstance(annotation, type) and issubclass(annotation, Enum):
        return {"enum": [e.value for e in annotation]}
    if isinstance(annotation, type) and is_dataclass(annotation):
        return schema_from_dataclass(annotation)
    return {}


def schema_from_dataclass(cls: type[Any]) -> dict[str, Any]:
    """Generate a strict JSON Schema (Draft 2020-12) for a dataclass."""
    if not is_dataclass(cls):
        raise ConfigurationError(f"{cls!r} is not a dataclass")
    hints = get_type_hints(cls)
    properties: dict[str, Any] = {}
    required: list[str] = []
    for f in fields(cls):
        if f.name.startswith("_"):
            continue
        prop = _python_type_to_schema(hints.get(f.name, Any))
        has_default = f.default is not dataclasses.MISSING or f.default_factory is not dataclasses.MISSING
        if not has_default:
            required.append(f.name)
        elif f.default is not dataclasses.MISSING and isinstance(f.default, (bool, int, float, str, type(None))):
            prop = dict(prop)
            prop["default"] = f.default
        properties[f.name] = prop
    schema: dict[str, Any] = {
        "type": "object",
        "properties": properties,
        "additionalProperties": False,
    }
    if required:
        schema["required"] = required
    return schema


def schema_from_callable(func: Any) -> dict[str, Any]:
    """Generate a JSON Schema from a callable or class __init__ signature."""
    cls_obj: Any = func
    target = cls_obj.__init__ if isinstance(func, type) else func
    sig = inspect.signature(target)
    try:
        hints = get_type_hints(target)
    except Exception:
        hints = {}
    properties: dict[str, Any] = {}
    required: list[str] = []
    has_var_kw = False
    for name, param in sig.parameters.items():
        if name in ("self", "cls"):
            continue
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            has_var_kw = True
            continue
        if param.kind == inspect.Parameter.VAR_POSITIONAL:
            continue
        prop = _python_type_to_schema(hints.get(name, param.annotation))
        if param.default is inspect.Parameter.empty:
            required.append(name)
        elif isinstance(param.default, (bool, int, float, str, type(None))):
            prop = dict(prop)
            prop["default"] = param.default
        properties[name] = prop
    schema: dict[str, Any] = {
        "type": "object",
        "properties": properties,
        "additionalProperties": has_var_kw,
    }
    if required:
        schema["required"] = required
    return schema


@dataclass(frozen=True)
class ComponentSpec:
    """Declarative specification for any registered LambdaTrain component."""

    type: str
    params: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> ComponentSpec:
        if not isinstance(data, Mapping):
            raise ConfigurationError(f"ComponentSpec requires a mapping, got {type(data).__name__}")
        if "type" not in data or not isinstance(data["type"], str) or not data["type"].strip():
            raise ConfigurationError("ComponentSpec requires a non-empty string 'type' field")
        if "params" in data:
            extra = set(data.keys()) - {"type", "params"}
            if extra:
                raise ConfigurationError(
                    f"ComponentSpec cannot mix 'params' with top-level keys: {sorted(extra)}"
                )
            params = data["params"]
            if not isinstance(params, Mapping):
                raise ConfigurationError("'params' in ComponentSpec must be a mapping")
            return cls(type=data["type"], params=dict(params))
        return cls(type=data["type"], params={k: v for k, v in data.items() if k != "type"})

    def to_dict(self) -> dict[str, Any]:
        return {"type": self.type, "params": dict(self.params)}


@dataclass(frozen=True)
class OptimizerConfig:
    """Declarative optimizer configuration."""

    type: str = "adamw"
    lr: float = 1e-3
    weight_decay: float = 0.0
    params: dict[str, Any] = field(default_factory=dict)
    param_groups: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        _check_strict_str("OptimizerConfig.type", self.type, non_empty=True)
        _check_strict_float("OptimizerConfig.lr", self.lr, gt_zero=True)
        _check_strict_float("OptimizerConfig.weight_decay", self.weight_decay, min_value=0.0)

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> OptimizerConfig:
        return _dataclass_from_mapping(cls, data)


@dataclass(frozen=True)
class SchedulerConfig:
    """Declarative learning-rate scheduler configuration."""

    type: str
    interval: str = "epoch"  # "epoch" | "step" | "metric"
    monitor: str | None = None
    warmup_steps: int = 0
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _check_strict_str("SchedulerConfig.type", self.type, non_empty=True)
        _check_strict_str("SchedulerConfig.interval", self.interval, non_empty=True)
        _check_strict_str("SchedulerConfig.monitor", self.monitor, allow_none=True, non_empty=True)
        _check_strict_int("SchedulerConfig.warmup_steps", self.warmup_steps, min_value=0)
        if self.interval not in {"epoch", "step", "metric"}:
            raise ConfigurationError(f"Invalid scheduler interval: {self.interval!r}")
        if self.interval == "metric" and not self.monitor:
            raise ConfigurationError("Metric-dependent scheduler requires 'monitor'")

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> SchedulerConfig:
        return _dataclass_from_mapping(cls, data)


@dataclass(frozen=True)
class EarlyStoppingConfig:
    """Declarative early stopping policy configuration."""

    monitor: str
    mode: str = "min"  # "min" | "max"
    patience: int = 5
    min_delta: float = 0.0
    warmup_observations: int = 0
    min_observations: int = 1
    target_threshold: float | None = None
    undefined_policy: str = "ignore"  # "ignore" | "stop" | "error"
    non_finite_policy: str = "error"  # "ignore" | "stop" | "error"

    def __post_init__(self) -> None:
        _check_strict_str("EarlyStoppingConfig.monitor", self.monitor, non_empty=True)
        _check_strict_str("EarlyStoppingConfig.mode", self.mode, non_empty=True)
        _check_strict_int("EarlyStoppingConfig.patience", self.patience, min_value=1)
        _check_strict_float("EarlyStoppingConfig.min_delta", self.min_delta, min_value=0.0)
        _check_strict_int("EarlyStoppingConfig.warmup_observations", self.warmup_observations, min_value=0)
        _check_strict_int("EarlyStoppingConfig.min_observations", self.min_observations, min_value=1)
        _check_strict_float("EarlyStoppingConfig.target_threshold", self.target_threshold, allow_none=True)
        if self.mode not in {"min", "max"}:
            raise ConfigurationError(f"EarlyStoppingConfig.mode must be 'min' or 'max', got {self.mode!r}")
        if self.undefined_policy not in {"ignore", "stop", "error"}:
            raise ConfigurationError(f"Invalid undefined_policy: {self.undefined_policy!r}")
        if self.non_finite_policy not in {"ignore", "stop", "error"}:
            raise ConfigurationError(f"Invalid non_finite_policy: {self.non_finite_policy!r}")

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> EarlyStoppingConfig:
        return _dataclass_from_mapping(cls, data)


@dataclass(frozen=True)
class CheckpointConfig:
    """Declarative training checkpoint policy."""

    save_latest: bool = True
    save_best: bool = True
    monitor: str | None = None
    mode: str = "min"
    every_n_epochs: int = 1
    save_optimizer_state: bool = True
    save_rng_state: bool = True
    load_best_on_fit_end: bool = False

    def __post_init__(self) -> None:
        _check_strict_bool("CheckpointConfig.save_latest", self.save_latest)
        _check_strict_bool("CheckpointConfig.save_best", self.save_best)
        _check_strict_str("CheckpointConfig.monitor", self.monitor, allow_none=True, non_empty=True)
        _check_strict_str("CheckpointConfig.mode", self.mode, non_empty=True)
        _check_strict_int("CheckpointConfig.every_n_epochs", self.every_n_epochs, min_value=1)
        _check_strict_bool("CheckpointConfig.save_optimizer_state", self.save_optimizer_state)
        _check_strict_bool("CheckpointConfig.save_rng_state", self.save_rng_state)
        _check_strict_bool("CheckpointConfig.load_best_on_fit_end", self.load_best_on_fit_end)
        if self.mode not in {"min", "max"}:
            raise ConfigurationError(f"CheckpointConfig.mode must be 'min' or 'max', got {self.mode!r}")

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> CheckpointConfig:
        return _dataclass_from_mapping(cls, data)


@dataclass(frozen=True)
class MetricScheduleConfig:
    """Declarative schedule governing when a metric is accumulated and computed."""

    every_n_epochs: int | None = 1
    every_n_steps: int | None = None
    every_n_validations: int | None = None
    on_fit_end: bool = False
    on_stage_end: bool = False
    on_procedure_end: bool = False
    on_final_evaluation: bool = False

    def __post_init__(self) -> None:
        for field_name in ("every_n_epochs", "every_n_steps", "every_n_validations"):
            _check_strict_int(f"MetricScheduleConfig.{field_name}", getattr(self, field_name), min_value=1, allow_none=True)
        for bname in ("on_fit_end", "on_stage_end", "on_procedure_end", "on_final_evaluation"):
            _check_strict_bool(f"MetricScheduleConfig.{bname}", getattr(self, bname))

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> MetricScheduleConfig:
        return _dataclass_from_mapping(cls, data)


@dataclass(frozen=True)
class TrainerConfig:
    """Typed configuration for an individual fitting operation."""

    backend: str = "torch"  # "torch" | "lightning" | "classical"
    max_epochs: int = 10
    max_steps: int | None = None
    batch_size: int = 32
    eval_batch_size: int | None = None
    gradient_accumulation_steps: int = 1
    gradient_clip_norm: float | None = None
    gradient_clip_value: float | None = None
    precision: str = "32-true"  # "32-true" | "16-mixed" | "bf16-mixed" | "64-true"
    val_check_interval_epochs: int = 1
    num_workers: int = 0
    pin_memory: bool = False
    seed: int = 0
    deterministic: bool = False
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    scheduler: SchedulerConfig | None = None
    early_stopping: EarlyStoppingConfig | None = None
    checkpointing: CheckpointConfig | None = None
    compile_model: bool = False
    manual_optimization: bool = False

    def __post_init__(self) -> None:
        _check_strict_str("TrainerConfig.backend", self.backend, non_empty=True)
        _check_strict_int("TrainerConfig.max_epochs", self.max_epochs, min_value=1)
        _check_strict_int("TrainerConfig.max_steps", self.max_steps, min_value=1, allow_none=True)
        _check_strict_int("TrainerConfig.batch_size", self.batch_size, min_value=1)
        _check_strict_int("TrainerConfig.eval_batch_size", self.eval_batch_size, min_value=1, allow_none=True)
        _check_strict_int("TrainerConfig.gradient_accumulation_steps", self.gradient_accumulation_steps, min_value=1)
        _check_strict_float("TrainerConfig.gradient_clip_norm", self.gradient_clip_norm, gt_zero=True, allow_none=True)
        _check_strict_float("TrainerConfig.gradient_clip_value", self.gradient_clip_value, gt_zero=True, allow_none=True)
        _check_strict_str("TrainerConfig.precision", self.precision, non_empty=True)
        _check_strict_int("TrainerConfig.val_check_interval_epochs", self.val_check_interval_epochs, min_value=1)
        _check_strict_int("TrainerConfig.num_workers", self.num_workers, min_value=0)
        _check_strict_bool("TrainerConfig.pin_memory", self.pin_memory)
        _check_strict_int("TrainerConfig.seed", self.seed, min_value=0)
        _check_strict_bool("TrainerConfig.deterministic", self.deterministic)
        _check_strict_bool("TrainerConfig.compile_model", self.compile_model)
        _check_strict_bool("TrainerConfig.manual_optimization", self.manual_optimization)
        if self.backend not in {"torch", "lightning", "classical"}:
            raise ConfigurationError(f"Unsupported backend: {self.backend!r}")
        if self.precision not in {"32-true", "16-mixed", "bf16-mixed", "64-true"}:
            raise ConfigurationError(f"Unsupported precision: {self.precision!r}")
        if not isinstance(self.optimizer, OptimizerConfig):
            raise ConfigurationError(f"TrainerConfig.optimizer must be OptimizerConfig, got {type(self.optimizer).__name__}")
        if self.scheduler is not None and not isinstance(self.scheduler, SchedulerConfig):
            raise ConfigurationError(f"TrainerConfig.scheduler must be SchedulerConfig or None, got {type(self.scheduler).__name__}")
        if self.early_stopping is not None and not isinstance(self.early_stopping, EarlyStoppingConfig):
            raise ConfigurationError(f"TrainerConfig.early_stopping must be EarlyStoppingConfig or None, got {type(self.early_stopping).__name__}")
        if self.checkpointing is not None and not isinstance(self.checkpointing, CheckpointConfig):
            raise ConfigurationError(f"TrainerConfig.checkpointing must be CheckpointConfig or None, got {type(self.checkpointing).__name__}")

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> TrainerConfig:
        return _dataclass_from_mapping(cls, data)
