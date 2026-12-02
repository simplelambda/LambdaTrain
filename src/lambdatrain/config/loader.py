"""Configuration parsing, dumping, YAML loading, and JSON Schema validation."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import jsonschema
import yaml

from lambdatrain.config.schema import ComponentSpec, _dataclass_from_mapping
from lambdatrain.core.errors import ConfigurationError


def _to_jsonable(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return _to_jsonable(asdict(value))
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(v) for v in value]
    return value


def validate_against_schema(payload: Any, schema: Mapping[str, Any]) -> None:
    """Validate a JSON-compatible payload against a Draft 2020-12 JSON Schema."""
    validator = jsonschema.Draft202012Validator(dict(schema))
    errors = sorted(validator.iter_errors(payload), key=lambda e: list(e.path))
    if errors:
        first = errors[0]
        loc = ".".join(str(p) for p in first.path) or "<root>"
        raise ConfigurationError(
            f"Schema validation failed at {loc}: {first.message}",
            code="SCHEMA_VALIDATION_ERROR",
            details={"path": loc, "error": first.message},
        )


def parse_config(source: Mapping[str, Any] | str | Path, config_cls: type[Any] | None = None) -> Any:
    """Parse a mapping, JSON string, or YAML/JSON file into a typed config or dict."""
    if isinstance(source, Path):
        text = source.read_text(encoding="utf-8")
        data = yaml.safe_load(text)
    elif isinstance(source, str):
        is_file = False
        if "\n" not in source and len(source) < 512:
            try:
                path = Path(source)
                is_file = path.exists() and path.is_file()
            except OSError:
                is_file = False
        if is_file:
            data = yaml.safe_load(Path(source).read_text(encoding="utf-8"))
        else:
            data = yaml.safe_load(source)
    elif isinstance(source, Mapping):
        data = dict(source)
    else:
        raise ConfigurationError(f"Unsupported config source type: {type(source).__name__}")

    if not isinstance(data, Mapping):
        raise ConfigurationError("Configuration document must deserialize to a mapping")

    if config_cls is None:
        return dict(data)
    if config_cls is ComponentSpec:
        return ComponentSpec.from_mapping(data)
    if is_dataclass(config_cls):
        return _dataclass_from_mapping(config_cls, data)
    raise ConfigurationError(f"Unsupported target config class: {config_cls!r}")


def dump_config(config: Any, *, format: str = "json") -> str:
    """Serialize a typed configuration or mapping to JSON or YAML."""
    payload = _to_jsonable(config)
    if format == "json":
        return json.dumps(payload, indent=2, sort_keys=True)
    if format == "yaml":
        return str(yaml.safe_dump(payload, sort_keys=True))
    raise ConfigurationError(f"Unsupported serialization format: {format!r}")
