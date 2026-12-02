"""Component catalog with lazy resolution, static schema lookup, and external registration."""

from __future__ import annotations

import builtins
import importlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from lambdatrain.config.loader import validate_against_schema
from lambdatrain.config.schema import ComponentSpec, schema_from_callable
from lambdatrain.core.errors import ConfigurationError, UnknownComponentError
from lambdatrain.registry.descriptor import ComponentDescriptor

_BUILTIN_SCHEMAS_PATH = Path(__file__).with_name("builtin_schemas.json")


class ComponentCatalog:
    """Registry of configurable LambdaTrain components.

    Supports backend-independent listing, metadata inspection, static JSON Schema
    validation (without importing heavy backends), and explicit external registration.
    """

    def __init__(self) -> None:
        self._descriptors: dict[str, ComponentDescriptor] = {}
        self._aliases: dict[str, str] = {}
        self._packaged_schemas: dict[str, dict[str, Any]] | None = None

    def register(
        self,
        descriptor: ComponentDescriptor,
        *,
        overwrite: bool = False,
    ) -> ComponentDescriptor:
        if descriptor.id in self._descriptors and not overwrite:
            raise ConfigurationError(
                f"Component {descriptor.id!r} is already registered",
                code="DUPLICATE_COMPONENT",
            )
        self._descriptors[descriptor.id] = descriptor
        for alias in descriptor.aliases:
            if alias in self._aliases and self._aliases[alias] != descriptor.id and not overwrite:
                raise ConfigurationError(
                    f"Alias {alias!r} is already registered to {self._aliases[alias]!r}",
                    code="DUPLICATE_ALIAS",
                )
            self._aliases[alias] = descriptor.id
        return descriptor

    def resolve_id(self, identifier: str) -> str:
        if identifier in self._descriptors:
            return identifier
        if identifier in self._aliases:
            return self._aliases[identifier]
        raise UnknownComponentError(identifier)

    def get(self, identifier: str) -> ComponentDescriptor:
        return self._descriptors[self.resolve_id(identifier)]

    def list(self, *, category: str | None = None) -> list[ComponentDescriptor]:
        items = list(self._descriptors.values())
        if category is not None:
            items = [d for d in items if d.category == category]
        return sorted(items, key=lambda d: d.id)

    def categories(self) -> builtins.list[str]:
        return sorted({d.category for d in self._descriptors.values()})

    def _load_packaged_schemas(self) -> dict[str, dict[str, Any]]:
        if self._packaged_schemas is None:
            if _BUILTIN_SCHEMAS_PATH.exists():
                raw = json.loads(_BUILTIN_SCHEMAS_PATH.read_text(encoding="utf-8"))
                self._packaged_schemas = dict(raw.get("schemas", {}))
            else:
                self._packaged_schemas = {}
        return self._packaged_schemas

    def schema(self, identifier: str) -> dict[str, Any]:
        """Return JSON Schema for a component without importing heavy backends when packaged."""
        desc = self.get(identifier)
        if desc.config_schema is not None:
            return dict(desc.config_schema)
        packaged = self._load_packaged_schemas().get(desc.id)
        if packaged is not None:
            return dict(packaged)
        target = self._resolve_target(desc)
        return schema_from_callable(target)

    def validate(self, spec: ComponentSpec | Mapping[str, Any]) -> ComponentSpec:
        parsed = spec if isinstance(spec, ComponentSpec) else ComponentSpec.from_mapping(spec)
        desc = self.get(parsed.type)
        schema = self.schema(desc.id)
        validate_against_schema(parsed.params, schema)
        return ComponentSpec(type=desc.id, params=dict(parsed.params))

    def _resolve_target(self, desc: ComponentDescriptor) -> Any:
        if desc.factory is not None:
            return desc.factory
        if ":" not in desc.target:
            raise ConfigurationError(f"Invalid component target {desc.target!r} for {desc.id!r}")
        mod_name, attr_name = desc.target.split(":", 1)
        module = importlib.import_module(mod_name)
        return getattr(module, attr_name)

    def build(self, spec: ComponentSpec | Mapping[str, Any], **overrides: Any) -> Any:
        """Validate and instantiate a registered component. Never executes arbitrary imports."""
        parsed = spec if isinstance(spec, ComponentSpec) else ComponentSpec.from_mapping(spec)
        desc = self.get(parsed.type)
        merged = dict(parsed.params)
        merged.update(overrides)
        # Validate only JSON-like values if no live objects were injected in overrides
        if not overrides:
            validate_against_schema(merged, self.schema(desc.id))
        target = self._resolve_target(desc)
        return target(**merged)

    def build_with_context(
        self,
        spec: ComponentSpec | Mapping[str, Any],
        *,
        runtime_args: tuple[Any, ...] = (),
        runtime_kwargs: Mapping[str, Any] | None = None,
        context: Any = None,
        validate_params: bool = True,
        exclude_from_validation: tuple[str, ...] = ("params", "optimizer", "context"),
    ) -> Any:
        """Validate user params and instantiate a registered component with explicit runtime dependencies.

        Separates declarative user configuration (``spec.params``) from live runtime objects
        (``runtime_args``, ``runtime_kwargs``, ``context``). ``context`` is forwarded ONLY when
        the target factory explicitly declares a named ``context`` parameter (never implicitly
        into ``**kwargs``).
        """
        import inspect

        parsed = spec if isinstance(spec, ComponentSpec) else ComponentSpec.from_mapping(spec)
        desc = self.get(parsed.type)
        user_params = dict(parsed.params)
        if validate_params:
            raw_schema = dict(self.schema(desc.id))
            if "required" in raw_schema:
                raw_schema["required"] = [r for r in raw_schema["required"] if r not in exclude_from_validation]
            if "properties" in raw_schema:
                raw_schema["properties"] = {
                    k: v for k, v in raw_schema["properties"].items() if k not in exclude_from_validation
                }
            validate_against_schema(user_params, raw_schema)

        target = self._resolve_target(desc)
        call_kwargs: dict[str, Any] = {}
        if runtime_kwargs:
            call_kwargs.update(runtime_kwargs)
        call_kwargs.update(user_params)
        if context is not None:
            sig = inspect.signature(target)
            if "context" in sig.parameters and "context" not in call_kwargs:
                call_kwargs["context"] = context
        return target(*runtime_args, **call_kwargs)


_DEFAULT_CATALOG: ComponentCatalog | None = None


def default_catalog() -> ComponentCatalog:
    """Return the global built-in LambdaTrain component catalog."""
    global _DEFAULT_CATALOG
    if _DEFAULT_CATALOG is None:
        from lambdatrain.registry.builtins import register_builtin_components

        cat = ComponentCatalog()
        register_builtin_components(cat)
        _DEFAULT_CATALOG = cat
    return _DEFAULT_CATALOG
