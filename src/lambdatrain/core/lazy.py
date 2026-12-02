"""Lazy import and optional dependency helpers."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from typing import Any

from lambdatrain.core.errors import MissingDependencyError


class LazyExports:
    """Install PEP 562 lazy attribute lookup on a package module."""

    def __init__(self, exports: Mapping[str, str]) -> None:
        self._exports = dict(exports)

    @classmethod
    def install(cls, module_globals: dict[str, Any], exports: Mapping[str, str]) -> None:
        helper = cls(exports)
        existing_all = list(module_globals.get("__all__", []))
        for name in exports:
            if name not in existing_all:
                existing_all.append(name)
        module_globals["__all__"] = existing_all

        def __getattr__(name: str) -> Any:
            target = helper._exports.get(name)
            if target is None:
                raise AttributeError(
                    f"module {module_globals.get('__name__', '<unknown>')!r} has no attribute {name!r}"
                )
            if ":" in target:
                mod_name, attr_name = target.split(":", 1)
                value = getattr(importlib.import_module(mod_name), attr_name)
            else:
                value = importlib.import_module(target)
            module_globals[name] = value
            return value

        def __dir__() -> list[str]:
            return sorted(set(module_globals) | set(helper._exports))

        module_globals["__getattr__"] = __getattr__
        module_globals["__dir__"] = __dir__


def require_dependency(
    module_name: str,
    *,
    extra: str | None = None,
    feature: str | None = None,
) -> Any:
    """Import an optional dependency or raise an actionable MissingDependencyError."""
    try:
        return importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name == module_name or (exc.name is not None and module_name.startswith(exc.name + ".")):
            raise MissingDependencyError(module_name, extra=extra, feature=feature) from exc
        raise
