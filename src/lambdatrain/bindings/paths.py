"""Safe dotted-path bindings and structured model invocation (no eval)."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from lambdatrain.core.errors import BindingError

_MISSING = object()


def resolve_path(
    root: Any,
    path: str,
    *,
    required: bool = True,
    default: Any = None,
) -> Any:
    """Resolve a dotted field path against nested mappings, sequences, or objects.

    Never evaluates arbitrary Python expressions.
    """
    if not isinstance(path, str) or not path.strip():
        raise BindingError(f"Binding path must be a non-empty string, got {path!r}")
    if path == ".":
        return root

    current: Any = root
    parts = path.split(".")
    for idx, part in enumerate(parts):
        if current is None:
            if required:
                prefix = ".".join(parts[:idx])
                raise BindingError(
                    f"Cannot resolve {path!r}: intermediate value at {prefix!r} is None",
                    details={"path": path, "failed_segment": part},
                )
            return default

        nxt = _MISSING
        if isinstance(current, Mapping):
            if part in current:
                nxt = current[part]
        elif isinstance(current, (list, tuple)) and part.isdigit():
            pos = int(part)
            if 0 <= pos < len(current):
                nxt = current[pos]
        if nxt is _MISSING:
            # Allow attribute access on structured containers (e.g. StructuredBatch, dataclasses)
            if not part.startswith("_") and hasattr(current, part):
                nxt = getattr(current, part)
        if nxt is _MISSING:
            if required:
                available = (
                    sorted(str(k) for k in current.keys())
                    if isinstance(current, Mapping)
                    else None
                )
                raise BindingError(
                    f"Missing required binding path {path!r} (segment {part!r} not found)",
                    details={"path": path, "failed_segment": part, "available_keys": available},
                )
            return default
        current = nxt
    return current


def resolve_bindings(
    context: Mapping[str, Any],
    bindings: Mapping[str, str],
    *,
    optional: Sequence[str] = (),
) -> dict[str, Any]:
    """Resolve a mapping of ``{target_arg: dotted_path}`` from a context dictionary."""
    optional_set = set(optional)
    resolved: dict[str, Any] = {}
    for arg_name, path in bindings.items():
        val = resolve_path(
            context,
            path,
            required=arg_name not in optional_set,
            default=None,
        )
        if val is not None or arg_name not in optional_set:
            resolved[arg_name] = val
    return resolved


@dataclass(frozen=True)
class ModelInputBinding:
    """Declarative or callable binding from a batch to native model invocation arguments."""

    positional: tuple[str, ...] = ()
    keyword: dict[str, str] = field(default_factory=dict)
    pass_full_batch: bool = False
    adapter: Callable[[Any], tuple[tuple[Any, ...], dict[str, Any]]] | None = None

    @classmethod
    def from_spec(
        cls,
        spec: str | Sequence[str] | Mapping[str, str] | ModelInputBinding | Callable[..., Any] | None,
    ) -> ModelInputBinding | None:
        if spec is None:
            return None
        if isinstance(spec, cls):
            return spec
        if callable(spec):
            return cls(adapter=spec)
        if isinstance(spec, str):
            return cls(positional=(spec,))
        if isinstance(spec, Mapping):
            return cls(keyword={str(k): str(v) for k, v in spec.items()})
        if isinstance(spec, Sequence):
            return cls(positional=tuple(str(x) for x in spec))
        raise BindingError(f"Unsupported model input binding specification: {type(spec).__name__}")


def invoke_model(
    model: Any,
    batch: Any,
    binding: ModelInputBinding | str | Sequence[str] | Mapping[str, str] | Callable[..., Any] | None = None,
) -> Any:
    """Invoke a native model (e.g. torch.nn.Module) using structured bindings."""
    resolved_binding = ModelInputBinding.from_spec(binding)
    if resolved_binding is None:
        # Sensible, safe default for ordinary supervised batches:
        # (x, y) tuple/list -> model(x); dict with 'x'/'inputs'/'features' -> model(val);
        # otherwise pass batch directly.
        if isinstance(batch, (tuple, list)) and len(batch) >= 1:
            return model(batch[0])
        if isinstance(batch, Mapping):
            for key in ("x", "inputs", "features"):
                if key in batch:
                    return model(batch[key])
        return model(batch)

    if resolved_binding.adapter is not None:
        adapted = resolved_binding.adapter(batch)
        if (
            isinstance(adapted, tuple)
            and len(adapted) == 2
            and isinstance(adapted[0], tuple)
            and isinstance(adapted[1], Mapping)
        ):
            return model(*adapted[0], **adapted[1])
        return model(adapted)

    if resolved_binding.pass_full_batch:
        return model(batch)

    ctx = {"batch": batch} if not (isinstance(batch, Mapping) and "batch" in batch) else batch

    def _lookup(path: str) -> Any:
        if path.startswith("batch."):
            return resolve_path(ctx, path, required=True)
        return resolve_path(batch, path, required=True)

    args = tuple(_lookup(p) for p in resolved_binding.positional)
    kwargs = {k: _lookup(p) for k, p in resolved_binding.keyword.items()}
    return model(*args, **kwargs)


def normalize_model_outputs(outputs: Any, *, default_key: str = "predictions") -> dict[str, Any]:
    """Normalize raw model outputs into a dictionary while preserving structured outputs."""
    if isinstance(outputs, Mapping):
        return dict(outputs)
    return {default_key: outputs}
