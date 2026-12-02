"""Field bindings and structured model invocation."""

from lambdatrain.bindings.paths import (
    ModelInputBinding,
    invoke_model,
    normalize_model_outputs,
    resolve_bindings,
    resolve_path,
)

__all__ = [
    "ModelInputBinding",
    "invoke_model",
    "normalize_model_outputs",
    "resolve_bindings",
    "resolve_path",
]
