"""Training backends (PyTorch, Lightning, Classical)."""

from lambdatrain.backends.base import (
    BackendCapabilities,
    TrainingBackend,
    get_backend,
    resolve_torch_device,
)

__all__ = [
    "BackendCapabilities",
    "TrainingBackend",
    "get_backend",
    "resolve_torch_device",
]
