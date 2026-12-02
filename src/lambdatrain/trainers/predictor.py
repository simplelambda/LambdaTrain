"""Standalone Predictor supporting batched inference, representations, and streaming sinks."""

from __future__ import annotations

from typing import Any

from lambdatrain.backends import TrainingBackend, get_backend
from lambdatrain.config.schema import TrainerConfig
from lambdatrain.core.protocols import ClassicalEstimatorProtocol, NativeNeuralModuleProtocol
from lambdatrain.core.types import BackendKind, ExecutionContext, PredictionResult
from lambdatrain.data import validate_population_access


class Predictor:
    """Runs batched prediction or representation extraction preserving sample IDs."""

    def __init__(
        self,
        config: TrainerConfig | dict[str, Any] | None = None,
        *,
        backend: TrainingBackend | None = None,
    ) -> None:
        if isinstance(config, dict):
            self.config = TrainerConfig.from_mapping(config)
        else:
            self.config = config or TrainerConfig()
        self._backend = backend

    def predict(
        self,
        *,
        model: Any,
        data: Any,
        model_inputs: Any = None,
        context: ExecutionContext | None = None,
        collate_fn: Any = None,
        sink: Any = None,
        **kwargs: Any,
    ) -> PredictionResult:
        validate_population_access(data, operation="predict", stage_id="Predictor.predict")
        if self._backend is not None:
            backend = self._backend
        elif isinstance(model, NativeNeuralModuleProtocol):
            backend = get_backend(BackendKind.TORCH)
        elif isinstance(model, ClassicalEstimatorProtocol):
            backend = get_backend(BackendKind.CLASSICAL)
        else:
            backend = get_backend(self.config.backend)
        return backend.predict(
            model=model,
            data=data,
            model_inputs=model_inputs,
            config=self.config,
            context=context,
            collate_fn=collate_fn,
            sink=sink,
            **kwargs,
        )
