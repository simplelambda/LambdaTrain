"""Standalone Evaluator performing inference-only scientific evaluation."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from lambdatrain.backends import TrainingBackend, get_backend
from lambdatrain.config.schema import TrainerConfig
from lambdatrain.core.protocols import ClassicalEstimatorProtocol, NativeNeuralModuleProtocol
from lambdatrain.core.types import BackendKind, EvaluationResult, ExecutionContext
from lambdatrain.data import validate_population_access


class Evaluator:
    """Evaluates an already fitted model without mutating parameters or module modes."""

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

    def evaluate(
        self,
        *,
        model: Any,
        data: Any,
        metrics: Sequence[Any] = (),
        objective: Any = None,
        model_inputs: Any = None,
        context: ExecutionContext | None = None,
        collate_fn: Any = None,
        population: str = "evaluation",
        on_final_evaluation: bool = True,
        **kwargs: Any,
    ) -> EvaluationResult:
        validate_population_access(data, operation="evaluate", stage_id="Evaluator.evaluate")
        if self._backend is not None:
            backend = self._backend
        elif isinstance(model, NativeNeuralModuleProtocol):
            backend = get_backend(BackendKind.TORCH)
        elif isinstance(model, ClassicalEstimatorProtocol):
            backend = get_backend(BackendKind.CLASSICAL)
        else:
            backend = get_backend(self.config.backend)
        return backend.evaluate(
            model=model,
            data=data,
            metrics=metrics,
            objective=objective,
            model_inputs=model_inputs,
            config=self.config,
            context=context,
            collate_fn=collate_fn,
            population=population,
            on_final_evaluation=on_final_evaluation,
            **kwargs,
        )
