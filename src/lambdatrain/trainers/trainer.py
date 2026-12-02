"""High-level Trainer facade over backend-neutral learning primitives."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from lambdatrain.backends import TrainingBackend, get_backend
from lambdatrain.config.schema import TrainerConfig
from lambdatrain.core.errors import LeakageError
from lambdatrain.core.protocols import ClassicalEstimatorProtocol, NativeNeuralModuleProtocol
from lambdatrain.core.types import BackendKind, ExecutionContext, TrainingResult
from lambdatrain.data import DataBundle, extract_provenance, validate_population_access


def _infer_backend_kind(model: Any, config: TrainerConfig) -> BackendKind:
    if config.backend == "classical":
        return BackendKind.CLASSICAL
    if config.backend == "lightning":
        return BackendKind.LIGHTNING
    if isinstance(model, NativeNeuralModuleProtocol):
        return BackendKind.TORCH
    if isinstance(model, ClassicalEstimatorProtocol):
        return BackendKind.CLASSICAL
    return BackendKind(config.backend)


class Trainer:
    """Executes an individual model fitting operation through a TrainingBackend.

    Supports both concise ordinary supervised usage and full structured/multi-domain
    configurations over the exact same execution primitives.
    """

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

    def fit(
        self,
        *,
        model: Any,
        train_data: Any = None,
        val_data: Any = None,
        data: DataBundle | None = None,
        objective: Any = None,
        loss: Any = None,
        metrics: Sequence[Any] = (),
        context: ExecutionContext | None = None,
        collate_fn: Any = None,
        train_sampler: Any = None,
        train_batch_sampler: Any = None,
        resume_from: str | None = None,
        frozen_modules: Sequence[str] = (),
        **kwargs: Any,
    ) -> TrainingResult:
        if data is not None:
            train_data = data.train if train_data is None else train_data
            val_data = data.val if val_data is None else val_data
            collate_fn = data.collate_fn if collate_fn is None else collate_fn

        # Enforce managed PopulationProvenance at the fundamental Trainer.fit() boundary!
        validate_population_access(train_data, operation="fit", stage_id="Trainer.fit(train_data)")
        if val_data is not None:
            val_prov = extract_provenance(val_data)
            if val_prov is not None:
                val_prov.check_operation("evaluate", stage_id="Trainer.fit(val_data)")
                if val_prov.protocol == "inductive" and val_prov.population in ("test", "outer_eval"):
                    raise LeakageError(
                        f"Trainer.fit(val_data) cannot use reserved {val_prov.population!r} population "
                        "for training-time validation/early-stopping under inductive protocol",
                        code="PROVENANCE_LEAKAGE",
                    )

        effective_objective = objective if objective is not None else loss
        backend = self._backend or get_backend(_infer_backend_kind(model, self.config))
        return backend.fit(
            model=model,
            train_data=train_data,
            val_data=val_data,
            objective=effective_objective,
            metrics=metrics,
            config=self.config,
            context=context,
            collate_fn=collate_fn,
            train_sampler=train_sampler,
            train_batch_sampler=train_batch_sampler,
            resume_from=resume_from,
            frozen_modules=frozen_modules,
            **kwargs,
        )
