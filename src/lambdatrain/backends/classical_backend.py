"""Native classical estimator backend (scikit-learn compatible, zero PyTorch dependency)."""

from __future__ import annotations

import inspect
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from lambdatrain.backends.base import BackendCapabilities, TrainingBackend
from lambdatrain.config.schema import TrainerConfig
from lambdatrain.core.errors import ContractError
from lambdatrain.core.reproducibility import seed_everything
from lambdatrain.core.types import (
    BackendKind,
    EvaluationResult,
    ExecutionContext,
    PredictionResult,
    RecoveryBoundary,
    StopReason,
    TrainingResult,
)
from lambdatrain.data import ArrayDataAdapter
from lambdatrain.metrics import MetricScheduler
from lambdatrain.telemetry import EventKind, LearningEvent, emit_event


def _extract_xy(data: Any) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, tuple[Any, ...]]:
    if isinstance(data, ArrayDataAdapter):
        X, y, w = data.as_arrays()
        return X, y, w, data.sample_ids
    if isinstance(data, tuple) and len(data) in (2, 3):
        X = np.asarray(data[0])
        y = None if data[1] is None else np.asarray(data[1])
        w = np.asarray(data[2]) if len(data) == 3 and data[2] is not None else None
        return X, y, w, tuple(range(X.shape[0]))
    if isinstance(data, Mapping):
        X = np.asarray(data["x"] if "x" in data else data["X"])
        y_raw = data.get("y", data.get("targets"))
        y = None if y_raw is None else np.asarray(y_raw)
        w_raw = data.get("sample_weight", data.get("weights"))
        w = None if w_raw is None else np.asarray(w_raw)
        ids = tuple(data.get("sample_ids", range(X.shape[0])))
        return X, y, w, ids
    raise ContractError(
        "ClassicalTrainingBackend expects ArrayDataAdapter, (X, y[, sample_weight]) tuple, or {'x', 'y'} mapping"
    )


class ClassicalTrainingBackend(TrainingBackend):
    """Native classical estimator backend (never simulates epochs or gradient early stopping)."""

    kind = BackendKind.CLASSICAL

    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            kind=BackendKind.CLASSICAL,
            recovery_boundary=RecoveryBoundary.NONE,
            supports_resume=False,
            supports_compile=False,
            supports_manual_optimization=False,
            supports_gradient_accumulation=False,
            supports_precisions=("32-true", "64-true"),
            supports_train_metrics=False,
            supports_step_scheduling=False,
            supports_cuda=False,
        )

    def fit(
        self,
        *,
        model: Any,
        train_data: Any,
        val_data: Any = None,
        objective: Any = None,
        metrics: Sequence[Any] = (),
        config: TrainerConfig | None = None,
        context: ExecutionContext | None = None,
        resume_from: str | None = None,
        **kwargs: Any,
    ) -> TrainingResult:
        cfg = config or TrainerConfig(backend="classical")
        self.validate_fit_config(cfg, resume_from=resume_from, objective=objective)
        ctx = context or ExecutionContext(seed=cfg.seed)
        repro = seed_everything(ctx.seed if ctx.seed != 0 else cfg.seed, include_torch=False)

        X_train, y_train, w_train, _ = _extract_xy(train_data)
        emit_event(
            ctx.telemetry,
            LearningEvent(kind=EventKind.FIT_STARTED, operation_id=ctx.operation_id, payload={"backend": "classical"}),
        )

        fit_kwargs: dict[str, Any] = {}
        if w_train is not None:
            sig = inspect.signature(model.fit)
            if "sample_weight" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            ):
                fit_kwargs["sample_weight"] = w_train

        if y_train is None:
            model.fit(X_train, **fit_kwargs)
        else:
            model.fit(X_train, y_train, **fit_kwargs)

        final_metrics: dict[str, Any] = {}
        final_scalars: dict[str, float] = {}
        val_history: list[dict[str, Any]] = []
        if val_data is not None:
            ev = self.evaluate(model=model, data=val_data, metrics=metrics, config=cfg, context=ctx, population="validation")
            final_metrics = ev.metrics
            final_scalars = ev.scalars
            val_history.append({"epoch": 1, **ev.scalars})

        emit_event(
            ctx.telemetry,
            LearningEvent(
                kind=EventKind.FIT_COMPLETED,
                operation_id=ctx.operation_id,
                payload={"stop_reason": StopReason.COMPLETED_BUDGET.value, "final_scalars": final_scalars},
            ),
        )
        return TrainingResult(
            model=model,
            backend=self.kind,
            stop_reason=StopReason.COMPLETED_BUDGET,
            completed_epochs=1,
            completed_steps=1,
            validation_history=val_history,
            final_metrics=final_metrics,
            final_scalars=final_scalars,
            recovery_boundary=RecoveryBoundary.NONE,
            reproducibility=repro,
        )

    def evaluate(
        self,
        *,
        model: Any,
        data: Any,
        metrics: Sequence[Any] = (),
        objective: Any = None,
        model_inputs: Any = None,
        config: TrainerConfig | None = None,
        context: ExecutionContext | None = None,
        population: str = "evaluation",
        on_final_evaluation: bool = True,
        **kwargs: Any,
    ) -> EvaluationResult:
        ctx = context or ExecutionContext()
        X, y, _, _ = _extract_xy(data)
        preds = model.predict(X)
        proba = model.predict_proba(X) if hasattr(model, "predict_proba") else None

        scheduler = MetricScheduler(metrics, population=population)
        scheduler.begin_pass(on_final_evaluation=on_final_evaluation)

        obs: dict[str, Any] = {
            "predictions": preds,
            "outputs": {"predictions": preds, "probabilities": proba},
            "targets": y,
            "batch": {"x": X, "y": y},
        }
        if proba is not None and proba.ndim == 2 and proba.shape[1] == 2:
            obs["outputs"]["positive_probabilities"] = proba[:, 1]
        scheduler.update(obs)
        m_res, scalars = scheduler.compute(synchronize=False)

        emit_event(
            ctx.telemetry,
            LearningEvent(
                kind=EventKind.EVALUATION_COMPLETED,
                operation_id=ctx.operation_id,
                population=population,
                payload={"scalars": scalars, "num_samples": int(X.shape[0])},
            ),
        )
        return EvaluationResult(
            metrics=m_res,
            scalars=scalars,
            population=population,
            num_samples=int(X.shape[0]),
            num_batches=1,
        )

    def predict(
        self,
        *,
        model: Any,
        data: Any,
        config: TrainerConfig | None = None,
        context: ExecutionContext | None = None,
        sink: Any = None,
        use_proba: bool = False,
        **kwargs: Any,
    ) -> PredictionResult:
        X, _, _, ids = _extract_xy(data)
        if use_proba:
            if not hasattr(model, "predict_proba"):
                raise ContractError(f"Estimator {type(model).__name__} does not support predict_proba")
            preds = model.predict_proba(X)
        else:
            preds = model.predict(X)
        if sink is not None:
            sink(preds, ids, data)
            return PredictionResult(predictions=None, sample_ids=ids, num_samples=int(X.shape[0]), num_batches=1, streamed=True)
        return PredictionResult(predictions=preds, sample_ids=ids, num_samples=int(X.shape[0]), num_batches=1, streamed=False)
