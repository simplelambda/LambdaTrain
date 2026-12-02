"""Composable learning stages, polymorphic recovery contracts, and procedure state management."""

from __future__ import annotations

import copy
import hashlib
import json
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from lambdatrain.checkpointing import (
    FreezePolicy,
    TransferReport,
    apply_freeze_policy,
    compute_callable_identity,
    compute_component_identity,
    compute_data_fingerprint,
    compute_learned_state_fingerprint,
    compute_metric_spec_fingerprint,
    compute_model_fingerprint,
    compute_objective_fingerprint,
    transfer_state_dict,
)
from lambdatrain.config.loader import dump_config
from lambdatrain.config.schema import TrainerConfig
from lambdatrain.core.errors import ContractError, LeakageError
from lambdatrain.core.reproducibility import derive_seed
from lambdatrain.core.types import (
    BackendKind,
    EvaluationResult,
    ExecutionContext,
    MetricStatus,
    PredictionResult,
    StageResult,
    StageStatus,
    StopReason,
    TrainingResult,
)
from lambdatrain.data.provenance import validate_population_access
from lambdatrain.metrics.base import MetricResult
from lambdatrain.telemetry import EventKind, LearningEvent, emit_event
from lambdatrain.trainers import Evaluator, Predictor, Trainer

_TERMINAL_FAILURE_STATUSES = frozenset(
    {
        StageStatus.CANCELLED.value,
        StageStatus.INTERRUPTED.value,
        StageStatus.FAILED.value,
    }
)


def _serialize_metric_results(metrics: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for key, val in metrics.items():
        if isinstance(val, MetricResult):
            raw_val = val.value
            safe_val: Any = raw_val if isinstance(raw_val, (int, float, str, bool, type(None), list, dict)) else val.scalar
            out[key] = {
                "name": val.name,
                "status": val.status.value,
                "scalar": val.scalar,
                "value": safe_val,
            }
    return out


def _deserialize_metric_results(raw: Mapping[str, Any]) -> dict[str, MetricResult]:
    out: dict[str, MetricResult] = {}
    for key, item in raw.items():
        if isinstance(item, Mapping):
            try:
                status = MetricStatus(item.get("status", MetricStatus.COMPUTED.value))
            except ValueError:
                status = MetricStatus.COMPUTED
            out[key] = MetricResult(
                name=str(item.get("name", key)),
                status=status,
                value=item.get("value"),
                scalar=item.get("scalar"),
            )
    return out


def _safe_ckpt_name(execution_path: str, suffix: str) -> str:
    clean = execution_path.replace("/", "__").replace(" ", "_")
    return f"{clean}_{suffix}"


@dataclass(frozen=True)
class StageRecoverySpec:
    """Declarative polymorphic recovery contract exposed by every Stage."""

    recoverable: bool = False
    persist_receipt: bool = True
    replay_policy: str = "rerun"  # "restore" | "rerun" | "forbid_replay"
    is_compound: bool = False


@dataclass
class ProcedureState:
    """Mutable execution state of a LearningProcedure with explicit accepted vs candidate separation."""

    artifacts: dict[str, Any] = field(default_factory=dict)
    accepted: dict[str, Any] = field(default_factory=dict)
    candidate: dict[str, Any] = field(default_factory=dict)
    stage_results: list[StageResult] = field(default_factory=list)
    allowed_populations: frozenset[str] | None = None
    provenance: list[dict[str, Any]] = field(default_factory=list)

    def get(self, key: str, default: Any = None) -> Any:
        if key in self.artifacts:
            return self.artifacts[key]
        if key in self.accepted:
            return self.accepted[key]
        return default

    def require(self, key: str) -> Any:
        if key in self.artifacts:
            return self.artifacts[key]
        if key in self.accepted:
            return self.accepted[key]
        raise ContractError(f"Required procedure artifact {key!r} is missing", code="MISSING_STAGE_INPUT")

    def set_artifact(self, key: str, value: Any) -> None:
        self.artifacts[key] = value

    def set_candidate(self, key: str, value: Any) -> None:
        self.candidate[key] = value

    def commit_candidate(self, keys: Sequence[str] | None = None) -> None:
        """Promote candidate state into accepted state and artifacts."""
        to_commit = list(self.candidate.keys()) if keys is None else list(keys)
        for k in to_commit:
            if k in self.candidate:
                self.accepted[k] = self.candidate[k]
                self.artifacts[k] = self.candidate[k]
        self.candidate.clear()

    def reject_candidate(self) -> None:
        """Discard uncommitted candidate state without mutating accepted state."""
        self.candidate.clear()

    def check_population(self, population: str | None, stage_id: str) -> None:
        if population is None or self.allowed_populations is None:
            return
        if population not in self.allowed_populations:
            raise LeakageError(
                f"Stage {stage_id!r} attempted to access disallowed population {population!r} "
                f"(allowed: {sorted(self.allowed_populations)})",
                code="DISALLOWED_POPULATION",
            )


class Stage(ABC):
    """Base contract for an individual stage inside a LearningProcedure."""

    stage_type: str = "stage"

    def __init__(
        self,
        stage_id: str,
        *,
        population: str | None = None,
        required_inputs: Sequence[str] = (),
        declared_outputs: Sequence[str] = (),
    ) -> None:
        if not stage_id or not stage_id.strip():
            raise ContractError("stage_id must be non-empty")
        self.stage_id = stage_id
        self.population = population
        self.required_inputs = tuple(required_inputs)
        self.declared_outputs = tuple(declared_outputs)

    def validate_inputs(self, state: ProcedureState) -> None:
        state.check_population(self.population, self.stage_id)
        for key in self.required_inputs:
            if key not in state.artifacts and key not in state.accepted:
                raise ContractError(
                    f"Stage {self.stage_id!r} missing required input {key!r}",
                    code="MISSING_STAGE_INPUT",
                )

    def recovery_spec(self) -> StageRecoverySpec:
        """Return this stage's polymorphic recovery and replay policy."""
        return StageRecoverySpec(recoverable=False, persist_receipt=True, replay_policy="rerun")

    def stage_fingerprint(self, state: ProcedureState, *, strict: bool = False) -> str:
        """Compute a deterministic scientific fingerprint of this stage's config and pre-execution inputs."""
        input_fps = {
            k: compute_data_fingerprint(state.get(k), strict=strict)
            for k in sorted(self.required_inputs)
        }
        payload = {
            "version": "stage-fp:4",
            "stage_id": self.stage_id,
            "stage_type": self.stage_type,
            "population": self.population,
            "required_inputs": list(self.required_inputs),
            "input_identities": input_fps,
            "declared_outputs": list(self.declared_outputs),
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:24]

    def capture_recovery_record(
        self,
        state: ProcedureState,
        result: StageResult,
        store: Any,
        execution_path: str,
    ) -> dict[str, Any] | None:
        """Serialize committed stage outputs into a JSON-safe recovery record (and optional checkpoints)."""
        return None

    def restore_from_record(
        self,
        state: ProcedureState,
        record: Mapping[str, Any],
        store: Any,
        execution_path: str,
    ) -> StageResult | None:
        """Restore committed stage outputs into ``state`` from a verified recovery record."""
        return None

    @abstractmethod
    def run(
        self,
        state: ProcedureState,
        context: ExecutionContext,
        *,
        runner: Callable[..., StageResult] | None = None,
    ) -> StageResult:
        """Execute the stage and return a typed StageResult."""


class FitStage(Stage):
    """Stage executing an individual model fitting operation."""

    stage_type = "fit"

    def __init__(
        self,
        stage_id: str,
        *,
        model_key: str | None = None,
        model_factory: Callable[[ProcedureState], Any] | None = None,
        train_data_key: str = "train_data",
        val_data_key: str | None = None,
        objective: Any = None,
        objective_key: str | None = None,
        metrics: Sequence[Any] = (),
        config: TrainerConfig | None = None,
        collate_fn: Any = None,
        output_model_key: str = "model",
        output_result_key: str | None = None,
        as_candidate: bool = False,
        clone_model_before_fit: bool = False,
        frozen_modules_key: str | None = None,
        population: str | None = "train",
    ) -> None:
        req = [train_data_key]
        if model_key is not None and model_factory is None:
            req.append(model_key)
        super().__init__(
            stage_id,
            population=population,
            required_inputs=req,
            declared_outputs=(output_model_key,),
        )
        self.model_key = model_key
        self.model_factory = model_factory
        self.train_data_key = train_data_key
        self.val_data_key = val_data_key
        self.objective = objective
        self.objective_key = objective_key
        self.metrics = tuple(metrics)
        self.config = config or TrainerConfig()
        self.collate_fn = collate_fn
        self.output_model_key = output_model_key
        self.output_result_key = output_result_key or f"{stage_id}_result"
        self.as_candidate = as_candidate
        self.clone_model_before_fit = clone_model_before_fit
        self.frozen_modules_key = frozen_modules_key

    def recovery_spec(self) -> StageRecoverySpec:
        return StageRecoverySpec(recoverable=True, persist_receipt=True, replay_policy="restore")

    def stage_fingerprint(self, state: ProcedureState, *, strict: bool = False) -> str:
        train_data = state.get(self.train_data_key)
        val_data = state.get(self.val_data_key) if self.val_data_key else None
        obj = state.get(self.objective_key) if self.objective_key else self.objective
        # Capture actual initial learned-state identity (model_key) OR verified factory+closure identity (model_factory)!
        if self.model_factory is None and self.model_key is not None:
            init_model = state.get(self.model_key)
            init_state_fp = compute_learned_state_fingerprint(init_model)
            init_arch_fp = compute_model_fingerprint(init_model) if init_model is not None else "none"
        else:
            init_state_fp, _ = compute_callable_identity(self.model_factory, strict=strict)
            init_arch_fp = "factory"
        payload = {
            "version": "fit-stage-fp:4",
            "stage_id": self.stage_id,
            "population": self.population,
            "as_candidate": self.as_candidate,
            "output_model_key": self.output_model_key,
            "output_result_key": self.output_result_key,
            "config_json": dump_config(self.config, format="json"),
            "init_state_fp": init_state_fp,
            "init_arch_fp": init_arch_fp,
            "train_data_fp": compute_data_fingerprint(train_data, strict=strict),
            "val_data_fp": compute_data_fingerprint(val_data, strict=strict),
            "objective_fp": compute_objective_fingerprint(obj, strict=strict) if obj is not None else "none",
            "metrics_fps": [compute_metric_spec_fingerprint(m, strict=strict) for m in self.metrics],
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:24]

    def capture_recovery_record(
        self,
        state: ProcedureState,
        result: StageResult,
        store: Any,
        execution_path: str,
    ) -> dict[str, Any] | None:
        fit_res = result.outputs.get(self.output_result_key)
        if not isinstance(fit_res, TrainingResult):
            return None
        ckpt_id = result.checkpoint_id
        ckpt_sha = str(result.provenance.get("checkpoint_sha256", ""))
        if store is not None and hasattr(fit_res.model, "state_dict"):
            if not ckpt_id or not store.exists(ckpt_id):
                ckpt_id = _safe_ckpt_name(execution_path, "committed")
                kind = "candidate" if self.as_candidate else "accepted"
                meta = store.save_torch(
                    ckpt_id,
                    {"model_state_dict": {k: v.detach().cpu() for k, v in fit_res.model.state_dict().items()}},
                    kind=kind,
                    stage_id=self.stage_id,
                    model_fingerprint=compute_model_fingerprint(fit_res.model),
                    immutable=not self.as_candidate,
                )
                ckpt_sha = meta.payload_sha256
            elif not ckpt_sha:
                ckpt_sha = store.read_metadata(ckpt_id).payload_sha256

        return {
            "checkpoint_id": ckpt_id,
            "checkpoint_sha256": ckpt_sha,
            "as_candidate": self.as_candidate,
            "init_learned_state_fp": result.provenance.get("init_learned_state_fp"),
            "result_summary": {
                "stop_reason": fit_res.stop_reason.value,
                "completed_epochs": fit_res.completed_epochs,
                "completed_steps": fit_res.completed_steps,
                "backend": fit_res.backend.value,
                "train_history": fit_res.train_history,
                "validation_history": fit_res.validation_history,
                "final_metrics": _serialize_metric_results(fit_res.final_metrics),
                "final_scalars": {
                    k: v for k, v in fit_res.final_scalars.items() if isinstance(v, (int, float))
                },
                "best_checkpoint_id": fit_res.best_checkpoint_id,
                "latest_checkpoint_id": fit_res.latest_checkpoint_id,
                "best_monitor_value": fit_res.best_monitor_value,
                "best_monitor_epoch": fit_res.best_monitor_epoch,
            },
        }

    def restore_from_record(
        self,
        state: ProcedureState,
        record: Mapping[str, Any],
        store: Any,
        execution_path: str,
    ) -> StageResult | None:
        stage_rec = record.get("recovery_record")
        if not isinstance(stage_rec, Mapping):
            return None
        ckpt_id = stage_rec.get("checkpoint_id") or record.get("checkpoint_id")
        if not ckpt_id or store is None or not store.exists(ckpt_id):
            return None

        if self.model_factory is not None:
            model = self.model_factory(state)
        elif self.model_key is not None:
            base_model = state.require(self.model_key)
            model = copy.deepcopy(base_model) if (self.clone_model_before_fit or self.as_candidate) else base_model
        else:
            return None

        expected_sha = stage_rec.get("checkpoint_sha256") or None
        expected_model_fp = compute_model_fingerprint(model) if hasattr(model, "state_dict") else None
        payload, _ = store.load_torch(
            ckpt_id,
            map_location="cpu",
            expected_sha256=expected_sha,
            expected_model_fingerprint=expected_model_fp,
        )
        model.load_state_dict(payload["model_state_dict"])

        summary = stage_rec.get("result_summary", {})
        try:
            backend_kind = BackendKind(summary.get("backend", BackendKind.TORCH.value))
        except ValueError:
            backend_kind = BackendKind.TORCH
        try:
            stop_reason = StopReason(summary.get("stop_reason", StopReason.COMPLETED_BUDGET.value))
        except ValueError:
            stop_reason = StopReason.COMPLETED_BUDGET

        restored_metrics = _deserialize_metric_results(summary.get("final_metrics", {}))
        restored_fit = TrainingResult(
            model=model,
            backend=backend_kind,
            stop_reason=stop_reason,
            completed_epochs=int(summary.get("completed_epochs", 0)),
            completed_steps=int(summary.get("completed_steps", 0)),
            train_history=list(summary.get("train_history", [])),
            validation_history=list(summary.get("validation_history", [])),
            final_metrics=restored_metrics,
            final_scalars=dict(summary.get("final_scalars", record.get("metrics", {}))),
            best_checkpoint_id=summary.get("best_checkpoint_id"),
            latest_checkpoint_id=summary.get("latest_checkpoint_id"),
            best_monitor_value=summary.get("best_monitor_value"),
            best_monitor_epoch=summary.get("best_monitor_epoch"),
            metadata={"recovered_from_path": execution_path},
        )
        if self.as_candidate:
            state.set_candidate(self.output_model_key, model)
            state.set_candidate(self.output_result_key, restored_fit)
        else:
            state.set_artifact(self.output_model_key, model)
            state.set_artifact(self.output_result_key, restored_fit)
        return StageResult(
            stage_id=self.stage_id,
            stage_type=self.stage_type,
            status=StageStatus.RECOVERED.value,
            outputs={self.output_model_key: model, self.output_result_key: restored_fit},
            population=self.population,
            metrics=dict(restored_fit.final_scalars),
            checkpoint_id=ckpt_id,
            provenance={"recovered_from_path": execution_path},
        )

    def run(
        self,
        state: ProcedureState,
        context: ExecutionContext,
        *,
        runner: Callable[..., StageResult] | None = None,
    ) -> StageResult:
        self.validate_inputs(state)
        if self.model_factory is not None:
            model = self.model_factory(state)
        elif self.model_key is not None:
            base_model = state.require(self.model_key)
            model = copy.deepcopy(base_model) if (self.clone_model_before_fit or self.as_candidate) else base_model
        else:
            raise ContractError(f"FitStage {self.stage_id!r} requires model_key or model_factory")

        init_learned_state_fp = compute_learned_state_fingerprint(model)

        train_data = state.require(self.train_data_key)
        validate_population_access(
            train_data,
            operation="pretrain" if self.population == "external_pretrain" else "fit",
            stage_id=self.stage_id,
            declared_population=self.population,
            allowed_populations=state.allowed_populations,
        )
        val_data = state.get(self.val_data_key) if self.val_data_key else None
        if val_data is not None:
            validate_population_access(
                val_data,
                operation="evaluate",
                stage_id=self.stage_id,
                allowed_populations=state.allowed_populations,
            )
        obj = state.require(self.objective_key) if self.objective_key else self.objective
        frozen_mods = state.get(self.frozen_modules_key, ()) if self.frozen_modules_key else ()

        stage_ctx = context.child(
            operation_id=f"{context.operation_id}_{self.stage_id}",
            seed=derive_seed(context.seed, self.stage_id),
        )
        resume_id: str | None = None
        if context.metadata.get("_resume_procedure") and context.checkpoint_store is not None:
            latest_id = f"{stage_ctx.operation_id}_latest"
            if context.checkpoint_store.exists(latest_id):
                resume_id = latest_id

        is_proc_end = bool(context.metadata.get("_on_procedure_end", False))
        res = Trainer(self.config).fit(
            model=model,
            train_data=train_data,
            val_data=val_data,
            objective=obj,
            metrics=self.metrics,
            context=stage_ctx,
            collate_fn=self.collate_fn,
            resume_from=resume_id,
            frozen_modules=frozen_mods,
            on_stage_end=True,
            on_procedure_end=is_proc_end,
        )

        # Honest stage status propagation: never mark a cancelled or interrupted FitStage as completed.
        if res.stop_reason == StopReason.EXTERNAL_STOP:
            stage_status = StageStatus.CANCELLED.value
        elif res.stop_reason == StopReason.INTERRUPTED:
            stage_status = StageStatus.INTERRUPTED.value
        elif res.stop_reason == StopReason.FAILED:
            stage_status = StageStatus.FAILED.value
        else:
            stage_status = StageStatus.COMPLETED.value

        committed_ckpt_id = res.best_checkpoint_id or res.latest_checkpoint_id
        committed_sha = ""
        if stage_status == StageStatus.COMPLETED.value:
            if self.as_candidate:
                state.set_candidate(self.output_model_key, res.model)
                state.set_candidate(self.output_result_key, res)
            else:
                state.set_artifact(self.output_model_key, res.model)
                state.set_artifact(self.output_result_key, res)
                if context.checkpoint_store is not None and hasattr(res.model, "state_dict"):
                    committed_ckpt_id = f"{stage_ctx.operation_id}_committed"
                    if not context.checkpoint_store.exists(committed_ckpt_id):
                        meta = context.checkpoint_store.save_torch(
                            committed_ckpt_id,
                            {"model_state_dict": {k: v.detach().cpu() for k, v in res.model.state_dict().items()}},
                            kind="accepted",
                            stage_id=self.stage_id,
                            model_fingerprint=compute_model_fingerprint(res.model),
                            immutable=True,
                        )
                        committed_sha = meta.payload_sha256
                    else:
                        committed_sha = context.checkpoint_store.read_metadata(committed_ckpt_id).payload_sha256

        return StageResult(
            stage_id=self.stage_id,
            stage_type=self.stage_type,
            status=stage_status,
            outputs={self.output_model_key: res.model, self.output_result_key: res}
            if stage_status == StageStatus.COMPLETED.value
            else {},
            population=self.population,
            metrics=res.final_scalars,
            checkpoint_id=committed_ckpt_id,
            provenance={
                "stop_reason": res.stop_reason.value,
                "completed_epochs": res.completed_epochs,
                "completed_steps": res.completed_steps,
                "backend": res.backend.value,
                "checkpoint_sha256": committed_sha,
                "init_learned_state_fp": init_learned_state_fp,
            },
        )


class EvaluateStage(Stage):
    """Stage evaluating a model on a declared data population."""

    stage_type = "evaluate"

    def __init__(
        self,
        stage_id: str,
        *,
        model_key: str = "model",
        data_key: str = "val_data",
        metrics: Sequence[Any] = (),
        objective: Any = None,
        model_inputs: Any = None,
        config: TrainerConfig | None = None,
        collate_fn: Any = None,
        output_key: str | None = None,
        from_candidate: bool = False,
        population: str | None = "validation",
    ) -> None:
        super().__init__(stage_id, population=population, required_inputs=(data_key,))
        self.model_key = model_key
        self.data_key = data_key
        self.metrics = tuple(metrics)
        self.objective = objective
        self.model_inputs = model_inputs
        self.config = config or TrainerConfig()
        self.collate_fn = collate_fn
        self.output_key = output_key or f"{stage_id}_eval"
        self.from_candidate = from_candidate

    def recovery_spec(self) -> StageRecoverySpec:
        return StageRecoverySpec(recoverable=True, persist_receipt=True, replay_policy="restore")

    def stage_fingerprint(self, state: ProcedureState, *, strict: bool = False) -> str:
        data = state.get(self.data_key)
        model = (
            state.candidate[self.model_key]
            if (self.from_candidate and self.model_key in state.candidate)
            else state.get(self.model_key)
        )
        payload = {
            "version": "eval-stage-fp:4",
            "stage_id": self.stage_id,
            "population": self.population,
            "from_candidate": self.from_candidate,
            "config_json": dump_config(self.config, format="json"),
            "data_fp": compute_data_fingerprint(data, strict=strict),
            "model_state_fp": compute_learned_state_fingerprint(model),
            "objective_fp": compute_objective_fingerprint(self.objective, strict=strict) if self.objective is not None else "none",
            "model_inputs_fp": compute_data_fingerprint(self.model_inputs, strict=False) if self.model_inputs is not None else "none",
            "metrics_fps": [compute_metric_spec_fingerprint(m, strict=strict) for m in self.metrics],
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:24]

    def capture_recovery_record(
        self,
        state: ProcedureState,
        result: StageResult,
        store: Any,
        execution_path: str,
    ) -> dict[str, Any] | None:
        ev = result.outputs.get(self.output_key)
        if not isinstance(ev, EvaluationResult):
            return None
        return {
            "population": ev.population,
            "num_samples": ev.num_samples,
            "scalars": {k: v for k, v in ev.scalars.items() if isinstance(v, (int, float))},
            "metrics": _serialize_metric_results(ev.metrics),
        }

    def restore_from_record(
        self,
        state: ProcedureState,
        record: Mapping[str, Any],
        store: Any,
        execution_path: str,
    ) -> StageResult | None:
        stage_rec = record.get("recovery_record")
        if not isinstance(stage_rec, Mapping):
            return None
        ev = EvaluationResult(
            metrics=_deserialize_metric_results(stage_rec.get("metrics", {})),
            scalars=dict(stage_rec.get("scalars", {})),
            population=str(stage_rec.get("population", self.population or "evaluation")),
            num_samples=int(stage_rec.get("num_samples", 0)),
            metadata={"recovered_from_path": execution_path},
        )
        state.set_artifact(self.output_key, ev)
        return StageResult(
            stage_id=self.stage_id,
            stage_type=self.stage_type,
            status=StageStatus.RECOVERED.value,
            outputs={self.output_key: ev},
            population=self.population,
            metrics=ev.scalars,
            provenance={"recovered_from_path": execution_path, "num_samples": ev.num_samples},
        )

    def run(
        self,
        state: ProcedureState,
        context: ExecutionContext,
        *,
        runner: Callable[..., StageResult] | None = None,
    ) -> StageResult:
        self.validate_inputs(state)
        model = (
            state.candidate[self.model_key]
            if (self.from_candidate and self.model_key in state.candidate)
            else state.require(self.model_key)
        )
        data = state.require(self.data_key)
        validate_population_access(
            data,
            operation="predict",
            stage_id=self.stage_id,
            declared_population=self.population,
            allowed_populations=state.allowed_populations,
        )
        validate_population_access(
            data,
            operation="evaluate",
            stage_id=self.stage_id,
            declared_population=self.population,
            allowed_populations=state.allowed_populations,
        )
        is_proc_end = bool(context.metadata.get("_on_procedure_end", False))
        ev = Evaluator(self.config).evaluate(
            model=model,
            data=data,
            metrics=self.metrics,
            objective=self.objective,
            model_inputs=self.model_inputs,
            context=context.child(operation_id=f"{context.operation_id}_{self.stage_id}"),
            collate_fn=self.collate_fn,
            population=self.population or "evaluation",
            on_final_evaluation=True,
            on_stage_end=True,
            on_procedure_end=is_proc_end,
        )
        state.set_artifact(self.output_key, ev)
        return StageResult(
            stage_id=self.stage_id,
            stage_type=self.stage_type,
            status=StageStatus.COMPLETED.value,
            outputs={self.output_key: ev},
            population=self.population,
            metrics=ev.scalars,
            provenance={"num_samples": ev.num_samples},
        )


class PredictStage(Stage):
    """Stage running batched prediction or representation extraction."""

    stage_type = "predict"

    def __init__(
        self,
        stage_id: str,
        *,
        model_key: str = "model",
        data_key: str = "train_data",
        model_inputs: Any = None,
        config: TrainerConfig | None = None,
        collate_fn: Any = None,
        output_key: str = "predictions",
        population: str | None = "train",
    ) -> None:
        super().__init__(
            stage_id,
            population=population,
            required_inputs=(model_key, data_key),
            declared_outputs=(output_key,),
        )
        self.model_key = model_key
        self.data_key = data_key
        self.model_inputs = model_inputs
        self.config = config or TrainerConfig()
        self.collate_fn = collate_fn
        self.output_key = output_key

    def recovery_spec(self) -> StageRecoverySpec:
        return StageRecoverySpec(recoverable=True, persist_receipt=True, replay_policy="restore")

    def stage_fingerprint(self, state: ProcedureState, *, strict: bool = False) -> str:
        model = state.get(self.model_key)
        data = state.get(self.data_key)
        payload = {
            "version": "predict-stage-fp:4",
            "stage_id": self.stage_id,
            "population": self.population,
            "config_json": dump_config(self.config, format="json"),
            "data_fp": compute_data_fingerprint(data, strict=strict),
            "model_state_fp": compute_learned_state_fingerprint(model),
            "model_inputs_fp": compute_data_fingerprint(self.model_inputs, strict=False) if self.model_inputs is not None else "none",
            "output_key": self.output_key,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:24]

    def capture_recovery_record(
        self,
        state: ProcedureState,
        result: StageResult,
        store: Any,
        execution_path: str,
    ) -> dict[str, Any] | None:
        pred = result.outputs.get(self.output_key)
        if not isinstance(pred, PredictionResult) or store is None:
            return None
        ckpt_id = _safe_ckpt_name(execution_path, "predictions")
        try:
            meta = store.save_torch(
                ckpt_id,
                {"predictions": pred.predictions},
                kind="exported",
                stage_id=self.stage_id,
                immutable=False,
            )
        except Exception:
            return None
        return {
            "checkpoint_id": ckpt_id,
            "checkpoint_sha256": meta.payload_sha256,
            "num_samples": pred.num_samples,
            "sample_ids": list(pred.sample_ids),
        }

    def restore_from_record(
        self,
        state: ProcedureState,
        record: Mapping[str, Any],
        store: Any,
        execution_path: str,
    ) -> StageResult | None:
        stage_rec = record.get("recovery_record")
        if not isinstance(stage_rec, Mapping) or store is None:
            return None
        ckpt_id = stage_rec.get("checkpoint_id")
        if not ckpt_id or not store.exists(ckpt_id):
            return None
        payload, _ = store.load_torch(
            ckpt_id,
            map_location="cpu",
            expected_sha256=stage_rec.get("checkpoint_sha256") or None,
        )
        pred = PredictionResult(
            predictions=payload["predictions"],
            sample_ids=tuple(stage_rec.get("sample_ids", ())),
            num_samples=int(stage_rec.get("num_samples", 0)),
            metadata={"recovered_from_path": execution_path},
        )
        state.set_artifact(self.output_key, pred)
        return StageResult(
            stage_id=self.stage_id,
            stage_type=self.stage_type,
            status=StageStatus.RECOVERED.value,
            outputs={self.output_key: pred},
            population=self.population,
            checkpoint_id=ckpt_id,
            provenance={"recovered_from_path": execution_path, "num_samples": pred.num_samples},
        )

    def run(
        self,
        state: ProcedureState,
        context: ExecutionContext,
        *,
        runner: Callable[..., StageResult] | None = None,
    ) -> StageResult:
        self.validate_inputs(state)
        model = state.require(self.model_key)
        data = state.require(self.data_key)
        validate_population_access(
            data,
            operation="predict",
            stage_id=self.stage_id,
            declared_population=self.population,
            allowed_populations=state.allowed_populations,
        )
        pred = Predictor(self.config).predict(
            model=model,
            data=data,
            model_inputs=self.model_inputs,
            context=context.child(operation_id=f"{context.operation_id}_{self.stage_id}"),
            collate_fn=self.collate_fn,
        )
        state.set_artifact(self.output_key, pred)
        return StageResult(
            stage_id=self.stage_id,
            stage_type=self.stage_type,
            status=StageStatus.COMPLETED.value,
            outputs={self.output_key: pred},
            population=self.population,
            provenance={"num_samples": pred.num_samples},
        )


class TransferStage(Stage):
    """Stage transferring selected learned state to a target model and applying FreezePolicy."""

    stage_type = "transfer"

    def __init__(
        self,
        stage_id: str,
        *,
        source_model_key: str,
        target_model_factory: Callable[[ProcedureState], Any],
        output_model_key: str = "model",
        include: Sequence[str] = (),
        exclude: Sequence[str] = (),
        remap: Mapping[str, str] | None = None,
        freeze_policy: FreezePolicy | None = None,
        frozen_modules_output_key: str = "frozen_modules",
        transfer_adapter: Callable[[Any, Any], Any] | None = None,
        population: str | None = None,
    ) -> None:
        super().__init__(
            stage_id,
            population=population,
            required_inputs=(source_model_key,),
            declared_outputs=(output_model_key,),
        )
        self.source_model_key = source_model_key
        self.target_model_factory = target_model_factory
        self.output_model_key = output_model_key
        self.include = tuple(include)
        self.exclude = tuple(exclude)
        self.remap = dict(remap or {})
        self.freeze_policy = freeze_policy
        self.frozen_modules_output_key = frozen_modules_output_key
        self.transfer_adapter = transfer_adapter

    def recovery_spec(self) -> StageRecoverySpec:
        return StageRecoverySpec(recoverable=True, persist_receipt=True, replay_policy="restore")

    def stage_fingerprint(self, state: ProcedureState, *, strict: bool = False) -> str:
        src = state.get(self.source_model_key)
        factory_fp, _ = compute_callable_identity(self.target_model_factory, strict=strict)
        adapter_fp, _ = compute_callable_identity(self.transfer_adapter, strict=strict)
        payload = {
            "version": "transfer-stage-fp:4",
            "stage_id": self.stage_id,
            "source_state_fp": compute_learned_state_fingerprint(src),
            "target_factory_fp": factory_fp,
            "adapter_fp": adapter_fp,
            "include": list(self.include),
            "exclude": list(self.exclude),
            "remap": dict(sorted(self.remap.items())),
            "freeze_patterns": list(self.freeze_policy.patterns) if self.freeze_policy else [],
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:24]

    def capture_recovery_record(
        self,
        state: ProcedureState,
        result: StageResult,
        store: Any,
        execution_path: str,
    ) -> dict[str, Any] | None:
        tgt = result.outputs.get(self.output_model_key)
        report = result.outputs.get("transfer_report")
        if store is None or tgt is None or not hasattr(tgt, "state_dict"):
            return None
        ckpt_id = _safe_ckpt_name(execution_path, "transferred")
        meta = store.save_torch(
            ckpt_id,
            {"model_state_dict": {k: v.detach().cpu() for k, v in tgt.state_dict().items()}},
            kind="accepted",
            stage_id=self.stage_id,
            model_fingerprint=compute_model_fingerprint(tgt),
            immutable=False,
        )
        return {
            "checkpoint_id": ckpt_id,
            "checkpoint_sha256": meta.payload_sha256,
            "transferred_keys": list(report.transferred_keys) if isinstance(report, TransferReport) else [],
            "skipped_source_keys": list(report.skipped_source_keys) if isinstance(report, TransferReport) else [],
            "unmatched_target_keys": list(report.unmatched_target_keys) if isinstance(report, TransferReport) else [],
            "remapped": dict(report.remapped) if isinstance(report, TransferReport) else {},
            "frozen_modules": list(state.get(self.frozen_modules_output_key, ())),
        }

    def restore_from_record(
        self,
        state: ProcedureState,
        record: Mapping[str, Any],
        store: Any,
        execution_path: str,
    ) -> StageResult | None:
        stage_rec = record.get("recovery_record")
        if not isinstance(stage_rec, Mapping) or store is None:
            return None
        ckpt_id = stage_rec.get("checkpoint_id")
        if not ckpt_id or not store.exists(ckpt_id):
            return None
        tgt = self.target_model_factory(state)
        payload, _ = store.load_torch(
            ckpt_id,
            map_location="cpu",
            expected_sha256=stage_rec.get("checkpoint_sha256") or None,
            expected_model_fingerprint=compute_model_fingerprint(tgt) if hasattr(tgt, "state_dict") else None,
        )
        tgt.load_state_dict(payload["model_state_dict"])
        if self.freeze_policy is not None:
            freeze_summary = apply_freeze_policy(tgt, self.freeze_policy)
            state.set_artifact(self.frozen_modules_output_key, freeze_summary["frozen_modules"])
        report = TransferReport(
            transferred_keys=tuple(stage_rec.get("transferred_keys", ())),
            skipped_source_keys=tuple(stage_rec.get("skipped_source_keys", ())),
            unmatched_target_keys=tuple(stage_rec.get("unmatched_target_keys", ())),
            remapped=dict(stage_rec.get("remapped", {})),
        )
        state.set_artifact(self.output_model_key, tgt)
        state.set_artifact(f"{self.stage_id}_transfer_report", report)
        return StageResult(
            stage_id=self.stage_id,
            stage_type=self.stage_type,
            status=StageStatus.RECOVERED.value,
            outputs={self.output_model_key: tgt, "transfer_report": report},
            population=self.population,
            checkpoint_id=ckpt_id,
            provenance={"recovered_from_path": execution_path, "transferred_keys": list(report.transferred_keys)},
        )

    def run(
        self,
        state: ProcedureState,
        context: ExecutionContext,
        *,
        runner: Callable[..., StageResult] | None = None,
    ) -> StageResult:
        self.validate_inputs(state)
        src = state.require(self.source_model_key)
        tgt = self.target_model_factory(state)
        report = transfer_state_dict(
            src,
            tgt,
            include=self.include,
            exclude=self.exclude,
            remap=self.remap,
            adapter=self.transfer_adapter,
        )
        freeze_summary: dict[str, list[str]] = {}
        if self.freeze_policy is not None:
            freeze_summary = apply_freeze_policy(tgt, self.freeze_policy)
            state.set_artifact(self.frozen_modules_output_key, freeze_summary["frozen_modules"])
        state.set_artifact(self.output_model_key, tgt)
        state.set_artifact(f"{self.stage_id}_transfer_report", report)
        return StageResult(
            stage_id=self.stage_id,
            stage_type=self.stage_type,
            status=StageStatus.COMPLETED.value,
            outputs={self.output_model_key: tgt, "transfer_report": report},
            population=self.population,
            provenance={"transferred_keys": list(report.transferred_keys), "freeze": freeze_summary},
        )


class CustomStage(Stage):
    """First-class extension point for arbitrary scientific operations.

    Supports optional ``persistence_adapter`` (object with ``save(outputs, store, path) -> dict``
    and ``load(record, store) -> dict``) for safe recovery, or explicit ``replay_policy``
    (``"rerun"`` or ``"forbid_replay"`` for side-effecting operations).
    """

    stage_type = "custom"

    def __init__(
        self,
        stage_id: str,
        fn: Callable[[ProcedureState, ExecutionContext], Mapping[str, Any] | None],
        *,
        required_inputs: Sequence[str] = (),
        declared_outputs: Sequence[str] = (),
        population: str | None = None,
        persistence_adapter: Any = None,
        replay_policy: str = "rerun",
        identity_version: str | None = None,
    ) -> None:
        super().__init__(
            stage_id,
            population=population,
            required_inputs=required_inputs,
            declared_outputs=declared_outputs,
        )
        if replay_policy not in {"rerun", "forbid_replay", "restore"}:
            raise ContractError(f"Unsupported replay_policy: {replay_policy!r}")
        self._fn = fn
        self.persistence_adapter = persistence_adapter
        self.replay_policy = "restore" if persistence_adapter is not None else replay_policy
        self.identity_version = identity_version

    def stage_fingerprint(self, state: ProcedureState, *, strict: bool = False) -> str:
        from lambdatrain.core.errors import RecoveryError

        fn_fp, _ = compute_callable_identity(self._fn, strict=strict)
        adapter_desc = compute_component_identity(self.persistence_adapter) if self.persistence_adapter is not None else None
        if strict and adapter_desc is not None and not adapter_desc.get("verified", False):
            raise RecoveryError(
                f"CustomStage {self.stage_id!r} persistence_adapter {type(self.persistence_adapter).__name__!r} "
                "lacks an explicit scientific identity; attach '_lambdatrain_component_id' or implement 'lambdatrain_identity()'",
                code="UNVERIFIED_ADAPTER_IDENTITY",
            )
        input_fps = {
            k: compute_data_fingerprint(state.get(k), strict=strict)
            for k in sorted(self.required_inputs)
        }
        payload = {
            "version": "custom-stage-fp:4",
            "stage_id": self.stage_id,
            "stage_type": self.stage_type,
            "population": self.population,
            "identity_version": self.identity_version,
            "fn_fp": fn_fp,
            "adapter": adapter_desc,
            "input_identities": input_fps,
            "declared_outputs": list(self.declared_outputs),
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:24]

    def recovery_spec(self) -> StageRecoverySpec:
        return StageRecoverySpec(
            recoverable=(self.persistence_adapter is not None),
            persist_receipt=True,
            replay_policy=self.replay_policy,
        )

    def capture_recovery_record(
        self,
        state: ProcedureState,
        result: StageResult,
        store: Any,
        execution_path: str,
    ) -> dict[str, Any] | None:
        if self.persistence_adapter is not None and hasattr(self.persistence_adapter, "save"):
            return dict(self.persistence_adapter.save(result.outputs, store, execution_path))
        return None

    def restore_from_record(
        self,
        state: ProcedureState,
        record: Mapping[str, Any],
        store: Any,
        execution_path: str,
    ) -> StageResult | None:
        if self.persistence_adapter is not None and hasattr(self.persistence_adapter, "load"):
            stage_rec = record.get("recovery_record")
            if isinstance(stage_rec, Mapping):
                restored_outputs = dict(self.persistence_adapter.load(stage_rec, store))
                for k, v in restored_outputs.items():
                    state.set_artifact(k, v)
                return StageResult(
                    stage_id=self.stage_id,
                    stage_type=self.stage_type,
                    status=StageStatus.RECOVERED.value,
                    outputs=restored_outputs,
                    population=self.population,
                    provenance={"recovered_from_path": execution_path},
                )
        return None

    def run(
        self,
        state: ProcedureState,
        context: ExecutionContext,
        *,
        runner: Callable[..., StageResult] | None = None,
    ) -> StageResult:
        self.validate_inputs(state)
        out = self._fn(state, context) or {}
        for k, v in out.items():
            state.set_artifact(k, v)
        return StageResult(
            stage_id=self.stage_id,
            stage_type=self.stage_type,
            status=StageStatus.COMPLETED.value,
            outputs=dict(out),
            population=self.population,
        )


class TransformStage(CustomStage):
    """Stage applying a population-scoped data transformation (prevents leakage)."""

    stage_type = "transform"


class ConditionalStage(Stage):
    """Branching stage supporting candidate comparison, acceptance, and rollback."""

    stage_type = "conditional"

    def __init__(
        self,
        stage_id: str,
        *,
        condition: Callable[[ProcedureState], bool],
        then_stages: Sequence[Stage] = (),
        else_stages: Sequence[Stage] = (),
        commit_on_true: bool = False,
        reject_on_false: bool = False,
        required_inputs: Sequence[str] = (),
    ) -> None:
        super().__init__(stage_id, required_inputs=required_inputs)
        self.condition = condition
        self.then_stages = tuple(then_stages)
        self.else_stages = tuple(else_stages)
        self.commit_on_true = commit_on_true
        self.reject_on_false = reject_on_false

    def stage_fingerprint(self, state: ProcedureState, *, strict: bool = False) -> str:
        cond_fp, _ = compute_callable_identity(self.condition, strict=strict)
        input_fps = {
            k: compute_data_fingerprint(state.get(k), strict=strict)
            for k in sorted(self.required_inputs)
        }
        cand_fps = {
            k: compute_data_fingerprint(v, strict=strict)
            for k, v in sorted(state.candidate.items())
        }
        payload = {
            "version": "cond-stage-fp:4",
            "stage_id": self.stage_id,
            "condition_fp": cond_fp,
            "commit_on_true": self.commit_on_true,
            "reject_on_false": self.reject_on_false,
            "input_identities": input_fps,
            "candidate_identities": cand_fps,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:24]

    def recovery_spec(self) -> StageRecoverySpec:
        # Leaf decision-only conditional stages (no child stages) can be restored directly;
        # branching conditional stages with children delegate child recovery via the common runner.
        has_children = bool(self.then_stages or self.else_stages)
        return StageRecoverySpec(
            recoverable=not has_children,
            persist_receipt=not has_children,
            replay_policy="restore" if not has_children else "rerun",
            is_compound=has_children,
        )

    def capture_recovery_record(
        self,
        state: ProcedureState,
        result: StageResult,
        store: Any,
        execution_path: str,
    ) -> dict[str, Any] | None:
        return {
            "condition": bool(result.provenance.get("condition", False)),
            "branch_taken": result.outputs.get("branch_taken", "else"),
            "commit_on_true": self.commit_on_true,
            "reject_on_false": self.reject_on_false,
        }

    def restore_from_record(
        self,
        state: ProcedureState,
        record: Mapping[str, Any],
        store: Any,
        execution_path: str,
    ) -> StageResult | None:
        stage_rec = record.get("recovery_record")
        if not isinstance(stage_rec, Mapping):
            return None
        passed = bool(stage_rec.get("condition", False))
        if passed and self.commit_on_true:
            state.commit_candidate()
        elif not passed and self.reject_on_false:
            state.reject_candidate()
        return StageResult(
            stage_id=self.stage_id,
            stage_type=self.stage_type,
            status=StageStatus.RECOVERED.value,
            outputs={"branch_taken": "then" if passed else "else", "executed": []},
            provenance={"condition": passed, "recovered_from_path": execution_path},
        )

    def run(
        self,
        state: ProcedureState,
        context: ExecutionContext,
        *,
        runner: Callable[..., StageResult] | None = None,
    ) -> StageResult:
        passed = bool(self.condition(state))
        if passed and self.commit_on_true:
            state.commit_candidate()
            emit_event(
                context.telemetry,
                LearningEvent(
                    kind=EventKind.CANDIDATE_DECIDED,
                    operation_id=context.operation_id,
                    stage_id=self.stage_id,
                    payload={"decision": "accepted"},
                ),
            )
        elif not passed and self.reject_on_false:
            state.reject_candidate()
            emit_event(
                context.telemetry,
                LearningEvent(
                    kind=EventKind.CANDIDATE_DECIDED,
                    operation_id=context.operation_id,
                    stage_id=self.stage_id,
                    payload={"decision": "rejected"},
                ),
            )

        branch_name = "then" if passed else "else"
        branch = self.then_stages if passed else self.else_stages
        parent_path = str(context.metadata.get("_execution_path", self.stage_id))
        is_proc_end = bool(context.metadata.get("_on_procedure_end", False))
        sub_results: list[str] = []
        for idx, st in enumerate(branch):
            if context.cancellation.is_cancelled:
                return StageResult(
                    stage_id=self.stage_id,
                    stage_type=self.stage_type,
                    status=StageStatus.CANCELLED.value,
                    outputs={"branch_taken": branch_name, "executed": sub_results},
                    provenance={"condition": passed},
                )
            child_path = f"{parent_path}/{branch_name}/{st.stage_id}"
            child_is_final = is_proc_end and (idx == len(branch) - 1)
            if runner is not None:
                res = runner(st, state, context, child_path, is_final_stage=child_is_final)
            else:
                res = st.run(state, context)
                state.stage_results.append(res)
            sub_results.append(res.stage_id)
            if res.status in _TERMINAL_FAILURE_STATUSES:
                return StageResult(
                    stage_id=self.stage_id,
                    stage_type=self.stage_type,
                    status=res.status,
                    outputs={"branch_taken": branch_name, "executed": sub_results},
                    provenance={"condition": passed, "stopped_child": res.stage_id},
                )
        return StageResult(
            stage_id=self.stage_id,
            stage_type=self.stage_type,
            status=StageStatus.COMPLETED.value,
            outputs={"branch_taken": branch_name, "executed": sub_results},
            provenance={"condition": passed},
        )


class RepeatStage(Stage):
    """Bounded iterative stage executing child stages up to ``max_iterations``."""

    stage_type = "repeat"

    def __init__(
        self,
        stage_id: str,
        *,
        stages: Sequence[Stage],
        max_iterations: int,
        stop_condition: Callable[[ProcedureState, int], bool] | None = None,
    ) -> None:
        if max_iterations < 1:
            raise ContractError("RepeatStage.max_iterations must be >= 1")
        super().__init__(stage_id)
        self.stages = tuple(stages)
        self.max_iterations = int(max_iterations)
        self.stop_condition = stop_condition

    def recovery_spec(self) -> StageRecoverySpec:
        return StageRecoverySpec(recoverable=False, persist_receipt=False, replay_policy="rerun", is_compound=True)

    def run(
        self,
        state: ProcedureState,
        context: ExecutionContext,
        *,
        runner: Callable[..., StageResult] | None = None,
    ) -> StageResult:
        parent_path = str(context.metadata.get("_execution_path", self.stage_id))
        is_proc_end = bool(context.metadata.get("_on_procedure_end", False))
        completed_iters = 0
        for it in range(1, self.max_iterations + 1):
            if context.cancellation.is_cancelled:
                return StageResult(
                    stage_id=self.stage_id,
                    stage_type=self.stage_type,
                    status=StageStatus.CANCELLED.value,
                    outputs={"completed_iterations": completed_iters},
                    provenance={"max_iterations": self.max_iterations, "stopped_before_iteration": it},
                )
            iter_ctx = context.child(
                operation_id=f"{context.operation_id}_{self.stage_id}_iter{it}",
                seed=derive_seed(context.seed, self.stage_id, it),
                metadata={"iteration": it},
            )
            state.set_artifact(f"{self.stage_id}_iteration", it)
            for s_idx, st in enumerate(self.stages):
                if iter_ctx.cancellation.is_cancelled:
                    return StageResult(
                        stage_id=self.stage_id,
                        stage_type=self.stage_type,
                        status=StageStatus.CANCELLED.value,
                        outputs={"completed_iterations": completed_iters},
                        provenance={"max_iterations": self.max_iterations, "stopped_iteration": it},
                    )
                child_path = f"{parent_path}/iter{it}/{st.stage_id}"
                child_is_final = (
                    is_proc_end and (it == self.max_iterations) and (s_idx == len(self.stages) - 1)
                )
                if runner is not None:
                    res = runner(st, state, iter_ctx, child_path, is_final_stage=child_is_final)
                else:
                    res = st.run(state, iter_ctx)
                    state.stage_results.append(res)
                if res.status in _TERMINAL_FAILURE_STATUSES:
                    return StageResult(
                        stage_id=self.stage_id,
                        stage_type=self.stage_type,
                        status=res.status,
                        outputs={"completed_iterations": completed_iters},
                        provenance={
                            "max_iterations": self.max_iterations,
                            "stopped_iteration": it,
                            "stopped_child": res.stage_id,
                        },
                    )
            completed_iters = it
            if self.stop_condition is not None and self.stop_condition(state, it):
                break
        return StageResult(
            stage_id=self.stage_id,
            stage_type=self.stage_type,
            status=StageStatus.COMPLETED.value,
            outputs={"completed_iterations": completed_iters},
            provenance={"max_iterations": self.max_iterations},
        )
