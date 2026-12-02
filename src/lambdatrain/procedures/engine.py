"""Composable LearningProcedure execution engine with polymorphic stage recovery."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from lambdatrain.core.errors import ContractError, RecoveryError
from lambdatrain.core.types import (
    ExecutionContext,
    ProcedureResult,
    StageResult,
    StageStatus,
    StopReason,
)
from lambdatrain.procedures.stages import ProcedureState, Stage
from lambdatrain.telemetry import EventKind, LearningEvent, emit_event

_TERMINAL_FAILURE_STATUSES = frozenset(
    {
        StageStatus.CANCELLED.value,
        StageStatus.INTERRUPTED.value,
        StageStatus.FAILED.value,
    }
)


def _sanitize_receipt_key(procedure_id: str, execution_path: str) -> str:
    safe_path = execution_path.replace("/", "__").replace(" ", "_")
    return f"{procedure_id}_stage_{safe_path}"


class LearningProcedure:
    """Executes an ordered sequence of composable learning stages with provenance, telemetry, and recovery.

    Unified execution semantics apply equally to top-level stages and nested compound stages:
    - Every stage receives uniform telemetry, declared-output validation, cancellation checks,
      provenance recording, and polymorphic receipt-backed recovery via ``Stage.recovery_spec()``,
      ``Stage.stage_fingerprint()``, ``Stage.capture_recovery_record()``, and
      ``Stage.restore_from_record()`` (zero concrete-stage dispatch inside the engine).
    - Strict recovery verifies both pre-execution scientific input fingerprints (including
      initial learned-state identity and verified data identity) and checkpoint SHA-256 digests.
    - Cancelled, interrupted, or failed stages stop the procedure immediately without advancing
      to dependent stages or emitting completion receipts.
    """

    def __init__(
        self,
        stages: Sequence[Stage],
        *,
        procedure_id: str = "procedure",
    ) -> None:
        if not stages:
            raise ContractError("LearningProcedure requires at least one stage")
        ids = [s.stage_id for s in stages]
        if len(set(ids)) != len(ids):
            raise ContractError(f"Duplicate stage_ids in LearningProcedure: {ids}")
        self.procedure_id = procedure_id
        self.stages = tuple(stages)

    def _try_restore_stage(
        self,
        stage: Stage,
        state: ProcedureState,
        ctx: ExecutionContext,
        execution_path: str,
    ) -> StageResult | None:
        store = ctx.checkpoint_store
        if store is None or not hasattr(store, "load_json_receipt"):
            return None
        spec = stage.recovery_spec()
        receipt_key = _sanitize_receipt_key(self.procedure_id, execution_path)
        receipt = store.load_json_receipt(receipt_key)
        if receipt is None or receipt.get("status") != StageStatus.COMPLETED.value:
            return None

        if not spec.recoverable:
            if spec.replay_policy == "forbid_replay":
                raise RecoveryError(
                    f"Stage {stage.stage_id!r} ({execution_path}) already completed and forbids silent replay",
                    code="NON_RECOVERABLE_STAGE",
                )
            return None

        # Validate required inputs and population permissions BEFORE restoring any committed outputs!
        stage.validate_inputs(state)

        # Enforce strict verified input identities (rejects approximate custom datasets, changed inputs & init weights!)
        expected_fp = receipt.get("stage_fingerprint")
        if expected_fp is None:
            raise RecoveryError(
                f"Stage {stage.stage_id!r} ({execution_path}) receipt is missing required stage_fingerprint",
                code="CORRUPTED_STAGE_RECEIPT",
            )
        current_fp = stage.stage_fingerprint(state, strict=True)
        if current_fp != expected_fp:
            raise RecoveryError(
                f"Stage {stage.stage_id!r} ({execution_path}) cannot be recovered because its "
                f"scientific configuration, initial learned state, or input data changed "
                f"(stored={expected_fp}, current={current_fp})",
                code="STAGE_RECOVERY_MISMATCH",
            )

        restored = stage.restore_from_record(state, receipt, store, execution_path)
        if restored is None:
            raise RecoveryError(
                f"Stage {stage.stage_id!r} ({execution_path}) has a committed receipt but its recovery "
                "record or checkpoint artifact is missing/corrupted; refusing silent replay",
                code="CORRUPTED_STAGE_RECEIPT",
            )
        for out_key in stage.declared_outputs:
            if out_key not in state.artifacts and out_key not in state.candidate and out_key not in state.accepted:
                raise RecoveryError(
                    f"Restored stage {stage.stage_id!r} did not populate declared output {out_key!r}",
                    code="MISSING_STAGE_OUTPUT",
                )
        return restored

    def _execute_stage(
        self,
        stage: Stage,
        state: ProcedureState,
        ctx: ExecutionContext,
        execution_path: str,
        *,
        resume: bool,
        is_final_stage: bool = False,
    ) -> StageResult:
        if ctx.cancellation.is_cancelled:
            return StageResult(
                stage_id=stage.stage_id,
                stage_type=stage.stage_type,
                status=StageStatus.CANCELLED.value,
                population=stage.population,
                provenance={"execution_path": execution_path},
            )

        if resume:
            restored = self._try_restore_stage(stage, state, ctx, execution_path)
            if restored is not None:
                state.stage_results.append(restored)
                state.provenance.append(
                    {
                        "stage_id": stage.stage_id,
                        "execution_path": execution_path,
                        "stage_type": stage.stage_type,
                        "status": StageStatus.RECOVERED.value,
                        "population": stage.population,
                        "provenance": restored.provenance,
                    }
                )
                return restored

        emit_event(
            ctx.telemetry,
            LearningEvent(
                kind=EventKind.STAGE_STARTED,
                operation_id=ctx.operation_id,
                procedure_id=self.procedure_id,
                stage_id=stage.stage_id,
                population=stage.population,
                payload={"stage_type": stage.stage_type, "execution_path": execution_path},
            ),
        )

        # Capture immutable pre-execution fingerprint BEFORE the stage mutates any model/state!
        pre_stage_fp = stage.stage_fingerprint(state, strict=False)

        stage_meta: dict[str, Any] = {"_execution_path": execution_path}
        if is_final_stage:
            stage_meta["_on_procedure_end"] = True
        stage_ctx = ctx.child(metadata=stage_meta)

        def _child_runner(
            child_stage: Stage,
            child_state: ProcedureState,
            child_ctx: ExecutionContext,
            child_path: str,
            *,
            is_final_stage: bool = False,
        ) -> StageResult:
            return self._execute_stage(
                child_stage,
                child_state,
                child_ctx,
                child_path,
                resume=resume,
                is_final_stage=is_final_stage,
            )

        res = stage.run(state, stage_ctx, runner=_child_runner)
        state.stage_results.append(res)

        if res.status in _TERMINAL_FAILURE_STATUSES:
            emit_event(
                ctx.telemetry,
                LearningEvent(
                    kind=EventKind.STAGE_COMPLETED,
                    operation_id=ctx.operation_id,
                    procedure_id=self.procedure_id,
                    stage_id=stage.stage_id,
                    population=stage.population,
                    payload={"status": res.status, "metrics": res.metrics, "execution_path": execution_path},
                ),
            )
            return res

        for out_key in stage.declared_outputs:
            if out_key not in state.artifacts and out_key not in state.candidate and out_key not in state.accepted:
                raise ContractError(
                    f"Stage {stage.stage_id!r} completed without producing declared output {out_key!r}",
                    code="MISSING_STAGE_OUTPUT",
                )

        spec = stage.recovery_spec()
        if (
            spec.persist_receipt
            and ctx.checkpoint_store is not None
            and hasattr(ctx.checkpoint_store, "save_json_receipt")
        ):
            rec_data = stage.capture_recovery_record(state, res, ctx.checkpoint_store, execution_path)
            receipt_payload: dict[str, Any] = {
                "schema_version": "lambdatrain-stage-receipt:3",
                "procedure_id": self.procedure_id,
                "execution_path": execution_path,
                "stage_id": stage.stage_id,
                "stage_type": stage.stage_type,
                "stage_fingerprint": pre_stage_fp,
                "status": res.status,
                "population": stage.population,
                "checkpoint_id": res.checkpoint_id,
                "metrics": {
                    k: v
                    for k, v in res.metrics.items()
                    if isinstance(v, (int, float, str, bool, type(None)))
                },
                "recovery_record": rec_data,
            }
            ctx.checkpoint_store.save_json_receipt(
                _sanitize_receipt_key(self.procedure_id, execution_path),
                receipt_payload,
            )

        state.provenance.append(
            {
                "stage_id": stage.stage_id,
                "execution_path": execution_path,
                "stage_type": stage.stage_type,
                "status": res.status,
                "population": stage.population,
                "provenance": res.provenance,
            }
        )
        emit_event(
            ctx.telemetry,
            LearningEvent(
                kind=EventKind.STAGE_COMPLETED,
                operation_id=ctx.operation_id,
                procedure_id=self.procedure_id,
                stage_id=stage.stage_id,
                population=stage.population,
                payload={"status": res.status, "metrics": res.metrics, "execution_path": execution_path},
            ),
        )
        return res

    def run(
        self,
        *,
        initial_artifacts: Mapping[str, Any] | None = None,
        allowed_populations: Sequence[str] | None = None,
        context: ExecutionContext | None = None,
        resume: bool = False,
    ) -> ProcedureResult:
        base_ctx = context or ExecutionContext(operation_id=self.procedure_id)
        ctx = base_ctx.child(metadata={"_resume_procedure": resume}) if resume else base_ctx
        state = ProcedureState(
            artifacts=dict(initial_artifacts or {}),
            allowed_populations=None if allowed_populations is None else frozenset(allowed_populations),
        )
        stop_reason = StopReason.COMPLETED_BUDGET
        status = StageStatus.COMPLETED.value

        num_stages = len(self.stages)
        for idx, stage in enumerate(self.stages):
            if ctx.cancellation.is_cancelled:
                stop_reason = StopReason.EXTERNAL_STOP
                status = StageStatus.CANCELLED.value
                break

            res = self._execute_stage(
                stage,
                state,
                ctx,
                stage.stage_id,
                resume=resume,
                is_final_stage=(idx == num_stages - 1),
            )
            if res.status in _TERMINAL_FAILURE_STATUSES:
                status = res.status
                stop_reason = (
                    StopReason.EXTERNAL_STOP
                    if res.status == StageStatus.CANCELLED.value
                    else (StopReason.FAILED if res.status == StageStatus.FAILED.value else StopReason.INTERRUPTED)
                )
                break

        return ProcedureResult(
            procedure_id=self.procedure_id,
            status=status,
            stop_reason=stop_reason,
            stage_results=state.stage_results,
            artifacts=state.artifacts,
            accepted_state=state.accepted,
            provenance={"stages": state.provenance},
        )
