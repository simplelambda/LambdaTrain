---
name: create-learning-stage
description: Guide for implementing composable Stage primitives inside LambdaTrain LearningProcedures.
---

# Skill: Create Learning Stage

## Purpose
Add a reusable stage primitive that composes cleanly inside `LearningProcedure` with declared inputs, outputs, population scope, and provenance.

## Applicable Architecture & Paths
- `src/lambdatrain/procedures/stages.py` (`Stage`, `ProcedureState`, `FitStage`, `EvaluateStage`, `PredictStage`, `TransferStage`, `TransformStage`, `CustomStage`, `ConditionalStage`, `RepeatStage`).
- `src/lambdatrain/procedures/engine.py` (`LearningProcedure`).

## Public Contracts & Requirements
- Subclass `Stage`, set `stage_type`, declare `required_inputs`, `declared_outputs`, and `population`.
- Call `self.validate_inputs(state)` at the start of `run(state, context, *, runner=None)` to enforce `allowed_populations` (`LeakageError`) and missing-input checks.
- For recoverable stages, override `recovery_spec() -> StageRecoverySpec`, `stage_fingerprint(state, *, strict=False)` (incorporating verified pre-execution input identities, learned-state identities, and explicit component/callable identities via `compute_callable_identity(..., strict=strict)` and `compute_component_identity`), `capture_recovery_record(...)`, and `restore_from_record(...)` — never add concrete `isinstance(stage, ...)` checks to `LearningProcedure`. Arbitrary user callables and persistence adapters require explicit `_lambdatrain_component_id` or `lambdatrain_identity()` for strict recovery.
- For compound stages, delegate child execution exclusively through the injected `runner` callback and propagate `cancelled`/`interrupted`/`failed` statuses immediately.
- Keep accepted state and uncommitted candidate state strictly separated (`state.set_candidate`, `state.commit_candidate`, `state.reject_candidate`).
- Derive stage-specific seeds deterministically via `derive_seed(context.seed, self.stage_id)`.

## Required Tests & Definition of Done
- Verify population leakage rejection (`LeakageError`), missing-input failure, candidate rollback without mutating accepted state, polymorphic recovery + mismatch rejection (`RecoveryError`), and provenance recording.
