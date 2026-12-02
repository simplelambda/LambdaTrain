# Public API, Interoperability & Compatibility Policy

## 1. Public Surface

Top-level (`import lambdatrain as lt`):
- **Configuration**: `TrainerConfig`, `OptimizerConfig`, `SchedulerConfig`, `EarlyStoppingConfig`, `CheckpointConfig`, `MetricScheduleConfig`, `ComponentSpec`, `parse_config`, `dump_config`.
- **Core types & errors**: `ExecutionContext`, `ResourceGrant`, `CancellationToken`, `TrainingResult`, `EvaluationResult`, `PredictionResult`, `ProcedureResult`, `StageResult`, `StageStatus`, `SchedulerInterval`, `MonitorMode`, `CheckpointKind`, `StopReason`, `MetricStatus`, `BackendKind`, `RecoveryBoundary`, `derive_seed`, `seed_everything`, and the `LambdaTrainError` hierarchy.
- **Registry**: `ComponentCatalog`, `ComponentDescriptor`, `ScientificReference`, `default_catalog`.
- **Lazy domain modules**: `bindings`, `data`, `losses`, `metrics`, `objectives`, `optimization`, `monitoring`, `telemetry`, `checkpointing`, `backends`, `trainers`, `procedures`, `strategies`, `evaluation`.

## 2. Native Model Interoperability

- **Neural (`torch.nn.Module`)**: Consumed directly without wrapping or subclassing. Native `forward`, autograd, hooks, `parameters()`, `named_parameters()`, `state_dict()`, `train()`/`eval()`, and `to()` are preserved.
- **Classical (scikit-learn compatible)**: Consumed directly via `fit(X, y[, sample_weight])`, `predict(X)`, and conditional `predict_proba(X)` without importing PyTorch.
- **`LambdaModels`**: Interoperates natively through `torch.nn.Module`, `SklearnEstimator`, and the public `adapter` hook in `transfer_state_dict(...)`.

## 3. Supported Recovery Boundaries

| Mechanism | Supported Boundary | Guarantees |
| :--- | :--- | :--- |
| `TorchTrainingBackend` + `LocalCheckpointStore` | `RecoveryBoundary.EPOCH` | Atomic generation publication (`CURRENT.json` pointer commit), SHA-256 verification, full-content data (`data-fp:3` / `managed-data-fp:3`), objective (`objective-fp:2`), and model fingerprint validation, and restoration of model, optimizer, scheduler (`SchedulerAdapter`), GradScaler, early stopping, checkpoint selection, `MetricScheduler` counters, and Python/NumPy/PyTorch/DataLoader-generator RNG states. Verified numerically (`atol=1e-6`) on deterministic CPU runs (bit-exactness across nondeterministic ops or hardware is NOT claimed). Mid-epoch exact recovery is NOT claimed. |
| `LearningProcedure` + `LocalCheckpointStore` | Committed stage boundary | Unified execution for top-level and nested (`RepeatStage`, `ConditionalStage`) stages. Verifies `stage_fingerprint` and checkpoint SHA-256 before restoring both model weights and `TrainingResult` without re-fitting committed stages. Rejects config/data drift with `RecoveryError(code="STAGE_RECOVERY_MISMATCH")`. |
| `LightningTrainingBackend` | `RecoveryBoundary.NONE` | Secondary backend; explicitly rejects `resume_from` before fitting (`BackendError(code="UNSUPPORTED_RESUME")`). |
| `iterative_jtt` | `RecoveryBoundary.ROUND` | Persists plan fingerprint, initial/source/candidate SHA-256 digests, and atomic round `decision.json` receipts. Detects modified checkpoint content and resumes without repeating committed rounds. |
| `ClassicalTrainingBackend` | `RecoveryBoundary.NONE` | Single-shot fit; explicitly rejects neural-only options (`gradient_accumulation_steps > 1`, `compile_model`, `resume_from`, `manual_optimization`). |
| Arbitrary `CustomStage` | User-defined | External side effects are not promised exactly-once replay. |

## 4. Loss Normalization & Gradient Accumulation Semantics

- Single-term and multi-term composite objectives accumulate exact numerator gradients and independent denominators across unequal microbatches and incomplete final accumulation windows (`_GradWindowAccumulator`), and aggregate epoch/evaluation losses via `LossAccumulator` (invariant to batch partitioning for supported reductions).
- **Explicit limitation**: Equivalence between microbatch gradient accumulation and a single large batch does not hold for inherently batch-dependent models or objectives such as BatchNorm running statistics or batch-wide contrastive losses (`InfoNCELoss`).

## 5. External Integration Contracts

External research frameworks (such as `LambdaForge`) integrate through four neutral public interfaces:
1. **Configuration & Declarative Construction**: Strict typed dataclasses (rejecting `bool` for `int`, `float` for `int`, `str` for `bool`), packaged Draft 2020-12 JSON Schemas (`builtin_schemas.json` covering 93 components including registered optimizers & schedulers), and `build_procedure_from_mapping(...)`.
2. **Execution, Provenance & Resources**: `ExecutionContext`, `ResourceGrant`, `CancellationToken`, `PopulationProvenance`, `ManagedPopulation` (enforcing `len(sample_ids) == len(data)` and combining population + content identity).
3. **Telemetry**: Structured `LearningEvent` (`EventKind`) emitted for fit, step, epoch, fresh metric observations, resource measurements, checkpoints, and stages.
4. **Portable Execution Units**: Closure-free `PortableUnitDescriptor` -> `ExternalExecutorProtocol.execute(units)` -> `UnitResult`, associated strictly by verified `unit_id` and mandatory scientific identities (`plan_identity`, `fold_index`, `seed`, `candidate_id`) via `associate_unit_results(..., require_identities=True)`.
