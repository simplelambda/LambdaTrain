# LambdaTrain Architecture & Architectural Decision Records (ADRs)

## 1. Responsibility Boundaries

| Concern | Owner |
| :--- | :--- |
| Model architectures, operators, clustering, distances, transforms | `LambdaModels` / native libraries |
| Training loops, losses, objectives, metrics, schedules, structured batching, procedures, JTT, splitting, CV, nested CV, local checkpoints, telemetry events | **`LambdaTrain`** |
| Cluster scheduling, SSH/SLURM, HPO search engines, cross-trial pruning, dataset registries, study databases, UI | `LambdaForge` |

`src/lambdatrain/` has **zero** imports of `lambdamodels` or `lambdaforge`, enforced by AST tests in `tests/test_lambdamodels_interop.py`.

## 2. Architectural Decision Records

### ADR-001: Lazy Top-Level Exports & Optional Backend Isolation
- **Problem**: External orchestrators and CLI tools need to inspect component metadata, validate declarative configurations, and run classical or splitting workloads without importing `torch` or `lightning`.
- **Alternatives**: (a) Eager imports of PyTorch at top level; (b) Separate packages per backend; (c) PEP 562 `LazyExports` with packaged `builtin_schemas.json`.
- **Chosen design**: `LazyExports` in `lambdatrain/__init__.py` plus static `src/lambdatrain/registry/builtin_schemas.json` generated deterministically by `tools/generate_builtin_schemas.py`.
- **Rationale**: Keeps `import lambdatrain` and `default_catalog().list()` / `.schema()` completely free of heavy imports while preserving a single ergonomic package.
- **Compatibility**: Adding a new built-in component requires regenerating `builtin_schemas.json` and passing `--check`.

### ADR-002: Native Model Interoperability Over Proprietary Base Classes
- **Problem**: Requiring a `LambdaTrainModel` superclass breaks direct usage of `torch.nn.Module`, Torchvision, `LambdaModels`, and scikit-learn estimators.
- **Alternatives**: (a) Mandatory wrapper/subclass; (b) Structural `@runtime_checkable` protocols + dotted-path `ModelInputBinding`.
- **Chosen design**: Native `torch.nn.Module` and scikit-learn estimator protocols (`NativeNeuralModuleProtocol`, `ClassicalEstimatorProtocol`) combined with declarative/callable `ModelInputBinding`.
- **Rationale**: Zero friction for users and native compatibility with `LambdaModels` without coupling.
- **Compatibility**: Advanced capabilities (custom parameter groups, custom weight transfer adapters) remain opt-in extension points.

### ADR-003: Multi-Domain Ragged Collation with Independent Relation Offsets
- **Problem**: Scientific samples frequently combine multiple variable-length domains (e.g., surface points and atoms) plus relations between distinct domains. Standard graph batching assumes one node population.
- **Alternatives**: (a) Flatten all domains into one homogeneous graph; (b) Hardcode domain types; (c) Open user-defined `ObservationDomain` + `DomainRelation` collated into `StructuredBatch`.
- **Chosen design**: `collate_domains` tracks independent `ptr`, `owner`, and `local_index` per domain and offsets relation source indices by `source_domain.ptr` and destination indices by `target_domain.ptr`.
- **Rationale**: Expresses arbitrary hierarchical and multi-domain scientific structures without domain-specific engine code.
- **Compatibility**: `StructuredBatch` supports both mapping and attribute access for `bindings.resolve_path`.

### ADR-004: NumPy-Backed Core Metrics with Independent Scheduling
- **Problem**: Metrics must work identically across PyTorch, Lightning, and PyTorch-free classical environments, and expensive metrics must not execute every epoch or distort early-stopping patience.
- **Alternatives**: (a) Require `torchmetrics` everywhere; (b) Implement NumPy-backed exact & bounded-memory streaming metrics with optional `TorchMetricsAdapter` / `SklearnMetricAdapter`, coordinated by `MetricScheduler`.
- **Chosen design**: Pure NumPy core metrics (accepting tensors seamlessly via `.detach().cpu().numpy()`), explicit `MetricStatus` (`COMPUTED`, `NOT_SCHEDULED`, `UNDEFINED`, `UNAVAILABLE`, `FAILED`), and `EarlyStoppingPolicy` counting only fresh eligible observations.
- **Rationale**: Eliminates PyTorch dependency for classical CV, prevents silent batch-averaging of global AUROC, and guarantees skipped metrics never trigger premature stopping.
- **Compatibility**: `MetricResult` separates `scalar` (monitorable) from structured `value` (matrices, per-group dicts, reports).

### ADR-005: Atomic Safe Checkpoints & Documented Epoch-Boundary Recovery
- **Problem**: Arbitrary `pickle` loading is unsafe, and partial resume that omits DataLoader shuffle generator or monitoring state diverges from uninterrupted training.
- **Alternatives**: (a) Standard `torch.save` with arbitrary Python objects; (b) Atomic `os.replace`, SHA-256 manifest, `_validate_safe_payload`, `torch.load(..., weights_only=True)`, and named `torch.Generator` RNG capture.
- **Chosen design**: `LocalCheckpointStore` with explicit `RecoveryBoundary.EPOCH` guarantee (numerically verified deterministic CPU resume; bit-exactness across nondeterministic ops/devices and mid-epoch exact recovery are intentionally NOT claimed) and full-content scientific identity (`data-fp:3`, `managed-data-fp:3`, `objective-fp:2`).
- **Rationale**: Honest, verifiable recovery guarantees without untrusted pickle execution.
- **Compatibility**: External systems can store/transfer checkpoint directories opaquely using `manifest.json` checksums.

### ADR-006: Neutral Execution Units for External Orchestration
- **Problem**: `LambdaTrain` must run CV and nested CV locally while allowing external systems (such as `LambdaForge`) to distribute folds or inner candidates across workers without embedding cluster infrastructure inside `LambdaTrain`.
- **Alternatives**: (a) Embed Ray/SLURM/SSH inside `LambdaTrain`; (b) Expose `ExecutableUnit` + `UnitResult` + `LocalExecutor` / `ExternalExecutorProtocol`.
- **Chosen design**: `cross_validate` and `nested_cross_validate` construct neutral `ExecutableUnit`s with explicit `train_members`, `eval_members`, and deterministic `seed`, executed by `LocalExecutor` by default or any user-supplied `executor`, and associate returned `UnitResult`s strictly with `require_identities=True`.
- **Rationale**: Clean separation of scientific protocol (LambdaTrain) from cluster/job scheduling (LambdaForge), while preventing silent misattribution of external results.

### ADR-007: Polymorphic Registered Factories & Unified Stage Execution
- **Problem**: Hardcoded `if/elif` chains for optimizers, schedulers, and scheduler stepping intervals prevent external extensibility without editing core code; duplicate execution paths between top-level and nested compound stages (`RepeatStage`, `ConditionalStage`) risk inconsistent telemetry, recovery, and cancellation semantics.
- **Chosen design**: Optimizers and schedulers are registered in `ComponentCatalog` (`optimizer.*`, `scheduler.*`) and dispatched polymorphically via `SchedulerAdapter` (`on_optimizer_step`, `on_epoch_end`, `on_metric_observed`). `LearningProcedure._execute_stage` is the single authoritative execution runner injected into compound stages (`RepeatStage`, `ConditionalStage`).
- **Rationale**: External packages can register custom optimizers, schedulers, metrics, losses, and stages with zero edits to LambdaTrain core, and nested stages share identical cancellation, provenance, and verified recovery semantics.
