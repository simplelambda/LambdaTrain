# LambdaTrain Contributor & Agent Guide

## Scope & Responsibility Boundaries

- **Belongs in LambdaTrain**: Training engines (`Trainer`, `TrainingBackend`), differentiable losses with explicit reduction/masking, composable objectives, stateful metrics with aggregation & independent scheduling, structured observation domains & multi-domain collation, dotted-path bindings, sampling & dynamic batching, optimizers/schedulers, observation-driven early stopping & checkpoint selection, atomic safe checkpoints & epoch-boundary recovery, transfer/freezing policies, composable learning procedures (`LearningProcedure`, `Stage`), JTT & iterative JTT, experimental splitting (`SplitPlan`, MILP group stratification), cross-validation, nested CV, neutral execution units, reproducibility, and structured telemetry.
- **Must NOT enter LambdaTrain**: Model architecture libraries, general mathematical operator catalogues, clustering/distance/activation/normalization libraries (belong in `LambdaModels`), dataset registries/replication, SSH/SLURM/cluster allocation, HPO search engines, sweeps, cross-trial pruning, study databases, or UIs (belong in `LambdaForge`).
- **Zero upstream coupling**: Production code under `src/lambdatrain/` must never import `lambdamodels` or `lambdaforge`.

## Architectural Rules

1. **Lazy imports & optional backends**: Never import `torch`, `lightning`, `sklearn`, `scipy`, or `torchmetrics` at package top level or during catalog listing, metadata inspection, or static schema lookup.
2. **Native model interoperability**: Consume native `torch.nn.Module` and native scikit-learn compatible estimators directly. Never introduce a mandatory LambdaTrain `Model` superclass.
3. **Data-agnostic contracts**: Never assume `(x, y)` tuples, fixed shapes, single domains, or complete supervision. Never silently broadcast incompatible predictions/targets or turn absent labels into zeros.
4. **Scientific honesty**: Separate `COMPUTED`, `NOT_SCHEDULED`, `UNDEFINED`, `UNAVAILABLE`, and `FAILED` metric states. Skipped metrics never decrement early-stopping patience. Partial CV / nested CV runs must report `complete=False` and `pooled_metrics=None`.
5. **Safe checkpoints & 3-tier scientific identity**: Use atomic writes (`os.replace`), SHA-256 verification, and `torch.load(..., weights_only=True)`. Never overwrite immutable accepted checkpoints. Enforce three explicit identity tiers: (1) canonically verified (supported tensors/arrays/collections, built-in `lambdatrain.*` & `torch.nn.modules.loss.*` components), (2) explicit externally asserted (`_lambdatrain_content_id` / `_lambdatrain_component_id` / `_lambdatrain_objective_id` / `lambdatrain_identity()`, where callers are responsible for bumping IDs when behavior changes), and (3) approximate diagnostic (`approx*`, `verified=False`, allowed in unmanaged runs and strictly rejected during checkpoint/stage recovery). Never infer verified identity for arbitrary user callables, custom modules, or duck-typed `state_dict` objects via qualnames, closures, or `repr()`.
6. **Strict config & zero eval**: Validate declarative specs against typed dataclasses and Draft 2020-12 JSON Schemas. Never execute `eval` or arbitrary dynamic imports from configuration.
7. **Polymorphic extensibility**: Register new optimizers (`optimizer.*`), schedulers (`scheduler.*` accepting optional `context: SchedulerContext`), and recoverable stages (`StageRecoverySpec`, `stage_fingerprint`, `capture_recovery_record`, `restore_from_record`) through public catalog/stage contracts (`ComponentCatalog.build_with_context`, `SchedulerAdapter`) without modifying core engine loops or adding concrete component dispatch chains.

## Task-to-Skill Routing Table

Before implementing or reviewing a component, read the corresponding repository-local skill under `.agents/skills/`:

| Task | Skill |
| :--- | :--- |
| Add a scientific metric or aggregator | `.agents/skills/create-metric/SKILL.md` |
| Add a differentiable loss function | `.agents/skills/create-loss/SKILL.md` |
| Add a learning objective | `.agents/skills/create-objective/SKILL.md` |
| Add a native data adapter or factory | `.agents/skills/create-data-adapter/SKILL.md` |
| Add a batching or collation strategy | `.agents/skills/create-batching-strategy/SKILL.md` |
| Add an experimental splitter | `.agents/skills/create-splitter/SKILL.md` |
| Add a composable learning stage | `.agents/skills/create-learning-stage/SKILL.md` |
| Add a reusable learning strategy | `.agents/skills/create-learning-strategy/SKILL.md` |
| Implement or extend a training backend | `.agents/skills/implement-training-backend/SKILL.md` |
| Implement or audit checkpointing & recovery | `.agents/skills/implement-checkpointing/SKILL.md` |
| Verify mathematical & scientific conformance | `.agents/skills/scientific-conformance/SKILL.md` |
| Review a component before merge | `.agents/skills/review-component/SKILL.md` |

## Verification Checklist

Run the same checks enforced in `.github/workflows/ci.yml`:

```bash
PYTHONPATH=src python tools/generate_builtin_schemas.py --check
ruff check --ignore E501 src tests examples tools
mypy -p lambdatrain
pytest -v
python -m build --wheel --sdist
```
