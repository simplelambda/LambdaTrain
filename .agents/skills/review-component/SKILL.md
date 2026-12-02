---
name: review-component
description: Pre-merge review checklist for LambdaTrain components, skills, schemas, and packaging.
---

# Skill: Review Component

## Purpose
Audit any new or modified LambdaTrain component before merge.

## Checklist
1. **Boundary check**: Does the code belong in LambdaTrain (not LambdaModels or LambdaForge)? Zero imports of `lambdamodels` or `lambdaforge` under `src/lambdatrain/`.
2. **Import isolation**: `import lambdatrain` and `default_catalog().list()` / `.schema()` must not import `torch`, `lightning`, `sklearn`, `scipy`, or `torchmetrics`.
3. **Config & schema**: Unknown config fields rejected; `python tools/generate_builtin_schemas.py --check` passes.
4. **Scientific honesty**: Explicit `MetricStatus`, explicit `empty` supervision policy, explicit `RecoveryBoundary`, no silent broadcasting or silent casting.
5. **Quality gates**: `ruff check`, `mypy -p lambdatrain`, `pytest -v`, and clean wheel build pass.
