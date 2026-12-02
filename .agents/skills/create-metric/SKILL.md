---
name: create-metric
description: Guide for implementing, registering, and testing a stateful scientific Metric in LambdaTrain.
---

# Skill: Create Metric

## Purpose
Implement a domain-agnostic, stateful mathematical metric reusable across arbitrary observation domains via `MetricSpec` bindings.

## Applicable Architecture & Paths
- Base contracts: `src/lambdatrain/metrics/base.py` (`Metric`, `MetricResult`, `MetricSpec`, `to_numpy`, `apply_mask_1d`).
- Implementations: `src/lambdatrain/metrics/{binary,multiclass,multilabel,regression,segmentation,ranking,grouped}.py`.
- Registry: `src/lambdatrain/registry/builtins.py` + `tools/generate_builtin_schemas.py`.

## Public Contracts & Requirements
- Implement `update(...)`, `compute() -> MetricResult`, and `reset()`.
- Support `state_dict()`, `load_state_dict()`, and `merge_distributed_state()` where meaningful.
- Work on NumPy arrays via `to_numpy(...)` so the metric runs both with PyTorch and in classical-only environments.
- Never silently average per-batch curve metrics (like AUROC) or convert undefined/NaN values to `0.0`; return `MetricResult.undefined(...)` with an explicit reason and support counts.
- Never require domain-specific copies of the same mathematical metric.

## Required Tests & Definition of Done
- Numerical parity against authoritative references (`scikit-learn`, `scipy.stats`, or analytical values).
- Mask handling (including NaN targets under `mask=False`), empty/single-class `MetricStatus.UNDEFINED`, multi-batch accumulation parity, and `state_dict` round-trip.
- Registered in `builtins.py` with `tools/generate_builtin_schemas.py --check` passing.
