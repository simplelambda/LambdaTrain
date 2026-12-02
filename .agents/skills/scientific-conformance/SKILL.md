---
name: scientific-conformance
description: Checklist for verifying mathematical correctness, leakage prevention, and scientific honesty across LambdaTrain.
---

# Skill: Scientific Conformance

## Purpose
Verify that every mathematical and experimental component upholds LambdaTrain's scientific guarantees rather than checking shapes alone.

## Core Invariants to Verify
1. **Masking**: Absent/NaN targets under `mask=False` must produce exact zero gradient and never contaminate losses or metrics.
2. **Aggregation**: Never average per-batch AUROC as a substitute for global AUROC; preserve global group IDs across batches.
3. **Scheduling**: Skipped metrics report `MetricStatus.NOT_SCHEDULED` and never decrement early-stopping patience.
4. **Leakage**: `SampleSchema` forbids binding target/loss/metadata as model inputs; `SplitPlan` enforces transitive closure over `groups` + `must_link`; nested CV hides outer eval from inner selection.
5. **Completeness**: Partial CV / nested CV runs must report `complete=False` and `pooled_metrics=None`.
6. **Reproducibility**: Derived seeds (`derive_seed`) are independent of execution order.

## Verification Command
```bash
PYTHONPATH=src pytest -v tests/test_losses_objectives_metrics.py tests/test_acceptance_scenarios.py
```
