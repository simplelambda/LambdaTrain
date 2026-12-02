---
name: create-loss
description: Guide for implementing, registering, and testing a differentiable Loss in LambdaTrain.
---

# Skill: Create Loss

## Purpose
Implement a reusable, AMP-safe differentiable loss separated from bindings, supervision selection, and objective composition.

## Applicable Architecture & Paths
- Base contracts: `src/lambdatrain/losses/base.py` (`Loss`, `Reduction`, `ReductionStats`, `observed_values`, `reduce_observations`).
- Implementations: `src/lambdatrain/losses/{classification,regression,segmentation,representation}.py`.
- Registry: `src/lambdatrain/registry/builtins.py`.

## Public Contracts & Requirements
- Subclass `Loss(nn.Module, ABC)` and accept explicit `reduction` and `empty` (`"error" | "zero"`) policies.
- Use `observed_values(...)` before loss kernels so masked NaN/sentinel targets produce exact zero gradients (`0 * NaN` never occurs).
- Preserve `supports_reduced_precision = False` by default so AMP autocast inputs upcast cleanly to `float32`.
- Reject silent shape broadcasting between predictions and targets.
- Populate `self.last_stats` with `ReductionStats` when using `reduce_observations(...)`.

## Required Tests & Definition of Done
- Gradient flow and exact zero gradient on masked NaN entries.
- Empty-supervision `ContractError(code="EMPTY_SUPERVISION")` vs `empty="zero"`.
- Mathematical parity against native PyTorch/reference formulas and schema drift check passing.
