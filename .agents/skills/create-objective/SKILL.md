---
name: create-objective
description: Guide for implementing declarative or custom Python learning Objectives in LambdaTrain.
---

# Skill: Create Objective

## Purpose
Define how a learning operation invokes one or more models, computes optimization losses, and emits detached observations for metrics.

## Applicable Architecture & Paths
- `src/lambdatrain/objectives/base.py` (`Objective`, `ObjectiveResult`, `BoundLossTerm`, `DeclarativeObjective`, `SupervisedObjective`, `CallableObjective`, `detach_tree`).

## Public Contracts & Requirements
- Return `ObjectiveResult` with differentiable `loss` (or `loss=None, skip_step=True`), scalar `loss_components`, detached `predictions`, and detached `metric_observations`.
- Expose any auxiliary trainable parameters (e.g. learnable temperatures or task weights) via `parameters()` and `named_parameters()`.
- Never retain autograd graphs inside `metric_observations` or `predictions` (use `detach_tree`).
- Never access private `Trainer` internals.

## Required Tests & Definition of Done
- Verify gradient updates on both model and objective-owned parameters.
- Verify `skip_step=True` skips optimizer steps cleanly without crashing.
- Verify detached observations feed `MetricScheduler` without leaking computation graphs.
