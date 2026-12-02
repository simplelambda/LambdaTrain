---
name: implement-training-backend
description: Guide for implementing or extending a TrainingBackend (Torch, Lightning, Classical, or custom).
---

# Skill: Implement Training Backend

## Purpose
Connect LambdaTrain's backend-neutral contracts (`Objective`, `MetricScheduler`, `EarlyStoppingPolicy`, `ExecutionContext`, `LocalCheckpointStore`) to a concrete computational engine.

## Applicable Architecture & Paths
- `src/lambdatrain/backends/{base,torch_backend,lightning_backend,classical_backend}.py`.

## Public Contracts & Requirements
- Subclass `TrainingBackend` implementing `fit`, `evaluate`, and `predict`.
- Respect `ResourceGrant` ceilings (never expand visible devices; clamp workers; restore CPU thread limits).
- Never import optional backend dependencies at module top level; use `require_dependency(...)` inside methods.
- Preserve native model semantics (and restore mixed submodule `.train()`/`.eval()` flags after standalone `evaluate`/`predict`).
- Do not simulate unsupported capabilities (e.g. never fake gradient epochs for classical estimators).

## Required Tests & Definition of Done
- Verify fit, evaluate, predict, resource grant enforcement, telemetry emission, and graceful `MissingDependencyError` when optional backend is absent.
