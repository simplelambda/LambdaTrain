---
name: create-splitter
description: Guide for implementing reproducible experimental splitting and stratification strategies in LambdaTrain.
---

# Skill: Create Splitter

## Purpose
Produce immutable, content-addressed `SplitPlan`s over stable sample identities while preventing group and must-link leakage.

## Applicable Architecture & Paths
- `src/lambdatrain/evaluation/splitting.py` (`Fold`, `SplitPlan`, `plan_folds`, `plan_holdout`).
- `src/lambdatrain/evaluation/group_assignment.py` (`solve_assignment` sparse MILP backend).

## Public Contracts & Requirements
- Compute transitive closure over `groups` and `must_link` edges before assigning folds.
- Never silently treat continuous float targets as discrete classes; require explicit `continuous_bins`.
- Compute and validate SHA-256 content identity over canonical JSON (`allow_nan=False`).
- Report impossible constraints or coverage shortages explicitly via `ContractError` or `plan.diagnostics`.

## Required Tests & Definition of Done
- Verify zero group/must-link overlap between train and eval, serialization/deserialization identity validation, deterministic seeding, and explicit failure on impossible splits.
