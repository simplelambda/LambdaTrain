---
name: create-data-adapter
description: Guide for adding native data adapters, factories, and read-only views in LambdaTrain.
---

# Skill: Create Data Adapter

## Purpose
Expose native Python, PyTorch, NumPy, or scientific data sources to LambdaTrain without imposing a mandatory proprietary `Dataset` base class.

## Applicable Architecture & Paths
- `src/lambdatrain/data/adapters.py` (`ReadOnlyView`, `DataFactory`, `DataBundle`, `ArrayDataAdapter`, `build_dataloader`).

## Public Contracts & Requirements
- Support native `Dataset`, `IterableDataset`, `DataLoader`, NumPy arrays, or custom sequences directly.
- Use `DataFactory` for fresh construction across independent fits, folds, and stages (never silently reuse mutable fitted transforms across folds).
- Preserve stable sample identifiers (`sample_ids`) and population tags (`population`).
- Do not embed dataset registry, downloading, or remote storage logic (owned by `LambdaForge`).

## Required Tests & Definition of Done
- Verify deterministic iteration under fixed seeds, sample ID preservation, and PyTorch-free fallback where applicable.
