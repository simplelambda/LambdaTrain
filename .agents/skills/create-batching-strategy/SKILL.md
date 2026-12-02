---
name: create-batching-strategy
description: Guide for implementing structured batching, collation, and dynamic batch sampling in LambdaTrain.
---

# Skill: Create Batching Strategy

## Purpose
Collate heterogeneous, ragged, graph, or multi-domain scientific samples while preserving exact identities, masks, dtypes, and index semantics.

## Applicable Architecture & Paths
- `src/lambdatrain/data/domains.py` (`FieldSpec`, `SampleSchema`, `ObservationDomain`, `DomainRelation`, `StructuredBatch`).
- `src/lambdatrain/data/batching.py` (`collate_samples`, `collate_graphs`, `collate_domains`, `move_to_device`).
- `src/lambdatrain/data/sampling.py` (`DeterministicIndexSampler`, `DynamicBatchSampler`).

## Public Contracts & Requirements
- Reject empty batches, object/pickle dtypes, silent dtype promotion, and implicit ragged stacking.
- For cross-domain relations `(source_domain -> target_domain)`, offset row 0 by `source_domain.ptr` and row 1 by `target_domain.ptr` independently.
- Preserve trailing vector/coordinate axes without flattening.
- In `DynamicBatchSampler`, enforce explicit `oversized_policy` (`"error" | "singleton" | "drop"`) and deterministic seeding.

## Required Tests & Definition of Done
- Test empty domains/relations, out-of-bounds edge indices, cross-domain offsets, padding masks, and `move_to_device` on nested structures.
