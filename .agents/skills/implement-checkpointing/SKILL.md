---
name: implement-checkpointing
description: Guide for implementing or auditing atomic training checkpoints, integrity verification, and recovery boundaries.
---

# Skill: Implement Checkpointing

## Purpose
Ensure recoverable training and procedure state is written atomically, verified cryptographically, loaded safely, and honors documented recovery boundaries.

## Applicable Architecture & Paths
- `src/lambdatrain/checkpointing/store.py` (`LocalCheckpointStore`, `CheckpointMetadata`).
- `src/lambdatrain/checkpointing/transfer.py` (`FreezePolicy`, `apply_freeze_policy`, `transfer_state_dict`).

## Public Contracts & Requirements
- Publish files atomically using temp file + `os.replace`.
- Record and verify SHA-256 checksums in `manifest.json`.
- Reject arbitrary Python objects before saving and load PyTorch tensors exclusively with `weights_only=True`.
- Protect `immutable=True` (and `kind="accepted"`) checkpoints from overwrite.
- Restore RNG state (including named DataLoader `torch.Generator`s) *after* loading model/optimizer/scheduler state.

## Required Tests & Definition of Done
- Numerically verified (`atol=1e-6`) uninterrupted vs interrupted-and-resumed deterministic CPU test (Scenario O); exact bitwise equality across nondeterministic ops or hardware is NOT claimed.
- Strict 3-tier identity verification: canonically verified built-ins/data, explicit externally asserted IDs (`_lambdatrain_component_id` / `_lambdatrain_content_id` / `lambdatrain_identity()`), and approximate diagnostic fingerprints (`approx*`). Arbitrary user callables, custom loss/metric modules, duck-typed `state_dict` objects, and opaque custom datasets must be rejected with `RecoveryError` during strict recovery unless explicitly identified.
- Checksum corruption detection, immutable overwrite rejection, and unsafe payload rejection.
