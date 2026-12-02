---
name: create-learning-strategy
description: Guide for composing reusable learning strategies (e.g. JTT, pretrain-finetune) over LambdaTrain primitives.
---

# Skill: Create Learning Strategy

## Purpose
Express multi-stage scientific methodologies (JTT, iterative JTT, pretraining/fine-tuning, self-training, distillation) by composing core primitives rather than creating a separate trainer.

## Applicable Architecture & Paths
- `src/lambdatrain/strategies/{jtt,iterative_jtt,pretrain_finetune}.py`.
- `src/lambdatrain/procedures/`.

## Public Contracts & Requirements
- Compose over `LearningProcedure`, `Stage`, `Trainer`, `Evaluator`, and `LocalCheckpointStore`.
- Distinguish published baseline methodology from optional extensions (e.g. standard JTT fresh init vs warm-start extension).
- Bound all iterative loops explicitly and record structured `StopReason`s.
- Never leak outer test evidence into candidate selection or error scanning.

## Required Tests & Definition of Done
- End-to-end integration test covering candidate acceptance/rejection, exact population membership, partial supervision, and crash-resume recovery where applicable.
