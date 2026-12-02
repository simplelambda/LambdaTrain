"""Validation-gated Iterative JTT with SHA-256 checkpoint integrity and resumable receipts."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from lambdatrain.checkpointing import LocalCheckpointStore
from lambdatrain.core.errors import ContractError, RecoveryError
from lambdatrain.core.types import StopReason
from lambdatrain.strategies.jtt import JTTStart, compute_jtt_weights


@dataclass(frozen=True)
class JTTRound:
    """Committed record of a single iterative JTT round including checkpoint content digests."""

    round_index: int
    accepted: bool
    source_checkpoint_id: str
    candidate_checkpoint_id: str
    baseline_score: float
    candidate_score: float
    error_count: int
    unassessed_count: int
    reason: str
    source_sha256: str = ""
    candidate_sha256: str = ""


@dataclass(frozen=True)
class IterativeJTTResult:
    """Typed outcome of validation-gated Iterative JTT."""

    accepted_checkpoint_id: str
    accepted_score: float
    rounds: tuple[JTTRound, ...]
    stop_reason: StopReason
    provenance: dict[str, Any] = field(default_factory=dict)


def _ckpt_digest(store: LocalCheckpointStore, checkpoint_id: str) -> tuple[str, int]:
    meta = store.read_metadata(checkpoint_id)
    return meta.payload_sha256, meta.payload_size_bytes


def _plan_fingerprint(
    training_members: Sequence[Any],
    *,
    initial_checkpoint_id: str,
    initial_sha256: str,
    protocol_id: str,
    max_rounds: int,
    error_weight: float,
    start_from: str,
    mode: str,
    minimum_improvement: float,
) -> str:
    payload = {
        "protocol_id": protocol_id,
        "initial_checkpoint_id": initial_checkpoint_id,
        "initial_sha256": initial_sha256,
        "members": [str(m) for m in sorted(training_members, key=str)],
        "max_rounds": max_rounds,
        "error_weight": error_weight,
        "start_from": start_from,
        "mode": mode,
        "minimum_improvement": minimum_improvement,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:24]


def iterative_jtt(
    *,
    training_members: Sequence[Any],
    initial_checkpoint_id: str,
    initial_score: float,
    store: LocalCheckpointStore,
    identify_errors: Callable[[str, tuple[Any, ...]], Mapping[Any, bool | None]],
    train_candidate: Callable[[str, Mapping[Any, float], int], str],
    evaluate_candidate: Callable[[str, int], float],
    max_rounds: int = 3,
    error_weight: float = 5.0,
    start_from: JTTStart | str = JTTStart.BEST,
    mode: str = "max",  # "max" | "min"
    minimum_improvement: float = 0.0,
    protocol_id: str = "default",
    run_id: str = "iterative_jtt",
) -> IterativeJTTResult:
    """Execute validation-gated Iterative JTT with cryptographic checkpoint content verification.

    Verifies SHA-256 digests of initial, source, and candidate checkpoints against committed
    receipts so modified checkpoints or incompatible protocols are rejected on resume.
    """
    if isinstance(max_rounds, bool) or max_rounds < 1:
        raise ContractError("max_rounds must be an integer >= 1")
    if mode not in {"max", "min"}:
        raise ContractError(f"mode must be 'max' or 'min', got {mode!r}")
    if isinstance(minimum_improvement, bool) or not math.isfinite(minimum_improvement) or minimum_improvement < 0.0:
        raise ContractError("minimum_improvement must be a finite float >= 0")
    start = JTTStart(start_from)
    if not store.exists(initial_checkpoint_id):
        raise ContractError(f"Initial checkpoint {initial_checkpoint_id!r} does not exist in store")

    init_sha, init_size = _ckpt_digest(store, initial_checkpoint_id)
    unique_members = tuple(sorted(training_members, key=str))
    plan_fp = _plan_fingerprint(
        unique_members,
        initial_checkpoint_id=initial_checkpoint_id,
        initial_sha256=init_sha,
        protocol_id=protocol_id,
        max_rounds=max_rounds,
        error_weight=error_weight,
        start_from=start.value,
        mode=mode,
        minimum_improvement=minimum_improvement,
    )

    plan_receipt_name = f"{run_id}_plan"
    existing_plan = store.load_json_receipt(plan_receipt_name)
    if existing_plan is not None:
        if existing_plan.get("plan_fingerprint") != plan_fp:
            raise RecoveryError(
                "Iterative JTT plan or initial checkpoint digest mismatch on resume",
                code="JTT_PLAN_MISMATCH",
            )
    else:
        store.save_json_receipt(
            plan_receipt_name,
            {
                "plan_fingerprint": plan_fp,
                "protocol_id": protocol_id,
                "initial_checkpoint_id": initial_checkpoint_id,
                "initial_sha256": init_sha,
                "initial_size_bytes": init_size,
                "initial_score": float(initial_score),
            },
        )

    accepted_ckpt = initial_checkpoint_id
    accepted_sha = init_sha
    accepted_score = float(initial_score)
    rounds: list[JTTRound] = []
    stop_reason = StopReason.COMPLETED_BUDGET

    for r in range(1, max_rounds + 1):
        source_ckpt = initial_checkpoint_id if start == JTTStart.INITIAL else accepted_ckpt
        source_sha, _ = _ckpt_digest(store, source_ckpt)

        decision_name = f"{run_id}_round_{r}_decision"
        saved_decision = store.load_json_receipt(decision_name)
        if saved_decision is not None:
            rd = JTTRound(**saved_decision["round"])
            # Cryptographically verify committed source & candidate checkpoints were not altered!
            if rd.source_sha256 and source_sha != rd.source_sha256:
                raise RecoveryError(
                    f"Round {r} source checkpoint {source_ckpt!r} content modified since receipt",
                    code="CHECKPOINT_CONTENT_MODIFIED",
                )
            if store.exists(rd.candidate_checkpoint_id):
                cand_sha_now, _ = _ckpt_digest(store, rd.candidate_checkpoint_id)
                if rd.candidate_sha256 and cand_sha_now != rd.candidate_sha256:
                    raise RecoveryError(
                        f"Round {r} candidate checkpoint {rd.candidate_checkpoint_id!r} content modified since receipt",
                        code="CHECKPOINT_CONTENT_MODIFIED",
                    )
            rounds.append(rd)
            if rd.accepted:
                accepted_ckpt = rd.candidate_checkpoint_id
                accepted_sha = rd.candidate_sha256
                accepted_score = rd.candidate_score
                continue
            stop_reason = StopReason(saved_decision["stop_reason"])
            break

        errors = identify_errors(accepted_ckpt, unique_members)
        _, err_members, unassessed, weights, is_uniform = compute_jtt_weights(
            unique_members, errors, error_weight=error_weight
        )
        if is_uniform:
            stop_reason = StopReason.UNIFORM_WEIGHTS
            rd = JTTRound(
                round_index=r,
                accepted=False,
                source_checkpoint_id=source_ckpt,
                candidate_checkpoint_id=accepted_ckpt,
                baseline_score=accepted_score,
                candidate_score=accepted_score,
                error_count=len(err_members),
                unassessed_count=len(unassessed),
                reason="uniform_weights",
                source_sha256=source_sha,
                candidate_sha256=accepted_sha,
            )
            rounds.append(rd)
            store.save_json_receipt(decision_name, {"round": rd.__dict__, "stop_reason": stop_reason.value})
            break

        cand_receipt_name = f"{run_id}_round_{r}_candidate"
        saved_cand = store.load_json_receipt(cand_receipt_name)
        if saved_cand is not None and store.exists(saved_cand["candidate_checkpoint_id"]):
            cand_ckpt = str(saved_cand["candidate_checkpoint_id"])
            cand_sha, _ = _ckpt_digest(store, cand_ckpt)
            if saved_cand.get("candidate_sha256") and cand_sha != saved_cand["candidate_sha256"]:
                raise RecoveryError(
                    f"Saved candidate checkpoint {cand_ckpt!r} content modified before decision",
                    code="CHECKPOINT_CONTENT_MODIFIED",
                )
        else:
            cand_ckpt = train_candidate(source_ckpt, weights, r)
            if cand_ckpt == accepted_ckpt or cand_ckpt == source_ckpt:
                raise ContractError(
                    "train_candidate must publish a distinct candidate checkpoint rather than overwriting source/accepted state",
                    code="IMMUTABLE_ACCEPTED_VIOLATED",
                )
            # Verify source checkpoint was not mutated by callback
            source_sha_after, _ = _ckpt_digest(store, source_ckpt)
            if source_sha_after != source_sha:
                raise ContractError(
                    f"train_candidate mutated immutable source checkpoint {source_ckpt!r}",
                    code="IMMUTABLE_ACCEPTED_VIOLATED",
                )
            cand_sha, cand_size = _ckpt_digest(store, cand_ckpt)
            store.save_json_receipt(
                cand_receipt_name,
                {"candidate_checkpoint_id": cand_ckpt, "candidate_sha256": cand_sha, "candidate_size_bytes": cand_size},
            )

        cand_score = float(evaluate_candidate(cand_ckpt, r))
        if not math.isfinite(cand_score):
            raise ContractError(f"evaluate_candidate returned non-finite score {cand_score!r}")
        gain = (cand_score - accepted_score) if mode == "max" else (accepted_score - cand_score)
        improved = gain > 0.0 and gain >= minimum_improvement

        if improved:
            rd = JTTRound(
                round_index=r,
                accepted=True,
                source_checkpoint_id=source_ckpt,
                candidate_checkpoint_id=cand_ckpt,
                baseline_score=accepted_score,
                candidate_score=cand_score,
                error_count=len(err_members),
                unassessed_count=len(unassessed),
                reason="accepted",
                source_sha256=source_sha,
                candidate_sha256=cand_sha,
            )
            rounds.append(rd)
            accepted_ckpt = cand_ckpt
            accepted_sha = cand_sha
            accepted_score = cand_score
            store.save_json_receipt(decision_name, {"round": rd.__dict__, "stop_reason": "continue"})
        else:
            stop_reason = StopReason.REJECTED
            rd = JTTRound(
                round_index=r,
                accepted=False,
                source_checkpoint_id=source_ckpt,
                candidate_checkpoint_id=cand_ckpt,
                baseline_score=accepted_score,
                candidate_score=cand_score,
                error_count=len(err_members),
                unassessed_count=len(unassessed),
                reason="rejected",
                source_sha256=source_sha,
                candidate_sha256=cand_sha,
            )
            rounds.append(rd)
            store.save_json_receipt(decision_name, {"round": rd.__dict__, "stop_reason": stop_reason.value})
            break

    return IterativeJTTResult(
        accepted_checkpoint_id=accepted_ckpt,
        accepted_score=accepted_score,
        rounds=tuple(rounds),
        stop_reason=stop_reason,
        provenance={"plan_fingerprint": plan_fp, "protocol_id": protocol_id, "run_id": run_id},
    )
