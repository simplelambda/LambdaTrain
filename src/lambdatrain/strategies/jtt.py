"""Just Train Twice (JTT) with exact LambdaForge weighting and strict boolean error semantics."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Any

import numpy as np

from lambdatrain.core.errors import ContractError


class JTTStart(str, Enum):
    """Initialization policy for the second JTT fitting stage."""

    INITIAL = "initial"  # Standard published JTT: fresh model initialization
    BEST = "best"  # Warm-start extension continuing from scan model


@dataclass(frozen=True)
class JTTResult:
    """Typed outcome of a Just Train Twice (JTT) learning procedure."""

    training_members: tuple[Any, ...]
    error_members: tuple[Any, ...]
    unassessed_members: tuple[Any, ...]
    weights: Mapping[Any, float]
    error_weight: float
    start_from: JTTStart
    reweighting_mode: str
    scan_model: Any
    final_model: Any
    skipped_second_fit: bool
    provenance: dict[str, Any] = field(default_factory=dict)


def binary_errors(
    scores: Mapping[Any, float],
    targets: Mapping[Any, float | None],
    *,
    threshold: float = 0.5,
) -> dict[Any, bool | None]:
    """Identify binary classification errors over sample IDs; None/NaN targets remain unassessed."""
    out: dict[Any, bool | None] = {}
    for sid, s in scores.items():
        t = targets.get(sid)
        if t is None or (isinstance(t, float) and np.isnan(t)):
            out[sid] = None
        else:
            pred = 1 if float(s) >= threshold else 0
            out[sid] = bool(pred != int(t))
    return out


def multilabel_errors(
    scores: Mapping[Any, Sequence[float] | np.ndarray],
    targets: Mapping[Any, Sequence[float] | np.ndarray],
    *,
    masks: Mapping[Any, Sequence[bool] | np.ndarray] | None = None,
    threshold: float = 0.5,
) -> dict[Any, bool | None]:
    """Identify multilabel errors over observed entries only; samples with zero observed labels are None."""
    out: dict[Any, bool | None] = {}
    for sid, s_raw in scores.items():
        if sid not in targets:
            out[sid] = None
            continue
        s = np.asarray(s_raw, dtype=np.float64)
        t = np.asarray(targets[sid], dtype=np.float64)
        if masks is not None and sid in masks:
            m = np.asarray(masks[sid], dtype=bool)
        else:
            m = ~np.isnan(t)
        if not np.any(m):
            out[sid] = None
            continue
        pred = (s[m] >= threshold).astype(np.int64)
        true = t[m].astype(np.int64)
        out[sid] = bool(np.any(pred != true))
    return out


def compute_jtt_weights(
    training_members: Sequence[Any],
    errors: Mapping[Any, bool | None],
    *,
    error_weight: float = 5.0,
) -> tuple[tuple[Any, ...], tuple[Any, ...], tuple[Any, ...], Mapping[Any, float], bool]:
    """Validate exact membership & strict boolean errors, and compute Forge-exact JTT weights.

    Exact scientific semantics preserved from LambdaForge ``jtt.py``:
    - Rejects non-bool values (e.g. ``"false"``, ``0``, ``1``); every value must be ``bool`` or ``None``.
    - ``assessable = len(members) - len(unassessed)``; ``needs_reweight = 0 < len(hard) < assessable``.
    - Unassessed (``None``) members ALWAYS receive exact neutral weight ``1.0``.
    - Assessable members receive ``(error_weight if needs_reweight and err else 1.0) / normalizer``
      where ``normalizer = 1 + (len(hard) / assessable) * (error_weight - 1)``.
    - Both the assessable mean weight and the full-population mean weight equal ``1.0``.
    - Returns ``is_uniform = not needs_reweight`` (True when all assessable samples have identical status).
    """
    if isinstance(error_weight, bool) or not math.isfinite(error_weight) or error_weight <= 1.0:
        raise ContractError("error_weight must be a finite float > 1.0", code="INVALID_JTT_POLICY")
    if not training_members:
        raise ContractError("training_members cannot be empty", code="EMPTY_POPULATION")

    unique_members = tuple(sorted(training_members, key=str))
    if len(unique_members) != len(set(training_members)):
        raise ContractError("training_members contains duplicate identifiers", code="DUPLICATE_MEMBERS")

    err_keys = set(errors.keys())
    mem_set = set(unique_members)
    if err_keys != mem_set:
        missing = sorted(mem_set - err_keys, key=str)
        extra = sorted(err_keys - mem_set, key=str)
        raise ContractError(
            f"JTT error map keys must match training_members exactly (missing={missing[:5]}, extra={extra[:5]})",
            code="POPULATION_MISMATCH",
        )

    for m in unique_members:
        val = errors[m]
        if val is not None and type(val) is not bool:
            raise ContractError(
                f"JTT error value for {m!r} must be strict bool or None, got {type(val).__name__} ({val!r})",
                code="INVALID_ERROR_VALUE",
            )

    hard = tuple(m for m in unique_members if errors[m] is True)
    unassessed = tuple(m for m in unique_members if errors[m] is None)
    assessable = len(unique_members) - len(unassessed)
    needs_reweight = 0 < len(hard) < assessable
    fraction = (len(hard) / float(assessable)) if needs_reweight else 0.0
    normalizer = 1.0 + fraction * (float(error_weight) - 1.0)

    weights = {
        m: (
            1.0
            if errors[m] is None
            else ((float(error_weight) if (needs_reweight and errors[m] is True) else 1.0) / normalizer)
        )
        for m in unique_members
    }
    return (
        unique_members,
        hard,
        unassessed,
        MappingProxyType(weights),
        not needs_reweight,
    )


def just_train_twice(
    *,
    training_members: Sequence[Any],
    fit_scan: Callable[[], Any],
    identify_errors: Callable[[Any, tuple[Any, ...]], Mapping[Any, bool | None]],
    fit_reweighted: Callable[[Mapping[Any, float]], Any] | None = None,
    continue_fit: Callable[[Any, Mapping[Any, float]], Any] | None = None,
    error_weight: float = 5.0,
    start_from: JTTStart | str = JTTStart.INITIAL,
    reweighting_mode: str = "objective",  # "objective" | "sampling" | "custom"
) -> JTTResult:
    """Execute Just Train Twice (JTT) over exact training sample identities."""
    start = JTTStart(start_from)
    if start == JTTStart.INITIAL and fit_reweighted is None:
        raise ContractError("start_from='initial' requires 'fit_reweighted'", code="INVALID_JTT_POLICY")
    if start == JTTStart.BEST and continue_fit is None:
        raise ContractError("start_from='best' requires 'continue_fit'", code="INVALID_JTT_POLICY")
    if reweighting_mode not in {"objective", "sampling", "custom"}:
        raise ContractError(f"Unsupported reweighting_mode: {reweighting_mode!r}")

    unique_members = tuple(sorted(training_members, key=str))
    if len(unique_members) != len(set(training_members)):
        raise ContractError("training_members contains duplicate identifiers", code="DUPLICATE_MEMBERS")

    scan_model = fit_scan()
    errors = identify_errors(scan_model, unique_members)
    members, err_members, unassessed, weights, is_uniform = compute_jtt_weights(
        unique_members, errors, error_weight=error_weight
    )

    if is_uniform and start == JTTStart.BEST:
        return JTTResult(
            training_members=members,
            error_members=err_members,
            unassessed_members=unassessed,
            weights=weights,
            error_weight=float(error_weight),
            start_from=start,
            reweighting_mode=reweighting_mode,
            scan_model=scan_model,
            final_model=scan_model,
            skipped_second_fit=True,
            provenance={"methodology": "warm_start_jtt_extension", "reason": "uniform_weights"},
        )

    if start == JTTStart.BEST:
        assert continue_fit is not None
        final_model = continue_fit(scan_model, weights)
        return JTTResult(
            training_members=members,
            error_members=err_members,
            unassessed_members=unassessed,
            weights=weights,
            error_weight=float(error_weight),
            start_from=start,
            reweighting_mode=reweighting_mode,
            scan_model=scan_model,
            final_model=final_model,
            skipped_second_fit=False,
            provenance={"methodology": "warm_start_jtt_extension"},
        )

    # Standard JTT: fresh initialization
    assert fit_reweighted is not None
    final_model = fit_reweighted(weights)
    if final_model is scan_model:
        raise ContractError(
            "Standard JTT (start_from='initial') requires fresh model initialization; "
            "fit_reweighted returned the same scan_model object.",
            code="JTT_FRESH_INIT_VIOLATED",
        )
    return JTTResult(
        training_members=members,
        error_members=err_members,
        unassessed_members=unassessed,
        weights=weights,
        error_weight=float(error_weight),
        start_from=start,
        reweighting_mode=reweighting_mode,
        scan_model=scan_model,
        final_model=final_model,
        skipped_second_fit=False,
        provenance={"methodology": "standard_jtt"},
    )
