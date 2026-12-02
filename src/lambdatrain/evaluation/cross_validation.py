"""Model-independent & procedure-based cross-validation with repeated-CV identity preservation."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from lambdatrain.core.errors import ContractError
from lambdatrain.core.reproducibility import derive_seed
from lambdatrain.core.types import ExecutionContext
from lambdatrain.data.provenance import ManagedPopulation, PopulationProvenance
from lambdatrain.evaluation.execution import (
    ExecutableUnit,
    LocalExecutor,
    PortableUnitDescriptor,
    associate_unit_results,
)
from lambdatrain.evaluation.splitting import Fold, SplitPlan


@dataclass(frozen=True)
class FoldFit:
    """Outcome of a single cross-validation fold."""

    fold_index: int
    seed: int
    train_members: tuple[Any, ...]
    eval_members: tuple[Any, ...]
    predictions: Mapping[Any, Any]
    metrics: dict[str, float | None]
    repeat: int = 0
    artifacts: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CVResult:
    """Scientifically honest cross-validation result preserving repeated-CV prediction identities."""

    plan_identity: str
    n_splits: int
    completed_folds: tuple[int, ...]
    complete: bool
    fold_results: tuple[FoldFit, ...]
    oof_predictions: dict[Any, Any]
    fold_summary: dict[str, dict[str, float | int | None]]
    pooled_metrics: dict[str, float | None] | None
    repeated_oof_predictions: dict[tuple[int, Any], Any] = field(default_factory=dict)
    oof_predictions_by_sample: dict[Any, list[dict[str, Any]]] = field(default_factory=dict)


def _validate_metrics_dict(metrics: Mapping[str, Any], context: str) -> dict[str, float | None]:
    clean: dict[str, float | None] = {}
    for k, v in metrics.items():
        if v is None:
            clean[str(k)] = None
        else:
            fv = float(v)
            if not math.isfinite(fv):
                raise ContractError(
                    f"Metric {k!r} in {context} returned non-finite value {v!r}; undefined metrics must return None",
                    code="NON_FINITE_METRIC",
                )
            clean[str(k)] = fv
    return clean


def _summarize_folds(fold_results: Sequence[FoldFit]) -> dict[str, dict[str, float | int | None]]:
    keys: set[str] = set()
    for fr in fold_results:
        keys.update(fr.metrics.keys())
    summary: dict[str, dict[str, float | int | None]] = {}
    for k in sorted(keys):
        vals = [fr.metrics[k] for fr in fold_results if fr.metrics.get(k) is not None]
        if not vals:
            summary[k] = {"support": 0, "mean": None, "sample_sd": None}
        else:
            arr = np.asarray(vals, dtype=np.float64)
            sd = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
            summary[k] = {"support": int(arr.size), "mean": float(np.mean(arr)), "sample_sd": sd}
    return summary


def cross_validate(
    plan: SplitPlan,
    *,
    fit_and_predict: Callable[[Fold, int], tuple[Mapping[Any, Any], Mapping[str, float | None]] | FoldFit],
    pooled_evaluator: Callable[[Mapping[Any, Any]], Mapping[str, float | None]] | None = None,
    repeat_aggregator: Callable[[Sequence[Any]], Any] | None = None,
    selected_folds: Sequence[int] | None = None,
    base_seed: int | None = None,
    executor: Any = None,
) -> CVResult:
    """Execute reproducible cross-validation over an immutable SplitPlan.

    Guarantees:
    - Associates external executor results strictly by verified ``unit_id``.
    - Preserves every (repeat, sample_id) prediction in repeated CV without overwriting.
    - Partial fold execution sets ``complete=False`` and ``pooled_metrics=None``.
    """
    plan.validate()
    seed0 = plan.seed if base_seed is None else int(base_seed)
    chosen_indices = (
        tuple(range(plan.n_splits))
        if selected_folds is None
        else tuple(sorted(set(int(i) for i in selected_folds)))
    )
    for idx in chosen_indices:
        if idx < 0 or idx >= plan.n_splits:
            raise ContractError(f"Invalid fold index {idx} for plan with {plan.n_splits} folds")

    exec_impl = executor if executor is not None else LocalExecutor()
    units: list[ExecutableUnit] = []
    for idx in chosen_indices:
        fold = plan.folds[idx]
        f_seed = derive_seed(seed0, "cv", plan.identity, fold.index, fold.repeat)

        def _make_runner(f: Fold = fold, s: int = f_seed) -> FoldFit:
            raw = fit_and_predict(f, s)
            if isinstance(raw, FoldFit):
                preds = dict(raw.predictions)
                mets = _validate_metrics_dict(raw.metrics, f"fold {f.index}")
                arts = dict(raw.artifacts)
            else:
                preds_raw, mets_raw = raw
                preds = dict(preds_raw)
                mets = _validate_metrics_dict(mets_raw, f"fold {f.index}")
                arts = {}
            expected_eval = set(f.eval)
            got_eval = set(preds.keys())
            if got_eval != expected_eval:
                missing = sorted(expected_eval - got_eval, key=str)
                extra = sorted(got_eval - expected_eval, key=str)
                raise ContractError(
                    f"Fold {f.index} prediction IDs mismatch (missing={missing[:5]}, extra={extra[:5]})",
                    code="OOF_MEMBERSHIP_MISMATCH",
                )
            return FoldFit(
                fold_index=f.index,
                seed=s,
                train_members=f.train,
                eval_members=f.eval,
                predictions=preds,
                metrics=mets,
                repeat=f.repeat,
                artifacts=arts,
            )

        uid = f"fold_{fold.index}"
        desc = PortableUnitDescriptor(
            unit_id=uid,
            kind="cv_fold",
            seed=f_seed,
            train_members=fold.train,
            eval_members=fold.eval,
            plan_identity=plan.identity,
            fold_index=fold.index,
            repeat_index=fold.repeat,
            population_identities={"split_plan": plan.identity},
            expected_outputs=("predictions", "metrics"),
        )
        units.append(
            ExecutableUnit(
                unit_id=uid,
                kind="cv_fold",
                seed=f_seed,
                train_members=fold.train,
                eval_members=fold.eval,
                fn=_make_runner,
                metadata={"fold_index": fold.index, "repeat": fold.repeat, "plan_identity": plan.identity},
                descriptor=desc,
            )
        )

    unit_results = exec_impl.execute(units)
    by_id = associate_unit_results(units, unit_results, allow_partial=False, require_identities=True)

    fold_fits: list[FoldFit] = []
    for unit in units:
        ur = by_id[unit.unit_id]
        if ur.status != "completed":
            raise ContractError(f"CV unit {ur.unit_id!r} failed: {ur.error}", code="CV_UNIT_FAILED")
        fold_fits.append(ur.value)

    fold_fits.sort(key=lambda ff: ff.fold_index)
    is_repeated = len({f.repeat for f in plan.folds}) > 1

    repeated_oof: dict[tuple[int, Any], Any] = {}
    by_sample: dict[Any, list[dict[str, Any]]] = {}
    oof: dict[Any, Any] = {}

    for ff in fold_fits:
        for sid, pred in ff.predictions.items():
            rep_key = (ff.repeat, sid)
            if rep_key in repeated_oof:
                raise ContractError(
                    f"Duplicate out-of-fold prediction for (repeat={ff.repeat}, member={sid!r})",
                    code="DUPLICATE_OOF",
                )
            repeated_oof[rep_key] = pred
            by_sample.setdefault(sid, []).append(
                {"repeat": ff.repeat, "fold_index": ff.fold_index, "seed": ff.seed, "prediction": pred}
            )
            if not is_repeated:
                oof[sid] = pred

    if is_repeated:
        if repeat_aggregator is not None:
            for sid, entries in by_sample.items():
                oof[sid] = repeat_aggregator([e["prediction"] for e in entries])
        else:
            # Preserve all repetitions explicitly rather than silently overwriting!
            for sid, entries in by_sample.items():
                oof[sid] = [e["prediction"] for e in entries]

    complete = len(fold_fits) == plan.n_splits
    pooled = None
    if complete and pooled_evaluator is not None and not is_repeated:
        if set(oof.keys()) != set(plan.members):
            raise ContractError("Complete CV OOF predictions do not cover all plan members", code="OOF_INCOMPLETE")
        pooled = _validate_metrics_dict(pooled_evaluator(oof), "pooled_oof")

    return CVResult(
        plan_identity=plan.identity,
        n_splits=plan.n_splits,
        completed_folds=tuple(ff.fold_index for ff in fold_fits),
        complete=complete,
        fold_results=tuple(fold_fits),
        oof_predictions=oof,
        fold_summary=_summarize_folds(fold_fits),
        pooled_metrics=pooled,
        repeated_oof_predictions=repeated_oof,
        oof_predictions_by_sample=by_sample,
    )


def cross_validate_procedure(
    plan: SplitPlan,
    *,
    build_fold_artifacts: Callable[[Fold, int], Mapping[str, Any]],
    procedure_factory: Callable[[Fold, int], Any],
    extract_predictions_and_metrics: Callable[[Any, Fold], tuple[Mapping[Any, Any], Mapping[str, float | None]]],
    pooled_evaluator: Callable[[Mapping[Any, Any]], Mapping[str, float | None]] | None = None,
    allowed_train_populations: Sequence[str] = ("outer_train", "train", "inner_train", "inner_validation", "validation", "external_pretrain"),
    selected_folds: Sequence[int] | None = None,
    base_seed: int | None = None,
    context: ExecutionContext | None = None,
    executor: Any = None,
) -> CVResult:
    """Execute a complete managed LearningProcedure inside every CV fold with provenance isolation.

    Automatically wraps ``train_data`` / ``eval_data`` (if not already ManagedPopulation) with
    verifiable ``PopulationProvenance`` tied to ``plan.identity`` and ``fold.index``.
    """
    base_ctx = context or ExecutionContext(operation_id="cv_procedure", seed=plan.seed)

    def _run_fold(fold: Fold, f_seed: int) -> FoldFit:
        raw_arts = dict(build_fold_artifacts(fold, f_seed))
        if "train_data" in raw_arts and not isinstance(raw_arts["train_data"], ManagedPopulation):
            raw_arts["train_data"] = ManagedPopulation(
                raw_arts["train_data"],
                PopulationProvenance(
                    population="outer_train",
                    sample_ids=fold.train,
                    split_plan_identity=plan.identity,
                    fold_index=fold.index,
                    repeat_index=fold.repeat,
                ),
            )
        if "eval_data" in raw_arts and not isinstance(raw_arts["eval_data"], ManagedPopulation):
            raw_arts["eval_data"] = ManagedPopulation(
                raw_arts["eval_data"],
                PopulationProvenance(
                    population="outer_eval",
                    sample_ids=fold.eval,
                    split_plan_identity=plan.identity,
                    fold_index=fold.index,
                    repeat_index=fold.repeat,
                ),
            )
        proc = procedure_factory(fold, f_seed)
        fold_ctx = base_ctx.child(
            operation_id=f"{base_ctx.operation_id}_fold_{fold.index}",
            seed=f_seed,
            metadata={"fold": fold.index, "repeat": fold.repeat, "plan_identity": plan.identity},
        )
        proc_res = proc.run(
            initial_artifacts=raw_arts,
            allowed_populations=tuple(set(allowed_train_populations) | {"outer_eval"}),
            context=fold_ctx,
        )
        preds, mets = extract_predictions_and_metrics(proc_res, fold)
        return FoldFit(
            fold_index=fold.index,
            seed=f_seed,
            train_members=fold.train,
            eval_members=fold.eval,
            predictions=preds,
            metrics=dict(mets),
            repeat=fold.repeat,
            artifacts={"procedure_result": proc_res},
        )

    return cross_validate(
        plan,
        fit_and_predict=_run_fold,
        pooled_evaluator=pooled_evaluator,
        selected_folds=selected_folds,
        base_seed=base_seed,
        executor=executor,
    )
