"""Rigorous nested cross-validation with verified identity-based external result association."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from lambdatrain.core.errors import ContractError
from lambdatrain.core.reproducibility import derive_seed
from lambdatrain.evaluation.cross_validation import (
    FoldFit,
    _summarize_folds,
    _validate_metrics_dict,
    cross_validate,
)
from lambdatrain.evaluation.execution import (
    ExecutableUnit,
    LocalExecutor,
    PortableUnitDescriptor,
    associate_unit_results,
)
from lambdatrain.evaluation.splitting import Fold, SplitPlan, plan_folds


@dataclass(frozen=True)
class CandidateSpec:
    """Finite candidate configuration evaluated inside inner folds."""

    candidate_id: str
    config: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CandidateSelectionPolicy:
    """Deterministic selection policy using inner-fold evidence only."""

    metric: str
    mode: str = "max"  # "max" | "min"

    def __post_init__(self) -> None:
        if self.mode not in {"max", "min"}:
            raise ContractError(f"mode must be 'max' or 'min', got {self.mode!r}")

    def select(self, candidate_scores: Mapping[str, float | None]) -> tuple[str, float]:
        valid = [
            (cid, float(score))
            for cid, score in candidate_scores.items()
            if score is not None and math.isfinite(float(score))
        ]
        if not valid:
            raise ContractError(
                f"No candidate produced a finite inner score for {self.metric!r}",
                code="NO_VALID_CANDIDATE",
            )
        if self.mode == "max":
            valid.sort(key=lambda item: (-item[1], item[0]))
        else:
            valid.sort(key=lambda item: (item[1], item[0]))
        return valid[0]


@dataclass(frozen=True)
class OuterFoldResult:
    """Auditable outcome of one outer fold in nested CV."""

    outer_fold_index: int
    selected_candidate_id: str
    selected_inner_score: float
    candidate_inner_scores: dict[str, float | None]
    failed_candidates: dict[str, str]
    inner_plan_identity: str
    outer_predictions: Mapping[Any, Any]
    outer_metrics: dict[str, float | None]


@dataclass(frozen=True)
class NestedCVResult:
    """Scientifically honest nested cross-validation outcome."""

    outer_plan_identity: str
    n_outer_splits: int
    completed_outer_folds: tuple[int, ...]
    complete: bool
    outer_results: tuple[OuterFoldResult, ...]
    oof_predictions: dict[Any, Any]
    outer_summary: dict[str, dict[str, float | int | None]]
    pooled_metrics: dict[str, float | None] | None


def nested_cross_validate(
    outer_plan: SplitPlan,
    *,
    candidates: Sequence[CandidateSpec],
    selection_policy: CandidateSelectionPolicy,
    evaluate_inner_fold: Callable[[CandidateSpec, Fold, int], tuple[Mapping[Any, Any], Mapping[str, float | None]]],
    refit_and_evaluate_outer: Callable[[CandidateSpec, Fold, int], tuple[Mapping[Any, Any], Mapping[str, float | None]]],
    inner_n_splits: int = 3,
    inner_strata: Mapping[Any, Any] | None = None,
    inner_groups: Mapping[Any, Any] | None = None,
    pooled_evaluator: Callable[[Mapping[Any, Any]], Mapping[str, float | None]] | None = None,
    selected_outer_folds: Sequence[int] | None = None,
    base_seed: int | None = None,
    executor: Any = None,
) -> NestedCVResult:
    """Execute nested cross-validation with strict outer-evaluation isolation and verified unit IDs.

    External executor results are ALWAYS associated by verified ``unit_id`` (never list position),
    making candidate selection invariant to arbitrary result arrival order.
    """
    outer_plan.validate()
    if not candidates:
        raise ContractError("nested_cross_validate requires at least one CandidateSpec")
    cids = [c.candidate_id for c in candidates]
    if len(set(cids)) != len(cids):
        raise ContractError(f"Duplicate candidate_ids: {cids}")

    seed0 = outer_plan.seed if base_seed is None else int(base_seed)
    chosen = (
        tuple(range(outer_plan.n_splits))
        if selected_outer_folds is None
        else tuple(sorted(set(int(i) for i in selected_outer_folds)))
    )
    exec_impl = executor if executor is not None else LocalExecutor()

    outer_results: list[OuterFoldResult] = []
    for o_idx in chosen:
        outer_fold = outer_plan.folds[o_idx]
        outer_train = outer_fold.train
        outer_eval = outer_fold.eval
        outer_train_set = set(outer_train)

        sub_groups = (
            {m: inner_groups[m] for m in outer_train}
            if inner_groups is not None
            else ({m: outer_plan.groups[m] for m in outer_train} if outer_plan.groups is not None else None)
        )
        sub_strata = {m: inner_strata[m] for m in outer_train} if inner_strata is not None else None
        inner_seed = derive_seed(seed0, "nested_inner_plan", outer_plan.identity, o_idx)
        inner_plan = plan_folds(
            outer_train,
            n_splits=inner_n_splits,
            groups=sub_groups,
            strata=sub_strata,
            seed=inner_seed,
        )
        assert set(inner_plan.members) == outer_train_set

        cand_units: list[ExecutableUnit] = []
        unit_to_cand: dict[str, CandidateSpec] = {}
        for cand in candidates:
            c_seed = derive_seed(seed0, "nested_cand", outer_plan.identity, o_idx, cand.candidate_id)
            uid = f"outer_{o_idx}_cand_{cand.candidate_id}"

            def _make_cand_runner(c: CandidateSpec = cand, ip: SplitPlan = inner_plan, s: int = c_seed) -> float | None:
                cv_res = cross_validate(
                    ip,
                    fit_and_predict=lambda f, f_seed: evaluate_inner_fold(c, f, f_seed),
                    base_seed=s,
                )
                summary = cv_res.fold_summary.get(selection_policy.metric, {})
                val = summary.get("mean")
                return None if val is None else float(val)

            desc = PortableUnitDescriptor(
                unit_id=uid,
                kind="inner_candidate",
                seed=c_seed,
                train_members=outer_train,
                eval_members=(),
                plan_identity=inner_plan.identity,
                fold_index=o_idx,
                candidate_id=cand.candidate_id,
                config={
                    "candidate": dict(cand.config),
                    "inner_n_splits": inner_n_splits,
                    "selection_metric": selection_policy.metric,
                    "selection_mode": selection_policy.mode,
                },
                population_identities={
                    "outer_plan": outer_plan.identity,
                    "inner_plan": inner_plan.identity,
                },
                expected_outputs=("inner_score",),
            )
            unit = ExecutableUnit(
                unit_id=uid,
                kind="inner_candidate",
                seed=c_seed,
                train_members=outer_train,
                eval_members=(),
                fn=_make_cand_runner,
                metadata={
                    "outer_fold": o_idx,
                    "candidate_id": cand.candidate_id,
                    "plan_identity": inner_plan.identity,
                },
                descriptor=desc,
            )
            cand_units.append(unit)
            unit_to_cand[uid] = cand

        unit_outcomes = exec_impl.execute(cand_units)
        # Verified identity-based association (immune to out-of-order / reversed executor results!)
        by_id = associate_unit_results(cand_units, unit_outcomes, allow_partial=False, require_identities=True)

        cand_scores: dict[str, float | None] = {}
        failed_cands: dict[str, str] = {}
        for uid, cand in unit_to_cand.items():
            uo = by_id[uid]
            if uo.status == "completed":
                cand_scores[cand.candidate_id] = uo.value
            else:
                cand_scores[cand.candidate_id] = None
                failed_cands[cand.candidate_id] = uo.error or "failed"

        winner_id, winner_inner_score = selection_policy.select(cand_scores)
        winner_spec = next(c for c in candidates if c.candidate_id == winner_id)

        refit_seed = derive_seed(seed0, "nested_refit", outer_plan.identity, o_idx, winner_id)
        outer_preds_raw, outer_mets_raw = refit_and_evaluate_outer(winner_spec, outer_fold, refit_seed)
        outer_preds = dict(outer_preds_raw)
        if set(outer_preds.keys()) != set(outer_eval):
            raise ContractError(
                f"Outer fold {o_idx} prediction IDs do not match outer eval members",
                code="OOF_MEMBERSHIP_MISMATCH",
            )
        outer_mets = _validate_metrics_dict(outer_mets_raw, f"outer_fold {o_idx}")

        outer_results.append(
            OuterFoldResult(
                outer_fold_index=o_idx,
                selected_candidate_id=winner_id,
                selected_inner_score=winner_inner_score,
                candidate_inner_scores=cand_scores,
                failed_candidates=failed_cands,
                inner_plan_identity=inner_plan.identity,
                outer_predictions=outer_preds,
                outer_metrics=outer_mets,
            )
        )

    oof: dict[Any, Any] = {}
    pseudo_fits: list[FoldFit] = []
    for ores in outer_results:
        oof.update(ores.outer_predictions)
        f = outer_plan.folds[ores.outer_fold_index]
        pseudo_fits.append(
            FoldFit(
                fold_index=ores.outer_fold_index,
                seed=0,
                train_members=f.train,
                eval_members=f.eval,
                predictions=ores.outer_predictions,
                metrics=ores.outer_metrics,
            )
        )

    complete = len(outer_results) == outer_plan.n_splits
    pooled = None
    if complete and pooled_evaluator is not None:
        pooled = _validate_metrics_dict(pooled_evaluator(oof), "nested_pooled_oof")

    return NestedCVResult(
        outer_plan_identity=outer_plan.identity,
        n_outer_splits=outer_plan.n_splits,
        completed_outer_folds=tuple(r.outer_fold_index for r in outer_results),
        complete=complete,
        outer_results=tuple(outer_results),
        oof_predictions=oof,
        outer_summary=_summarize_folds(pseudo_fits),
        pooled_metrics=pooled,
    )


def nested_cross_validate_procedure(
    outer_plan: SplitPlan,
    *,
    candidates: Sequence[CandidateSpec],
    selection_policy: CandidateSelectionPolicy,
    build_fold_artifacts: Callable[[CandidateSpec, Fold, int, bool], Mapping[str, Any]],
    procedure_factory: Callable[[CandidateSpec, Fold, int, bool], Any],
    extract_predictions_and_metrics: Callable[[Any, Fold, bool], tuple[Mapping[Any, Any], Mapping[str, float | None]]],
    inner_n_splits: int = 3,
    inner_strata: Mapping[Any, Any] | None = None,
    inner_groups: Mapping[Any, Any] | None = None,
    pooled_evaluator: Callable[[Mapping[Any, Any]], Mapping[str, float | None]] | None = None,
    selected_outer_folds: Sequence[int] | None = None,
    base_seed: int | None = None,
    context: Any = None,
    executor: Any = None,
) -> NestedCVResult:
    """Execute complete managed LearningProcedures inside inner and outer nested CV folds.

    Automatically wraps fold data in ``ManagedPopulation`` with verifiable ``PopulationProvenance``
    so ``outer_eval`` is strictly isolated from inner candidate selection and outer refitting.
    """
    from lambdatrain.core.types import ExecutionContext
    from lambdatrain.data.provenance import ManagedPopulation, PopulationProvenance

    base_ctx = context or ExecutionContext(operation_id="nested_cv_procedure", seed=outer_plan.seed)

    def _wrap_and_run(cand: CandidateSpec, fold: Fold, f_seed: int, is_outer: bool) -> tuple[Mapping[Any, Any], Mapping[str, float | None]]:
        raw = dict(build_fold_artifacts(cand, fold, f_seed, is_outer))
        train_pop_name = "outer_train" if is_outer else "inner_train"
        eval_pop_name = "outer_eval" if is_outer else "inner_validation"
        if "train_data" in raw and not isinstance(raw["train_data"], ManagedPopulation):
            raw["train_data"] = ManagedPopulation(
                raw["train_data"],
                PopulationProvenance(
                    population=train_pop_name,
                    sample_ids=fold.train,
                    split_plan_identity=outer_plan.identity,
                    fold_index=fold.index,
                ),
            )
        if "eval_data" in raw and not isinstance(raw["eval_data"], ManagedPopulation):
            raw["eval_data"] = ManagedPopulation(
                raw["eval_data"],
                PopulationProvenance(
                    population=eval_pop_name,
                    sample_ids=fold.eval,
                    split_plan_identity=outer_plan.identity,
                    fold_index=fold.index,
                ),
            )
        proc = procedure_factory(cand, fold, f_seed, is_outer)
        fold_ctx = base_ctx.child(
            operation_id=f"{base_ctx.operation_id}_{'outer' if is_outer else 'inner'}_{fold.index}_{cand.candidate_id}",
            seed=f_seed,
        )
        allowed = (
            ("outer_train", "train", "inner_train", "inner_validation", "validation", "external_pretrain", "outer_eval")
            if is_outer
            else ("inner_train", "train", "inner_validation", "validation", "external_pretrain")
        )
        proc_res = proc.run(initial_artifacts=raw, allowed_populations=allowed, context=fold_ctx)
        return extract_predictions_and_metrics(proc_res, fold, is_outer)

    return nested_cross_validate(
        outer_plan,
        candidates=candidates,
        selection_policy=selection_policy,
        evaluate_inner_fold=lambda c, f, s: _wrap_and_run(c, f, s, False),
        refit_and_evaluate_outer=lambda c, f, s: _wrap_and_run(c, f, s, True),
        inner_n_splits=inner_n_splits,
        inner_strata=inner_strata,
        inner_groups=inner_groups,
        pooled_evaluator=pooled_evaluator,
        selected_outer_folds=selected_outer_folds,
        base_seed=base_seed,
        executor=executor,
    )
