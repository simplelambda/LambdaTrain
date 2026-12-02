"""Authoritative declarative construction for objectives, metrics, and complete learning procedures."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from lambdatrain.checkpointing import FreezePolicy
from lambdatrain.config.schema import (
    MetricScheduleConfig,
    TrainerConfig,
    _check_strict_bool,
    _check_strict_float,
    _check_strict_int,
    _check_strict_str,
)
from lambdatrain.core.errors import ConfigurationError
from lambdatrain.registry import ComponentCatalog, default_catalog


def _resolve_trusted_callable(
    ref: str,
    *,
    callables: Mapping[str, Callable[..., Any]] | None,
    catalog: ComponentCatalog,
) -> Callable[..., Any]:
    if callables is not None and ref in callables:
        return callables[ref]
    try:
        desc = catalog.get(ref)
        target = catalog._resolve_target(desc)
        if callable(target):
            return target
    except Exception:
        pass
    raise ConfigurationError(
        f"Unregistered callable reference {ref!r}; register it via 'callables' or ComponentCatalog",
        code="UNREGISTERED_CALLABLE",
    )


def build_metric_spec_from_mapping(
    spec: Mapping[str, Any],
    *,
    catalog: ComponentCatalog | None = None,
) -> Any:
    """Build a MetricSpec declaratively from a JSON/YAML mapping using registered catalog metrics."""
    from lambdatrain.metrics import MetricSpec

    cat = catalog or default_catalog()
    if "name" not in spec or "type" not in spec:
        raise ConfigurationError("Metric spec requires 'name' and 'type'")
    allowed = {"name", "type", "params", "inputs", "optional_inputs", "schedule", "population"}
    unknown = sorted(set(spec.keys()) - allowed)
    if unknown:
        raise ConfigurationError(f"Unknown keys in metric spec: {unknown}", code="UNKNOWN_CONFIG_FIELD")
    _check_strict_str("metric.name", spec["name"], non_empty=True)
    _check_strict_str("metric.type", spec["type"], non_empty=True)
    m_type = spec["type"]
    m_params = dict(spec.get("params", {}))
    cat.validate({"type": m_type, "params": m_params})
    schedule = MetricScheduleConfig.from_mapping(spec["schedule"]) if "schedule" in spec else MetricScheduleConfig()
    inputs = dict(spec.get("inputs", {"predictions": "predictions", "targets": "targets"}))
    opt_inputs = tuple(spec.get("optional_inputs", ("mask", "weights", "group_ids")))
    pop = spec.get("population", "validation")
    _check_strict_str("metric.population", pop, non_empty=True)

    def _factory() -> Any:
        return cat.build({"type": m_type, "params": m_params})

    import json

    _factory._lambdatrain_component_id = f"catalog:{m_type}:{json.dumps(m_params, sort_keys=True)}"  # type: ignore[attr-defined]

    return MetricSpec(
        name=spec["name"],
        metric=_factory,
        inputs=inputs,
        optional_inputs=opt_inputs,
        schedule=schedule,
        population=pop,
    )


def build_objective_from_mapping(
    spec: Mapping[str, Any],
    *,
    catalog: ComponentCatalog | None = None,
    callables: Mapping[str, Callable[..., Any]] | None = None,
) -> Any:
    """Build a DeclarativeObjective, SupervisedObjective, or registered CallableObjective."""
    from lambdatrain.objectives import (
        BoundLossTerm,
        CallableObjective,
        DeclarativeObjective,
        SupervisedObjective,
    )

    cat = catalog or default_catalog()
    if "callable" in spec:
        _check_strict_str("objective.callable", spec["callable"], non_empty=True)
        fn = _resolve_trusted_callable(spec["callable"], callables=callables, catalog=cat)
        return CallableObjective(fn)
    if "terms" in spec:
        terms = []
        for term_raw in spec["terms"]:
            if not isinstance(term_raw, Mapping) or "name" not in term_raw or "loss" not in term_raw:
                raise ConfigurationError("Each objective term requires 'name' and 'loss'")
            _check_strict_str("term.name", term_raw["name"], non_empty=True)
            weight = term_raw.get("weight", 1.0)
            _check_strict_float("term.weight", weight, min_value=0.0)
            skip_empty = term_raw.get("skip_on_empty", False)
            _check_strict_bool("term.skip_on_empty", skip_empty)
            loss_obj = cat.build(term_raw["loss"])
            terms.append(
                BoundLossTerm(
                    name=term_raw["name"],
                    loss=loss_obj,
                    inputs=dict(term_raw["inputs"]),
                    weight=float(weight),
                    optional_inputs=tuple(term_raw.get("optional_inputs", ())),
                    skip_on_empty=skip_empty,
                )
            )
        return DeclarativeObjective(
            terms=terms,
            model_inputs=spec.get("model_inputs"),
            default_output_key=str(spec.get("default_output_key", "predictions")),
        )
    if "loss" in spec:
        loss_obj = cat.build(spec["loss"])
        return SupervisedObjective(
            loss=loss_obj,
            model_inputs=spec.get("model_inputs"),
            prediction_key=spec.get("prediction_key"),
            target_key=spec.get("target_key"),
            mask_key=spec.get("mask_key"),
            weight_key=spec.get("weight_key"),
            loss_name=str(spec.get("loss_name", "loss")),
        )
    raise ConfigurationError("Objective spec must contain 'terms', 'loss', or 'callable'")


def _build_stage_from_mapping(
    st: Mapping[str, Any],
    *,
    catalog: ComponentCatalog,
    callables: Mapping[str, Callable[..., Any]] | None,
) -> Any:
    from lambdatrain.procedures import (
        ConditionalStage,
        CustomStage,
        EvaluateStage,
        FitStage,
        PredictStage,
        RepeatStage,
        TransferStage,
        TransformStage,
    )

    if not isinstance(st, Mapping) or "type" not in st or "stage_id" not in st:
        raise ConfigurationError("Each stage spec requires 'stage_id' and 'type'")
    _check_strict_str("stage.stage_id", st["stage_id"], non_empty=True)
    _check_strict_str("stage.type", st["type"], non_empty=True)
    stype = st["type"]
    sid = st["stage_id"]

    cfg = TrainerConfig.from_mapping(st["trainer"]) if "trainer" in st else TrainerConfig()
    metrics = [build_metric_spec_from_mapping(m, catalog=catalog) for m in st.get("metrics", ())]
    collate_fn = (
        _resolve_trusted_callable(st["collate_fn"], callables=callables, catalog=catalog)
        if "collate_fn" in st and isinstance(st["collate_fn"], str)
        else st.get("collate_fn")
    )

    if stype == "fit":
        obj = build_objective_from_mapping(st["objective"], catalog=catalog, callables=callables) if "objective" in st else None
        model_factory = (
            _resolve_trusted_callable(st["model_factory"], callables=callables, catalog=catalog)
            if "model_factory" in st and isinstance(st["model_factory"], str)
            else None
        )
        as_cand = st.get("as_candidate", False)
        _check_strict_bool("fit.as_candidate", as_cand)
        return FitStage(
            sid,
            model_key=st.get("model_key", None if model_factory is not None else "model"),
            model_factory=model_factory,
            train_data_key=str(st.get("train_data_key", "train_data")),
            val_data_key=st.get("val_data_key"),
            objective=obj,
            objective_key=st.get("objective_key"),
            metrics=metrics,
            config=cfg,
            collate_fn=collate_fn,
            output_model_key=str(st.get("output_model_key", "model")),
            output_result_key=st.get("output_result_key"),
            as_candidate=as_cand,
            frozen_modules_key=st.get("frozen_modules_key"),
            population=st.get("population", "train"),
        )
    if stype == "evaluate":
        obj = build_objective_from_mapping(st["objective"], catalog=catalog, callables=callables) if "objective" in st else None
        from_cand = st.get("from_candidate", False)
        _check_strict_bool("evaluate.from_candidate", from_cand)
        return EvaluateStage(
            sid,
            model_key=str(st.get("model_key", "model")),
            data_key=str(st.get("data_key", "eval_data")),
            metrics=metrics,
            objective=obj,
            model_inputs=st.get("model_inputs"),
            config=cfg,
            collate_fn=collate_fn,
            output_key=st.get("output_key"),
            from_candidate=from_cand,
            population=st.get("population", "evaluation"),
        )
    if stype == "predict":
        return PredictStage(
            sid,
            model_key=str(st.get("model_key", "model")),
            data_key=str(st.get("data_key", "eval_data")),
            model_inputs=st.get("model_inputs"),
            config=cfg,
            collate_fn=collate_fn,
            output_key=str(st.get("output_key", "predictions")),
            population=st.get("population", "evaluation"),
        )
    if stype == "transfer":
        if "source_model_key" not in st or "target_model_factory" not in st:
            raise ConfigurationError("TransferStage spec requires 'source_model_key' and 'target_model_factory'")
        tgt_factory = _resolve_trusted_callable(str(st["target_model_factory"]), callables=callables, catalog=catalog)
        freeze_policy = None
        if "freeze_policy" in st and st["freeze_policy"] is not None:
            fp = st["freeze_policy"]
            freeze_bn = fp.get("freeze_batchnorm_stats", True)
            set_eval = fp.get("set_eval_mode", True)
            _check_strict_bool("freeze_policy.freeze_batchnorm_stats", freeze_bn)
            _check_strict_bool("freeze_policy.set_eval_mode", set_eval)
            freeze_policy = FreezePolicy(
                patterns=tuple(fp.get("patterns", ())),
                freeze_batchnorm_stats=freeze_bn,
                set_eval_mode=set_eval,
            )
        return TransferStage(
            sid,
            source_model_key=str(st["source_model_key"]),
            target_model_factory=tgt_factory,
            output_model_key=str(st.get("output_model_key", "model")),
            include=tuple(st.get("include", ())),
            exclude=tuple(st.get("exclude", ())),
            remap=st.get("remap"),
            freeze_policy=freeze_policy,
            frozen_modules_output_key=str(st.get("frozen_modules_output_key", "frozen_modules")),
            population=st.get("population"),
        )
    if stype in ("custom", "transform"):
        if "fn" not in st:
            raise ConfigurationError(f"{stype} stage requires registered 'fn' reference")
        fn = _resolve_trusted_callable(str(st["fn"]), callables=callables, catalog=catalog)
        cls = TransformStage if stype == "transform" else CustomStage
        return cls(
            sid,
            fn,
            required_inputs=tuple(st.get("required_inputs", ())),
            declared_outputs=tuple(st.get("declared_outputs", ())),
            population=st.get("population"),
        )
    if stype == "conditional":
        if "condition" not in st:
            raise ConfigurationError("ConditionalStage requires registered 'condition' predicate reference")
        cond_fn = _resolve_trusted_callable(str(st["condition"]), callables=callables, catalog=catalog)
        commit_t = st.get("commit_on_true", False)
        reject_f = st.get("reject_on_false", False)
        _check_strict_bool("conditional.commit_on_true", commit_t)
        _check_strict_bool("conditional.reject_on_false", reject_f)
        then_s = [_build_stage_from_mapping(x, catalog=catalog, callables=callables) for x in st.get("then_stages", ())]
        else_s = [_build_stage_from_mapping(x, catalog=catalog, callables=callables) for x in st.get("else_stages", ())]
        return ConditionalStage(
            sid,
            condition=cond_fn,
            then_stages=then_s,
            else_stages=else_s,
            commit_on_true=commit_t,
            reject_on_false=reject_f,
        )
    if stype == "repeat":
        if "max_iterations" not in st or "stages" not in st:
            raise ConfigurationError("RepeatStage requires 'max_iterations' and 'stages'")
        _check_strict_int("repeat.max_iterations", st["max_iterations"], min_value=1)
        stop_fn = (
            _resolve_trusted_callable(str(st["stop_condition"]), callables=callables, catalog=catalog)
            if "stop_condition" in st and st["stop_condition"] is not None
            else None
        )
        sub_stages = [_build_stage_from_mapping(x, catalog=catalog, callables=callables) for x in st["stages"]]
        return RepeatStage(
            sid,
            stages=sub_stages,
            max_iterations=st["max_iterations"],
            stop_condition=stop_fn,
        )
    raise ConfigurationError(f"Unsupported declarative stage type: {stype!r}")


def build_procedure_from_mapping(
    spec: Mapping[str, Any],
    *,
    catalog: ComponentCatalog | None = None,
    callables: Mapping[str, Callable[..., Any]] | None = None,
) -> Any:
    """Construct a complete LearningProcedure (including nested conditional/repeat/transfer/custom stages)
    from a declarative JSON/YAML specification using only registered components and trusted callables.
    """
    from lambdatrain.procedures import LearningProcedure

    cat = catalog or default_catalog()
    if "stages" not in spec or not isinstance(spec["stages"], Sequence) or not spec["stages"]:
        raise ConfigurationError("Procedure spec requires a non-empty 'stages' list")

    built_stages = [_build_stage_from_mapping(st, catalog=cat, callables=callables) for st in spec["stages"]]
    return LearningProcedure(built_stages, procedure_id=str(spec.get("procedure_id", "declarative_procedure")))
