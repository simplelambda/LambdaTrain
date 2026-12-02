"""Section 28: Complete integrated complex scientific acceptance scenario."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from lambdatrain.checkpointing import LocalCheckpointStore, transfer_state_dict
from lambdatrain.config import (
    CheckpointConfig,
    EarlyStoppingConfig,
    MetricScheduleConfig,
    OptimizerConfig,
    TrainerConfig,
    build_procedure_from_mapping,
)
from lambdatrain.core import (
    CancellationToken,
    ExecutionContext,
    MetricStatus,
    ResourceGrant,
    StageStatus,
    StopReason,
)
from lambdatrain.data import (
    DomainRelation,
    ManagedPopulation,
    PopulationProvenance,
    collate_domains,
)
from lambdatrain.evaluation import (
    CandidateSelectionPolicy,
    CandidateSpec,
    nested_cross_validate,
    nested_cross_validate_procedure,
    plan_folds,
)
from lambdatrain.losses import BinaryCrossEntropyWithLogitsLoss, MeanSquaredErrorLoss
from lambdatrain.metrics import MAE, AggregationMode, BinaryAUROC, GroupedMetric, MetricSpec
from lambdatrain.objectives import (
    BoundLossTerm,
    CallableObjective,
    DeclarativeObjective,
    ObjectiveResult,
)
from lambdatrain.procedures import ProcedureState
from lambdatrain.telemetry import EventKind, InMemoryTelemetrySink
from lambdatrain.trainers import Evaluator, Predictor, Trainer


class _MultiDomainBackbone(nn.Module):
    def __init__(self, hidden: int = 8) -> None:
        super().__init__()
        self.pt_enc = nn.Linear(4, hidden)
        self.at_enc = nn.Linear(3, hidden)

    def encode(
        self,
        pt_x: torch.Tensor,
        at_x: torch.Tensor,
        p2a_edges: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hp = torch.relu(self.pt_enc(pt_x))
        ha = torch.relu(self.at_enc(at_x))
        if p2a_edges.shape[1] > 0:
            hp = hp.clone()
            hp.index_add_(0, p2a_edges[0], 0.1 * ha[p2a_edges[1]])
        return hp, ha


class _PretrainReconModel(nn.Module):
    def __init__(self, hidden: int = 8) -> None:
        super().__init__()
        self.backbone = _MultiDomainBackbone(hidden)
        self.pt_recon = nn.Linear(hidden, 4)

    def forward(self, *, pt_x: torch.Tensor, at_x: torch.Tensor, p2a_edges: torch.Tensor) -> dict[str, torch.Tensor]:
        hp, _ = self.backbone.encode(pt_x, at_x, p2a_edges)
        return {"pt_recon": self.pt_recon(hp)}


class _MultiDomainTaskModel(nn.Module):
    def __init__(self, hidden: int = 8) -> None:
        super().__init__()
        self.backbone = _MultiDomainBackbone(hidden)
        self.bag_head = nn.Linear(hidden * 2, 1)
        self.aux_head = nn.Linear(hidden * 2, 1)
        self.pt_head = nn.Linear(hidden, 1)
        self.at_head = nn.Linear(hidden, 1)

    def forward(
        self,
        *,
        pt_x: torch.Tensor,
        pt_owner: torch.Tensor,
        pt_ptr: torch.Tensor,
        at_x: torch.Tensor,
        at_owner: torch.Tensor,
        p2a_edges: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        hp, ha = self.backbone.encode(pt_x, at_x, p2a_edges)
        n_b = pt_ptr.numel() - 1
        g = torch.stack(
            [torch.cat([hp[pt_owner == i].mean(0), ha[at_owner == i].mean(0)]) for i in range(n_b)],
            dim=0,
        )
        return {
            "bag_logits": self.bag_head(g).squeeze(-1),
            "aux_pred": self.aux_head(g).squeeze(-1),
            "pt_logits": self.pt_head(hp).squeeze(-1),
            "at_logits": self.at_head(ha).squeeze(-1),
        }


def _build_synthetic_scientific_dataset(n_samples: int = 18, seed: int = 17) -> tuple[dict[str, dict[str, Any]], dict[str, str], dict[str, int]]:
    rng = np.random.default_rng(seed)
    samples: dict[str, dict[str, Any]] = {}
    groups: dict[str, str] = {}
    strata: dict[str, int] = {}
    for i in range(n_samples):
        sid = f"entity_{i:02d}"
        gid = f"cluster_{i // 3}"
        n_pt = int(rng.integers(4, 8))
        n_at = int(rng.integers(3, 6))
        pt_x = rng.normal(size=(n_pt, 4)).astype(np.float32)
        at_x = rng.normal(size=(n_at, 3)).astype(np.float32)
        edges = np.vstack([rng.integers(0, n_pt, size=5), rng.integers(0, n_at, size=5)]).astype(np.int64)
        bag_y = int(i % 2)
        pt_mask = rng.random(n_pt) > 0.25
        pt_mask[0] = True
        pt_y = np.where(pt_mask, (pt_x[:, 0] > 0).astype(np.float32), np.nan).astype(np.float32)
        samples[sid] = {
            "sample_id": sid,
            "sample": {
                "bag_y": torch.tensor(float(bag_y), dtype=torch.float32),
                "aux_y": torch.tensor(float(pt_x.mean()), dtype=torch.float32),
            },
            "points": {
                "features": torch.from_numpy(pt_x),
                "targets": torch.from_numpy(pt_y),
                "mask": torch.from_numpy(pt_mask),
                "entity_id": [sid] * n_pt,
            },
            "atoms": {
                "features": torch.from_numpy(at_x),
                "targets": torch.from_numpy((at_x[:, 0] > 0).astype(np.float32)),
            },
            "relations": {"p2a": {"edge_index": torch.from_numpy(edges)}},
        }
        groups[sid] = gid
        strata[sid] = bag_y
    return samples, groups, strata


def _collate(items: list[dict[str, Any]]) -> Any:
    has_conf = all("derived_conf" in it.get("sample", {}) for it in items)
    sample_fields = ("bag_y", "aux_y", "derived_conf") if has_conf else ("bag_y", "aux_y")
    return collate_domains(
        items,
        domains=("points", "atoms"),
        relations=(DomainRelation("p2a", "points", "atoms"),),
        sample_fields=sample_fields,
    )


def test_section_28_complex_scientific_end_to_end_acceptance(tmp_path: Path) -> None:
    samples_map, groups, strata = _build_synthetic_scientific_dataset(n_samples=18)
    members = sorted(samples_map.keys())
    outer_plan = plan_folds(members, n_splits=2, groups=groups, strata=strata, seed=3)

    task_obj = DeclarativeObjective(
        model_inputs={
            "pt_x": "batch.points.features",
            "pt_owner": "batch.points.owner",
            "pt_ptr": "batch.points.ptr",
            "at_x": "batch.atoms.features",
            "at_owner": "batch.atoms.owner",
            "p2a_edges": "batch.relations.p2a.edge_index",
        },
        terms=[
            BoundLossTerm("bag", BinaryCrossEntropyWithLogitsLoss(), {"predictions": "outputs.bag_logits", "targets": "batch.sample.bag_y"}),
            BoundLossTerm("aux", MeanSquaredErrorLoss(), {"predictions": "outputs.aux_pred", "targets": "batch.sample.aux_y"}, weight=0.25),
            BoundLossTerm("points", BinaryCrossEntropyWithLogitsLoss(empty="zero"), {"predictions": "outputs.pt_logits", "targets": "batch.points.targets", "mask": "batch.points.mask"}, skip_on_empty=True),
            BoundLossTerm("atoms", BinaryCrossEntropyWithLogitsLoss(), {"predictions": "outputs.at_logits", "targets": "batch.atoms.targets"}),
        ],
    )
    metrics = [
        MetricSpec("train.bag.auroc", lambda: BinaryAUROC(), inputs={"predictions": "outputs.bag_logits", "targets": "batch.sample.bag_y"}, population="train"),
        MetricSpec("val.bag.auroc", lambda: BinaryAUROC(), inputs={"predictions": "outputs.bag_logits", "targets": "batch.sample.bag_y"}, schedule=MetricScheduleConfig(every_n_epochs=1), population="validation"),
        MetricSpec("val.points.auroc", lambda: BinaryAUROC(), inputs={"predictions": "outputs.pt_logits", "targets": "batch.points.targets", "mask": "batch.points.mask"}, schedule=MetricScheduleConfig(every_n_epochs=2, on_fit_end=True), population="validation"),
        MetricSpec(
            "val.points.per_entity_auroc",
            lambda: GroupedMetric(name="val.points.per_entity_auroc", metric_factory=lambda: BinaryAUROC(), aggregation=AggregationMode.MACRO_GROUP),
            inputs={"predictions": "outputs.pt_logits", "targets": "batch.points.targets", "mask": "batch.points.mask", "group_ids": "batch.points.entity_id"},
            schedule=MetricScheduleConfig(every_n_epochs=2, on_fit_end=True),
            population="validation",
        ),
        MetricSpec("val.aux.mae", lambda: MAE(), inputs={"predictions": "outputs.aux_pred", "targets": "batch.sample.aux_y"}, population="validation"),
        MetricSpec("test.bag.auroc", lambda: BinaryAUROC(), inputs={"predictions": "outputs.bag_logits", "targets": "batch.sample.bag_y"}, population="test"),
    ]

    def masked_recon_obj(model: nn.Module, batch: Any, ctx: Any) -> ObjectiveResult:
        mask = torch.rand_like(batch.points.features) > 0.3
        out = model(pt_x=batch.points.features * mask.float(), at_x=batch.atoms.features, p2a_edges=batch.relations.p2a.edge_index)
        loss = MeanSquaredErrorLoss()(out["pt_recon"], batch.points.features)
        return ObjectiveResult(loss=loss, loss_components={"recon": float(loss.detach().item())})

    def eval_inner(cand: CandidateSpec, inner_fold: Any, f_seed: int) -> tuple[dict[str, float], dict[str, float | None]]:
        tr = [samples_map[m] for m in inner_fold.train]
        ev = [samples_map[m] for m in inner_fold.eval]
        m = _MultiDomainTaskModel(hidden=cand.config["hidden"])
        cfg = TrainerConfig(max_epochs=2, batch_size=3, seed=f_seed, optimizer=OptimizerConfig(lr=2e-2))
        Trainer(cfg).fit(model=m, train_data=tr, val_data=ev, objective=task_obj, metrics=metrics, collate_fn=_collate, context=ExecutionContext(resources=ResourceGrant(accelerator="cpu")))
        pred = Predictor(cfg).predict(model=m, data=ev, model_inputs=task_obj.model_inputs, collate_fn=_collate, context=ExecutionContext(resources=ResourceGrant(accelerator="cpu")))
        logits = pred.predictions["bag_logits"].tolist()
        ev_res = Evaluator(cfg).evaluate(model=m, data=ev, objective=task_obj, metrics=metrics, collate_fn=_collate, population="validation", context=ExecutionContext(resources=ResourceGrant(accelerator="cpu")))
        return {sid: float(val) for sid, val in zip(inner_fold.eval, logits, strict=True)}, {"val_loss": ev_res.scalars["loss"]}

    def refit_outer(cand: CandidateSpec, outer_fold: Any, f_seed: int) -> tuple[dict[str, float], dict[str, float | None]]:
        # 1. Provenance-tagged fold populations
        tr_pop = ManagedPopulation(
            [samples_map[m] for m in outer_fold.train],
            PopulationProvenance(population="outer_train", sample_ids=outer_fold.train, split_plan_identity=outer_plan.identity, fold_index=outer_fold.index),
        )
        ev_pop = ManagedPopulation(
            [samples_map[m] for m in outer_fold.eval],
            PopulationProvenance(population="outer_eval", sample_ids=outer_fold.eval, split_plan_identity=outer_plan.identity, fold_index=outer_fold.index),
        )
        # 2. Fold-specific masked reconstruction pretraining
        pre_model = _PretrainReconModel(hidden=cand.config["hidden"])
        Trainer(TrainerConfig(max_epochs=2, batch_size=3, seed=f_seed)).fit(
            model=pre_model,
            train_data=tr_pop,
            objective=CallableObjective(masked_recon_obj),
            collate_fn=_collate,
            context=ExecutionContext(resources=ResourceGrant(accelerator="cpu")),
        )
        # 3. Selective state transfer + supervised multi-objective fit with interrupt & recovery!
        store = LocalCheckpointStore(tmp_path / f"outer_{outer_fold.index}")
        sink = InMemoryTelemetrySink()
        cancel = CancellationToken()

        class _InterruptAtEpoch1:
            def emit(self, ev: Any) -> None:
                sink.emit(ev)
                if ev.kind == EventKind.EPOCH_COMPLETED and ev.epoch == 1:
                    cancel.cancel("planned_interrupt")

        task_model = _MultiDomainTaskModel(hidden=cand.config["hidden"])
        transfer_state_dict(pre_model, task_model, include=("backbone.*",))
        fit_cfg = TrainerConfig(
            max_epochs=3,
            batch_size=3,
            gradient_accumulation_steps=2,
            seed=f_seed,
            optimizer=OptimizerConfig(lr=2e-2),
            early_stopping=EarlyStoppingConfig(monitor="val.loss", mode="min", patience=3),
            checkpointing=CheckpointConfig(save_latest=True, save_best=True, monitor="val.loss", mode="min"),
        )
        ctx1 = ExecutionContext(
            operation_id=f"outer_{outer_fold.index}_fit",
            resources=ResourceGrant(accelerator="cpu"),
            checkpoint_store=store,
            cancellation=cancel,
            telemetry=_InterruptAtEpoch1(),
        )
        # Group-safe independent internal validation split from outer_train (never reuse train as val!)
        internal_split = plan_folds(
            list(outer_fold.train),
            n_splits=3,
            groups={m: groups[m] for m in outer_fold.train},
            strata={m: strata[m] for m in outer_fold.train},
            seed=f_seed,
        ).folds[0]
        assert set(groups[m] for m in internal_split.train).isdisjoint(set(groups[m] for m in internal_split.eval))
        fit_tr_pop = ManagedPopulation(
            [samples_map[m] for m in internal_split.train],
            PopulationProvenance(
                population="train",
                sample_ids=internal_split.train,
                split_plan_identity=outer_plan.identity,
                fold_index=outer_fold.index,
            ),
        )
        fit_val_pop = ManagedPopulation(
            [samples_map[m] for m in internal_split.eval],
            PopulationProvenance(
                population="validation",
                sample_ids=internal_split.eval,
                split_plan_identity=outer_plan.identity,
                fold_index=outer_fold.index,
            ),
        )
        assert set(internal_split.train).isdisjoint(set(internal_split.eval))

        r1 = Trainer(fit_cfg).fit(model=task_model, train_data=fit_tr_pop, val_data=fit_val_pop, objective=task_obj, metrics=metrics, collate_fn=_collate, context=ctx1)
        assert r1.stop_reason == StopReason.EXTERNAL_STOP
        assert r1.completed_epochs == 1

        # Resume from epoch 1 -> 3!
        ctx2 = ExecutionContext(operation_id=f"outer_{outer_fold.index}_fit", resources=ResourceGrant(accelerator="cpu"), checkpoint_store=store, telemetry=sink)
        r2 = Trainer(fit_cfg).fit(model=task_model, train_data=fit_tr_pop, val_data=fit_val_pop, objective=task_obj, metrics=metrics, collate_fn=_collate, context=ctx2, resume_from=r1.latest_checkpoint_id)
        assert r2.completed_epochs == 3
        assert "train.bag.auroc" in r2.train_history[-1]
        assert "val.points.auroc" in r2.final_metrics

        # 4. Final outer-fold evaluation & OOF prediction collection
        pred = Predictor(fit_cfg).predict(model=task_model, data=ev_pop, model_inputs=task_obj.model_inputs, collate_fn=_collate, context=ctx2)
        ev_res = Evaluator(fit_cfg).evaluate(model=task_model, data=ev_pop, objective=task_obj, metrics=metrics, collate_fn=_collate, population="test", context=ctx2)
        logits = pred.predictions["bag_logits"].tolist()
        return {sid: float(val) for sid, val in zip(outer_fold.eval, logits, strict=True)}, {"test_auroc": ev_res.scalars.get("test.bag.auroc")}

    ncv = nested_cross_validate(
        outer_plan,
        candidates=[CandidateSpec("h8", {"hidden": 8}), CandidateSpec("h12", {"hidden": 12})],
        selection_policy=CandidateSelectionPolicy(metric="val_loss", mode="min"),
        evaluate_inner_fold=eval_inner,
        refit_and_evaluate_outer=refit_outer,
        inner_n_splits=2,
        inner_strata=strata,
        pooled_evaluator=lambda oof: {"pooled_count": float(len(oof))},
    )
    assert ncv.complete is True
    assert set(ncv.oof_predictions.keys()) == set(members)
    assert ncv.pooled_metrics == {"pooled_count": 18.0}


def test_integrated_declarative_procedure_nested_cv_recovery_and_candidate_selection(tmp_path: Path) -> None:
    """Integrated end-to-end acceptance: declarative procedure + nested_cross_validate_procedure
    + group-safe internal val split + effective derived supervision + real OOF predictions + RepeatStage recovery."""
    # 24 entities across 8 distinct clusters (3 entities/cluster) so outer (2) x inner (2) x val (2) are all strictly group-disjoint!
    samples_map, groups, strata = _build_synthetic_scientific_dataset(n_samples=24, seed=29)
    members = sorted(samples_map.keys())
    outer_plan = plan_folds(members, n_splits=2, groups=groups, strata=strata, seed=11)

    def masked_recon_obj(model: nn.Module, batch: Any, ctx: Any) -> ObjectiveResult:
        mask = torch.rand_like(batch.points.features) > 0.3
        out = model(pt_x=batch.points.features * mask.float(), at_x=batch.atoms.features, p2a_edges=batch.relations.p2a.edge_index)
        loss = MeanSquaredErrorLoss()(out["pt_recon"], batch.points.features)
        return ObjectiveResult(loss=loss, loss_components={"recon": float(loss.detach().item())})

    def _derive_refined_data(state: ProcedureState, _ctx: ExecutionContext) -> dict[str, Any]:
        # Real derived supervision: compute per-sample confidence weights from model predictions
        # that are CONSUMED by the candidate objective's weighted bag loss!
        tr_pop = state.require("train_data")
        preds = state.require("train_preds")
        logits = preds.predictions["bag_logits"].detach().cpu().tolist()
        raw_items = tr_pop.data if hasattr(tr_pop, "data") else tr_pop
        derived = []
        for item, logit in zip(raw_items, logits, strict=True):
            copied = dict(item)
            copied["sample"] = dict(item["sample"])
            conf = float(0.25 + 1.5 * torch.sigmoid(torch.tensor(logit)).item())
            copied["sample"]["derived_conf"] = torch.tensor(conf, dtype=torch.float32)
            derived.append(copied)
        return {"refined_train_data": derived}

    def _candidate_improves(state: ProcedureState) -> bool:
        best_loss = state.get("best_val_loss")
        if best_loss is None:
            best_loss = float(state.require("baseline_eval").scalars["loss"])
        cand_loss = float(state.require("cand_eval").scalars["loss"])
        improved = cand_loss <= float(best_loss)
        if improved:
            state.set_artifact("best_val_loss", cand_loss)
        return improved

    def _build_decl_procedure(cand: CandidateSpec, seed: int, *, procedure_id: str) -> Any:
        hidden = int(cand.config["hidden"])
        lr = float(cand.config["lr"])
        task_obj_spec = {
            "type": "declarative",
            "model_inputs": {
                "pt_x": "batch.points.features",
                "pt_owner": "batch.points.owner",
                "pt_ptr": "batch.points.ptr",
                "at_x": "batch.atoms.features",
                "at_owner": "batch.atoms.owner",
                "p2a_edges": "batch.relations.p2a.edge_index",
            },
            "terms": [
                {
                    "name": "bag",
                    "loss": {"type": "loss.bce_with_logits"},
                    "inputs": {"predictions": "outputs.bag_logits", "targets": "batch.sample.bag_y"},
                },
                {
                    "name": "points",
                    "loss": {"type": "loss.bce_with_logits", "params": {"empty": "zero"}},
                    "inputs": {"predictions": "outputs.pt_logits", "targets": "batch.points.targets", "mask": "batch.points.mask"},
                    "skip_on_empty": True,
                },
            ],
        }
        cand_weighted_obj_spec = {
            "type": "declarative",
            "model_inputs": task_obj_spec["model_inputs"],
            "terms": [
                {
                    "name": "bag",
                    "loss": {"type": "loss.bce_with_logits"},
                    "inputs": {
                        "predictions": "outputs.bag_logits",
                        "targets": "batch.sample.bag_y",
                        "weights": "batch.sample.derived_conf",
                    },
                    "optional_inputs": ["weights"],
                },
                {
                    "name": "points",
                    "loss": {"type": "loss.bce_with_logits", "params": {"empty": "zero"}},
                    "inputs": {"predictions": "outputs.pt_logits", "targets": "batch.points.targets", "mask": "batch.points.mask"},
                    "skip_on_empty": True,
                },
            ],
        }
        proc_end_metric_spec = {
            "name": "proc_end.bag.auroc",
            "type": "binary.auroc",
            "inputs": {"predictions": "outputs.bag_logits", "targets": "batch.sample.bag_y"},
            "schedule": {"every_n_epochs": None, "on_procedure_end": True},
            "population": "validation",
        }
        spec = {
            "procedure_id": procedure_id,
            "stages": [
                {
                    "type": "fit",
                    "stage_id": "pretrain",
                    "model_factory": "pre_factory",
                    "train_data_key": "pretrain_data",
                    "objective": {"callable": "recon_obj"},
                    "collate_fn": "collate",
                    "output_model_key": "pre_model",
                    "population": "train",
                    "trainer": {"max_epochs": 1, "batch_size": 3, "seed": seed, "optimizer": {"lr": lr}},
                },
                {
                    "type": "transfer",
                    "stage_id": "transfer_backbone",
                    "source_model_key": "pre_model",
                    "target_model_factory": "task_factory",
                    "output_model_key": "model",
                    "include": ["backbone.*"],
                },
                {
                    "type": "fit",
                    "stage_id": "baseline_fit",
                    "model_key": "model",
                    "train_data_key": "train_data",
                    "val_data_key": "val_data",
                    "objective": task_obj_spec,
                    "collate_fn": "collate",
                    "output_model_key": "model",
                    "population": "train",
                    "trainer": {"max_epochs": 1, "batch_size": 3, "seed": seed, "optimizer": {"lr": lr}},
                },
                {
                    "type": "evaluate",
                    "stage_id": "baseline_eval",
                    "model_key": "model",
                    "data_key": "val_data",
                    "objective": task_obj_spec,
                    "metrics": [proc_end_metric_spec],
                    "collate_fn": "collate",
                    "output_key": "baseline_eval",
                    "population": "validation",
                },
                {
                    "type": "repeat",
                    "stage_id": "refine_loop",
                    "max_iterations": 2,
                    "stages": [
                        {
                            "type": "predict",
                            "stage_id": "extract_train_preds",
                            "model_key": "model",
                            "data_key": "train_data",
                            "model_inputs": task_obj_spec["model_inputs"],
                            "collate_fn": "collate",
                            "output_key": "train_preds",
                            "population": "train",
                        },
                        {
                            "type": "custom",
                            "stage_id": "derive_supervision",
                            "fn": "derive_fn",
                            "required_inputs": ["train_data", "train_preds"],
                            "declared_outputs": ["refined_train_data"],
                            "population": "train",
                        },
                        {
                            "type": "fit",
                            "stage_id": "cand_fit",
                            "model_key": "model",
                            "train_data_key": "refined_train_data",
                            "val_data_key": "val_data",
                            "objective": cand_weighted_obj_spec,
                            "collate_fn": "collate",
                            "output_model_key": "model",
                            "as_candidate": True,
                            "population": "train",
                            "trainer": {"max_epochs": 1, "batch_size": 3, "seed": seed + 1, "optimizer": {"lr": lr}},
                        },
                        {
                            "type": "evaluate",
                            "stage_id": "cand_eval",
                            "model_key": "model",
                            "data_key": "val_data",
                            "objective": task_obj_spec,
                            "collate_fn": "collate",
                            "output_key": "cand_eval",
                            "from_candidate": True,
                            "population": "validation",
                        },
                        {
                            "type": "conditional",
                            "stage_id": "accept_or_reject",
                            "condition": "cand_improves",
                            "commit_on_true": True,
                            "reject_on_false": True,
                        },
                    ],
                },
                {
                    "type": "predict",
                    "stage_id": "final_predict",
                    "model_key": "model",
                    "data_key": "eval_data",
                    "model_inputs": task_obj_spec["model_inputs"],
                    "collate_fn": "collate",
                    "output_key": "final_preds",
                    "population": "validation",
                },
                {
                    "type": "evaluate",
                    "stage_id": "final_eval",
                    "model_key": "model",
                    "data_key": "eval_data",
                    "objective": task_obj_spec,
                    "metrics": [proc_end_metric_spec],
                    "collate_fn": "collate",
                    "output_key": "final_eval",
                    "population": "validation",
                },
            ],
        }
        def _pre_factory(_st: ProcedureState) -> nn.Module:
            return _PretrainReconModel(hidden=hidden)

        _pre_factory._lambdatrain_component_id = f"pre_recon:hidden={hidden}"  # type: ignore[attr-defined]

        def _task_factory(_st: ProcedureState) -> nn.Module:
            return _MultiDomainTaskModel(hidden=hidden)

        _task_factory._lambdatrain_component_id = f"task_model:hidden={hidden}"  # type: ignore[attr-defined]
        masked_recon_obj._lambdatrain_component_id = "masked_recon_obj:v1"  # type: ignore[attr-defined]
        _derive_refined_data._lambdatrain_component_id = "derive_refined_data:v1"  # type: ignore[attr-defined]
        _candidate_improves._lambdatrain_component_id = "candidate_improves:v1"  # type: ignore[attr-defined]

        return build_procedure_from_mapping(
            spec,
            callables={
                "pre_factory": _pre_factory,
                "task_factory": _task_factory,
                "recon_obj": masked_recon_obj,
                "collate": _collate,
                "derive_fn": _derive_refined_data,
                "cand_improves": _candidate_improves,
            },
        )

    def _split_fold_artifacts(fold: Any, f_seed: int, *, is_outer: bool) -> dict[str, Any]:
        # Group-safe independent internal validation split strictly disjoint in BOTH samples AND groups!
        inner = plan_folds(
            list(fold.train),
            n_splits=2,
            groups={m: groups[m] for m in fold.train},
            strata={m: strata[m] for m in fold.train},
            seed=f_seed,
        ).folds[0]
        assert set(inner.train).isdisjoint(set(inner.eval))
        assert set(fold.train).isdisjoint(set(fold.eval))
        assert set(groups[m] for m in inner.train).isdisjoint(set(groups[m] for m in inner.eval))
        assert set(groups[m] for m in fold.train).isdisjoint(set(groups[m] for m in fold.eval))
        return {
            "pretrain_data": ManagedPopulation([samples_map[m] for m in inner.train], PopulationProvenance("train", sample_ids=inner.train)),
            "train_data": ManagedPopulation([samples_map[m] for m in inner.train], PopulationProvenance("train", sample_ids=inner.train)),
            "val_data": ManagedPopulation([samples_map[m] for m in inner.eval], PopulationProvenance("validation", sample_ids=inner.eval)),
            "eval_data": ManagedPopulation(
                [samples_map[m] for m in fold.eval],
                PopulationProvenance("validation", sample_ids=fold.eval),
            ),
        }

    # Verify derived_conf actually changes the candidate objective learning signal!
    probe_model = _MultiDomainTaskModel(hidden=8)
    probe_items_lo = [dict(samples_map[m], sample={**samples_map[m]["sample"], "derived_conf": torch.tensor(0.2)}) for m in members[:4]]
    probe_items_hi = [dict(samples_map[m], sample={**samples_map[m]["sample"], "derived_conf": torch.tensor(5.0)}) for m in members[:4]]
    from lambdatrain.config.builder import build_objective_from_mapping
    probe_obj = build_objective_from_mapping(
        {
            "model_inputs": {
                "pt_x": "batch.points.features",
                "pt_owner": "batch.points.owner",
                "pt_ptr": "batch.points.ptr",
                "at_x": "batch.atoms.features",
                "at_owner": "batch.atoms.owner",
                "p2a_edges": "batch.relations.p2a.edge_index",
            },
            "terms": [
                {
                    "name": "bag",
                    "loss": {"type": "loss.bce_with_logits", "params": {"reduction": "sum"}},
                    "inputs": {"predictions": "outputs.bag_logits", "targets": "batch.sample.bag_y", "weights": "batch.sample.derived_conf"},
                }
            ],
        }
    )
    loss_lo = float(probe_obj.compute(probe_model, _collate(probe_items_lo)).loss.detach().item())
    loss_hi = float(probe_obj.compute(probe_model, _collate(probe_items_hi)).loss.detach().item())
    assert loss_hi > loss_lo * 10.0  # Derived supervision directly scales learning signal

    def _extract_real_oof(pres: Any, fold: Any, is_outer: bool) -> tuple[dict[str, float], dict[str, float]]:
        logits = pres.artifacts["final_preds"].predictions["bag_logits"].detach().cpu().tolist()
        assert len(logits) == len(fold.eval)
        preds_map = {sid: float(val) for sid, val in zip(fold.eval, logits, strict=True)}
        if is_outer:
            # Verify numerical correspondence with direct Predictor inference on the accepted fitted model
            direct = Predictor(TrainerConfig(batch_size=3)).predict(
                model=pres.artifacts["model"],
                data=[samples_map[m] for m in fold.eval],
                model_inputs={
                    "pt_x": "batch.points.features",
                    "pt_owner": "batch.points.owner",
                    "pt_ptr": "batch.points.ptr",
                    "at_x": "batch.atoms.features",
                    "at_owner": "batch.atoms.owner",
                    "p2a_edges": "batch.relations.p2a.edge_index",
                },
                collate_fn=_collate,
                context=ExecutionContext(resources=ResourceGrant(accelerator="cpu")),
            )
            assert np.allclose(logits, direct.predictions["bag_logits"].detach().cpu().tolist(), atol=1e-6)
            return preds_map, {
                "outer_loss": float(pres.artifacts["final_eval"].scalars["loss"]),
                "proc_end_computed": 1.0
                if pres.artifacts["final_eval"].metrics["proc_end.bag.auroc"].status == MetricStatus.COMPUTED
                and pres.artifacts["baseline_eval"].metrics["proc_end.bag.auroc"].status == MetricStatus.NOT_SCHEDULED
                else 0.0,
            }
        return preds_map, {"val_loss": float(pres.artifacts["final_eval"].scalars["loss"])}

    # 1. Execute full declarative procedure inside nested_cross_validate_procedure
    ncv = nested_cross_validate_procedure(
        outer_plan,
        candidates=[CandidateSpec("h8", {"hidden": 8, "lr": 2e-2}), CandidateSpec("h10", {"hidden": 10, "lr": 1e-2})],
        selection_policy=CandidateSelectionPolicy(metric="val_loss", mode="min"),
        build_fold_artifacts=lambda _c, f, s, is_outer: _split_fold_artifacts(f, s, is_outer=is_outer),
        procedure_factory=lambda c, f, s, is_outer: _build_decl_procedure(
            c, s, procedure_id=f"{'outer' if is_outer else 'inner'}_{c.candidate_id}_{f.index}"
        ),
        extract_predictions_and_metrics=_extract_real_oof,
        inner_n_splits=2,
        inner_groups=groups,
        inner_strata=strata,
        pooled_evaluator=lambda oof: {"n_oof": float(len(oof)), "oof_std": float(np.std(list(oof.values())))},
        context=ExecutionContext(resources=ResourceGrant(accelerator="cpu")),
    )
    assert ncv.complete is True
    assert set(ncv.oof_predictions.keys()) == set(members)
    assert ncv.pooled_metrics is not None and ncv.pooled_metrics["oof_std"] > 0.0
    assert all(r.outer_metrics["proc_end_computed"] == 1.0 for r in ncv.outer_results)

    # 2. Verify interruption inside RepeatStage and recovery skipping committed pretraining!
    fold0 = outer_plan.folds[0]
    arts = _split_fold_artifacts(fold0, 77, is_outer=True)
    proc = _build_decl_procedure(CandidateSpec("h8", {"hidden": 8, "lr": 2e-2}), 77, procedure_id="recover_complex")
    store = LocalCheckpointStore(tmp_path / "recover_complex_store")
    token = CancellationToken()

    class _CancelInRepeat:
        def emit(self, ev: Any) -> None:
            if ev.kind == EventKind.STAGE_COMPLETED and ev.stage_id == "derive_supervision":
                token.cancel("stop_inside_repeat")

    ctx_int = ExecutionContext(
        operation_id="recover_complex",
        resources=ResourceGrant(accelerator="cpu"),
        checkpoint_store=store,
        cancellation=token,
        telemetry=_CancelInRepeat(),
    )
    r_int = proc.run(initial_artifacts=arts, context=ctx_int)
    assert r_int.status == StageStatus.CANCELLED.value
    assert r_int.stop_reason == StopReason.EXTERNAL_STOP
    assert "final_eval" not in r_int.artifacts  # dependent post-repeat stage did NOT execute

    # Resume: pretrain & baseline_fit are recovered without re-fitting, and final_eval completes!
    ctx_res = ExecutionContext(
        operation_id="recover_complex",
        resources=ResourceGrant(accelerator="cpu"),
        checkpoint_store=store,
    )
    r_res = proc.run(initial_artifacts=arts, context=ctx_res, resume=True)
    assert r_res.status == StageStatus.COMPLETED.value
    assert r_res.stage_results[0].stage_id == "pretrain"
    assert r_res.stage_results[0].status == StageStatus.RECOVERED.value
    assert "final_eval" in r_res.artifacts
