"""End-to-end acceptance tests covering Scenarios A through T (excluding R in its dedicated file)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from torch.utils.data import TensorDataset

from lambdatrain.checkpointing import FreezePolicy, LocalCheckpointStore
from lambdatrain.config import (
    EarlyStoppingConfig,
    MetricScheduleConfig,
    OptimizerConfig,
    TrainerConfig,
)
from lambdatrain.core import (
    ExecutionContext,
    LeakageError,
    MetricStatus,
    ResourceGrant,
    StopReason,
)
from lambdatrain.data import DomainRelation, collate_domains
from lambdatrain.evaluation import (
    CandidateSelectionPolicy,
    CandidateSpec,
    ExecutableUnit,
    UnitResult,
    cross_validate,
    nested_cross_validate,
    plan_folds,
)
from lambdatrain.losses import (
    BinaryCrossEntropyWithLogitsLoss,
    CrossEntropyLoss,
    DiceLoss,
    MeanSquaredErrorLoss,
)
from lambdatrain.metrics import (
    MAE,
    AggregationMode,
    BinaryAccuracy,
    BinaryAUROC,
    BinaryAveragePrecision,
    GroupedMetric,
    Metric,
    MetricResult,
    MetricSpec,
    MulticlassAccuracy,
    SegmentationDice,
    SegmentationIoU,
)
from lambdatrain.objectives import (
    BoundLossTerm,
    CallableObjective,
    DeclarativeObjective,
    ObjectiveResult,
)
from lambdatrain.procedures import (
    ConditionalStage,
    CustomStage,
    EvaluateStage,
    FitStage,
    LearningProcedure,
    PredictStage,
    RepeatStage,
)
from lambdatrain.strategies import (
    JTTStart,
    binary_errors,
    build_pretrain_finetune_procedure,
    iterative_jtt,
    just_train_twice,
)
from lambdatrain.trainers import Evaluator, Trainer


# ---------------------------------------------------------------------------
# Scenario B: Multiple target types (classification + regression simultaneously)
# ---------------------------------------------------------------------------
def test_scenario_b_multiple_target_types() -> None:
    torch.manual_seed(0)
    X = torch.randn(48, 6)
    y_cls = (X[:, 0] > 0).float()
    y_reg = 2.0 * X[:, 1] - 0.5 * X[:, 2]

    ds = [{"x": X[i], "y_cls": y_cls[i], "y_reg": y_reg[i]} for i in range(48)]

    class MultiHeadNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.backbone = nn.Sequential(nn.Linear(6, 16), nn.ReLU())
            self.cls_head = nn.Linear(16, 1)
            self.reg_head = nn.Linear(16, 1)

        def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
            h = self.backbone(x)
            return {"cls_logits": self.cls_head(h).squeeze(-1), "reg_pred": self.reg_head(h).squeeze(-1)}

    model = MultiHeadNet()
    obj = DeclarativeObjective(
        model_inputs="batch.x",
        terms=[
            BoundLossTerm("cls", BinaryCrossEntropyWithLogitsLoss(), {"predictions": "outputs.cls_logits", "targets": "batch.y_cls"}),
            BoundLossTerm("reg", MeanSquaredErrorLoss(), {"predictions": "outputs.reg_pred", "targets": "batch.y_reg"}, weight=0.5),
        ],
    )
    metrics = [
        MetricSpec("val.auroc", lambda: BinaryAUROC(), inputs={"predictions": "outputs.cls_logits", "targets": "batch.y_cls"}),
        MetricSpec("val.mae", lambda: MAE(), inputs={"predictions": "outputs.reg_pred", "targets": "batch.y_reg"}),
    ]
    cfg = TrainerConfig(max_epochs=4, batch_size=16, seed=1, optimizer=OptimizerConfig(lr=5e-2))
    res = Trainer(cfg).fit(
        model=model,
        train_data=ds[:36],
        val_data=ds[36:],
        objective=obj,
        metrics=metrics,
        context=ExecutionContext(resources=ResourceGrant(accelerator="cpu")),
    )
    assert "val.auroc" in res.final_scalars
    assert "val.mae" in res.final_scalars


# ---------------------------------------------------------------------------
# Scenario C: Dense structured prediction (2D segmentation with masks)
# ---------------------------------------------------------------------------
def test_scenario_c_dense_structured_prediction() -> None:
    torch.manual_seed(1)
    imgs = torch.randn(16, 2, 8, 8)
    targets = (imgs[:, 0:1] > 0).float()
    masks = torch.ones_like(targets, dtype=torch.bool)
    masks[:, :, 0, :] = False  # Masked border row

    ds = [{"img": imgs[i], "seg": targets[i], "mask": masks[i]} for i in range(16)]
    model = nn.Conv2d(2, 1, kernel_size=3, padding=1)
    obj = DeclarativeObjective(
        model_inputs="batch.img",
        terms=[BoundLossTerm("dice", DiceLoss(), {"predictions": "outputs.predictions", "targets": "batch.seg", "mask": "batch.mask"})],
    )
    metrics = [
        MetricSpec("val.dice", lambda: SegmentationDice(), inputs={"predictions": "outputs.predictions", "targets": "batch.seg", "mask": "batch.mask"}),
        MetricSpec("val.iou", lambda: SegmentationIoU(), inputs={"predictions": "outputs.predictions", "targets": "batch.seg", "mask": "batch.mask"}),
    ]
    res = Trainer(TrainerConfig(max_epochs=3, batch_size=8, optimizer=OptimizerConfig(lr=5e-2))).fit(
        model=model,
        train_data=ds[:12],
        val_data=ds[12:],
        objective=obj,
        metrics=metrics,
        context=ExecutionContext(resources=ResourceGrant(accelerator="cpu")),
    )
    assert 0.0 <= res.final_scalars["val.dice"] <= 1.0
    assert 0.0 <= res.final_scalars["val.iou"] <= 1.0


# ---------------------------------------------------------------------------
# Scenario D: Variable-length MIL (bag-level + partial instance-level supervision)
# ---------------------------------------------------------------------------
def test_scenario_d_variable_length_mil() -> None:
    rng = np.random.default_rng(10)
    samples = []
    for i in range(12):
        n_inst = int(rng.integers(4, 10))
        feats = rng.normal(size=(n_inst, 4)).astype(np.float32)
        inst_y = (feats[:, 0] > 0).astype(np.float32)
        inst_mask = rng.random(n_inst) > 0.3
        if not inst_mask.any():
            inst_mask[0] = True
        inst_y_masked = np.where(inst_mask, inst_y, np.nan).astype(np.float32)
        bag_y = np.float32(1.0 if inst_y.mean() > 0.5 else 0.0)
        samples.append(
            {
                "sample_id": f"bag_{i}",
                "sample": {"bag_target": torch.tensor(bag_y)},
                "instances": {
                    "features": torch.from_numpy(feats),
                    "targets": torch.from_numpy(inst_y_masked),
                    "mask": torch.from_numpy(inst_mask),
                    "bag_id": [f"bag_{i}"] * n_inst,
                },
            }
        )

    def collate_mil(batch_list: list[dict[str, Any]]) -> Any:
        return collate_domains(batch_list, domains=("instances",), sample_fields=("bag_target",))

    class SimpleMILNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.enc = nn.Linear(4, 8)
            self.inst_head = nn.Linear(8, 1)
            self.bag_head = nn.Linear(8, 1)

        def forward(self, x: torch.Tensor, owner: torch.Tensor, ptr: torch.Tensor) -> dict[str, torch.Tensor]:
            h = torch.relu(self.enc(x))
            inst_logits = self.inst_head(h).squeeze(-1)
            n_bags = ptr.numel() - 1
            bag_embs = torch.stack([h[owner == b].mean(dim=0) for b in range(n_bags)], dim=0)
            bag_logits = self.bag_head(bag_embs).squeeze(-1)
            return {"bag_logits": bag_logits, "inst_logits": inst_logits}

    obj = DeclarativeObjective(
        model_inputs={"x": "batch.instances.features", "owner": "batch.instances.owner", "ptr": "batch.instances.ptr"},
        terms=[
            BoundLossTerm("bag", BinaryCrossEntropyWithLogitsLoss(), {"predictions": "outputs.bag_logits", "targets": "batch.sample.bag_target"}),
            BoundLossTerm(
                "inst",
                BinaryCrossEntropyWithLogitsLoss(empty="zero"),
                {"predictions": "outputs.inst_logits", "targets": "batch.instances.targets", "mask": "batch.instances.mask"},
            ),
        ],
    )
    metrics = [
        MetricSpec("val.bag.auroc", lambda: BinaryAUROC(), inputs={"predictions": "outputs.bag_logits", "targets": "batch.sample.bag_target"}),
        MetricSpec("val.inst.pooled_auroc", lambda: BinaryAUROC(), inputs={"predictions": "outputs.inst_logits", "targets": "batch.instances.targets", "mask": "batch.instances.mask"}),
        MetricSpec(
            "val.inst.per_bag_auroc",
            lambda: GroupedMetric(name="val.inst.per_bag_auroc", metric_factory=lambda: BinaryAUROC(), aggregation=AggregationMode.MACRO_GROUP),
            inputs={"predictions": "outputs.inst_logits", "targets": "batch.instances.targets", "mask": "batch.instances.mask", "group_ids": "batch.instances.bag_id"},
        ),
    ]
    res = Trainer(TrainerConfig(max_epochs=3, batch_size=4, optimizer=OptimizerConfig(lr=5e-2))).fit(
        model=SimpleMILNet(),
        train_data=samples[:8],
        val_data=samples[8:],
        objective=obj,
        metrics=metrics,
        collate_fn=collate_mil,
        context=ExecutionContext(resources=ResourceGrant(accelerator="cpu")),
    )
    assert "val.inst.pooled_auroc" in res.final_scalars
    assert "val.inst.per_bag_auroc" in res.final_metrics


# ---------------------------------------------------------------------------
# Scenario E: Multiple independent scientific domains (global + surface + atoms + cross-domain relations)
# ---------------------------------------------------------------------------
def test_scenario_e_multiple_independent_domains() -> None:
    rng = np.random.default_rng(20)
    samples = []
    for i in range(10):
        n_surf = int(rng.integers(5, 10))
        n_atom = int(rng.integers(3, 8))
        surf_x = rng.normal(size=(n_surf, 5)).astype(np.float32)
        atom_x = rng.normal(size=(n_atom, 4)).astype(np.float32)
        s2a = np.vstack([rng.integers(0, n_surf, size=6), rng.integers(0, n_atom, size=6)]).astype(np.int64)
        surf_y = (surf_x[:, 0] > 0).astype(np.float32)
        atom_y = (atom_x[:, 0] > 0).astype(np.float32)
        surf_mask = rng.random(n_surf) > 0.2
        if not surf_mask.any():
            surf_mask[0] = True
        samples.append(
            {
                "sample_id": f"struct_{i}",
                "sample": {
                    "global_target": torch.tensor(float(i % 2), dtype=torch.float32),
                    "aux_target": torch.tensor(float(surf_x.mean()), dtype=torch.float32),
                },
                "surface": {
                    "features": torch.from_numpy(surf_x),
                    "targets": torch.from_numpy(surf_y),
                    "mask": torch.from_numpy(surf_mask),
                },
                "atoms": {
                    "features": torch.from_numpy(atom_x),
                    "targets": torch.from_numpy(atom_y),
                },
                "relations": {"surface_to_atom": {"edge_index": torch.from_numpy(s2a)}},
            }
        )

    def collate_multi(batch_list: list[dict[str, Any]]) -> Any:
        return collate_domains(
            batch_list,
            domains=("surface", "atoms"),
            relations=(DomainRelation("surface_to_atom", "surface", "atoms"),),
            sample_fields=("global_target", "aux_target"),
        )

    class MultiDomainNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.surf_enc = nn.Linear(5, 8)
            self.atom_enc = nn.Linear(4, 8)
            self.surf_head = nn.Linear(8, 1)
            self.atom_head = nn.Linear(8, 1)
            self.global_head = nn.Linear(16, 1)
            self.aux_head = nn.Linear(16, 1)

        def forward(
            self,
            *,
            surface_x: torch.Tensor,
            surface_owner: torch.Tensor,
            surface_ptr: torch.Tensor,
            atom_x: torch.Tensor,
            atom_owner: torch.Tensor,
            s2a_edge_index: torch.Tensor,
        ) -> dict[str, torch.Tensor]:
            hs = torch.relu(self.surf_enc(surface_x))
            ha = torch.relu(self.atom_enc(atom_x))
            # Cross-domain message passing using independently offset edge indices
            if s2a_edge_index.shape[1] > 0:
                src, dst = s2a_edge_index[0], s2a_edge_index[1]
                hs = hs.clone()
                hs.index_add_(0, src, 0.1 * ha[dst])
            n_b = surface_ptr.numel() - 1
            g_emb = torch.stack(
                [torch.cat([hs[surface_owner == b].mean(0), ha[atom_owner == b].mean(0)]) for b in range(n_b)],
                dim=0,
            )
            return {
                "global_logits": self.global_head(g_emb).squeeze(-1),
                "aux_pred": self.aux_head(g_emb).squeeze(-1),
                "surface_logits": self.surf_head(hs).squeeze(-1),
                "atom_logits": self.atom_head(ha).squeeze(-1),
            }

    obj = DeclarativeObjective(
        model_inputs={
            "surface_x": "batch.surface.features",
            "surface_owner": "batch.surface.owner",
            "surface_ptr": "batch.surface.ptr",
            "atom_x": "batch.atoms.features",
            "atom_owner": "batch.atoms.owner",
            "s2a_edge_index": "batch.relations.surface_to_atom.edge_index",
        },
        terms=[
            BoundLossTerm("global", BinaryCrossEntropyWithLogitsLoss(), {"predictions": "outputs.global_logits", "targets": "batch.sample.global_target"}),
            BoundLossTerm("aux", MeanSquaredErrorLoss(), {"predictions": "outputs.aux_pred", "targets": "batch.sample.aux_target"}),
            BoundLossTerm("surface", BinaryCrossEntropyWithLogitsLoss(), {"predictions": "outputs.surface_logits", "targets": "batch.surface.targets", "mask": "batch.surface.mask"}),
            BoundLossTerm("atom", BinaryCrossEntropyWithLogitsLoss(), {"predictions": "outputs.atom_logits", "targets": "batch.atoms.targets"}),
        ],
    )
    # Same mathematical BinaryAUROC reused across three distinct observation domains!
    metrics = [
        MetricSpec("sample.auroc", lambda: BinaryAUROC(), inputs={"predictions": "outputs.global_logits", "targets": "batch.sample.global_target"}),
        MetricSpec("surface.auroc", lambda: BinaryAUROC(), inputs={"predictions": "outputs.surface_logits", "targets": "batch.surface.targets", "mask": "batch.surface.mask"}),
        MetricSpec("atom.auroc", lambda: BinaryAUROC(), inputs={"predictions": "outputs.atom_logits", "targets": "batch.atoms.targets"}),
    ]
    res = Trainer(TrainerConfig(max_epochs=3, batch_size=5, optimizer=OptimizerConfig(lr=3e-2))).fit(
        model=MultiDomainNet(),
        train_data=samples[:6],
        val_data=samples[6:],
        objective=obj,
        metrics=metrics,
        collate_fn=collate_multi,
        context=ExecutionContext(resources=ResourceGrant(accelerator="cpu")),
    )
    assert all(k in res.final_scalars for k in ("sample.auroc", "surface.auroc", "atom.auroc"))


# ---------------------------------------------------------------------------
# Scenario F: Metric scheduling & patience on fresh eligible observations only
# ---------------------------------------------------------------------------
def test_scenario_f_metric_scheduling_and_patience() -> None:
    torch.manual_seed(0)
    X = torch.randn(40, 4)
    y = (X[:, 0] > 0).float()
    ds = TensorDataset(X, y)
    model = nn.Sequential(nn.Linear(4, 1), nn.Flatten(0))

    metrics = [
        MetricSpec("every1", lambda: BinaryAveragePrecision(), schedule=MetricScheduleConfig(every_n_epochs=1)),
        MetricSpec("every5", lambda: BinaryAUROC(), schedule=MetricScheduleConfig(every_n_epochs=5, on_fit_end=True)),
        MetricSpec("every10", lambda: BinaryAccuracy(), schedule=MetricScheduleConfig(every_n_epochs=10)),
        MetricSpec("final_only", lambda: BinaryAUROC(), schedule=MetricScheduleConfig(every_n_epochs=None, on_final_evaluation=True), population="test"),
    ]
    # Monitor every5 with patience=2: epochs 1..4 are NOT_SCHEDULED and must NOT trigger early stop!
    cfg = TrainerConfig(
        max_epochs=10,
        batch_size=20,
        optimizer=OptimizerConfig(lr=1e-4),
        early_stopping=EarlyStoppingConfig(monitor="every5", mode="max", patience=2),
    )
    res = Trainer(cfg).fit(
        model=model,
        train_data=ds,
        val_data=ds,
        loss=BinaryCrossEntropyWithLogitsLoss(),
        metrics=metrics,
        context=ExecutionContext(resources=ResourceGrant(accelerator="cpu")),
    )
    counts = res.metadata["metric_compute_counts"]
    assert counts["every1"] == 10
    assert counts["every5"] == 2  # epochs 5 and 10 only!
    assert counts["every10"] == 1  # epoch 10 only!
    assert "final_only" not in counts  # test-population metric never attached to validation scheduler
    assert res.completed_epochs == 10  # skipped epochs 1..4, 6..9 did NOT exhaust patience=2

    ev = Evaluator(cfg).evaluate(
        model=model,
        data=ds,
        metrics=metrics,
        context=ExecutionContext(resources=ResourceGrant(accelerator="cpu")),
        population="test",
        on_final_evaluation=True,
    )
    assert ev.metrics["final_only"].status == MetricStatus.COMPUTED
    assert "every1" not in ev.metrics  # validation-only metrics do not leak into test eval


# ---------------------------------------------------------------------------
# Scenario G: Custom structured metric & custom Python objective
# ---------------------------------------------------------------------------
def test_scenario_g_custom_metric_and_objective() -> None:
    class CustomMarginReportMetric(Metric):
        def __init__(self) -> None:
            super().__init__(name="custom.margin_report", higher_is_better=True)
            self._margins: list[float] = []

        def reset(self) -> None:
            self._margins.clear()

        def update(self, predictions: torch.Tensor, targets: torch.Tensor, **_: Any) -> None:
            signed = (2.0 * targets - 1.0) * predictions
            self._margins.extend(signed.detach().cpu().tolist())

        def compute(self) -> MetricResult:
            arr = np.asarray(self._margins)
            return MetricResult(
                name=self.name,
                status=MetricStatus.COMPUTED,
                value={"mean_margin": float(arr.mean()), "min_margin": float(arr.min())},
                scalar=float(arr.mean()),
                higher_is_better=True,
                valid_support=int(arr.size),
                total_support=int(arr.size),
            )

    def custom_obj_fn(model: nn.Module, batch: tuple[torch.Tensor, torch.Tensor], ctx: Any) -> ObjectiveResult:
        x, y = batch
        logits = model(x).squeeze(-1)
        loss = BinaryCrossEntropyWithLogitsLoss()(logits, y) + 1e-3 * logits.pow(2).mean()
        return ObjectiveResult(
            loss=loss,
            loss_components={"bce_reg": float(loss.detach().item())},
            predictions=logits.detach(),
            metric_observations={"predictions": logits.detach(), "targets": y.detach()},
        )

    X = torch.randn(32, 4)
    y = (X[:, 0] > 0).float()
    ds = TensorDataset(X, y)
    res = Trainer(TrainerConfig(max_epochs=2, batch_size=16)).fit(
        model=nn.Linear(4, 1),
        train_data=ds,
        val_data=ds,
        objective=CallableObjective(custom_obj_fn),
        metrics=[CustomMarginReportMetric()],
        context=ExecutionContext(resources=ResourceGrant(accelerator="cpu")),
    )
    assert res.final_metrics["custom.margin_report"].status == MetricStatus.COMPUTED
    assert "min_margin" in res.final_metrics["custom.margin_report"].value


# ---------------------------------------------------------------------------
# Scenario H: Pretraining -> partial transfer -> freeze (incl. BatchNorm) -> fine-tune
# ---------------------------------------------------------------------------
def test_scenario_h_pretrain_transfer_freeze_finetune() -> None:
    torch.manual_seed(0)
    X = torch.randn(40, 6)
    y = (X[:, 0] + X[:, 1] > 0).long()

    class Encoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(6, 8)
            self.bn = nn.BatchNorm1d(8)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.relu(self.bn(self.lin(x)))

    class PretrainModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = Encoder()
            self.recon_head = nn.Linear(8, 6)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.recon_head(self.encoder(x))

    class FinetuneModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = Encoder()
            self.cls_head = nn.Linear(8, 2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.cls_head(self.encoder(x))

    def masked_recon_obj(model: nn.Module, batch: tuple[torch.Tensor, torch.Tensor], ctx: Any) -> ObjectiveResult:
        x, _ = batch
        mask = torch.rand_like(x) > 0.3
        recon = model(x * mask.float())
        loss = MeanSquaredErrorLoss()(recon, x, mask=~mask if (~mask).any() else torch.ones_like(mask))
        return ObjectiveResult(loss=loss, loss_components={"recon": float(loss.detach().item())})

    proc = build_pretrain_finetune_procedure(
        pretrain_model_factory=lambda s: PretrainModel(),
        pretrain_objective=CallableObjective(masked_recon_obj),
        pretrain_config=TrainerConfig(max_epochs=2, batch_size=16, optimizer=OptimizerConfig(lr=1e-2)),
        finetune_model_factory=lambda s: FinetuneModel(),
        finetune_objective=CrossEntropyLoss(),
        finetune_config=TrainerConfig(max_epochs=3, batch_size=16, optimizer=OptimizerConfig(lr=5e-2)),
        transfer_include=("encoder.*",),
        freeze_policy=FreezePolicy(patterns=("encoder",), freeze_batchnorm_stats=True, set_eval_mode=True),
        finetune_metrics=[MulticlassAccuracy(num_classes=2, name="val.acc")],
    )
    ds = TensorDataset(X, y)
    res = proc.run(
        initial_artifacts={"pretrain_data": ds, "train_data": ds, "val_data": ds},
        context=ExecutionContext(resources=ResourceGrant(accelerator="cpu")),
    )
    assert res.status == "completed"
    pre_m = res.artifacts["pretrained_model"]
    ft_m = res.artifacts["model"]
    # Frozen encoder weights AND BatchNorm running_mean must remain identical to pretrained!
    assert torch.allclose(pre_m.encoder.lin.weight, ft_m.encoder.lin.weight)
    assert torch.allclose(pre_m.encoder.bn.running_mean, ft_m.encoder.bn.running_mean)
    assert ft_m.encoder.lin.weight.requires_grad is False
    assert ft_m.cls_head.weight.requires_grad is True


# ---------------------------------------------------------------------------
# Scenario I: Arbitrary multi-stage procedure with custom ops, conditional commit & repeat
# ---------------------------------------------------------------------------
def test_scenario_i_arbitrary_multistage_procedure() -> None:
    torch.manual_seed(0)
    X = torch.randn(32, 4)
    y = (X[:, 0] > 0).long()
    ds = TensorDataset(X, y)

    def derive_pseudo_labels(state: Any, ctx: Any) -> dict[str, Any]:
        preds = state.require("preds").predictions
        pseudo = preds.argmax(dim=-1)
        return {"derived_data": TensorDataset(X, pseudo)}

    proc = LearningProcedure(
        [
            FitStage("base_fit", model_factory=lambda s: nn.Linear(4, 2), train_data_key="train_data", val_data_key="val_data", objective=CrossEntropyLoss(), config=TrainerConfig(max_epochs=2, batch_size=16)),
            PredictStage("predict_base", model_key="model", data_key="train_data", output_key="preds"),
            CustomStage("derive_supervision", derive_pseudo_labels, required_inputs=("preds",), declared_outputs=("derived_data",), population="train"),
            RepeatStage(
                "refine_loop",
                max_iterations=2,
                stages=[
                    FitStage("cand_fit", model_key="model", train_data_key="derived_data", val_data_key="val_data", objective=CrossEntropyLoss(), config=TrainerConfig(max_epochs=1, batch_size=16), as_candidate=True),
                    EvaluateStage("cand_eval", model_key="model", data_key="val_data", metrics=[MulticlassAccuracy(num_classes=2, name="val.acc")], from_candidate=True, output_key="cand_eval_res"),
                    ConditionalStage("accept_or_reject", condition=lambda s: s.require("cand_eval_res").scalars.get("val.acc", 0.0) >= 0.0, commit_on_true=True, reject_on_false=True),
                ],
            ),
            EvaluateStage("final_test", model_key="model", data_key="val_data", metrics=[MulticlassAccuracy(num_classes=2, name="test.acc")], population="test"),
        ],
        procedure_id="scientific_refinement",
    )
    res = proc.run(
        initial_artifacts={"train_data": ds, "val_data": ds},
        context=ExecutionContext(resources=ResourceGrant(accelerator="cpu")),
    )
    assert res.status == "completed"
    assert "model" in res.accepted_state
    assert "test.acc" in res.artifacts["final_test_eval"].scalars


# ---------------------------------------------------------------------------
# Scenarios J & K: Standard JTT + Iterative validation-gated JTT with recovery
# ---------------------------------------------------------------------------
def test_scenarios_j_and_k_jtt_and_iterative_jtt(tmp_path: Path) -> None:
    members = ["s0", "s1", "s2", "s3", "s4"]
    targets = {"s0": 1, "s1": 0, "s2": 1, "s3": 0, "s4": None}  # s4 partially supervised (unassessed)

    def fit_scan() -> dict[str, str]:
        return {"model": "scan"}

    def id_errs(model: Any, mems: tuple[Any, ...]) -> dict[Any, bool | None]:
        scores = {"s0": 0.9, "s1": 0.8, "s2": 0.2, "s3": 0.1, "s4": 0.6}  # s1 & s2 are errors
        return binary_errors(scores, targets)

    jtt_res = just_train_twice(
        training_members=members,
        fit_scan=fit_scan,
        identify_errors=id_errs,
        fit_reweighted=lambda w: {"model": "fresh", "weights": dict(w)},
        error_weight=5.0,
        start_from=JTTStart.INITIAL,
    )
    assert set(jtt_res.error_members) == {"s1", "s2"}
    assert jtt_res.unassessed_members == ("s4",)
    assert np.mean(list(jtt_res.weights.values())) == pytest.approx(1.0)
    assert jtt_res.weights["s4"] == pytest.approx(1.0)  # Unassessed retains exact neutral 1.0
    assert jtt_res.weights["s1"] > jtt_res.weights["s4"] > jtt_res.weights["s0"]

    # Scenario K: Iterative JTT with crash recovery after round 1
    store = LocalCheckpointStore(tmp_path / "jtt_store")
    store.save_torch("init", {"w": torch.tensor([0.0])}, kind="accepted", immutable=True)
    train_calls: list[int] = []

    def train_cand(src: str, weights: Any, rnd: int) -> str:
        train_calls.append(rnd)
        cid = f"cand_r{rnd}"
        store.save_torch(cid, {"w": torch.tensor([float(rnd)])}, kind="candidate")
        return cid

    def eval_cand(cid: str, rnd: int) -> float:
        return 0.80 if rnd == 1 else 0.75  # Round 1 improves over 0.70, Round 2 rejected!

    res1 = iterative_jtt(
        training_members=members,
        initial_checkpoint_id="init",
        initial_score=0.70,
        store=store,
        identify_errors=lambda ckpt, m: {k: (k == "s1") for k in m},
        train_candidate=train_cand,
        evaluate_candidate=eval_cand,
        max_rounds=3,
        mode="max",
        run_id="ijtt",
    )
    assert res1.accepted_checkpoint_id == "cand_r1"
    assert res1.stop_reason == StopReason.REJECTED
    assert len(res1.rounds) == 2
    assert train_calls == [1, 2]

    # Resume same run_id -> zero additional training calls!
    res2 = iterative_jtt(
        training_members=members,
        initial_checkpoint_id="init",
        initial_score=0.70,
        store=store,
        identify_errors=lambda ckpt, m: {k: (k == "s1") for k in m},
        train_candidate=train_cand,
        evaluate_candidate=eval_cand,
        max_rounds=3,
        mode="max",
        run_id="ijtt",
    )
    assert train_calls == [1, 2]  # Committed rounds recovered without retraining!
    assert res2.accepted_checkpoint_id == "cand_r1"


# ---------------------------------------------------------------------------
# Scenarios L, M, N, Q, S: Grouped CV, Nested CV, Pretrain-in-CV leakage, Classical CV, External Executor
# ---------------------------------------------------------------------------
def test_scenarios_l_m_n_q_s_cv_nested_cv_leakage_classical_and_executor() -> None:
    rng = np.random.default_rng(42)
    members = [f"m_{i:02d}" for i in range(30)]
    groups = {m: f"g_{i // 3}" for i, m in enumerate(members)}  # 10 groups of 3
    X_map = {m: rng.normal(size=4) for m in members}
    y_map = {m: int(X_map[m][0] > 0) for m in members}

    # Scenario L: Group-disjoint stratified MILP SplitPlan + CV + partial fold check
    plan = plan_folds(members, n_splits=5, groups=groups, strata=y_map, seed=7)
    for f in plan.folds:
        assert set(groups[m] for m in f.train).isdisjoint(set(groups[m] for m in f.eval))

    # Scenario Q + S: Classical sklearn CV executed via custom ExternalExecutor adapter!
    executed_unit_ids: list[str] = []

    class TestExternalExecutor:
        def execute(self, units: list[ExecutableUnit]) -> list[UnitResult]:
            out = []
            for u in units:
                executed_unit_ids.append(u.unit_id)
                desc = u.portable_descriptor()
                out.append(
                    UnitResult(
                        unit_id=u.unit_id,
                        status="completed",
                        value=u.fn(),
                        plan_identity=desc.plan_identity,
                        candidate_id=desc.candidate_id,
                        fold_index=desc.fold_index,
                        seed=desc.seed,
                        spec_identity=desc.spec_identity,
                    )
                )
            return out

    def fit_classical_fold(fold: Any, f_seed: int) -> tuple[dict[str, int], dict[str, float]]:
        X_tr = np.stack([X_map[m] for m in fold.train])
        y_tr = np.asarray([y_map[m] for m in fold.train])
        X_ev = np.stack([X_map[m] for m in fold.eval])
        y_ev = np.asarray([y_map[m] for m in fold.eval])
        clf = LogisticRegression(random_state=f_seed % 10000)
        clf.fit(X_tr, y_tr)
        preds = clf.predict(X_ev)
        acc = float(np.mean(preds == y_ev))
        return {m: int(p) for m, p in zip(fold.eval, preds, strict=False)}, {"acc": acc}

    cv_full = cross_validate(
        plan,
        fit_and_predict=fit_classical_fold,
        pooled_evaluator=lambda oof: {"pooled_acc": float(np.mean([oof[m] == y_map[m] for m in members]))},
        executor=TestExternalExecutor(),
    )
    assert cv_full.complete is True
    assert len(executed_unit_ids) == 5
    assert cv_full.pooled_metrics is not None

    # Partial CV honesty
    cv_part = cross_validate(plan, fit_and_predict=fit_classical_fold, selected_folds=[0, 1])
    assert cv_part.complete is False
    assert cv_part.pooled_metrics is None

    # Scenario M: Nested CV verifying outer eval is NEVER visible during inner selection
    outer_plan = plan_folds(members, n_splits=3, groups=groups, strata=y_map, seed=11)
    candidates = [CandidateSpec("c_small", {"C": 0.1}), CandidateSpec("c_large", {"C": 10.0})]
    seen_in_inner: dict[int, set[str]] = {}

    def eval_inner(cand: CandidateSpec, inner_fold: Any, f_seed: int) -> tuple[dict[str, int], dict[str, float]]:
        # Record every member seen during inner CV
        seen_in_inner.setdefault(0, set()).update(inner_fold.train)
        seen_in_inner[0].update(inner_fold.eval)
        X_tr = np.stack([X_map[m] for m in inner_fold.train])
        y_tr = np.asarray([y_map[m] for m in inner_fold.train])
        X_ev = np.stack([X_map[m] for m in inner_fold.eval])
        y_ev = np.asarray([y_map[m] for m in inner_fold.eval])
        clf = LogisticRegression(C=cand.config["C"], random_state=f_seed % 10000)
        clf.fit(X_tr, y_tr)
        preds = clf.predict(X_ev)
        return {m: int(p) for m, p in zip(inner_fold.eval, preds, strict=False)}, {"acc": float(np.mean(preds == y_ev))}

    def refit_outer(cand: CandidateSpec, outer_fold: Any, f_seed: int) -> tuple[dict[str, int], dict[str, float]]:
        X_tr = np.stack([X_map[m] for m in outer_fold.train])
        y_tr = np.asarray([y_map[m] for m in outer_fold.train])
        X_ev = np.stack([X_map[m] for m in outer_fold.eval])
        y_ev = np.asarray([y_map[m] for m in outer_fold.eval])
        clf = LogisticRegression(C=cand.config["C"], random_state=f_seed % 10000)
        clf.fit(X_tr, y_tr)
        preds = clf.predict(X_ev)
        return {m: int(p) for m, p in zip(outer_fold.eval, preds, strict=False)}, {"acc": float(np.mean(preds == y_ev))}

    ncv = nested_cross_validate(
        outer_plan,
        candidates=candidates,
        selection_policy=CandidateSelectionPolicy(metric="acc", mode="max"),
        evaluate_inner_fold=eval_inner,
        refit_and_evaluate_outer=refit_outer,
        inner_n_splits=2,
        inner_strata=y_map,
        selected_outer_folds=[0],  # Check partial nested CV too
    )
    assert ncv.complete is False
    assert ncv.pooled_metrics is None
    # Outer fold 0 eval members must NEVER have been seen in inner folds!
    assert seen_in_inner[0].isdisjoint(set(outer_plan.folds[0].eval))

    # Scenario N: Procedure inside CV rejects disallowed population access (LeakageError)
    leaky_proc = LearningProcedure(
        [CustomStage("leaky_pretrain", lambda s, c: {}, population="outer_eval")]
    )
    with pytest.raises(LeakageError):
        leaky_proc.run(allowed_populations=("outer_train",))


# ---------------------------------------------------------------------------
# Scenario T: Resource constraints (CPU thread limit restoration & CUDA if available)
# ---------------------------------------------------------------------------
def test_scenario_t_resource_constraints() -> None:
    prev_threads = torch.get_num_threads()
    X = torch.randn(16, 4)
    y = torch.randint(0, 2, (16,))
    ds = TensorDataset(X, y)
    res = Trainer(TrainerConfig(max_epochs=1, batch_size=8)).fit(
        model=nn.Linear(4, 2),
        train_data=ds,
        loss=CrossEntropyLoss(),
        context=ExecutionContext(resources=ResourceGrant(accelerator="cpu", max_cpu_threads=1, max_dataloader_workers=0)),
    )
    assert res.metadata["device"] == "cpu"
    assert torch.get_num_threads() == prev_threads  # Restored cleanly!

    if torch.cuda.is_available():
        res_gpu = Trainer(TrainerConfig(max_epochs=1, batch_size=8)).fit(
            model=nn.Linear(4, 2),
            train_data=ds,
            loss=CrossEntropyLoss(),
            context=ExecutionContext(resources=ResourceGrant(accelerator="cuda", visible_devices=(0,))),
        )
        assert res_gpu.metadata["device"] == "cuda:0"
