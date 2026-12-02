"""Final consolidation regression tests for all defects in the second independent review."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset

from lambdatrain.checkpointing import (
    LocalCheckpointStore,
    compute_data_fingerprint,
    compute_model_fingerprint,
)
from lambdatrain.config import (
    CheckpointConfig,
    MetricScheduleConfig,
    OptimizerConfig,
    TrainerConfig,
    build_procedure_from_mapping,
)
from lambdatrain.core import (
    BackendError,
    CancellationToken,
    ContractError,
    ExecutionContext,
    LeakageError,
    ResourceGrant,
    StopReason,
)
from lambdatrain.data import ManagedPopulation, PopulationProvenance
from lambdatrain.evaluation import (
    CandidateSelectionPolicy,
    CandidateSpec,
    ExecutableUnit,
    PortableUnitDescriptor,
    UnitResult,
    associate_unit_results,
    nested_cross_validate_procedure,
    plan_folds,
)
from lambdatrain.losses import CrossEntropyLoss, InfoNCELoss, MeanSquaredErrorLoss
from lambdatrain.metrics import BinaryAccuracy, MetricSpec
from lambdatrain.objectives import BoundLossTerm, DeclarativeObjective
from lambdatrain.procedures import EvaluateStage, FitStage, LearningProcedure
from lambdatrain.telemetry import EventKind, InMemoryTelemetrySink
from lambdatrain.trainers import Trainer


# ---------------------------------------------------------------------------
# 1. Weighted loss gradient accumulation (0.20 vs 0.15 defect)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("weight", [0.25, 0.5, 1.0, 2.0])
def test_weighted_loss_gradient_accumulation_exact_equivalence(weight: float) -> None:
    # With w0=0, x=1, y=[1,2,3], mean(y)=2, lr=0.1, weight=w_c:
    # Exact grad = w_c * 2 * (0 - 2) = -4 * w_c -> w1 = 0.4 * w_c (for w_c=0.5 -> 0.20!)
    samples = [
        {"x": torch.tensor([1.0]), "y": torch.tensor([1.0])},
        {"x": torch.tensor([1.0]), "y": torch.tensor([2.0])},
        {"x": torch.tensor([1.0]), "y": torch.tensor([3.0])},
    ]
    obj = DeclarativeObjective(
        model_inputs="batch.x",
        terms=[BoundLossTerm("mse", MeanSquaredErrorLoss(), {"predictions": "outputs.predictions", "targets": "batch.y"}, weight=weight)],
    )

    def run_case(bs: int, accum: int) -> float:
        m = nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            m.weight.fill_(0.0)
        cfg = TrainerConfig(max_epochs=1, batch_size=bs, gradient_accumulation_steps=accum, optimizer=OptimizerConfig(type="sgd", lr=0.1))
        Trainer(cfg).fit(
            model=m,
            train_data=samples,
            objective=obj,
            train_sampler=[0, 1, 2],
            context=ExecutionContext(resources=ResourceGrant(accelerator="cpu")),
        )
        return float(m.weight.item())

    expected = 0.40 * weight
    assert run_case(3, 1) == pytest.approx(expected, abs=1e-6)
    assert run_case(2, 2) == pytest.approx(expected, abs=1e-6)  # unequal microbatches 2 + 1
    assert run_case(3, 2) == pytest.approx(expected, abs=1e-6)  # incomplete window 1 of 2


# ---------------------------------------------------------------------------
# 2. Lightning backend honestly rejects gradient_accumulation_steps > 1
# ---------------------------------------------------------------------------
def test_lightning_rejects_unsupported_gradient_accumulation() -> None:
    ds = TensorDataset(torch.ones(6, 1), torch.ones(6, 1))
    with pytest.raises(BackendError) as exc:
        Trainer(TrainerConfig(backend="lightning", max_epochs=1, batch_size=2, gradient_accumulation_steps=2)).fit(
            model=nn.Linear(1, 1),
            train_data=ds,
            loss=MeanSquaredErrorLoss(),
            context=ExecutionContext(resources=ResourceGrant(accelerator="cpu")),
        )
    assert exc.value.code == "UNSUPPORTED_OPTION"


# ---------------------------------------------------------------------------
# 3. Unified optimizer-step completion path & train every_n_steps=2 over 4 steps
# ---------------------------------------------------------------------------
def test_train_metric_every_n_steps_fires_at_steps_2_and_4() -> None:
    X = torch.randn(16, 4)
    y = (X[:, 0] > 0).float()
    ds = TensorDataset(X, y)
    model = nn.Sequential(nn.Linear(4, 1), nn.Flatten(0))
    sink = InMemoryTelemetrySink()

    metrics = [
        MetricSpec(
            "train.step_acc",
            lambda: BinaryAccuracy(),
            schedule=MetricScheduleConfig(every_n_epochs=None, every_n_steps=2),
            population="train",
        )
    ]
    # 16 samples, batch_size=4 -> 4 optimizer steps -> every_n_steps=2 MUST fire at step 2 and step 4!
    cfg = TrainerConfig(max_epochs=1, batch_size=4)
    res = Trainer(cfg).fit(
        model=model,
        train_data=ds,
        loss=MeanSquaredErrorLoss(),
        metrics=metrics,
        context=ExecutionContext(resources=ResourceGrant(accelerator="cpu"), telemetry=sink),
    )
    assert res.completed_steps == 4
    metric_events = [e for e in sink.by_kind(EventKind.METRIC_OBSERVED) if e.payload.get("metric") == "train.step_acc"]
    assert [e.step for e in metric_events] == [2, 4]
    assert all(e.payload.get("window") == "step" for e in metric_events)
    assert res.metadata["metric_compute_counts"]["train.step_acc"] == 2

    # Incomplete final accumulation window ALSO emits STEP_COMPLETED consistently
    sink2 = InMemoryTelemetrySink()
    Trainer(TrainerConfig(max_epochs=1, batch_size=5, gradient_accumulation_steps=2)).fit(
        model=nn.Sequential(nn.Linear(4, 1), nn.Flatten(0)),
        train_data=ds,  # 16 samples -> batches of 5,5 (step 1), 5,1 (step 2)
        loss=MeanSquaredErrorLoss(),
        context=ExecutionContext(resources=ResourceGrant(accelerator="cpu"), telemetry=sink2),
    )
    assert len(sink2.by_kind(EventKind.STEP_COMPLETED)) == 2


# ---------------------------------------------------------------------------
# 4. Direct Trainer.fit() enforces ManagedPopulation restrictions
# ---------------------------------------------------------------------------
def test_direct_trainer_fit_rejects_managed_test_population() -> None:
    ds = TensorDataset(torch.randn(10, 4), torch.randint(0, 2, (10,)))
    test_pop = ManagedPopulation(ds, PopulationProvenance(population="test", sample_ids=tuple(range(10))))
    train_pop = ManagedPopulation(ds, PopulationProvenance(population="train", sample_ids=tuple(range(10))))

    with pytest.raises(LeakageError) as exc1:
        Trainer(TrainerConfig(max_epochs=1)).fit(
            model=nn.Linear(4, 2),
            train_data=test_pop,
            loss=CrossEntropyLoss(),
            context=ExecutionContext(resources=ResourceGrant(accelerator="cpu")),
        )
    assert exc1.value.code == "PROVENANCE_LEAKAGE"

    # Also cannot supply reserved test population as val_data to Trainer.fit() under inductive protocol
    with pytest.raises(LeakageError) as exc2:
        Trainer(TrainerConfig(max_epochs=1)).fit(
            model=nn.Linear(4, 2),
            train_data=train_pop,
            val_data=test_pop,
            loss=CrossEntropyLoss(),
            context=ExecutionContext(resources=ResourceGrant(accelerator="cpu")),
        )
    assert exc2.value.code == "PROVENANCE_LEAKAGE"


# ---------------------------------------------------------------------------
# 5. Non-parametric model fingerprint (Dropout 0.1 vs 0.9), content-aware list data fp, aux objective state
# ---------------------------------------------------------------------------
def test_dropout_fingerprint_list_data_fingerprint_and_aux_objective_recovery(tmp_path: Path) -> None:
    m_d1 = nn.Sequential(nn.Linear(4, 8), nn.Dropout(0.1), nn.Linear(8, 2))
    m_d9 = nn.Sequential(nn.Linear(4, 8), nn.Dropout(0.9), nn.Linear(8, 2))
    assert compute_model_fingerprint(m_d1) != compute_model_fingerprint(m_d9)

    list_a = [{"x": torch.zeros(4), "y": 0}, {"x": torch.zeros(4), "y": 1}]
    list_b = [{"x": torch.ones(4), "y": 0}, {"x": torch.ones(4), "y": 1}]
    assert compute_data_fingerprint(list_a) != compute_data_fingerprint(list_b)

    # Auxiliary trainable objective parameter (learnable InfoNCE temperature) saved & restored
    store = LocalCheckpointStore(tmp_path / "aux_ckpt")
    infonce1 = InfoNCELoss(temperature=0.1, learnable_temperature=True)
    obj1 = DeclarativeObjective(
        model_inputs="batch.x",
        terms=[BoundLossTerm("nce", infonce1, {"first": "outputs.z1", "second": "outputs.z2"})],
    )

    class PairNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.enc = nn.Linear(4, 4)

        def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
            z = self.enc(x)
            return {"z1": z, "z2": z + 0.1}

    samples = [{"x": torch.randn(4)} for _ in range(8)]
    cfg = TrainerConfig(
        max_epochs=2,
        batch_size=4,
        optimizer=OptimizerConfig(lr=0.1),
        checkpointing=CheckpointConfig(save_latest=True, save_best=False),
    )
    ctx = ExecutionContext(operation_id="aux_run", resources=ResourceGrant(accelerator="cpu"), checkpoint_store=store)
    r1 = Trainer(cfg).fit(model=PairNet(), train_data=samples, objective=obj1, context=ctx)
    trained_temp = float(infonce1.raw_temperature.detach().item())

    # Restore into fresh InfoNCELoss with different initial raw_temperature
    infonce2 = InfoNCELoss(temperature=0.5, learnable_temperature=True)
    obj2 = DeclarativeObjective(
        model_inputs="batch.x",
        terms=[BoundLossTerm("nce", infonce2, {"first": "outputs.z1", "second": "outputs.z2"})],
    )
    Trainer(cfg).fit(model=PairNet(), train_data=samples, objective=obj2, context=ctx, resume_from=r1.latest_checkpoint_id)
    assert float(infonce2.raw_temperature.detach().item()) == pytest.approx(trained_temp, abs=1e-6)


# ---------------------------------------------------------------------------
# 6. Real LearningProcedure recovery without repeating completed stages + honest cancellation
# ---------------------------------------------------------------------------
def test_procedure_recovery_skips_committed_stage_and_propagates_cancellation(tmp_path: Path) -> None:
    ds = TensorDataset(torch.randn(16, 4), torch.randint(0, 2, (16,)))
    store = LocalCheckpointStore(tmp_path / "proc_store")
    pretrain_runs = [0]

    def make_pre_model(state: Any) -> nn.Module:
        pretrain_runs[0] += 1
        return nn.Linear(4, 2)

    make_pre_model._lambdatrain_component_id = "test_pre_linear_4_2"  # type: ignore[attr-defined]

    cancel = CancellationToken()

    class _CancelDuringStage2:
        def emit(self, ev: Any) -> None:
            if ev.kind == EventKind.EPOCH_COMPLETED and ev.operation_id.endswith("stage2") and ev.epoch == 1:
                cancel.cancel("interrupt_stage2")

    proc = LearningProcedure(
        [
            FitStage("pretrain", model_factory=make_pre_model, train_data_key="train_data", objective=CrossEntropyLoss(), config=TrainerConfig(max_epochs=1, batch_size=8, checkpointing=CheckpointConfig(save_latest=True, save_best=False)), output_model_key="pre_model"),
            FitStage("stage2", model_key="pre_model", train_data_key="train_data", objective=CrossEntropyLoss(), config=TrainerConfig(max_epochs=3, batch_size=8, checkpointing=CheckpointConfig(save_latest=True, save_best=False)), output_model_key="model"),
            EvaluateStage("stage3", model_key="model", data_key="eval_data", population="test"),
        ],
        procedure_id="rec_proc",
    )
    ctx1 = ExecutionContext(operation_id="rec_proc", resources=ResourceGrant(accelerator="cpu"), checkpoint_store=store, cancellation=cancel, telemetry=_CancelDuringStage2())
    res1 = proc.run(initial_artifacts={"train_data": ds, "eval_data": ds}, context=ctx1)
    assert res1.status == "cancelled"
    assert res1.stop_reason == StopReason.EXTERNAL_STOP
    assert [sr.stage_id for sr in res1.stage_results] == ["pretrain", "stage2"]
    assert res1.stage_results[1].status == "cancelled"  # Never falsely marked completed!

    # Resume with resume=True: pretrain is RECOVERED (not re-run!), stage2 resumes epochs 1->3, stage3 completes!
    ctx2 = ExecutionContext(operation_id="rec_proc", resources=ResourceGrant(accelerator="cpu"), checkpoint_store=store)
    res2 = proc.run(initial_artifacts={"train_data": ds, "eval_data": ds}, context=ctx2, resume=True)
    assert res2.status == "completed"
    assert res2.stage_results[0].status == "recovered"
    assert res2.stage_results[1].status == "completed"
    assert res2.stage_results[2].status == "completed"


# ---------------------------------------------------------------------------
# 7. Complete declarative procedure + nested_cross_validate_procedure + strict UnitResult identity
# ---------------------------------------------------------------------------
def test_full_declarative_procedure_and_managed_nested_cv_and_strict_unit_identities() -> None:
    torch.manual_seed(0)
    members = [f"s{i:02d}" for i in range(18)]
    groups = {m: f"g{i // 3}" for i, m in enumerate(members)}
    X_map = {m: torch.randn(4) for m in members}
    y_map = {m: int(X_map[m][0].item() > 0) for m in members}
    outer_plan = plan_folds(members, n_splits=2, groups=groups, strata=y_map, seed=0)

    def make_linear(state: Any) -> nn.Module:
        return nn.Linear(4, 2)

    def derive_fn(state: Any, ctx: Any) -> dict[str, Any]:
        return {"derived_flag": True}

    def accept_cond(state: Any) -> bool:
        return True

    callables = {"make_linear": make_linear, "derive_fn": derive_fn, "accept_cond": accept_cond}

    def build_decl_proc(cand: CandidateSpec, fold: Any, f_seed: int, is_outer: bool) -> Any:
        spec = {
            "procedure_id": f"decl_{cand.candidate_id}",
            "stages": [
                {
                    "stage_id": "pretrain",
                    "type": "fit",
                    "model_factory": "make_linear",
                    "train_data_key": "train_data",
                    "output_model_key": "pre_model",
                    "trainer": {"max_epochs": 1, "batch_size": 6, "seed": f_seed, "optimizer": {"type": "sgd", "lr": cand.config["lr"]}},
                    "objective": {"loss": {"type": "loss.cross_entropy"}},
                },
                {
                    "stage_id": "transfer",
                    "type": "transfer",
                    "source_model_key": "pre_model",
                    "target_model_factory": "make_linear",
                    "output_model_key": "model",
                    "freeze_policy": {"patterns": [], "freeze_batchnorm_stats": True, "set_eval_mode": True},
                },
                {
                    "stage_id": "custom_proc",
                    "type": "custom",
                    "fn": "derive_fn",
                    "declared_outputs": ["derived_flag"],
                },
                {
                    "stage_id": "refine",
                    "type": "repeat",
                    "max_iterations": 1,
                    "stages": [
                        {
                            "stage_id": "cand_fit",
                            "type": "fit",
                            "model_key": "model",
                            "train_data_key": "train_data",
                            "as_candidate": True,
                            "trainer": {"max_epochs": 1, "batch_size": 6, "seed": f_seed},
                            "objective": {"loss": {"type": "loss.cross_entropy"}},
                        },
                        {
                            "stage_id": "gate",
                            "type": "conditional",
                            "condition": "accept_cond",
                            "commit_on_true": True,
                            "reject_on_false": True,
                        },
                    ],
                },
                {
                    "stage_id": "eval_out",
                    "type": "evaluate",
                    "model_key": "model",
                    "data_key": "eval_data",
                    "population": "outer_eval" if is_outer else "inner_validation",
                    "metrics": [{"name": "acc", "type": "multiclass.accuracy", "params": {"num_classes": 2}, "population": "any"}],
                },
                {
                    "stage_id": "pred_out",
                    "type": "predict",
                    "model_key": "model",
                    "data_key": "eval_data",
                    "output_key": "preds",
                    "population": "outer_eval" if is_outer else "inner_validation",
                },
            ],
        }
        return build_procedure_from_mapping(spec, callables=callables)

    def build_arts(cand: CandidateSpec, fold: Any, f_seed: int, is_outer: bool) -> dict[str, Any]:
        tr_ds = TensorDataset(torch.stack([X_map[m] for m in fold.train]), torch.tensor([y_map[m] for m in fold.train]))
        ev_ds = TensorDataset(torch.stack([X_map[m] for m in fold.eval]), torch.tensor([y_map[m] for m in fold.eval]))
        return {"train_data": tr_ds, "eval_data": ev_ds}

    def extract(proc_res: Any, fold: Any, is_outer: bool) -> tuple[dict[str, int], dict[str, float | None]]:
        preds = proc_res.artifacts["preds"].predictions.argmax(dim=-1).tolist()
        acc = proc_res.artifacts["eval_out_eval"].scalars.get("acc")
        return {m: int(p) for m, p in zip(fold.eval, preds, strict=True)}, {"acc": acc}

    ncv = nested_cross_validate_procedure(
        outer_plan,
        candidates=[CandidateSpec("lr_low", {"lr": 0.01}), CandidateSpec("lr_high", {"lr": 0.1})],
        selection_policy=CandidateSelectionPolicy(metric="acc", mode="max"),
        build_fold_artifacts=build_arts,
        procedure_factory=build_decl_proc,
        extract_predictions_and_metrics=extract,
        inner_n_splits=2,
        inner_strata=y_map,
        context=ExecutionContext(resources=ResourceGrant(accelerator="cpu")),
    )
    assert ncv.complete is True
    assert set(ncv.oof_predictions.keys()) == set(members)

    # Strict identity requirement in associate_unit_results
    desc = PortableUnitDescriptor("u1", "inner_candidate", seed=7, train_members=(), eval_members=(), plan_identity="p1", fold_index=0, candidate_id="c1")
    u = ExecutableUnit("u1", "inner_candidate", 7, (), (), fn=lambda: 1.0, descriptor=desc)
    with pytest.raises(ContractError) as exc_id:
        associate_unit_results([u], [UnitResult("u1", "completed", 1.0)], require_identities=True)
    assert exc_id.value.code == "MISSING_UNIT_IDENTITY"
