"""Extension conformance, scientific identity, unified nested execution, and architecture tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import TensorDataset

from lambdatrain.checkpointing import (
    LocalCheckpointStore,
    compute_data_fingerprint,
    compute_objective_fingerprint,
)
from lambdatrain.config import (
    CheckpointConfig,
    MetricScheduleConfig,
    OptimizerConfig,
    SchedulerConfig,
    TrainerConfig,
)
from lambdatrain.core import (
    CancellationToken,
    ContractError,
    ExecutionContext,
    MetricStatus,
    RecoveryError,
    ResourceGrant,
    SchedulerInterval,
    StageStatus,
    StopReason,
    TrainingResult,
)
from lambdatrain.data import ManagedPopulation, PopulationProvenance
from lambdatrain.evaluation import (
    CandidateSelectionPolicy,
    CandidateSpec,
    ExecutableUnit,
    UnitResult,
    cross_validate,
    nested_cross_validate,
    plan_folds,
)
from lambdatrain.losses import BinaryFocalLoss, InfoNCELoss
from lambdatrain.metrics import MetricSpec, MulticlassAccuracy
from lambdatrain.objectives import BoundLossTerm, DeclarativeObjective, SupervisedObjective
from lambdatrain.optimization import SchedulerAdapter
from lambdatrain.procedures import (
    CustomStage,
    EvaluateStage,
    FitStage,
    LearningProcedure,
    ProcedureState,
    RepeatStage,
)
from lambdatrain.registry import ComponentDescriptor, default_catalog
from lambdatrain.telemetry import EventKind
from lambdatrain.trainers import Trainer


# ---------------------------------------------------------------------------
# 1. External custom optimizer & scheduler via ComponentCatalog (no core edits)
# ---------------------------------------------------------------------------
def test_external_custom_optimizer_and_scheduler_registration_and_recovery(tmp_path: Path) -> None:
    cat = default_catalog()
    step_events: list[str] = []

    class CustomScaledSGD(torch.optim.SGD):
        def step(self, closure: Any = None) -> Any:
            step_events.append("opt_step")
            return super().step(closure)

    class CustomDecayAdapter(SchedulerAdapter):
        def __init__(self, optimizer: Any, *, factor: float = 0.5) -> None:
            super().__init__(None, interval=SchedulerInterval.EPOCH)
            self._opt = optimizer
            self._factor = float(factor)
            self._epochs = 0

        def on_epoch_end(self) -> bool:
            self._epochs += 1
            step_events.append(f"sched_epoch_{self._epochs}")
            for pg in self._opt.param_groups:
                pg["lr"] *= self._factor
            return True

        def state_dict(self) -> dict[str, Any]:
            return {"epochs": self._epochs, "factor": self._factor}

        def load_state_dict(self, state_dict: dict[str, Any]) -> None:
            self._epochs = int(state_dict["epochs"])

    def make_custom_opt(params: Any, *, lr: float = 1e-3, weight_decay: float = 0.0, **_kwargs: Any) -> Any:
        return CustomScaledSGD(params, lr=lr, weight_decay=weight_decay)

    def make_custom_sched(
        optimizer: Any,
        *,
        factor: float = 0.5,
        **_kwargs: Any,
    ) -> SchedulerAdapter:
        return CustomDecayAdapter(optimizer, factor=float(factor))

    opt_desc = ComponentDescriptor(
        id="optimizer.custom_scaled_sgd",
        category="optimizer",
        name="CustomScaledSGD",
        description="External test optimizer",
        target="custom:custom_scaled_sgd",
        aliases=("custom_scaled_sgd",),
        factory=make_custom_opt,
    )
    sched_desc = ComponentDescriptor(
        id="scheduler.custom_decay",
        category="scheduler",
        name="CustomDecayAdapter",
        description="External test scheduler",
        target="custom:custom_decay",
        aliases=("custom_decay",),
        factory=make_custom_sched,
    )
    cat.register(opt_desc, overwrite=True)
    cat.register(sched_desc, overwrite=True)
    try:
        torch.manual_seed(0)
        ds = TensorDataset(torch.randn(16, 4), torch.randn(16, 1))
        store = LocalCheckpointStore(tmp_path / "ext_opt_ckpt")

        cfg = TrainerConfig(
            max_epochs=2,
            batch_size=8,
            optimizer=OptimizerConfig(type="custom_scaled_sgd", lr=0.1),
            scheduler=SchedulerConfig(
                type="custom_decay",
                interval=SchedulerInterval.EPOCH.value,
                params={"factor": 0.5},
            ),
            checkpointing=CheckpointConfig(save_latest=True, save_best=False),
        )
        token = CancellationToken()
        cancel_on_first = [True]

        class _CancelSink:
            def emit(self, ev: Any) -> None:
                if cancel_on_first[0] and getattr(ev, "kind", None) == EventKind.EPOCH_COMPLETED and ev.epoch == 1:
                    cancel_on_first[0] = False
                    token.cancel("stop_after_epoch_1")

        ctx1 = ExecutionContext(
            operation_id="ext_opt_run",
            resources=ResourceGrant(accelerator="cpu"),
            checkpoint_store=store,
            cancellation=token,
            telemetry=_CancelSink(),
        )
        m1 = nn.Linear(4, 1)
        r1 = Trainer(cfg).fit(
            model=m1,
            train_data=ds,
            objective=SupervisedObjective(nn.MSELoss()),
            context=ctx1,
        )
        assert r1.completed_epochs == 1
        assert "opt_step" in step_events
        assert "sched_epoch_1" in step_events

        # Resume with identical scientific config for epoch 2 and verify custom scheduler state restored cleanly
        ctx2 = ExecutionContext(
            operation_id="ext_opt_run",
            resources=ResourceGrant(accelerator="cpu"),
            checkpoint_store=store,
        )
        m2 = nn.Linear(4, 1)
        r2 = Trainer(cfg).fit(
            model=m2,
            train_data=ds,
            objective=SupervisedObjective(nn.MSELoss()),
            context=ctx2,
            resume_from=r1.latest_checkpoint_id,
        )
        assert r2.completed_epochs == 2
        assert "sched_epoch_2" in step_events
    finally:
        cat._descriptors.pop("optimizer.custom_scaled_sgd", None)
        cat._aliases.pop("custom_scaled_sgd", None)
        cat._descriptors.pop("scheduler.custom_decay", None)
        cat._aliases.pop("custom_decay", None)


# ---------------------------------------------------------------------------
# 2. Rigorous scientific identity (full content, population+content, hyperparams)
# ---------------------------------------------------------------------------
def test_rigorous_scientific_identity_no_truncation_or_sampling() -> None:
    # Tensors differing ONLY beyond byte 4096 (index 2000 of float32 = byte 8000)
    t1 = torch.zeros(3000, dtype=torch.float32)
    t2 = torch.zeros(3000, dtype=torch.float32)
    t2[2000] = 1.0
    assert compute_data_fingerprint(TensorDataset(t1)) != compute_data_fingerprint(TensorDataset(t2))

    # Python sequences differing ONLY at a deep un-sampled index (index 137 of 200)
    seq1 = [{"x": torch.zeros(2), "y": 0} for _ in range(200)]
    seq2 = [{"x": torch.zeros(2), "y": 0} for _ in range(200)]
    seq2[137] = {"x": torch.zeros(2), "y": 1}
    assert compute_data_fingerprint(seq1) != compute_data_fingerprint(seq2)

    # ManagedPopulation with identical sample_ids & provenance but different labels/features
    prov = PopulationProvenance(population="train", sample_ids=("s0", "s1", "s2", "s3"))
    mp1 = ManagedPopulation(TensorDataset(torch.zeros(4, 2), torch.tensor([0, 1, 0, 1])), prov)
    mp2 = ManagedPopulation(TensorDataset(torch.zeros(4, 2), torch.tensor([1, 0, 1, 0])), prov)
    assert compute_data_fingerprint(mp1) != compute_data_fingerprint(mp2)

    # ManagedPopulation rejects mismatched sample_ids length
    bad_prov = PopulationProvenance(population="train", sample_ids=("s0", "s1"))
    with pytest.raises(ContractError) as exc_len:
        ManagedPopulation(TensorDataset(torch.zeros(4, 2), torch.tensor([0, 1, 0, 1])), bad_prov)
    assert exc_len.value.code == "POPULATION_LENGTH_MISMATCH"

    # Objective fingerprint captures loss hyperparameters & fixed buffers
    o_f1 = DeclarativeObjective(
        model_inputs="batch.x",
        terms=[BoundLossTerm("f", BinaryFocalLoss(gamma=1.0), {"logits": "outputs", "targets": "batch.y"})],
    )
    o_f2 = DeclarativeObjective(
        model_inputs="batch.x",
        terms=[BoundLossTerm("f", BinaryFocalLoss(gamma=2.0), {"logits": "outputs", "targets": "batch.y"})],
    )
    assert compute_objective_fingerprint(o_f1) != compute_objective_fingerprint(o_f2)

    o_t1 = DeclarativeObjective(
        model_inputs="batch.x",
        terms=[BoundLossTerm("nce", InfoNCELoss(temperature=0.1, learnable_temperature=False), {"first": "outputs.a", "second": "outputs.b"})],
    )
    o_t2 = DeclarativeObjective(
        model_inputs="batch.x",
        terms=[BoundLossTerm("nce", InfoNCELoss(temperature=0.5, learnable_temperature=False), {"first": "outputs.a", "second": "outputs.b"})],
    )
    assert compute_objective_fingerprint(o_t1) != compute_objective_fingerprint(o_t2)


# ---------------------------------------------------------------------------
# 3. Unified nested stage execution, verified recovery & cancellation propagation
# ---------------------------------------------------------------------------
def test_procedure_recovery_restores_training_result_and_rejects_mismatch(tmp_path: Path) -> None:
    store = LocalCheckpointStore(tmp_path / "proc_rec")
    ds1 = TensorDataset(torch.randn(16, 4), torch.randn(16, 1))
    ds2 = TensorDataset(torch.randn(16, 4), torch.randn(16, 1))
    fit_calls = 0

    def model_factory(_state: ProcedureState) -> nn.Module:
        nonlocal fit_calls
        fit_calls += 1
        torch.manual_seed(11)
        return nn.Linear(4, 1)

    model_factory._lambdatrain_component_id = "test_linear_4_1_seed11"  # type: ignore[attr-defined]

    cfg = TrainerConfig(max_epochs=2, batch_size=8, optimizer=OptimizerConfig(lr=0.05))
    proc = LearningProcedure(
        [
            FitStage(
                "pretrain",
                model_factory=model_factory,
                train_data_key="train_data",
                objective=SupervisedObjective(nn.MSELoss()),
                config=cfg,
                output_model_key="model",
                output_result_key="pretrain_result",
            ),
            CustomStage(
                "downstream",
                fn=lambda st, _ctx: {
                    "seen_epochs": st.require("pretrain_result").completed_epochs,
                    "seen_steps": st.require("pretrain_result").completed_steps,
                },
                required_inputs=("model", "pretrain_result"),
                declared_outputs=("seen_epochs", "seen_steps"),
            ),
        ],
        procedure_id="proc_verify",
    )
    ctx = ExecutionContext(
        operation_id="proc_verify",
        resources=ResourceGrant(accelerator="cpu"),
        checkpoint_store=store,
    )
    res1 = proc.run(initial_artifacts={"train_data": ds1}, context=ctx)
    assert res1.status == StageStatus.COMPLETED.value
    assert res1.artifacts["seen_epochs"] == 2

    # Valid resume restores BOTH model AND TrainingResult without re-fitting
    res2 = proc.run(initial_artifacts={"train_data": ds1}, context=ctx, resume=True)
    assert res2.status == StageStatus.COMPLETED.value
    assert res2.stage_results[0].status == StageStatus.RECOVERED.value
    assert isinstance(res2.artifacts["pretrain_result"], TrainingResult)
    assert res2.artifacts["seen_epochs"] == 2
    assert res2.artifacts["seen_steps"] == res1.artifacts["seen_steps"]
    assert torch.allclose(res2.artifacts["model"].weight, res1.artifacts["model"].weight)

    # Mismatched train_data on resume MUST raise RecoveryError(code="STAGE_RECOVERY_MISMATCH")
    with pytest.raises(RecoveryError) as exc_data:
        proc.run(initial_artifacts={"train_data": ds2}, context=ctx, resume=True)
    assert exc_data.value.code == "STAGE_RECOVERY_MISMATCH"

    # Mismatched max_epochs on resume MUST raise RecoveryError(code="STAGE_RECOVERY_MISMATCH")
    proc_changed = LearningProcedure(
        [
            FitStage(
                "pretrain",
                model_factory=model_factory,
                train_data_key="train_data",
                objective=SupervisedObjective(nn.MSELoss()),
                config=TrainerConfig(max_epochs=5, batch_size=8, optimizer=OptimizerConfig(lr=0.05)),
                output_model_key="model",
                output_result_key="pretrain_result",
            ),
        ],
        procedure_id="proc_verify",
    )
    with pytest.raises(RecoveryError) as exc_cfg:
        proc_changed.run(initial_artifacts={"train_data": ds1}, context=ctx, resume=True)
    assert exc_cfg.value.code == "STAGE_RECOVERY_MISMATCH"


def test_repeat_stage_cancellation_propagates_and_skips_dependent_stages() -> None:
    token = CancellationToken()
    post_repeat_ran = False
    iter_ran: list[int] = []

    def step_fn(state: ProcedureState, ctx: ExecutionContext) -> dict[str, Any]:
        it = int(state.require("loop_iteration"))
        iter_ran.append(it)
        if it == 2:
            token.cancel("stop_inside_repeat")
        return {"last_iter": it}

    def after_fn(_state: ProcedureState, _ctx: ExecutionContext) -> dict[str, Any]:
        nonlocal post_repeat_ran
        post_repeat_ran = True
        return {"after": True}

    proc = LearningProcedure(
        [
            RepeatStage(
                "loop",
                max_iterations=5,
                stages=[
                    CustomStage("body", fn=step_fn),
                    CustomStage("second_in_iter", fn=lambda _s, _c: {"ran_second": True}),
                ],
            ),
            CustomStage("after_loop", fn=after_fn),
        ],
        procedure_id="cancel_repeat",
    )
    res = proc.run(context=ExecutionContext(operation_id="cancel_repeat", cancellation=token))
    assert res.status == StageStatus.CANCELLED.value
    assert res.stop_reason == StopReason.EXTERNAL_STOP
    assert iter_ran == [1, 2]
    assert post_repeat_ran is False


# ---------------------------------------------------------------------------
# 4. Strict external execution identities in cross_validate and nested_cross_validate
# ---------------------------------------------------------------------------
def test_cv_and_nested_cv_reject_external_results_missing_identities() -> None:
    members = [f"m{i}" for i in range(12)]
    strata = {m: i % 2 for i, m in enumerate(members)}
    plan = plan_folds(members, strata=strata, n_splits=2, seed=5)

    class IncompleteIdentityExecutor:
        def execute(self, units: list[ExecutableUnit]) -> list[UnitResult]:
            return [UnitResult(unit_id=u.unit_id, status="completed", value=u.fn()) for u in units]

    with pytest.raises(ContractError) as exc_cv:
        cross_validate(
            plan,
            fit_and_predict=lambda f, _s: ({m: 0 for m in f.eval}, {"acc": 1.0}),
            executor=IncompleteIdentityExecutor(),
        )
    assert exc_cv.value.code == "MISSING_UNIT_IDENTITY"

    with pytest.raises(ContractError) as exc_ncv:
        nested_cross_validate(
            plan,
            candidates=[CandidateSpec("c1", {"lr": 0.1}), CandidateSpec("c2", {"lr": 0.01})],
            selection_policy=CandidateSelectionPolicy(metric="acc", mode="max"),
            evaluate_inner_fold=lambda _c, f, _s: ({m: 0 for m in f.eval}, {"acc": 0.8}),
            refit_and_evaluate_outer=lambda _c, f, _s: ({m: 0 for m in f.eval}, {"acc": 0.8}),
            inner_n_splits=2,
            executor=IncompleteIdentityExecutor(),
        )
    assert exc_ncv.value.code == "MISSING_UNIT_IDENTITY"


# ---------------------------------------------------------------------------
# 5. Complete metric lifecycle: on_stage_end and on_procedure_end through LearningProcedure
# ---------------------------------------------------------------------------
def test_metric_lifecycle_on_stage_end_and_on_procedure_end() -> None:
    torch.manual_seed(0)
    x = torch.randn(16, 4)
    y = (x[:, 0] > 0).long()
    ds = TensorDataset(x, y)
    model = nn.Linear(4, 2)

    m_stage = MetricSpec(
        name="stage_only_acc",
        metric=MulticlassAccuracy(num_classes=2, name="stage_only_acc"),
        schedule=MetricScheduleConfig(every_n_epochs=None, on_stage_end=True, on_final_evaluation=False),
    )
    m_proc = MetricSpec(
        name="proc_only_acc",
        metric=MulticlassAccuracy(num_classes=2, name="proc_only_acc"),
        schedule=MetricScheduleConfig(every_n_epochs=None, on_procedure_end=True, on_final_evaluation=False),
    )

    proc = LearningProcedure(
        [
            EvaluateStage(
                "mid_eval",
                model_key="model",
                data_key="val_data",
                metrics=[m_stage, m_proc],
                output_key="mid_res",
                population="validation",
            ),
            EvaluateStage(
                "final_eval",
                model_key="model",
                data_key="val_data",
                metrics=[m_stage, m_proc],
                output_key="final_res",
                population="validation",
            ),
        ],
        procedure_id="lifecycle_proc",
    )
    res = proc.run(
        initial_artifacts={"model": model, "val_data": ds},
        context=ExecutionContext(operation_id="lifecycle_proc", resources=ResourceGrant(accelerator="cpu")),
    )
    mid_res = res.artifacts["mid_res"]
    final_res = res.artifacts["final_res"]

    assert mid_res.metrics["stage_only_acc"].status == MetricStatus.COMPUTED
    assert mid_res.metrics["proc_only_acc"].status == MetricStatus.NOT_SCHEDULED
    assert final_res.metrics["stage_only_acc"].status == MetricStatus.COMPUTED
    assert final_res.metrics["proc_only_acc"].status == MetricStatus.COMPUTED
    assert np.isfinite(final_res.metrics["proc_only_acc"].value)
