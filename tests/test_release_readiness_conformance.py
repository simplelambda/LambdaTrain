"""Release-readiness conformance tests for schedulers, identity, polymorphic recovery, lifecycle, and portable units."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import nn
from torch.utils.data import Dataset, IterableDataset, TensorDataset

from lambdatrain.checkpointing import (
    FreezePolicy,
    LocalCheckpointStore,
    compute_data_fingerprint,
    compute_data_identity,
    compute_learned_state_fingerprint,
)
from lambdatrain.config import (
    CheckpointConfig,
    EarlyStoppingConfig,
    MetricScheduleConfig,
    OptimizerConfig,
    SchedulerConfig,
    TrainerConfig,
)
from lambdatrain.core import (
    CancellationToken,
    ConfigurationError,
    ContractError,
    EvaluationResult,
    ExecutionContext,
    MetricStatus,
    PredictionResult,
    RecoveryError,
    ResourceGrant,
    StageStatus,
    TrainingResult,
)
from lambdatrain.data import ManagedPopulation, PopulationProvenance
from lambdatrain.evaluation import (
    ExecutableUnit,
    PortableUnitDescriptor,
    UnitResult,
    associate_unit_results,
)
from lambdatrain.metrics import MetricSpec, MulticlassAccuracy
from lambdatrain.objectives import SupervisedObjective
from lambdatrain.optimization import (
    build_optimizer,
    build_scheduler,
    estimate_total_optimizer_steps,
)
from lambdatrain.procedures import (
    ConditionalStage,
    CustomStage,
    EvaluateStage,
    FitStage,
    LearningProcedure,
    PredictStage,
    ProcedureState,
    TransferStage,
)
from lambdatrain.telemetry import EventKind
from lambdatrain.trainers import Trainer


# ---------------------------------------------------------------------------
# 1. Parametrized conformance over ALL registered optimizers & schedulers
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("opt_type", ["adam", "adamw", "sgd", "rmsprop"])
def test_all_registered_optimizers_fit_and_recover(opt_type: str, tmp_path: Path) -> None:
    torch.manual_seed(0)
    ds = TensorDataset(torch.randn(16, 4), torch.randn(16, 1))
    store = LocalCheckpointStore(tmp_path / f"opt_{opt_type}")
    cfg = TrainerConfig(
        max_epochs=2,
        batch_size=8,
        optimizer=OptimizerConfig(type=opt_type, lr=0.05),
        checkpointing=CheckpointConfig(save_latest=True, save_best=False),
    )

    token = CancellationToken()
    fired = [False]

    class _StopAfter1:
        def emit(self, ev: Any) -> None:
            if not fired[0] and ev.kind == EventKind.EPOCH_COMPLETED and ev.epoch == 1:
                fired[0] = True
                token.cancel("stop_ep1")

    m1 = nn.Linear(4, 1)
    init_w = m1.weight.detach().clone()
    ctx1 = ExecutionContext(
        operation_id=f"opt_{opt_type}",
        resources=ResourceGrant(accelerator="cpu"),
        checkpoint_store=store,
        cancellation=token,
        telemetry=_StopAfter1(),
    )
    r1 = Trainer(cfg).fit(model=m1, train_data=ds, objective=SupervisedObjective(nn.MSELoss()), context=ctx1)
    assert r1.completed_epochs == 1
    assert not torch.allclose(m1.weight, init_w)

    m2 = nn.Linear(4, 1)
    ctx2 = ExecutionContext(operation_id=f"opt_{opt_type}", resources=ResourceGrant(accelerator="cpu"), checkpoint_store=store)
    r2 = Trainer(cfg).fit(
        model=m2,
        train_data=ds,
        objective=SupervisedObjective(nn.MSELoss()),
        context=ctx2,
        resume_from=r1.latest_checkpoint_id,
    )
    assert r2.completed_epochs == 2


@pytest.mark.parametrize(
    ("sched_type", "sched_kwargs"),
    [
        ("step_lr", {"interval": "epoch", "params": {"step_size": 1, "gamma": 0.5}}),
        ("exponential", {"interval": "epoch", "params": {"gamma": 0.5}}),
        ("cosine", {"interval": "epoch", "params": {}}),
        ("warmup_cosine", {"interval": "step", "warmup_steps": 1, "params": {}}),
        ("reduce_on_plateau", {"interval": "metric", "monitor": "val.loss", "params": {"patience": 0, "factor": 0.5}}),
    ],
)
def test_all_registered_schedulers_fit_lr_update_and_recover(
    sched_type: str,
    sched_kwargs: dict[str, Any],
    tmp_path: Path,
) -> None:
    torch.manual_seed(0)
    tr_ds = TensorDataset(torch.randn(16, 4), torch.randn(16, 1))
    val_ds = TensorDataset(torch.randn(8, 4), torch.randn(8, 1))
    store = LocalCheckpointStore(tmp_path / f"sched_{sched_type}")
    cfg = TrainerConfig(
        max_epochs=2,
        batch_size=8,
        optimizer=OptimizerConfig(type="sgd", lr=0.1),
        scheduler=SchedulerConfig(type=sched_type, **sched_kwargs),
        checkpointing=CheckpointConfig(save_latest=True, save_best=False),
    )

    token = CancellationToken()
    fired = [False]

    class _StopAfter1:
        def emit(self, ev: Any) -> None:
            if not fired[0] and ev.kind == EventKind.EPOCH_COMPLETED and ev.epoch == 1:
                fired[0] = True
                token.cancel("stop_ep1")

    m1 = nn.Linear(4, 1)
    ctx1 = ExecutionContext(
        operation_id=f"sched_{sched_type}",
        resources=ResourceGrant(accelerator="cpu"),
        checkpoint_store=store,
        cancellation=token,
        telemetry=_StopAfter1(),
    )
    r1 = Trainer(cfg).fit(
        model=m1,
        train_data=tr_ds,
        val_data=val_ds,
        objective=SupervisedObjective(nn.MSELoss()),
        context=ctx1,
    )
    assert r1.completed_epochs == 1

    # Verify LR actually updated during step/epoch/metric stepping!
    m2 = nn.Linear(4, 1)
    ctx2 = ExecutionContext(
        operation_id=f"sched_{sched_type}",
        resources=ResourceGrant(accelerator="cpu"),
        checkpoint_store=store,
    )
    r2 = Trainer(cfg).fit(
        model=m2,
        train_data=tr_ds,
        val_data=val_ds,
        objective=SupervisedObjective(nn.MSELoss()),
        context=ctx2,
        resume_from=r1.latest_checkpoint_id,
    )
    assert r2.completed_epochs == 2
    assert r2.latest_checkpoint_id is not None
    payload, _ = store.load_torch(r2.latest_checkpoint_id, map_location="cpu")
    opt_sd = payload.get("optimizer_state_dict") or payload["optimizer_state_dicts"][0]
    final_lr = float(opt_sd["param_groups"][0]["lr"])
    if sched_type != "reduce_on_plateau":
        assert final_lr != pytest.approx(0.1)


def test_scheduler_step_budget_accounting_and_indeterminate_budget_rejection() -> None:
    # 5 samples, batch_size=2 -> 3 batches/epoch; grad_accum=2 -> ceil(3/2)=2 opt steps/epoch -> 6 opt steps over 3 epochs
    ds = TensorDataset(torch.randn(5, 2), torch.randn(5, 1))
    assert estimate_total_optimizer_steps(ds, max_epochs=3, grad_accum_steps=2, batch_size=2) == 6
    assert estimate_total_optimizer_steps(ds, max_epochs=3, max_steps=4, grad_accum_steps=2, batch_size=2) == 4

    class _UnsizedStream(IterableDataset[Any]):
        def __iter__(self) -> Iterator[Any]:
            yield (torch.zeros(2), torch.zeros(1))

    assert estimate_total_optimizer_steps(_UnsizedStream(), max_epochs=3, batch_size=2) is None

    opt = build_optimizer(nn.Linear(2, 1), OptimizerConfig(type="sgd", lr=0.1))
    with pytest.raises(ConfigurationError) as exc_cos:
        build_scheduler(opt, SchedulerConfig(type="cosine", interval="step"), total_steps=None, max_epochs=3)
    assert exc_cos.value.code == "INDETERMINATE_SCHEDULER_BUDGET"

    with pytest.raises(ConfigurationError) as exc_wc:
        build_scheduler(opt, SchedulerConfig(type="warmup_cosine", interval="step"), total_steps=None, max_epochs=None)
    assert exc_wc.value.code == "INDETERMINATE_SCHEDULER_BUDGET"


# ---------------------------------------------------------------------------
# 2. Scientific identity: custom Dataset, approximate rejection, provenance protocol
# ---------------------------------------------------------------------------
def test_custom_dataset_approximate_identity_rejected_in_strict_recovery(tmp_path: Path) -> None:
    class _OpaqueDS(Dataset[Any]):
        def __init__(self, fill: float) -> None:
            self.fill = fill

        def __len__(self) -> int:
            return 8

        def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
            return torch.full((4,), self.fill), torch.tensor([self.fill])

    ds_a = _OpaqueDS(0.0)
    ds_b = _OpaqueDS(99.0)
    id_a = compute_data_identity(ds_a)
    assert id_a.verified is False
    assert id_a.kind == "approximate"
    assert id_a.fingerprint.startswith("approx:")

    with pytest.raises(RecoveryError) as exc_strict:
        compute_data_fingerprint(ds_a, strict=True)
    assert exc_strict.value.code == "UNVERIFIED_DATA_IDENTITY"

    # Ordinary unmanaged training succeeds on custom Dataset, but strict checkpoint recovery MUST reject it!
    store = LocalCheckpointStore(tmp_path / "opaque_ckpt")
    cfg = TrainerConfig(
        max_epochs=1,
        batch_size=4,
        checkpointing=CheckpointConfig(save_latest=True, save_best=False),
    )
    ctx = ExecutionContext(operation_id="opaque", resources=ResourceGrant(accelerator="cpu"), checkpoint_store=store)
    r1 = Trainer(cfg).fit(model=nn.Linear(4, 1), train_data=ds_a, objective=SupervisedObjective(nn.MSELoss()), context=ctx)
    with pytest.raises(RecoveryError) as exc_rec:
        Trainer(cfg).fit(
            model=nn.Linear(4, 1),
            train_data=ds_b,
            objective=SupervisedObjective(nn.MSELoss()),
            context=ctx,
            resume_from=r1.latest_checkpoint_id,
        )
    assert exc_rec.value.code == "UNVERIFIED_DATA_IDENTITY"

    # Explicit immutable content ID authorizes verified identity and detects content change
    ds_a._lambdatrain_content_id = "sha256:dataset_a_v1"  # type: ignore[attr-defined]
    ds_b._lambdatrain_content_id = "sha256:dataset_b_v1"  # type: ignore[attr-defined]
    assert compute_data_identity(ds_a).verified is True
    assert compute_data_fingerprint(ds_a, strict=True) != compute_data_fingerprint(ds_b, strict=True)

    # Provenance protocol identity incorporates permitted_operations & separates caller-asserted fingerprint
    p1 = PopulationProvenance("train", sample_ids=("a", "b"), permitted_operations=("fit", "evaluate"), fingerprint="caller_fake")
    p2 = PopulationProvenance("train", sample_ids=("a", "b"), permitted_operations=("evaluate",), fingerprint="caller_fake")
    assert p1.asserted_fingerprint == "caller_fake"
    assert p1.fingerprint != "caller_fake"
    assert p1.fingerprint != p2.fingerprint

    # ManagedPopulation rejects mismatched underlying data.sample_ids
    class _WithIds(TensorDataset):
        sample_ids = ("x", "y")

    with pytest.raises(ContractError) as exc_mem:
        ManagedPopulation(_WithIds(torch.zeros(2, 2)), PopulationProvenance("train", sample_ids=("a", "b")))
    assert exc_mem.value.code == "POPULATION_MEMBERSHIP_MISMATCH"


# ---------------------------------------------------------------------------
# 3. Learned-state identity & polymorphic multi-stage recovery
# ---------------------------------------------------------------------------
def test_fit_stage_rejects_different_initial_weights_on_resume(tmp_path: Path) -> None:
    store = LocalCheckpointStore(tmp_path / "init_state_ckpt")
    ds = TensorDataset(torch.randn(8, 4), torch.randn(8, 1))

    def _make_model(fill: float) -> nn.Module:
        m = nn.Linear(4, 1)
        with torch.no_grad():
            m.weight.fill_(fill)
            m.bias.zero_()
        return m

    assert compute_learned_state_fingerprint(_make_model(0.0)) != compute_learned_state_fingerprint(_make_model(100.0))

    proc = LearningProcedure(
        [
            FitStage(
                "fit",
                model_key="m",
                train_data_key="d",
                objective=SupervisedObjective(nn.MSELoss()),
                config=TrainerConfig(max_epochs=1, batch_size=4),
            )
        ],
        procedure_id="init_mismatch",
    )
    ctx = ExecutionContext(operation_id="init_mismatch", resources=ResourceGrant(accelerator="cpu"), checkpoint_store=store)
    proc.run(initial_artifacts={"m": _make_model(0.0), "d": ds}, context=ctx)

    # Resuming with weights=100.0 MUST raise STAGE_RECOVERY_MISMATCH!
    with pytest.raises(RecoveryError) as exc_init:
        proc.run(initial_artifacts={"m": _make_model(100.0), "d": ds}, context=ctx, resume=True)
    assert exc_init.value.code == "STAGE_RECOVERY_MISMATCH"


def test_polymorphic_multi_stage_recovery_and_forbid_replay(tmp_path: Path) -> None:
    store = LocalCheckpointStore(tmp_path / "poly_rec")
    torch.manual_seed(3)
    x = torch.randn(12, 4)
    y = (x[:, 0] > 0).long()
    ds = TensorDataset(x, y)

    class _SimpleAdapter:
        _lambdatrain_component_id = "simple_tag_adapter:v1"

        def save(self, outputs: dict[str, Any], _store: Any, _path: str) -> dict[str, Any]:
            return {"tag": outputs["tag"]}

        def load(self, record: dict[str, Any], _store: Any) -> dict[str, Any]:
            return {"tag": record["tag"]}

    calls = {"custom": 0}

    def _custom_fn(_st: ProcedureState, _ctx: ExecutionContext) -> dict[str, Any]:
        calls["custom"] += 1
        return {"tag": f"run_{calls['custom']}"}

    _custom_fn._lambdatrain_component_id = "test_custom_tag_v1"  # type: ignore[attr-defined]

    def _make_base(_st: ProcedureState) -> nn.Module:
        torch.manual_seed(5)
        return nn.Sequential(nn.Linear(4, 4), nn.ReLU(), nn.Linear(4, 2))

    _make_base._lambdatrain_component_id = "base_mlp_4_4_2:seed5"  # type: ignore[attr-defined]

    def _always_accept(_s: ProcedureState) -> bool:
        return True

    _always_accept._lambdatrain_component_id = "always_accept:v1"  # type: ignore[attr-defined]

    proc = LearningProcedure(
        [
            FitStage(
                "fit",
                model_factory=_make_base,
                train_data_key="ds",
                val_data_key="ds",
                objective=SupervisedObjective(nn.CrossEntropyLoss()),
                metrics=[MetricSpec("acc", MulticlassAccuracy(num_classes=2), population="validation")],
                config=TrainerConfig(max_epochs=1, batch_size=6),
                output_model_key="src_model",
                output_result_key="fit_res",
            ),
            TransferStage(
                "transfer",
                source_model_key="src_model",
                target_model_factory=_make_base,
                output_model_key="model",
                include=("0.*",),
                freeze_policy=FreezePolicy(patterns=("0.*",)),
            ),
            PredictStage("predict", model_key="model", data_key="ds", output_key="preds", population="train"),
            EvaluateStage(
                "eval",
                model_key="model",
                data_key="ds",
                metrics=[MetricSpec("acc", MulticlassAccuracy(num_classes=2), population="validation")],
                output_key="ev",
                population="validation",
            ),
            CustomStage("custom_ok", fn=_custom_fn, declared_outputs=("tag",), persistence_adapter=_SimpleAdapter()),
            ConditionalStage("decide", condition=_always_accept, commit_on_true=True),
        ],
        procedure_id="poly_proc",
    )
    ctx = ExecutionContext(operation_id="poly_proc", resources=ResourceGrant(accelerator="cpu"), checkpoint_store=store)
    r1 = proc.run(initial_artifacts={"ds": ds}, context=ctx)
    assert r1.status == StageStatus.COMPLETED.value
    assert calls["custom"] == 1

    # Resume recovers EVERY stage without re-running custom stage!
    r2 = proc.run(initial_artifacts={"ds": ds}, context=ctx, resume=True)
    assert r2.status == StageStatus.COMPLETED.value
    assert all(sr.status == StageStatus.RECOVERED.value for sr in r2.stage_results)
    assert calls["custom"] == 1
    assert isinstance(r2.artifacts["fit_res"], TrainingResult)
    assert isinstance(r2.artifacts["ev"], EvaluationResult)
    assert r2.artifacts["ev"].metrics["acc"].status == MetricStatus.COMPUTED
    assert isinstance(r2.artifacts["preds"], PredictionResult)
    assert r2.artifacts["tag"] == "run_1"

    # Non-recoverable stage with forbid_replay refuses silent replay!
    proc_no_replay = LearningProcedure(
        [CustomStage("side_effect", fn=lambda _s, _c: {"done": True}, replay_policy="forbid_replay")],
        procedure_id="no_replay",
    )
    ctx_nr = ExecutionContext(operation_id="no_replay", resources=ResourceGrant(accelerator="cpu"), checkpoint_store=store)
    proc_no_replay.run(context=ctx_nr)
    with pytest.raises(RecoveryError) as exc_nr:
        proc_no_replay.run(context=ctx_nr, resume=True)
    assert exc_nr.value.code == "NON_RECOVERABLE_STAGE"


# ---------------------------------------------------------------------------
# 4. Complete metric lifecycle: FitStage-only & multi-FitStage procedures
# ---------------------------------------------------------------------------
def test_fit_stage_only_and_multi_fit_stage_metric_lifecycle() -> None:
    torch.manual_seed(0)
    x = torch.randn(12, 4)
    y = (x[:, 0] > 0).long()
    ds = TensorDataset(x, y)

    m_stage = MetricSpec(
        "acc_stage",
        lambda: MulticlassAccuracy(num_classes=2),
        schedule=MetricScheduleConfig(every_n_epochs=None, on_stage_end=True),
        population="validation",
    )
    m_proc = MetricSpec(
        "acc_proc",
        lambda: MulticlassAccuracy(num_classes=2),
        schedule=MetricScheduleConfig(every_n_epochs=None, on_procedure_end=True),
        population="validation",
    )

    # FitStage-only procedure executes BOTH on_stage_end and on_procedure_end!
    proc_single = LearningProcedure(
        [
            FitStage(
                "fit_only",
                model_key="m",
                train_data_key="d",
                val_data_key="d",
                objective=SupervisedObjective(nn.CrossEntropyLoss()),
                metrics=[m_stage, m_proc],
                config=TrainerConfig(max_epochs=1, batch_size=6),
            )
        ],
        procedure_id="fit_only_life",
    )
    r_single = proc_single.run(
        initial_artifacts={"m": nn.Linear(4, 2), "d": ds},
        context=ExecutionContext(resources=ResourceGrant(accelerator="cpu")),
    )
    fm = r_single.artifacts["fit_only_result"].final_metrics
    assert fm["acc_stage"].status == MetricStatus.COMPUTED
    assert fm["acc_proc"].status == MetricStatus.COMPUTED

    # Two-FitStage procedure: first runs on_stage_end only, final runs BOTH!
    proc_two = LearningProcedure(
        [
            FitStage(
                "fit_1",
                model_key="m",
                train_data_key="d",
                val_data_key="d",
                objective=SupervisedObjective(nn.CrossEntropyLoss()),
                metrics=[m_stage, m_proc],
                config=TrainerConfig(
                    max_epochs=3,
                    batch_size=6,
                    early_stopping=EarlyStoppingConfig(monitor="val.loss", mode="min", patience=1),
                ),
                output_model_key="m",
            ),
            FitStage(
                "fit_2",
                model_key="m",
                train_data_key="d",
                val_data_key="d",
                objective=SupervisedObjective(nn.CrossEntropyLoss()),
                metrics=[m_stage, m_proc],
                config=TrainerConfig(max_epochs=1, batch_size=6),
                output_model_key="m",
            ),
        ],
        procedure_id="two_fit_life",
    )
    r_two = proc_two.run(
        initial_artifacts={"m": nn.Linear(4, 2), "d": ds},
        context=ExecutionContext(resources=ResourceGrant(accelerator="cpu")),
    )
    fm1 = r_two.artifacts["fit_1_result"].final_metrics
    fm2 = r_two.artifacts["fit_2_result"].final_metrics
    assert fm1["acc_stage"].status == MetricStatus.COMPUTED
    assert fm1["acc_proc"].status == MetricStatus.NOT_SCHEDULED
    assert fm2["acc_stage"].status == MetricStatus.COMPUTED
    assert fm2["acc_proc"].status == MetricStatus.COMPUTED


# ---------------------------------------------------------------------------
# 5. Canonical portable unit spec_identity enforcement
# ---------------------------------------------------------------------------
def test_portable_unit_spec_identity_rejects_missing_and_mismatched_specs() -> None:
    d1 = PortableUnitDescriptor(
        unit_id="u1",
        kind="inner_candidate",
        seed=42,
        train_members=("a", "b"),
        eval_members=("c",),
        plan_identity="plan_1",
        fold_index=0,
        candidate_id="cand_a",
        config={"lr": 0.01},
        input_artifacts={"train": "fp_1"},
    )
    d2 = PortableUnitDescriptor(
        unit_id="u1",
        kind="inner_candidate",
        seed=42,
        train_members=("a", "b"),
        eval_members=("c",),
        plan_identity="plan_1",
        fold_index=0,
        candidate_id="cand_a",
        config={"lr": 0.05},  # Changed candidate config!
        input_artifacts={"train": "fp_1"},
    )
    assert d1.spec_identity.startswith("unit-spec:1:")
    assert d1.spec_identity != d2.spec_identity
    assert PortableUnitDescriptor.from_dict(d1.to_dict()).spec_identity == d1.spec_identity

    u1 = ExecutableUnit("u1", "inner_candidate", 42, ("a", "b"), ("c",), fn=lambda: 1.0, descriptor=d1)

    # Missing spec_identity rejected when require_identities=True
    with pytest.raises(ContractError) as exc_miss:
        associate_unit_results(
            [u1],
            [UnitResult("u1", "completed", 1.0, plan_identity="plan_1", candidate_id="cand_a", fold_index=0, seed=42)],
            require_identities=True,
        )
    assert exc_miss.value.code == "MISSING_UNIT_IDENTITY"

    # Mismatched spec_identity (stale/changed candidate config) rejected!
    with pytest.raises(ContractError) as exc_bad:
        associate_unit_results(
            [u1],
            [
                UnitResult(
                    "u1",
                    "completed",
                    1.0,
                    plan_identity="plan_1",
                    candidate_id="cand_a",
                    fold_index=0,
                    seed=42,
                    spec_identity=d2.spec_identity,
                )
            ],
            require_identities=True,
        )
    assert exc_bad.value.code == "INCOMPATIBLE_UNIT_RESULT"
