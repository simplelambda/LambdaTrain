"""Targeted regression tests for every defect identified in the independent scientific review."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset

from lambdatrain.checkpointing import LocalCheckpointStore
from lambdatrain.config import (
    CheckpointConfig,
    MetricScheduleConfig,
    OptimizerConfig,
    TrainerConfig,
    build_procedure_from_mapping,
)
from lambdatrain.core import (
    BackendError,
    ConfigurationError,
    ContractError,
    ExecutionContext,
    LeakageError,
    MetricStatus,
    RecoveryError,
    ResourceGrant,
)
from lambdatrain.data import ManagedPopulation, PopulationProvenance
from lambdatrain.evaluation import (
    CandidateSelectionPolicy,
    CandidateSpec,
    ExecutableUnit,
    PortableUnitDescriptor,
    SplitPlan,
    UnitResult,
    associate_unit_results,
    cross_validate,
    nested_cross_validate,
    plan_folds,
)
from lambdatrain.losses import (
    BinaryCrossEntropyWithLogitsLoss,
    CrossEntropyLoss,
    MeanSquaredErrorLoss,
)
from lambdatrain.metrics import BinaryAccuracy, BinaryAUROC, MetricSpec
from lambdatrain.objectives import (
    BoundLossTerm,
    CallableObjective,
    DeclarativeObjective,
    ObjectiveResult,
)
from lambdatrain.procedures import FitStage, LearningProcedure
from lambdatrain.strategies import compute_jtt_weights, iterative_jtt
from lambdatrain.telemetry import EventKind, InMemoryTelemetrySink
from lambdatrain.trainers import Evaluator, Trainer


# ---------------------------------------------------------------------------
# 1. Exact loss normalization & gradient accumulation (0.40 vs 0.35 vs 0.20 defect)
# ---------------------------------------------------------------------------
def test_exact_gradient_accumulation_unequal_batches_and_incomplete_window() -> None:
    # Linear model y_hat = w * 1.0, MSE loss (w - y)^2 -> dL/dw = 2*(w - y)
    # With w0 = 0.0, targets = [1.0, 2.0, 3.0], mean target = 2.0, lr = 0.1:
    # Exact grad = 2*(0 - 2.0) = -4.0 -> w1 = 0.0 - 0.1 * (-4.0) = 0.40!
    X = torch.ones(3, 1)
    y = torch.tensor([[1.0], [2.0], [3.0]])
    ds = TensorDataset(X, y)

    def run_case(batch_size: int, accum: int) -> float:
        m = nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            m.weight.fill_(0.0)
        cfg = TrainerConfig(
            max_epochs=1,
            batch_size=batch_size,
            gradient_accumulation_steps=accum,
            optimizer=OptimizerConfig(type="sgd", lr=0.1),
            seed=0,
        )
        Trainer(cfg).fit(
            model=m,
            train_data=ds,
            loss=MeanSquaredErrorLoss(),
            train_sampler=list(range(3)),
            context=ExecutionContext(resources=ResourceGrant(accelerator="cpu")),
        )
        return float(m.weight.item())

    w_full = run_case(batch_size=3, accum=1)
    w_unequal = run_case(batch_size=2, accum=2)  # microbatches of size 2 and 1
    w_incomplete = run_case(batch_size=3, accum=2)  # 1 microbatch in window of 2

    assert w_full == pytest.approx(0.40, abs=1e-6)
    assert w_unequal == pytest.approx(0.40, abs=1e-6)
    assert w_incomplete == pytest.approx(0.40, abs=1e-6)


def test_composite_multi_term_independent_denominators_grad_accumulation() -> None:
    # Two loss terms with DIFFERENT valid masks across unequal microbatches!
    samples = [
        {"x": torch.tensor([1.0]), "y1": torch.tensor([1.0]), "m1": torch.tensor([True]), "y2": torch.tensor([2.0]), "m2": torch.tensor([True])},
        {"x": torch.tensor([1.0]), "y1": torch.tensor([3.0]), "m1": torch.tensor([True]), "y2": torch.tensor([float("nan")]), "m2": torch.tensor([False])},
        {"x": torch.tensor([1.0]), "y1": torch.tensor([float("nan")]), "m1": torch.tensor([False]), "y2": torch.tensor([4.0]), "m2": torch.tensor([True])},
    ]

    class TwoHead(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.zeros(1))

        def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
            return {"p1": x * self.w, "p2": x * self.w}

    obj = DeclarativeObjective(
        model_inputs="batch.x",
        terms=[
            BoundLossTerm("t1", MeanSquaredErrorLoss(empty="zero"), {"predictions": "outputs.p1", "targets": "batch.y1", "mask": "batch.m1"}, weight=1.0, skip_on_empty=True),
            BoundLossTerm("t2", MeanSquaredErrorLoss(empty="zero"), {"predictions": "outputs.p2", "targets": "batch.y2", "mask": "batch.m2"}, weight=0.5, skip_on_empty=True),
        ],
    )

    def run_comp(bs: int, accum: int) -> float:
        m = TwoHead()
        cfg = TrainerConfig(max_epochs=1, batch_size=bs, gradient_accumulation_steps=accum, optimizer=OptimizerConfig(type="sgd", lr=0.1))
        Trainer(cfg).fit(
            model=m,
            train_data=samples,
            objective=obj,
            train_sampler=[0, 1, 2],
            context=ExecutionContext(resources=ResourceGrant(accelerator="cpu")),
        )
        return float(m.w.item())

    # Full batch vs microbatches (2 + 1) must produce IDENTICAL parameter updates!
    assert run_comp(3, 1) == pytest.approx(run_comp(2, 2), abs=1e-6)


def test_evaluation_loss_invariant_to_batch_partitioning() -> None:
    torch.manual_seed(0)
    X = torch.randn(7, 4)
    y = torch.randn(7, 1)
    ds = TensorDataset(X, y)
    model = nn.Linear(4, 1)
    loss_fn = MeanSquaredErrorLoss()

    ev1 = Evaluator(TrainerConfig(batch_size=1)).evaluate(model=model, data=ds, objective=loss_fn, context=ExecutionContext(resources=ResourceGrant(accelerator="cpu")))
    ev3 = Evaluator(TrainerConfig(batch_size=3)).evaluate(model=model, data=ds, objective=loss_fn, context=ExecutionContext(resources=ResourceGrant(accelerator="cpu")))
    ev7 = Evaluator(TrainerConfig(batch_size=7)).evaluate(model=model, data=ds, objective=loss_fn, context=ExecutionContext(resources=ResourceGrant(accelerator="cpu")))

    assert ev1.scalars["loss"] == pytest.approx(ev7.scalars["loss"], abs=1e-6)
    assert ev3.scalars["loss"] == pytest.approx(ev7.scalars["loss"], abs=1e-6)


# ---------------------------------------------------------------------------
# 2. Precision float64, manual optimization, bfloat16 metrics, and Lightning resume rejection
# ---------------------------------------------------------------------------
def test_precision_float64_preserves_int_targets_and_bfloat16_metrics() -> None:
    X = torch.randn(16, 4, dtype=torch.float32)
    y = torch.randint(0, 2, (16,), dtype=torch.int64)
    ds = TensorDataset(X, y)
    model = nn.Linear(4, 2)
    cfg = TrainerConfig(max_epochs=1, batch_size=8, precision="64-true")
    Trainer(cfg).fit(model=model, train_data=ds, loss=CrossEntropyLoss(), context=ExecutionContext(resources=ResourceGrant(accelerator="cpu")))
    assert model.weight.dtype == torch.float64

    # bfloat16 metric conversion must not raise NumPy unsupported dtype error
    bf_preds = torch.tensor([2.0, -1.0, 1.5, -2.0], dtype=torch.bfloat16)
    bf_targets = torch.tensor([1, 0, 1, 0], dtype=torch.int64)
    m = BinaryAUROC()
    m.update(bf_preds, bf_targets)
    assert m.compute().scalar == pytest.approx(1.0)


def test_manual_optimization_and_lightning_resume_rejection() -> None:
    X = torch.randn(16, 4)
    y = torch.randn(16, 1)
    ds = TensorDataset(X, y)
    model = nn.Linear(4, 1)

    # manual_optimization=True without manual_step must fail explicitly
    with pytest.raises(ConfigurationError) as exc:
        Trainer(TrainerConfig(max_epochs=1, manual_optimization=True)).fit(
            model=model, train_data=ds, loss=MeanSquaredErrorLoss(), context=ExecutionContext(resources=ResourceGrant(accelerator="cpu"))
        )
    assert exc.value.code == "MISSING_MANUAL_STEP"

    # Real manual optimization with explicit manual_step works
    step_calls = [0]

    def custom_manual(m: nn.Module, batch: Any, opts: Any, ctx: Any) -> ObjectiveResult:
        bx, by = batch
        opts[0].zero_grad()
        loss = MeanSquaredErrorLoss()(m(bx), by)
        loss.backward()
        opts[0].step()
        step_calls[0] += 1
        return ObjectiveResult(loss=loss.detach(), loss_components={"mse": float(loss.detach().item())})

    res = Trainer(TrainerConfig(max_epochs=1, batch_size=8, manual_optimization=True)).fit(
        model=model,
        train_data=ds,
        objective=CallableObjective(manual_step=custom_manual),
        context=ExecutionContext(resources=ResourceGrant(accelerator="cpu")),
    )
    assert step_calls[0] == 2
    assert res.completed_steps == 2

    # Lightning backend rejects nonexistent/unsupported resume_from BEFORE fitting
    with pytest.raises(BackendError) as exc2:
        Trainer(TrainerConfig(backend="lightning", max_epochs=1)).fit(
            model=nn.Linear(4, 1),
            train_data=ds,
            loss=MeanSquaredErrorLoss(),
            resume_from="nonexistent_ckpt",
            context=ExecutionContext(resources=ResourceGrant(accelerator="cpu")),
        )
    assert exc2.value.code == "UNSUPPORTED_RESUME"


# ---------------------------------------------------------------------------
# 3. Train metrics, fit-end outside val interval, telemetry events
# ---------------------------------------------------------------------------
def test_train_metrics_fit_end_outside_val_interval_and_telemetry() -> None:
    torch.manual_seed(0)
    X = torch.randn(20, 4)
    y = (X[:, 0] > 0).float()
    ds = TensorDataset(X, y)
    model = nn.Sequential(nn.Linear(4, 1), nn.Flatten(0))
    sink = InMemoryTelemetrySink()

    # max_epochs=3 with val_check_interval_epochs=2 -> epoch 3 is NOT a regular val epoch,
    # yet on_fit_end metric MUST still execute!
    metrics = [
        MetricSpec("train.acc", lambda: BinaryAccuracy(), population="train"),
        MetricSpec("val.fit_end_auroc", lambda: BinaryAUROC(), schedule=MetricScheduleConfig(every_n_epochs=None, on_fit_end=True), population="validation"),
    ]
    cfg = TrainerConfig(max_epochs=3, batch_size=10, val_check_interval_epochs=2)
    res = Trainer(cfg).fit(
        model=model,
        train_data=ds,
        val_data=ds,
        loss=BinaryCrossEntropyWithLogitsLoss(),
        metrics=metrics,
        context=ExecutionContext(resources=ResourceGrant(accelerator="cpu"), telemetry=sink),
    )
    assert "train.acc" in res.train_history[-1]
    assert res.final_metrics["val.fit_end_auroc"].status == MetricStatus.COMPUTED
    assert len(sink.by_kind(EventKind.METRIC_OBSERVED)) >= 4
    assert len(sink.by_kind(EventKind.RESOURCE_OBSERVATION)) == 3


# ---------------------------------------------------------------------------
# 4. PopulationProvenance leakage prevention & SplitPlan v2 integrity
# ---------------------------------------------------------------------------
def test_population_provenance_blocks_fit_on_test_data() -> None:
    X = torch.randn(10, 4)
    y = torch.randint(0, 2, (10,))
    test_pop = ManagedPopulation(TensorDataset(X, y), PopulationProvenance(population="test", sample_ids=tuple(range(10))))

    proc = LearningProcedure(
        [FitStage("sneaky_fit", model_factory=lambda s: nn.Linear(4, 2), train_data_key="test_data", objective=CrossEntropyLoss(), population="train")]
    )
    with pytest.raises(LeakageError) as exc:
        proc.run(initial_artifacts={"test_data": test_pop}, context=ExecutionContext(resources=ResourceGrant(accelerator="cpu")))
    assert exc.value.code == "PROVENANCE_LEAKAGE"


def test_split_plan_predefined_group_leakage_and_int_id_roundtrip(tmp_path: Path) -> None:
    members = [0, 1, 2, 3, 4, 5]
    groups = {0: "g0", 1: "g0", 2: "g1", 3: "g1", 4: "g2", 5: "g2"}

    # Predefined fold splitting g0 across fold 0 and fold 1 MUST raise LeakageError!
    with pytest.raises(LeakageError) as exc:
        plan_folds(members, predefined={0: 0, 1: 1, 2: 0, 3: 0, 4: 1, 5: 1}, groups=groups)
    assert exc.value.code == "GROUP_LEAKAGE"

    # Valid plan preserves exact integer IDs & group correspondence across JSON serialization!
    plan = plan_folds(members, n_splits=3, groups=groups, seed=0)
    pfile = plan.write(tmp_path / "plan.json")
    restored = SplitPlan.read(pfile, expected_members=members)
    assert restored.members == plan.members
    assert all(type(m) is int for m in restored.members)
    assert restored.groups is not None
    assert all(type(k) is int for k in restored.groups.keys())
    assert restored.groups[0] == "g0"

    # Tampering with groups invalidates content identity!
    raw = plan.to_dict()
    raw["groups_pairs"][0][1] = "TAMPERED"
    with pytest.raises(ContractError) as exc2:
        SplitPlan.from_dict(raw)
    assert exc2.value.code == "CORRUPT_SPLIT_PLAN"


# ---------------------------------------------------------------------------
# 5. Repeated CV prediction preservation & out-of-order Nested CV association
# ---------------------------------------------------------------------------
def test_repeated_cv_preserves_all_repetitions_and_nested_cv_handles_reversed_results() -> None:
    members = [f"s{i}" for i in range(12)]
    rep_plan = plan_folds(members, n_splits=3, repeats=2, seed=0)
    cv = cross_validate(
        rep_plan,
        fit_and_predict=lambda f, seed: ({m: float(f.repeat * 10 + f.index) for m in f.eval}, {"m": 1.0}),
    )
    assert len(cv.repeated_oof_predictions) == 24  # 12 samples x 2 repeats, zero overwrites!
    assert len(cv.oof_predictions_by_sample["s0"]) == 2
    assert len(cv.oof_predictions["s0"]) == 2

    # Nested CV with an external executor returning results in REVERSED order!
    outer = plan_folds(members, n_splits=2, seed=1)
    candidates = [CandidateSpec("bad_cand", {"score": 0.1}), CandidateSpec("good_cand", {"score": 0.9})]

    class ReversingExecutor:
        def execute(self, units: list[ExecutableUnit]) -> list[UnitResult]:
            out = []
            for u in reversed(units):
                desc = u.portable_descriptor()
                # Verify portable descriptor is JSON-serializable without closures
                roundtripped = PortableUnitDescriptor.from_dict(desc.to_dict())
                assert roundtripped.unit_id == u.unit_id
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

    ncv = nested_cross_validate(
        outer,
        candidates=candidates,
        selection_policy=CandidateSelectionPolicy(metric="acc", mode="max"),
        evaluate_inner_fold=lambda c, f, s: ({m: 0 for m in f.eval}, {"acc": c.config["score"]}),
        refit_and_evaluate_outer=lambda c, f, s: ({m: 0 for m in f.eval}, {"acc": c.config["score"]}),
        inner_n_splits=2,
        executor=ReversingExecutor(),
    )
    assert all(r.selected_candidate_id == "good_cand" for r in ncv.outer_results)

    # Duplicate / missing / unexpected unit results rejected explicitly
    dummy_u = ExecutableUnit("u1", "cv_fold", 0, (), (), fn=lambda: 1)
    with pytest.raises(ContractError) as exc_dup:
        associate_unit_results([dummy_u], [UnitResult("u1", "completed", 1), UnitResult("u1", "completed", 1)])
    assert exc_dup.value.code == "DUPLICATE_UNIT_RESULT"
    with pytest.raises(ContractError) as exc_unexp:
        associate_unit_results([dummy_u], [UnitResult("u_other", "completed", 1)])
    assert exc_unexp.value.code == "UNEXPECTED_UNIT_RESULT"


# ---------------------------------------------------------------------------
# 6. Exact LambdaForge JTT parity, Iterative JTT SHA-256 verification, atomic checkpoints
# ---------------------------------------------------------------------------
def test_jtt_forge_parity_and_iterative_jtt_content_modification_detection(tmp_path: Path) -> None:
    # Unassessed sample keeps EXACT neutral weight 1.0!
    _, hard, unassessed, weights, is_uniform = compute_jtt_weights(
        ["a", "b", "c"], {"a": True, "b": False, "c": None}, error_weight=3.0
    )
    assert hard == ("a",)
    assert unassessed == ("c",)
    assert not is_uniform
    assert weights["c"] == pytest.approx(1.0, abs=1e-12)
    assert weights["a"] == pytest.approx(1.5, abs=1e-12)
    assert weights["b"] == pytest.approx(0.5, abs=1e-12)
    assert np.mean(list(weights.values())) == pytest.approx(1.0, abs=1e-12)

    # Non-boolean string "false" MUST be rejected!
    with pytest.raises(ContractError) as exc_str:
        compute_jtt_weights(["a", "b"], {"a": True, "b": "false"}, error_weight=3.0)  # type: ignore[dict-item]
    assert exc_str.value.code == "INVALID_ERROR_VALUE"

    # All assessable samples identical -> uniform weights (no meaningless reweighting)!
    _, _, _, w_all_err, is_uni = compute_jtt_weights(["a", "b", "c"], {"a": True, "b": True, "c": None}, error_weight=5.0)
    assert is_uni is True
    assert all(v == 1.0 for v in w_all_err.values())

    # Iterative JTT detects modified candidate checkpoint on resume
    store = LocalCheckpointStore(tmp_path / "ijtt")
    store.save_torch("init", {"w": torch.tensor([0.0])}, kind="accepted", immutable=True)
    iterative_jtt(
        training_members=["a", "b"],
        initial_checkpoint_id="init",
        initial_score=0.5,
        store=store,
        identify_errors=lambda ckpt, m: {"a": True, "b": False},
        train_candidate=lambda src, w, r: (store.save_torch(f"c{r}", {"w": torch.tensor([float(r)])}, kind="candidate"), f"c{r}")[1],
        evaluate_candidate=lambda cid, r: 0.8 if r == 1 else 0.7,
        max_rounds=2,
        run_id="rtest",
    )
    # Tamper with c1 (non-immutable candidate) and attempt resume -> MUST raise RecoveryError!
    store.save_torch("c1", {"w": torch.tensor([999.0])}, kind="candidate")
    with pytest.raises(RecoveryError) as exc_mod:
        iterative_jtt(
            training_members=["a", "b"],
            initial_checkpoint_id="init",
            initial_score=0.5,
            store=store,
            identify_errors=lambda ckpt, m: {"a": True, "b": False},
            train_candidate=lambda src, w, r: "c_new",
            evaluate_candidate=lambda cid, r: 0.8,
            max_rounds=2,
            run_id="rtest",
        )
    assert exc_mod.value.code == "CHECKPOINT_CONTENT_MODIFIED"


def test_checkpoint_atomic_fault_injection_and_architecture_mismatch(tmp_path: Path) -> None:
    store = LocalCheckpointStore(tmp_path / "atomic")
    store.save_torch("latest", {"v": torch.tensor([1.0])}, kind="latest", epoch=1)

    # Inject crash right before CURRENT.json commit
    with pytest.raises(RuntimeError, match="simulated crash"):
        store.save_torch(
            "latest",
            {"v": torch.tensor([2.0])},
            kind="latest",
            epoch=2,
            _fault_before_commit=lambda: (_ for _ in ()).throw(RuntimeError("simulated crash")),
        )
    # Generation 1 MUST still be intact and recoverable!
    payload, meta = store.load_torch("latest")
    assert meta.epoch == 1
    assert payload["v"].item() == 1.0

    # Recovery rejects different activation (ReLU vs Tanh) despite identical parameter shapes!
    ds1 = TensorDataset(torch.randn(16, 4), torch.randint(0, 2, (16,)))
    ds2 = TensorDataset(torch.randn(16, 4), torch.randint(0, 2, (16,)))
    cfg = TrainerConfig(
        max_epochs=1,
        batch_size=8,
        checkpointing=CheckpointConfig(save_latest=True, save_best=False),
    )
    m_relu = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
    ctx = ExecutionContext(operation_id="arch_test", resources=ResourceGrant(accelerator="cpu"), checkpoint_store=store)
    res = Trainer(cfg).fit(model=m_relu, train_data=ds1, loss=CrossEntropyLoss(), context=ctx)

    m_tanh = nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Linear(8, 2))
    with pytest.raises(RecoveryError) as exc_arch:
        Trainer(cfg).fit(model=m_tanh, train_data=ds1, loss=CrossEntropyLoss(), context=ctx, resume_from=res.latest_checkpoint_id)
    assert exc_arch.value.code == "MODEL_ARCHITECTURE_MISMATCH"

    # Recovery rejects different dataset!
    m_relu2 = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
    with pytest.raises(RecoveryError) as exc_pop:
        Trainer(cfg).fit(model=m_relu2, train_data=ds2, loss=CrossEntropyLoss(), context=ctx, resume_from=res.latest_checkpoint_id)
    assert exc_pop.value.code == "POPULATION_MISMATCH"


# ---------------------------------------------------------------------------
# 7. Strict declarative configuration & declarative procedure builder
# ---------------------------------------------------------------------------
def test_strict_config_type_rejection_and_declarative_procedure_builder() -> None:
    with pytest.raises(ConfigurationError):
        TrainerConfig(max_epochs=True)  # type: ignore[arg-type]
    with pytest.raises(ConfigurationError):
        TrainerConfig(batch_size=1.5)  # type: ignore[arg-type]
    with pytest.raises(ConfigurationError):
        TrainerConfig(compile_model="false")  # type: ignore[arg-type]

    spec = {
        "procedure_id": "decl_test",
        "stages": [
            {
                "stage_id": "train_stage",
                "type": "fit",
                "trainer": {"max_epochs": 2, "batch_size": 8, "optimizer": {"type": "adam", "lr": 0.01}},
                "objective": {"loss": {"type": "loss.cross_entropy"}},
                "metrics": [{"name": "val.acc", "type": "multiclass.accuracy", "params": {"num_classes": 2}}],
                "train_data_key": "train_data",
                "val_data_key": "val_data",
            },
            {
                "stage_id": "eval_stage",
                "type": "evaluate",
                "data_key": "test_data",
                "population": "test",
                "metrics": [{"name": "test.acc", "type": "multiclass.accuracy", "params": {"num_classes": 2}, "population": "test"}],
            },
        ],
    }
    proc = build_procedure_from_mapping(spec)
    X = torch.randn(16, 4)
    y = torch.randint(0, 2, (16,))
    ds = TensorDataset(X, y)
    res = proc.run(
        initial_artifacts={"model": nn.Linear(4, 2), "train_data": ds, "val_data": ds, "test_data": ds},
        context=ExecutionContext(resources=ResourceGrant(accelerator="cpu")),
    )
    assert res.status == "completed"
    assert "test.acc" in res.artifacts["eval_stage_eval"].scalars
