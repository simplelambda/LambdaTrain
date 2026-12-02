"""Targeted regression tests for strict 3-tier scientific identity, immutability, and recovery contracts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import TensorDataset

from lambdatrain.checkpointing import (
    LocalCheckpointStore,
    compute_callable_identity,
    compute_data_fingerprint,
    compute_data_identity,
    compute_metric_spec_fingerprint,
    compute_objective_fingerprint,
)
from lambdatrain.config import CheckpointConfig, MetricScheduleConfig, TrainerConfig
from lambdatrain.core import (
    ContractError,
    ExecutionContext,
    LeakageError,
    RecoveryError,
    ResourceGrant,
    StageStatus,
)
from lambdatrain.evaluation import (
    CandidateSelectionPolicy,
    CandidateSpec,
    ExecutableUnit,
    PortableUnitDescriptor,
    UnitResult,
    nested_cross_validate,
    plan_folds,
)
from lambdatrain.metrics import BinaryF1, MetricSpec
from lambdatrain.objectives import BoundLossTerm, DeclarativeObjective, SupervisedObjective
from lambdatrain.procedures import (
    ConditionalStage,
    CustomStage,
    EvaluateStage,
    FitStage,
    LearningProcedure,
    ProcedureState,
    TransferStage,
)
from lambdatrain.trainers import Trainer

_GLOBAL_FACTOR = 2


# ---------------------------------------------------------------------------
# 1. Callable identity: global-variable callable rejected without explicit ID
# ---------------------------------------------------------------------------
def test_global_variable_callable_rejected_in_strict_recovery_and_supported_with_explicit_id(tmp_path: Path) -> None:
    global _GLOBAL_FACTOR

    class _ScalarAdapter:
        _lambdatrain_component_id = "scalar_y_adapter:v1"

        def save(self, outputs: dict[str, Any], _store: Any, _path: str) -> dict[str, Any]:
            return {"y": outputs["y"]}

        def load(self, record: dict[str, Any], _store: Any) -> dict[str, Any]:
            return {"y": record["y"]}

    def operation(state: ProcedureState, _ctx: ExecutionContext) -> dict[str, Any]:
        return {"y": state.require("x") * _GLOBAL_FACTOR}

    # Without explicit identity, arbitrary callable is approximate and MUST fail strict recovery!
    fp, verified = compute_callable_identity(operation, strict=False)
    assert verified is False and fp.startswith("approx-callable:")
    with pytest.raises(RecoveryError) as exc_unv:
        compute_callable_identity(operation, strict=True)
    assert exc_unv.value.code == "UNVERIFIED_CALLABLE_IDENTITY"

    store = LocalCheckpointStore(tmp_path / "global_op")
    proc_unann = LearningProcedure(
        [
            CustomStage(
                "op",
                operation,
                required_inputs=("x",),
                declared_outputs=("y",),
                persistence_adapter=_ScalarAdapter(),
            )
        ],
        procedure_id="global_unann",
    )
    ctx_u = ExecutionContext(operation_id="global_unann", checkpoint_store=store)
    _GLOBAL_FACTOR = 2
    # Ordinary unmanaged execution succeeds with zero boilerplate!
    r1 = proc_unann.run(initial_artifacts={"x": 3}, context=ctx_u)
    assert r1.artifacts["y"] == 6

    # Strict recovery MUST reject unannotated callable even after FACTOR changes to 5!
    _GLOBAL_FACTOR = 5
    with pytest.raises(RecoveryError) as exc_rec:
        proc_unann.run(initial_artifacts={"x": 3}, context=ctx_u, resume=True)
    assert exc_rec.value.code == "UNVERIFIED_CALLABLE_IDENTITY"

    # With explicit versioned identity, identical version recovers and bumped version rejects!
    _GLOBAL_FACTOR = 2
    operation._lambdatrain_component_id = "op:factor=2"  # type: ignore[attr-defined]
    proc_ann = LearningProcedure(
        [
            CustomStage(
                "op",
                operation,
                required_inputs=("x",),
                declared_outputs=("y",),
                persistence_adapter=_ScalarAdapter(),
            )
        ],
        procedure_id="global_ann",
    )
    ctx_a = ExecutionContext(operation_id="global_ann", checkpoint_store=store)
    r_a1 = proc_ann.run(initial_artifacts={"x": 3}, context=ctx_a)
    assert r_a1.artifacts["y"] == 6
    r_a2 = proc_ann.run(initial_artifacts={"x": 3}, context=ctx_a, resume=True)
    assert r_a2.stage_results[0].status == StageStatus.RECOVERED.value
    assert r_a2.artifacts["y"] == 6

    _GLOBAL_FACTOR = 5
    operation._lambdatrain_component_id = "op:factor=5"  # type: ignore[attr-defined]
    with pytest.raises(RecoveryError) as exc_bump:
        proc_ann.run(initial_artifacts={"x": 3}, context=ctx_a, resume=True)
    assert exc_bump.value.code == "STAGE_RECOVERY_MISMATCH"
    _GLOBAL_FACTOR = 2


# ---------------------------------------------------------------------------
# 2. CustomStage & ConditionalStage input identity + recovery validation
# ---------------------------------------------------------------------------
def test_custom_stage_rejects_changed_inputs_and_enforces_population_and_corrupt_receipt(tmp_path: Path) -> None:
    class _ScalarAdapter:
        _lambdatrain_component_id = "scalar_y_adapter:v1"

        def save(self, outputs: dict[str, Any], _store: Any, _path: str) -> dict[str, Any]:
            return {"y": outputs["y"]}

        def load(self, record: dict[str, Any], _store: Any) -> dict[str, Any]:
            return {"y": record["y"]}

    def _dbl(st: ProcedureState, _ctx: ExecutionContext) -> dict[str, Any]:
        return {"y": st.require("x") * 2}

    _dbl._lambdatrain_component_id = "dbl_x:v1"  # type: ignore[attr-defined]

    store = LocalCheckpointStore(tmp_path / "custom_id")
    proc = LearningProcedure(
        [
            CustomStage(
                "dbl",
                _dbl,
                required_inputs=("x",),
                declared_outputs=("y",),
                population="train",
                persistence_adapter=_ScalarAdapter(),
            )
        ],
        procedure_id="dbl_proc",
    )
    ctx = ExecutionContext(operation_id="dbl_proc", checkpoint_store=store)
    r1 = proc.run(initial_artifacts={"x": 2}, allowed_populations=("train",), context=ctx)
    assert r1.artifacts["y"] == 4

    # Identical input recovers cleanly
    r_same = proc.run(initial_artifacts={"x": 2}, allowed_populations=("train",), context=ctx, resume=True)
    assert r_same.stage_results[0].status == StageStatus.RECOVERED.value
    assert r_same.artifacts["y"] == 4

    # Changed input x=9 MUST raise STAGE_RECOVERY_MISMATCH (never silently return 4!)
    with pytest.raises(RecoveryError) as exc_diff:
        proc.run(initial_artifacts={"x": 9}, allowed_populations=("train",), context=ctx, resume=True)
    assert exc_diff.value.code == "STAGE_RECOVERY_MISMATCH"

    # Population restriction is enforced BEFORE restoring outputs!
    with pytest.raises(LeakageError) as exc_pop:
        proc.run(initial_artifacts={"x": 2}, allowed_populations=("validation",), context=ctx, resume=True)
    assert exc_pop.value.code == "DISALLOWED_POPULATION"

    # Corrupted receipt (missing recovery_record) raises CORRUPTED_STAGE_RECEIPT instead of silent replay
    receipt_path = tmp_path / "custom_id" / "dbl_proc_stage_dbl.json"
    raw = json.loads(receipt_path.read_text(encoding="utf-8"))
    raw["recovery_record"] = None
    receipt_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(RecoveryError) as exc_corrupt:
        proc.run(initial_artifacts={"x": 2}, allowed_populations=("train",), context=ctx, resume=True)
    assert exc_corrupt.value.code == "CORRUPTED_STAGE_RECEIPT"


def test_conditional_stage_rejects_recovery_when_inputs_change(tmp_path: Path) -> None:
    def _gate(st: ProcedureState) -> bool:
        return bool(st.require("score") > 0.5)

    _gate._lambdatrain_component_id = "score_gt_0.5:v1"  # type: ignore[attr-defined]

    store = LocalCheckpointStore(tmp_path / "cond_id")
    proc = LearningProcedure(
        [
            ConditionalStage(
                "gate",
                condition=_gate,
                required_inputs=("score",),
                commit_on_true=True,
                reject_on_false=True,
            )
        ],
        procedure_id="cond_proc",
    )
    ctx = ExecutionContext(operation_id="cond_proc", checkpoint_store=store)
    proc.run(initial_artifacts={"score": 0.9}, context=ctx)
    with pytest.raises(RecoveryError) as exc_cond:
        proc.run(initial_artifacts={"score": 0.1}, context=ctx, resume=True)
    assert exc_cond.value.code == "STAGE_RECOVERY_MISMATCH"


# ---------------------------------------------------------------------------
# 3. FitStage & TransferStage model_factory identity (unverified vs explicit)
# ---------------------------------------------------------------------------
def test_fit_stage_and_transfer_stage_reject_unverified_and_changed_factories(tmp_path: Path) -> None:
    def unannotated_factory(fill: float) -> Any:
        def make_model(_state: ProcedureState) -> nn.Module:
            m = nn.Linear(1, 1)
            with torch.no_grad():
                m.weight.fill_(fill)
                m.bias.zero_()
            return m

        return make_model

    def identified_factory(fill: float) -> Any:
        fn = unannotated_factory(fill)
        fn._lambdatrain_component_id = f"linear_1_1:fill={fill}"
        return fn

    store = LocalCheckpointStore(tmp_path / "factory_id")
    ds = TensorDataset(torch.randn(8, 1), torch.randn(8, 1))

    # Unannotated factory works for unmanaged training, rejected in strict recovery!
    ctx_u = ExecutionContext(operation_id="fac_unann", resources=ResourceGrant(accelerator="cpu"), checkpoint_store=store)
    p_u = LearningProcedure(
        [FitStage("fit", model_factory=unannotated_factory(0.0), train_data_key="d", objective=SupervisedObjective(nn.MSELoss()), config=TrainerConfig(max_epochs=1, batch_size=4))],
        procedure_id="fac_unann",
    )
    p_u.run(initial_artifacts={"d": ds}, context=ctx_u)
    with pytest.raises(RecoveryError) as exc_unann:
        p_u.run(initial_artifacts={"d": ds}, context=ctx_u, resume=True)
    assert exc_unann.value.code == "UNVERIFIED_CALLABLE_IDENTITY"

    # Explicitly identified factory recovers when identical and rejects when fill changes 0 -> 100!
    ctx = ExecutionContext(operation_id="fac_proc", resources=ResourceGrant(accelerator="cpu"), checkpoint_store=store)
    p0 = LearningProcedure(
        [FitStage("fit", model_factory=identified_factory(0.0), train_data_key="d", objective=SupervisedObjective(nn.MSELoss()), config=TrainerConfig(max_epochs=1, batch_size=4))],
        procedure_id="fac_proc",
    )
    p100 = LearningProcedure(
        [FitStage("fit", model_factory=identified_factory(100.0), train_data_key="d", objective=SupervisedObjective(nn.MSELoss()), config=TrainerConfig(max_epochs=1, batch_size=4))],
        procedure_id="fac_proc",
    )
    p0.run(initial_artifacts={"d": ds}, context=ctx)

    with pytest.raises(RecoveryError) as exc_fac:
        p100.run(initial_artifacts={"d": ds}, context=ctx, resume=True)
    assert exc_fac.value.code == "STAGE_RECOVERY_MISMATCH"

    r_ok = p0.run(initial_artifacts={"d": ds}, context=ctx, resume=True)
    assert r_ok.stage_results[0].status == StageStatus.RECOVERED.value

    # TransferStage target_model_factory identity check
    src = nn.Linear(1, 1)
    st_state = ProcedureState(artifacts={"src": src})
    t0 = TransferStage("tr", source_model_key="src", target_model_factory=identified_factory(0.0))
    t100 = TransferStage("tr", source_model_key="src", target_model_factory=identified_factory(100.0))
    assert t0.stage_fingerprint(st_state, strict=True) != t100.stage_fingerprint(st_state, strict=True)


# ---------------------------------------------------------------------------
# 4. Objective, private-attribute CustomLoss, nested unverified loss, and MetricSpec
# ---------------------------------------------------------------------------
def test_objective_private_attr_custom_loss_and_metric_spec_identity(tmp_path: Path) -> None:
    # Native PyTorch CrossEntropyLoss with different weight buffers -> canonically verified & distinct!
    o1 = SupervisedObjective(nn.CrossEntropyLoss(weight=torch.tensor([1.0, 2.0])))
    o2 = SupervisedObjective(nn.CrossEntropyLoss(weight=torch.tensor([2.0, 1.0])))
    fp1 = compute_objective_fingerprint(o1, strict=True)
    fp2 = compute_objective_fingerprint(o2, strict=True)
    assert fp1 != fp2 and not fp1.startswith("approx")

    # Custom loss with PRIVATE self._scale: MUST be approximate/unverified without explicit identity!
    class _PrivateScaleLoss(nn.Module):
        def __init__(self, scale: float) -> None:
            super().__init__()
            self._scale = scale

        def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
            return ((pred - target) ** 2).mean() * self._scale

    c_unann = SupervisedObjective(_PrivateScaleLoss(1.0))
    assert compute_objective_fingerprint(c_unann, strict=False).startswith("approx-objective:")
    with pytest.raises(RecoveryError) as exc_obj:
        compute_objective_fingerprint(c_unann, strict=True)
    assert exc_obj.value.code == "UNVERIFIED_OBJECTIVE_IDENTITY"

    # Nested unverified custom loss inside DeclarativeObjective propagates approximate status!
    decl_unann = DeclarativeObjective(
        terms=[BoundLossTerm("custom", _PrivateScaleLoss(1.0), {"pred": "outputs", "target": "batch.y"})]
    )
    assert compute_objective_fingerprint(decl_unann, strict=False).startswith("approx-objective:")
    with pytest.raises(RecoveryError) as exc_nested:
        compute_objective_fingerprint(decl_unann, strict=True)
    assert exc_nested.value.code == "UNVERIFIED_OBJECTIVE_IDENTITY"

    # Ordinary unmanaged training with _PrivateScaleLoss succeeds, but strict checkpoint resume rejects it!
    store = LocalCheckpointStore(tmp_path / "custom_loss_ckpt")
    ds = TensorDataset(torch.randn(8, 2), torch.randn(8, 1))
    cfg = TrainerConfig(max_epochs=1, batch_size=4, checkpointing=CheckpointConfig(save_latest=True, save_best=False))
    ctx = ExecutionContext(operation_id="closs", resources=ResourceGrant(accelerator="cpu"), checkpoint_store=store)
    r1 = Trainer(cfg).fit(model=nn.Linear(2, 1), train_data=ds, objective=c_unann, context=ctx)
    with pytest.raises(RecoveryError) as exc_ckpt:
        Trainer(cfg).fit(
            model=nn.Linear(2, 1),
            train_data=ds,
            objective=SupervisedObjective(_PrivateScaleLoss(9.0)),
            context=ctx,
            resume_from=r1.latest_checkpoint_id,
        )
    assert exc_ckpt.value.code == "UNVERIFIED_OBJECTIVE_IDENTITY"

    # With explicit lambdatrain_identity(), _PrivateScaleLoss(1.0) vs (9.0) are verified & distinct!
    class _IdentifiedScaleLoss(_PrivateScaleLoss):
        def lambdatrain_identity(self) -> str:
            return f"private_scale_loss:v1:scale={self._scale}"

    ci1 = SupervisedObjective(_IdentifiedScaleLoss(1.0))
    ci9 = SupervisedObjective(_IdentifiedScaleLoss(9.0))
    assert compute_objective_fingerprint(ci1, strict=True) != compute_objective_fingerprint(ci9, strict=True)

    # MetricSpec identity captures metric config & schedule, not just metric name!
    m1 = MetricSpec("f1", BinaryF1(threshold=0.5), schedule=MetricScheduleConfig(every_n_epochs=1))
    m2 = MetricSpec("f1", BinaryF1(threshold=0.7), schedule=MetricScheduleConfig(every_n_epochs=1))
    m3 = MetricSpec("f1", BinaryF1(threshold=0.5), schedule=MetricScheduleConfig(every_n_epochs=2))
    assert len(
        {
            compute_metric_spec_fingerprint(m1, strict=True),
            compute_metric_spec_fingerprint(m2, strict=True),
            compute_metric_spec_fingerprint(m3, strict=True),
        }
    ) == 3

    ev1 = EvaluateStage("ev", model_key="m", data_key="d", metrics=[m1])
    ev2 = EvaluateStage("ev", model_key="m", data_key="d", metrics=[m2])
    st = ProcedureState(artifacts={"m": nn.Linear(2, 1), "d": TensorDataset(torch.zeros(4, 2), torch.zeros(4))})
    assert ev1.stage_fingerprint(st, strict=True) != ev2.stage_fingerprint(st, strict=True)


# ---------------------------------------------------------------------------
# 5. Unknown nested objects & duck-typed state_dict objects never falsely verify
# ---------------------------------------------------------------------------
def test_unknown_nested_and_duck_typed_state_dict_objects_propagate_unverified() -> None:
    class _Opaque:
        def __init__(self, secret: int) -> None:
            self.secret = secret

        def __repr__(self) -> str:
            return "Opaque()"

    class _FakeStateDict:
        def __init__(self, hidden_cfg: int) -> None:
            self._hidden_cfg = hidden_cfg

        def state_dict(self) -> dict[str, Any]:
            return {"w": torch.zeros(2)}

    # Arbitrary duck-typed state_dict object MUST NOT be treated as verified!
    fake_id = compute_data_identity(_FakeStateDict(1))
    assert fake_id.verified is False and fake_id.kind == "approximate"
    assert compute_data_identity([_FakeStateDict(1)]).verified is False
    with pytest.raises(RecoveryError) as exc_fake:
        compute_data_fingerprint(_FakeStateDict(1), strict=True)
    assert exc_fake.value.code == "UNVERIFIED_DATA_IDENTITY"

    id_list = compute_data_identity([_Opaque(1)])
    assert id_list.verified is False
    assert id_list.kind == "approximate"
    assert id_list.fingerprint.startswith("approx:")

    id_dict = compute_data_identity({"nested": {"val": _Opaque(2)}})
    assert id_dict.verified is False

    obj_arr = np.array([_Opaque(1)], dtype=object)
    assert compute_data_identity(obj_arr).verified is False

    with pytest.raises(RecoveryError) as exc_unv:
        compute_data_fingerprint([_Opaque(1)], strict=True)
    assert exc_unv.value.code == "UNVERIFIED_DATA_IDENTITY"

    class _IdentifiedOpaque(_Opaque):
        def lambdatrain_identity(self) -> str:
            return f"secret:{self.secret}"

    assert compute_data_identity([_IdentifiedOpaque(1)]).verified is True
    assert compute_data_fingerprint([_IdentifiedOpaque(1)], strict=True) != compute_data_fingerprint(
        [_IdentifiedOpaque(2)], strict=True
    )


# ---------------------------------------------------------------------------
# 6. Deeply immutable PortableUnitDescriptor & populated CV/Nested CV specs
# ---------------------------------------------------------------------------
def test_portable_unit_descriptor_deep_immutability_and_populated_nested_cv_specs() -> None:
    cfg: dict[str, Any] = {"lr": 0.1, "nested": {"alpha": 1, "items": [1, 2]}}
    desc = PortableUnitDescriptor("u1", "inner_candidate", 7, ("a",), ("b",), config=cfg)
    orig_id = desc.spec_identity

    cfg["lr"] = 0.9
    cfg["nested"]["alpha"] = 99
    cfg["nested"]["items"].append(3)
    assert desc.config["lr"] == 0.1
    assert desc.config["nested"]["alpha"] == 1
    assert desc.config["nested"]["items"] == (1, 2)
    assert desc.spec_identity == orig_id

    with pytest.raises(TypeError):
        desc.config["lr"] = 0.5  # type: ignore[index]

    with pytest.raises(ContractError) as exc_np:
        PortableUnitDescriptor("u2", "cv_fold", 1, ("a",), ("b",), config={"bad": object()})
    assert exc_np.value.code == "NON_PORTABLE_UNIT_SPEC"

    with pytest.raises(ContractError) as exc_nan:
        PortableUnitDescriptor("u3", "cv_fold", 1, ("a",), ("b",), config={"x": float("nan")})
    assert exc_nan.value.code == "NON_PORTABLE_UNIT_SPEC"

    seen_descs: list[PortableUnitDescriptor] = []

    class _CapturingExecutor:
        def execute(self, units: list[ExecutableUnit]) -> list[UnitResult]:
            out = []
            for u in units:
                d = u.portable_descriptor()
                seen_descs.append(d)
                out.append(
                    UnitResult(
                        unit_id=u.unit_id,
                        status="completed",
                        value=u.fn(),
                        plan_identity=d.plan_identity,
                        candidate_id=d.candidate_id,
                        fold_index=d.fold_index,
                        seed=d.seed,
                        spec_identity=d.spec_identity,
                    )
                )
            return out

    members = [f"m{i}" for i in range(12)]
    strata = {m: i % 2 for i, m in enumerate(members)}
    plan = plan_folds(members, n_splits=2, strata=strata, seed=3)
    nested_cross_validate(
        plan,
        candidates=[CandidateSpec("c1", {"lr": 0.01}), CandidateSpec("c2", {"lr": 0.1})],
        selection_policy=CandidateSelectionPolicy(metric="acc", mode="max"),
        evaluate_inner_fold=lambda c, f, _s: ({m: 0 for m in f.eval}, {"acc": c.config["lr"]}),
        refit_and_evaluate_outer=lambda c, f, _s: ({m: 0 for m in f.eval}, {"acc": c.config["lr"]}),
        inner_n_splits=2,
        executor=_CapturingExecutor(),
    )
    assert len(seen_descs) == 4
    for d in seen_descs:
        assert "candidate" in d.config and "inner_n_splits" in d.config
        assert "outer_plan" in d.population_identities and "inner_plan" in d.population_identities
        assert d.expected_outputs == ("inner_score",)
