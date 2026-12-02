"""Phases 4 & 5 tests: Trainer, Evaluator, Predictor, Lightning, Classical, Checkpoints, Telemetry."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from torch.utils.data import TensorDataset

from lambdatrain.checkpointing import LocalCheckpointStore
from lambdatrain.config import CheckpointConfig, EarlyStoppingConfig, OptimizerConfig, TrainerConfig
from lambdatrain.core import (
    BackendKind,
    CancellationToken,
    ExecutionContext,
    ResourceGrant,
    StopReason,
)
from lambdatrain.losses import CrossEntropyLoss
from lambdatrain.metrics import BinaryAccuracy, MetricSpec, MulticlassAccuracy
from lambdatrain.telemetry import EventKind, InMemoryTelemetrySink
from lambdatrain.trainers import Evaluator, Predictor, Trainer


def _make_classification_data(n: int = 80, seed: int = 0) -> tuple[TensorDataset, TensorDataset]:
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(n, 8, generator=g)
    w = torch.randn(8, 3, generator=g)
    y = (X @ w).argmax(dim=-1)
    return TensorDataset(X[:60], y[:60]), TensorDataset(X[60:], y[60:])


def test_ordinary_supervised_training_evaluation_and_streaming_prediction() -> None:
    train_ds, val_ds = _make_classification_data()
    model = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 3))
    sink = InMemoryTelemetrySink()

    cfg = TrainerConfig(
        max_epochs=6,
        batch_size=16,
        seed=42,
        optimizer=OptimizerConfig(type="adamw", lr=5e-2),
        early_stopping=EarlyStoppingConfig(monitor="val.loss", mode="min", patience=4),
    )
    ctx = ExecutionContext(operation_id="sup_test", resources=ResourceGrant(accelerator="cpu", max_cpu_threads=2), telemetry=sink)
    res = Trainer(cfg).fit(
        model=model,
        train_data=train_ds,
        val_data=val_ds,
        loss=CrossEntropyLoss(),
        metrics=[MulticlassAccuracy(num_classes=3, name="val.acc")],
        context=ctx,
    )
    assert res.backend == BackendKind.TORCH
    assert res.completed_epochs >= 1
    assert "val.acc" in res.final_scalars
    assert len(sink.by_kind(EventKind.FIT_STARTED)) == 1
    assert len(sink.by_kind(EventKind.FIT_COMPLETED)) == 1

    # Evaluator preserves mixed module modes
    model[0].train(True)
    model[2].train(False)
    ev = Evaluator(cfg).evaluate(
        model=model,
        data=val_ds,
        metrics=[MulticlassAccuracy(num_classes=3, name="test.acc")],
        context=ctx,
    )
    assert model[0].training is True
    assert model[2].training is False
    assert ev.num_samples == 20
    assert "test.acc" in ev.scalars

    # Predictor streaming sink
    streamed_batches = []
    pred = Predictor(cfg).predict(
        model=model,
        data=val_ds,
        context=ctx,
        sink=lambda out, ids, batch: streamed_batches.append(out.shape[0]),
    )
    assert pred.streamed is True
    assert sum(streamed_batches) == 20


def test_lightning_backend_fit() -> None:
    pytest.importorskip("lightning")
    train_ds, val_ds = _make_classification_data()
    model = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 3))
    cfg = TrainerConfig(
        backend="lightning",
        max_epochs=3,
        batch_size=16,
        seed=7,
        optimizer=OptimizerConfig(type="adam", lr=1e-2),
    )
    ctx = ExecutionContext(resources=ResourceGrant(accelerator="cpu"))
    res = Trainer(cfg).fit(
        model=model,
        train_data=train_ds,
        val_data=val_ds,
        loss=CrossEntropyLoss(),
        metrics=[MulticlassAccuracy(num_classes=3, name="val.acc")],
        context=ctx,
    )
    assert res.backend == BackendKind.LIGHTNING
    assert res.completed_epochs == 3
    assert "val.acc" in res.final_scalars


def test_classical_estimator_backend() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 4))
    y = (X[:, 0] + X[:, 1] > 0).astype(np.int64)
    clf = LogisticRegression(random_state=0)
    cfg = TrainerConfig(backend="classical", seed=0)
    res = Trainer(cfg).fit(
        model=clf,
        train_data=(X[:40], y[:40]),
        val_data=(X[40:], y[40:]),
        metrics=[
            MetricSpec(
                "val.acc",
                lambda: BinaryAccuracy(from_logits=False),
                inputs={"predictions": "outputs.predictions", "targets": "targets"},
            )
        ],
    )
    assert res.backend == BackendKind.CLASSICAL
    assert res.final_scalars["val.acc"] > 0.7
    pred = Predictor(cfg).predict(model=clf, data=(X[40:], None), use_proba=True)
    assert pred.predictions.shape == (20, 2)


def test_exact_epoch_boundary_checkpoint_recovery(tmp_path: Path) -> None:
    train_ds, val_ds = _make_classification_data(seed=5)
    base_cfg = TrainerConfig(
        max_epochs=6,
        batch_size=15,
        seed=99,
        optimizer=OptimizerConfig(type="sgd", lr=0.05),
        checkpointing=CheckpointConfig(save_latest=True, save_best=True, monitor="val.loss", mode="min"),
    )

    # Uninterrupted 6 epochs
    torch.manual_seed(1234)
    m_full = nn.Sequential(nn.Linear(8, 12), nn.ReLU(), nn.Linear(12, 3))
    init_state = {k: v.clone() for k, v in m_full.state_dict().items()}
    ctx_full = ExecutionContext(operation_id="full", resources=ResourceGrant(accelerator="cpu"))
    Trainer(base_cfg).fit(model=m_full, train_data=train_ds, val_data=val_ds, loss=CrossEntropyLoss(), context=ctx_full)

    # Interrupted at epoch 3, then resumed to epoch 6
    store = LocalCheckpointStore(tmp_path / "ckpts")
    cfg_part1 = TrainerConfig(
        max_epochs=3,
        batch_size=15,
        seed=99,
        optimizer=OptimizerConfig(type="sgd", lr=0.05),
        checkpointing=CheckpointConfig(save_latest=True, save_best=True, monitor="val.loss", mode="min"),
    )
    m_resumed = nn.Sequential(nn.Linear(8, 12), nn.ReLU(), nn.Linear(12, 3))
    m_resumed.load_state_dict(init_state)
    ctx_p1 = ExecutionContext(operation_id="resumable", resources=ResourceGrant(accelerator="cpu"), checkpoint_store=store)
    res_p1 = Trainer(cfg_part1).fit(model=m_resumed, train_data=train_ds, val_data=val_ds, loss=CrossEntropyLoss(), context=ctx_p1)
    assert res_p1.completed_epochs == 3
    assert res_p1.latest_checkpoint_id is not None

    # Resume with same max_epochs=6 (override config_id check by using same checkpoint store and matching config? Note: max_epochs differs in cfg_part1 vs base_cfg, so load directly or test with cancellation!)
    # Actually let's test the exact real-world resume pattern: same TrainerConfig(max_epochs=6) cancelled after epoch 3!
    cancel = CancellationToken()
    sink = InMemoryTelemetrySink()
    m_cancel = nn.Sequential(nn.Linear(8, 12), nn.ReLU(), nn.Linear(12, 3))
    m_cancel.load_state_dict(init_state)

    class _CancelAtEpoch3:
        def emit(self, ev) -> None:
            sink.emit(ev)
            if ev.kind == EventKind.EPOCH_COMPLETED and ev.epoch == 3:
                cancel.cancel("test_interrupt")

    ctx_c1 = ExecutionContext(
        operation_id="run_c",
        resources=ResourceGrant(accelerator="cpu"),
        checkpoint_store=store,
        cancellation=cancel,
        telemetry=_CancelAtEpoch3(),
    )
    res_c1 = Trainer(base_cfg).fit(model=m_cancel, train_data=train_ds, val_data=val_ds, loss=CrossEntropyLoss(), context=ctx_c1)
    assert res_c1.stop_reason == StopReason.EXTERNAL_STOP
    assert res_c1.completed_epochs == 3
    assert res_c1.latest_checkpoint_id == "run_c_latest"

    # Resume from epoch 3 -> 6 into a fresh model instance
    m_c2 = nn.Sequential(nn.Linear(8, 12), nn.ReLU(), nn.Linear(12, 3))
    ctx_c2 = ExecutionContext(operation_id="run_c", resources=ResourceGrant(accelerator="cpu"), checkpoint_store=store)
    res_c2 = Trainer(base_cfg).fit(
        model=m_c2,
        train_data=train_ds,
        val_data=val_ds,
        loss=CrossEntropyLoss(),
        context=ctx_c2,
        resume_from=res_c1.latest_checkpoint_id,
    )
    assert res_c2.completed_epochs == 6
    assert res_c2.stop_reason == StopReason.COMPLETED_BUDGET
    # Weights must match uninterrupted training closely (exact on CPU deterministic)
    for k in m_full.state_dict():
        assert torch.allclose(m_full.state_dict()[k], m_c2.state_dict()[k], atol=1e-6), f"Mismatch in {k}"
