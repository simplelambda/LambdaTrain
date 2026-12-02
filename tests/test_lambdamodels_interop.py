"""Scenario R: Dedicated LambdaModels interoperability tests + zero production coupling check."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import TensorDataset

from lambdatrain.checkpointing import transfer_state_dict
from lambdatrain.config import OptimizerConfig, TrainerConfig
from lambdatrain.core import BackendKind, ExecutionContext, ResourceGrant
from lambdatrain.losses import (
    CrossEntropyLoss,
    MeanSquaredErrorLoss,
)
from lambdatrain.metrics import MAE, BinaryAccuracy, MetricSpec, MulticlassAccuracy
from lambdatrain.objectives import BoundLossTerm, DeclarativeObjective
from lambdatrain.trainers import Trainer


def test_zero_production_imports_of_lambdamodels_or_lambdaforge() -> None:
    """Verify no file under src/lambdatrain/ imports lambdamodels or lambdaforge."""
    src_root = Path(__file__).resolve().parents[1] / "src" / "lambdatrain"
    forbidden = {"lambdamodels", "lambdaforge"}
    violations: list[str] = []
    for py_file in src_root.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] in forbidden:
                        violations.append(f"{py_file}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module.split(".")[0] in forbidden:
                    violations.append(f"{py_file}: from {node.module}")
    assert not violations, f"Forbidden upstream imports found: {violations}"


@pytest.mark.interop
def test_scenario_r_lambdamodels_native_interoperability() -> None:
    lm_models = pytest.importorskip("lambdamodels.models")
    lm_transfer = pytest.importorskip("lambdamodels.persistence")

    torch.manual_seed(0)
    X = torch.randn(32, 16)
    y_cls = torch.randint(0, 3, (32,))
    y_reg = torch.randn(32, 1)

    # 1. Dense MLP trained natively as torch.nn.Module
    mlp = lm_models.MLP(in_features=16, out_features=3, hidden=[24, 12])
    ds_cls = TensorDataset(X, y_cls)
    res_mlp = Trainer(TrainerConfig(max_epochs=2, batch_size=16, optimizer=OptimizerConfig(lr=1e-2))).fit(
        model=mlp,
        train_data=ds_cls,
        val_data=ds_cls,
        loss=CrossEntropyLoss(),
        metrics=[MulticlassAccuracy(num_classes=3, name="val.acc")],
        context=ExecutionContext(resources=ResourceGrant(accelerator="cpu")),
    )
    assert res_mlp.backend == BackendKind.TORCH
    assert "val.acc" in res_mlp.final_scalars

    # 2. EncoderHeadModel + LambdaModels transfer_weights via public adapter extension point
    pre_model = lm_models.EncoderHeadModel(
        encoder=lm_models.MLP(in_features=16, out_features=8, hidden=[12]),
        head=lm_models.ReconstructionHead(8, 16),
    )
    ft_model = lm_models.EncoderHeadModel(
        encoder=lm_models.MLP(in_features=16, out_features=8, hidden=[12]),
        head=lm_models.ClassificationHead(8, num_classes=3),
    )
    report = transfer_state_dict(
        pre_model,
        ft_model,
        adapter=lambda s, t: lm_transfer.transfer_weights(s, t, include=("encoder.*",)),
    )
    assert len(report.transferred_keys) > 0

    # 3. MultiTaskModel with dict outputs
    mt_model = lm_models.MultiTaskModel(
        backbone=lm_models.MLP(in_features=16, out_features=8, hidden=[12]),
        heads={"cls": lm_models.ClassificationHead(8, 3), "reg": lm_models.RegressionHead(8, 1)},
    )
    ds_mt = [{"x": X[i], "y_cls": y_cls[i], "y_reg": y_reg[i]} for i in range(32)]
    mt_obj = DeclarativeObjective(
        model_inputs="batch.x",
        terms=[
            BoundLossTerm("cls", CrossEntropyLoss(), {"predictions": "outputs.cls", "targets": "batch.y_cls"}),
            BoundLossTerm("reg", MeanSquaredErrorLoss(), {"predictions": "outputs.reg", "targets": "batch.y_reg"}),
        ],
    )
    res_mt = Trainer(TrainerConfig(max_epochs=2, batch_size=16)).fit(
        model=mt_model,
        train_data=ds_mt,
        val_data=ds_mt,
        objective=mt_obj,
        metrics=[MetricSpec("val.mae", lambda: MAE(), inputs={"predictions": "outputs.reg", "targets": "batch.y_reg"})],
        context=ExecutionContext(resources=ResourceGrant(accelerator="cpu")),
    )
    assert "val.mae" in res_mt.final_scalars

    # 4. Classical SklearnEstimator from LambdaModels trained via ClassicalTrainingBackend
    rng = np.random.default_rng(0)
    Xc = rng.normal(size=(40, 6))
    yc = (Xc[:, 0] > 0).astype(np.int64)
    rf = lm_models.SklearnEstimator("random_forest_classifier", {"n_estimators": 10}, seed=0)
    res_rf = Trainer(TrainerConfig(backend="classical")).fit(
        model=rf,
        train_data=(Xc[:30], yc[:30]),
        val_data=(Xc[30:], yc[30:]),
        metrics=[MetricSpec("val.acc", lambda: BinaryAccuracy(from_logits=False), inputs={"predictions": "outputs.predictions", "targets": "targets"})],
    )
    assert res_rf.backend == BackendKind.CLASSICAL
    assert "val.acc" in res_rf.final_scalars
