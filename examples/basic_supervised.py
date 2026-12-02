"""Concise ordinary supervised training with a native PyTorch model."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset

from lambdatrain import (
    EarlyStoppingConfig,
    ExecutionContext,
    OptimizerConfig,
    ResourceGrant,
    Trainer,
    TrainerConfig,
)
from lambdatrain.losses import CrossEntropyLoss
from lambdatrain.metrics import MulticlassAccuracy


def main() -> None:
    torch.manual_seed(0)
    X = torch.randn(120, 8)
    y = (X[:, 0] + X[:, 1] > 0).long()

    model = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 2))
    cfg = TrainerConfig(
        max_epochs=8,
        batch_size=16,
        seed=0,
        optimizer=OptimizerConfig(type="adamw", lr=2e-2),
        early_stopping=EarlyStoppingConfig(monitor="val.loss", mode="min", patience=3),
    )
    res = Trainer(cfg).fit(
        model=model,
        train_data=TensorDataset(X[:90], y[:90]),
        val_data=TensorDataset(X[90:], y[90:]),
        loss=CrossEntropyLoss(),
        metrics=[MulticlassAccuracy(num_classes=2, name="val.acc")],
        context=ExecutionContext(resources=ResourceGrant(accelerator="cpu")),
    )
    print(f"Completed {res.completed_epochs} epochs | stop_reason={res.stop_reason.value} | scalars={res.final_scalars}")


if __name__ == "__main__":
    main()
