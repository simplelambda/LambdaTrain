# LambdaTrain

*Leer en Español: [README.es.md](README.es.md)*

**LambdaTrain** is an independent, general-purpose Python library for scientific machine learning, training, evaluation, and composable learning procedures within the SimpleLambda ecosystem.

- **Independent & Backend-Native**: Consumes native `torch.nn.Module` (PyTorch, Torchvision, `LambdaModels`, custom modules) and native scikit-learn compatible estimators directly—with zero mandatory `Model` inheritance and zero production dependencies on `LambdaModels` or `LambdaForge`.
- **Data-Agnostic & Multi-Domain**: Handles structured, hierarchical, ragged, graph, and multi-domain scientific data (`StructuredBatch`, `collate_domains`, `collate_graphs`, `DynamicBatchSampler`) with independent cross-domain index offsets and dotted-path bindings.
- **Scientifically Explicit**: NaN-safe masked losses with exact reduction denominators, reusable metrics with global/grouped aggregation and independent per-metric schedules, observation-driven early stopping (skipped metrics never decrement patience), immutable content-addressed `SplitPlan`s, leakage-guarded CV & nested CV, atomic SHA-256 checkpoints with numerically verified epoch-boundary recovery, and composable multi-stage `LearningProcedure`s (pretraining, transfer/freezing, JTT, iterative JTT).

## Installation

```bash
# Lightweight core (config, registry, schemas, NumPy metrics, splitting)
pip install -e .

# Optional capability groups
pip install -e ".[neural]"       # PyTorch native training backend
pip install -e ".[lightning]"    # PyTorch Lightning backend
pip install -e ".[classical]"    # Scikit-learn classical backend (no PyTorch)
pip install -e ".[evaluation]"   # SciPy MILP stratified group splitting
pip install -e ".[metrics]"      # TorchMetrics / sklearn metric adapters
pip install -e ".[dev]"          # Testing, linting, typing, packaging
```

## Quickstart

```python
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset
from lambdatrain import EarlyStoppingConfig, OptimizerConfig, Trainer, TrainerConfig
from lambdatrain.losses import CrossEntropyLoss
from lambdatrain.metrics import MulticlassAccuracy

X = torch.randn(120, 8)
y = (X[:, 0] + X[:, 1] > 0).long()
model = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 2))

cfg = TrainerConfig(
    max_epochs=10,
    batch_size=16,
    optimizer=OptimizerConfig(type="adamw", lr=1e-2),
    early_stopping=EarlyStoppingConfig(monitor="val.loss", mode="min", patience=3),
)
result = Trainer(cfg).fit(
    model=model,
    train_data=TensorDataset(X[:90], y[:90]),
    val_data=TensorDataset(X[90:], y[90:]),
    loss=CrossEntropyLoss(),
    metrics=[MulticlassAccuracy(num_classes=2, name="val.acc")],
)
print(result.stop_reason, result.final_scalars)
```

## Documentation & Examples

- [Architecture & ADRs](docs/ARCHITECTURE_AND_ADRS.md)
- [Public API & Compatibility Policy](docs/PUBLIC_API_AND_COMPATIBILITY.md)
- [LambdaForge Migration Matrix](docs/migration/MIGRATION_MATRIX.md)
- [Contributor & Agent Guide](AGENTS.md)
- Executable examples:
  - [`examples/basic_supervised.py`](examples/basic_supervised.py)
  - [`examples/multi_domain_scientific.py`](examples/multi_domain_scientific.py)
  - [`examples/classical_cv_without_torch.py`](examples/classical_cv_without_torch.py)
