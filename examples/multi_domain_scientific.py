"""Complex synthetic scientific example: multiple ragged domains, cross-domain relations, and shared metrics."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn

from lambdatrain import ExecutionContext, OptimizerConfig, ResourceGrant, Trainer, TrainerConfig
from lambdatrain.data import DomainRelation, collate_domains
from lambdatrain.losses import BinaryCrossEntropyWithLogitsLoss, MeanSquaredErrorLoss
from lambdatrain.metrics import BinaryAUROC, MetricSpec
from lambdatrain.objectives import BoundLossTerm, DeclarativeObjective


class MultiDomainScientificModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.surface_enc = nn.Linear(5, 8)
        self.atom_enc = nn.Linear(4, 8)
        self.surface_head = nn.Linear(8, 1)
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
        s2a_edges: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        hs = torch.relu(self.surface_enc(surface_x))
        ha = torch.relu(self.atom_enc(atom_x))
        if s2a_edges.shape[1] > 0:
            hs = hs.clone()
            hs.index_add_(0, s2a_edges[0], 0.1 * ha[s2a_edges[1]])
        n_b = surface_ptr.numel() - 1
        g = torch.stack(
            [torch.cat([hs[surface_owner == i].mean(0), ha[atom_owner == i].mean(0)]) for i in range(n_b)],
            dim=0,
        )
        return {
            "global_logits": self.global_head(g).squeeze(-1),
            "aux_pred": self.aux_head(g).squeeze(-1),
            "surface_logits": self.surface_head(hs).squeeze(-1),
            "atom_logits": self.atom_head(ha).squeeze(-1),
        }


def main() -> None:
    rng = np.random.default_rng(42)
    samples: list[dict[str, Any]] = []
    for i in range(12):
        ns, na = int(rng.integers(5, 10)), int(rng.integers(3, 8))
        sx = rng.normal(size=(ns, 5)).astype(np.float32)
        ax = rng.normal(size=(na, 4)).astype(np.float32)
        edges = np.vstack([rng.integers(0, ns, size=6), rng.integers(0, na, size=6)]).astype(np.int64)
        smask = rng.random(ns) > 0.2
        smask[0] = True
        samples.append(
            {
                "sample_id": f"mol_{i}",
                "sample": {
                    "global_y": torch.tensor(float(i % 2), dtype=torch.float32),
                    "aux_y": torch.tensor(float(sx.mean()), dtype=torch.float32),
                },
                "surface": {
                    "features": torch.from_numpy(sx),
                    "targets": torch.from_numpy((sx[:, 0] > 0).astype(np.float32)),
                    "mask": torch.from_numpy(smask),
                },
                "atoms": {
                    "features": torch.from_numpy(ax),
                    "targets": torch.from_numpy((ax[:, 0] > 0).astype(np.float32)),
                },
                "relations": {"surface_to_atom": {"edge_index": torch.from_numpy(edges)}},
            }
        )

    def collate(items: list[dict[str, Any]]) -> Any:
        return collate_domains(
            items,
            domains=("surface", "atoms"),
            relations=(DomainRelation("surface_to_atom", "surface", "atoms"),),
            sample_fields=("global_y", "aux_y"),
        )

    obj = DeclarativeObjective(
        model_inputs={
            "surface_x": "batch.surface.features",
            "surface_owner": "batch.surface.owner",
            "surface_ptr": "batch.surface.ptr",
            "atom_x": "batch.atoms.features",
            "atom_owner": "batch.atoms.owner",
            "s2a_edges": "batch.relations.surface_to_atom.edge_index",
        },
        terms=[
            BoundLossTerm("global", BinaryCrossEntropyWithLogitsLoss(), {"predictions": "outputs.global_logits", "targets": "batch.sample.global_y"}),
            BoundLossTerm("aux", MeanSquaredErrorLoss(), {"predictions": "outputs.aux_pred", "targets": "batch.sample.aux_y"}),
            BoundLossTerm("surface", BinaryCrossEntropyWithLogitsLoss(), {"predictions": "outputs.surface_logits", "targets": "batch.surface.targets", "mask": "batch.surface.mask"}),
            BoundLossTerm("atom", BinaryCrossEntropyWithLogitsLoss(), {"predictions": "outputs.atom_logits", "targets": "batch.atoms.targets"}),
        ],
    )
    metrics = [
        MetricSpec("sample.auroc", lambda: BinaryAUROC(), inputs={"predictions": "outputs.global_logits", "targets": "batch.sample.global_y"}),
        MetricSpec("surface.auroc", lambda: BinaryAUROC(), inputs={"predictions": "outputs.surface_logits", "targets": "batch.surface.targets", "mask": "batch.surface.mask"}),
        MetricSpec("atom.auroc", lambda: BinaryAUROC(), inputs={"predictions": "outputs.atom_logits", "targets": "batch.atoms.targets"}),
    ]
    res = Trainer(TrainerConfig(max_epochs=3, batch_size=4, optimizer=OptimizerConfig(lr=3e-2))).fit(
        model=MultiDomainScientificModel(),
        train_data=samples[:8],
        val_data=samples[8:],
        objective=obj,
        metrics=metrics,
        collate_fn=collate,
        context=ExecutionContext(resources=ResourceGrant(accelerator="cpu")),
    )
    print("Multi-domain validation scalars:", res.final_scalars)


if __name__ == "__main__":
    main()
