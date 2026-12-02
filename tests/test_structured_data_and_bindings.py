"""Phase 2 tests: bindings, SampleSchema, multi-domain collation, graphs, and dynamic batching."""

from __future__ import annotations

import numpy as np
import pytest

from lambdatrain.bindings import ModelInputBinding, invoke_model, resolve_path
from lambdatrain.core.errors import BindingError, ContractError
from lambdatrain.data import (
    DeterministicIndexSampler,
    DomainRelation,
    DynamicBatchSampler,
    FieldSpec,
    SamplerConfig,
    SampleSchema,
    collate_domains,
    collate_graphs,
    collate_samples,
)


def test_sample_schema_forbids_target_leakage_and_object_dtype() -> None:
    with pytest.raises(ContractError) as exc:
        FieldSpec(name="bad", dtype="object")
    assert exc.value.code == "OBJECT_DTYPE_FORBIDDEN"

    with pytest.raises(ContractError) as exc2:
        SampleSchema(
            fields=(
                FieldSpec(name="x", dtype="float32", role="input"),
                FieldSpec(name="y", dtype="int64", role="target"),
            ),
            model_inputs={"x": "x", "leak": "y"},
        )
    assert exc2.value.code == "LEAKAGE_BINDING_FORBIDDEN"


def test_collate_samples_padding_and_strict_stack() -> None:
    schema = SampleSchema(
        fields=(
            FieldSpec(name="seq", dtype="float32", shape=(None, 3), collate="pad"),
            FieldSpec(name="y", dtype="int64", shape=(), collate="stack", role="target"),
        )
    )
    s1 = {"seq": np.ones((2, 3), dtype=np.float32), "y": np.int64(1)}
    s2 = {"seq": np.full((4, 3), 2.0, dtype=np.float32), "y": np.int64(0)}
    batch = collate_samples([s1, s2], schema)
    assert batch["seq"].shape == (2, 4, 3)
    assert batch["masks"]["seq:padding"].tolist() == [
        [True, True, False, False],
        [True, True, True, True],
    ]

    strict_schema = SampleSchema(fields=(FieldSpec(name="seq", dtype="float32", collate="stack"),))
    with pytest.raises(ContractError) as exc:
        collate_samples([s1, s2], strict_schema)
    assert exc.value.code == "RAGGED_STACK_FORBIDDEN"


def test_collate_graphs_offsets_and_vector_axes() -> None:
    g1 = {
        "x": np.zeros((3, 4), dtype=np.float32),
        "vec": np.ones((3, 2, 3), dtype=np.float32),
        "edge_index": np.array([[0, 1], [1, 2]], dtype=np.int64),
    }
    g2 = {
        "x": np.ones((2, 4), dtype=np.float32),
        "vec": np.full((2, 2, 3), 2.0, dtype=np.float32),
        "edge_index": np.array([[0], [1]], dtype=np.int64),
    }
    batch = collate_graphs([g1, g2], node_fields=("x", "vec"))
    assert batch["x"].shape == (5, 4)
    assert batch["vec"].shape == (5, 2, 3)
    assert batch["ptr"].tolist() == [0, 3, 5]
    assert batch["batch"].tolist() == [0, 0, 0, 1, 1]
    assert batch["edge_index"].tolist() == [[0, 1, 3], [1, 2, 4]]


def test_collate_multiple_independent_domains_and_cross_domain_relations() -> None:
    s0 = {
        "sample_id": "prot_0",
        "sample": {"targets": np.float32(1.0)},
        "surface": {
            "features": np.zeros((3, 5), dtype=np.float32),
            "targets": np.array([1, 0, 1], dtype=np.float32),
        },
        "atoms": {
            "features": np.ones((2, 4), dtype=np.float32),
            "targets": np.array([0, 1], dtype=np.float32),
        },
        "relations": {
            "surface_to_atom": {"edge_index": np.array([[0, 2], [0, 1]], dtype=np.int64)},
        },
    }
    s1 = {
        "sample_id": "prot_1",
        "sample": {"targets": np.float32(0.0)},
        "surface": {
            "features": np.ones((2, 5), dtype=np.float32),
            "targets": np.array([0, 0], dtype=np.float32),
        },
        "atoms": {
            "features": np.full((4, 4), 2.0, dtype=np.float32),
            "targets": np.array([1, 1, 0, 0], dtype=np.float32),
        },
        "relations": {
            "surface_to_atom": {"edge_index": np.array([[1], [3]], dtype=np.int64)},
        },
    }
    batch = collate_domains(
        [s0, s1],
        domains=("surface", "atoms"),
        relations=(DomainRelation("surface_to_atom", "surface", "atoms"),),
        sample_fields=("targets",),
    )
    assert batch.sample_ids == ("prot_0", "prot_1")
    assert batch.surface.ptr.tolist() == [0, 3, 5]
    assert batch.atoms.ptr.tolist() == [0, 2, 6]
    # Source index offset by surface ptr (+3), target index offset by atoms ptr (+2)!
    assert batch.relations["surface_to_atom"].edge_index.tolist() == [[0, 2, 4], [0, 1, 5]]

    # Dotted-path bindings + structured model invocation
    assert resolve_path({"batch": batch}, "batch.surface.features").shape == (5, 5)
    assert resolve_path({"batch": batch}, "batch.atoms.owner").tolist() == [0, 0, 1, 1, 1, 1]

    captured = {}

    def dummy_model(*, surface_x, atom_x, s2a_edge_index):
        captured["shapes"] = (surface_x.shape, atom_x.shape, s2a_edge_index.shape)
        return {"ok": True}

    binding = ModelInputBinding.from_spec(
        {
            "surface_x": "batch.surface.features",
            "atom_x": "batch.atoms.features",
            "s2a_edge_index": "batch.relations.surface_to_atom.edge_index",
        }
    )
    out = invoke_model(dummy_model, batch, binding)
    assert out == {"ok": True}
    assert captured["shapes"] == ((5, 5), (6, 4), (2, 3))

    with pytest.raises(BindingError):
        resolve_path({"batch": batch}, "batch.nonexistent.field")


def test_dynamic_batch_sampler_and_deterministic_weighted_sampler() -> None:
    costs = [{"surf": 4, "atom": 2}, {"surf": 5, "atom": 3}, {"surf": 3, "atom": 4}, {"surf": 6, "atom": 1}]
    sampler1 = DynamicBatchSampler(costs, max_cost={"surf": 8, "atom": 5}, shuffle=True, seed=7)
    sampler2 = DynamicBatchSampler(costs, max_cost={"surf": 8, "atom": 5}, shuffle=True, seed=7)
    b1 = list(sampler1)
    b2 = list(sampler2)
    assert b1 == b2
    for batch_idxs in b1:
        assert sum(costs[i]["surf"] for i in batch_idxs) <= 8
        assert sum(costs[i]["atom"] for i in batch_idxs) <= 5

    with pytest.raises(ContractError) as exc:
        list(DynamicBatchSampler([{"surf": 20}], max_cost={"surf": 8}, oversized_policy="error"))
    assert exc.value.code == "OVERSIZED_SAMPLE"

    # Weighted sampler reproducibility
    ws1 = DeterministicIndexSampler(4, config=SamplerConfig(strategy="weighted", seed=11), weights=[1, 2, 3, 4])
    ws2 = DeterministicIndexSampler(4, config=SamplerConfig(strategy="weighted", seed=11), weights=[1, 2, 3, 4])
    assert list(ws1) == list(ws2)
