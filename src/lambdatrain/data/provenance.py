"""Verifiable scientific population identity and provenance for leakage prevention."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any

from lambdatrain.core.errors import ContractError, LeakageError

DEFAULT_PERMITTED_OPS: dict[str, tuple[str, ...]] = {
    "train": ("fit", "pretrain", "transform", "scan", "predict", "evaluate"),
    "inner_train": ("fit", "pretrain", "transform", "scan", "predict", "evaluate"),
    "outer_train": ("fit", "pretrain", "transform", "scan", "predict", "evaluate"),
    "external_pretrain": ("pretrain", "transform", "predict", "evaluate"),
    "unlabeled": ("pretrain", "transform", "predict", "evaluate"),
    "validation": ("evaluate", "predict"),
    "inner_validation": ("evaluate", "predict"),
    "test": ("evaluate", "predict"),
    "outer_eval": ("evaluate", "predict"),
}


def _compute_provenance_fingerprint(
    *,
    population: str,
    sample_ids: tuple[Any, ...],
    source_id: str | None,
    split_plan_identity: str | None,
    fold_index: int | None,
    repeat_index: int | None,
    parent_fingerprints: tuple[str, ...],
    permitted_operations: tuple[str, ...],
    protocol: str,
) -> str:
    payload = {
        "version": "pop-prov:2",
        "population": population,
        "sample_ids": [[type(x).__name__, x] for x in sample_ids],
        "source_id": source_id,
        "split_plan_identity": split_plan_identity,
        "fold_index": fold_index,
        "repeat_index": repeat_index,
        "parent_fingerprints": list(parent_fingerprints),
        "permitted_operations": sorted(set(permitted_operations)),
        "protocol": protocol,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:24]


@dataclass(frozen=True)
class PopulationProvenance:
    """Immutable scientific identity and permitted operation scope of a data population.

    The canonical ``fingerprint`` is always computed locally from population membership,
    split/fold metadata, protocol, and permitted operations. Caller-supplied external
    identifiers are stored separately in ``asserted_fingerprint`` and never replace the
    locally verified protocol fingerprint.
    """

    population: str
    sample_ids: tuple[Any, ...] = ()
    source_id: str | None = None
    split_plan_identity: str | None = None
    fold_index: int | None = None
    repeat_index: int | None = None
    parent_fingerprints: tuple[str, ...] = ()
    permitted_operations: tuple[str, ...] = ()
    protocol: str = "inductive"  # "inductive" | "transductive" | "external_pretrain"
    fingerprint: str = field(default="")
    asserted_fingerprint: str | None = field(default=None)

    def __post_init__(self) -> None:
        if not self.population or not self.population.strip():
            raise ContractError("PopulationProvenance.population must be non-empty")
        if self.protocol not in {"inductive", "transductive", "external_pretrain"}:
            raise ContractError(f"Unsupported protocol: {self.protocol!r}")
        if not self.permitted_operations:
            default_ops = DEFAULT_PERMITTED_OPS.get(self.population, ("evaluate", "predict"))
            if self.protocol == "transductive":
                default_ops = ("fit", "pretrain", "transform", "scan", "predict", "evaluate")
            object.__setattr__(self, "permitted_operations", default_ops)
        # Preserve any caller-provided fingerprint separately; always compute canonical local fingerprint
        if self.fingerprint and self.asserted_fingerprint is None:
            object.__setattr__(self, "asserted_fingerprint", self.fingerprint)
        fp = _compute_provenance_fingerprint(
            population=self.population,
            sample_ids=self.sample_ids,
            source_id=self.source_id,
            split_plan_identity=self.split_plan_identity,
            fold_index=self.fold_index,
            repeat_index=self.repeat_index,
            parent_fingerprints=self.parent_fingerprints,
            permitted_operations=self.permitted_operations,
            protocol=self.protocol,
        )
        object.__setattr__(self, "fingerprint", fp)

    def check_operation(self, operation: str, *, stage_id: str = "<stage>") -> None:
        """Verify that ``operation`` is permitted on this population under its protocol."""
        if operation not in self.permitted_operations:
            raise LeakageError(
                f"Operation {operation!r} in stage {stage_id!r} is forbidden on population "
                f"{self.population!r} (protocol={self.protocol!r}, permitted={self.permitted_operations})",
                code="PROVENANCE_LEAKAGE",
                details={
                    "stage_id": stage_id,
                    "operation": operation,
                    "population": self.population,
                    "protocol": self.protocol,
                },
            )


class ManagedPopulation:
    """Transparent wrapper attaching verifiable PopulationProvenance to any native data source.

    Validates sample membership length when ``sample_ids`` are declared, and preserves
    both population identity and underlying content identity.
    """

    def __init__(self, data: Any, provenance: PopulationProvenance) -> None:
        if provenance.sample_ids:
            try:
                data_len = len(data)
            except TypeError:
                data_len = None
            if data_len is not None and data_len != len(provenance.sample_ids):
                raise ContractError(
                    f"ManagedPopulation sample_ids length ({len(provenance.sample_ids)}) != data length ({data_len})",
                    code="POPULATION_LENGTH_MISMATCH",
                )
            if hasattr(data, "sample_ids"):
                actual_ids = tuple(data.sample_ids)
                if actual_ids and actual_ids != tuple(provenance.sample_ids):
                    raise ContractError(
                        "ManagedPopulation declared sample_ids do not match underlying data.sample_ids",
                        code="POPULATION_MEMBERSHIP_MISMATCH",
                    )
        self.data = data
        self.provenance = provenance

    @property
    def sample_ids(self) -> tuple[Any, ...]:
        if self.provenance.sample_ids:
            return self.provenance.sample_ids
        if hasattr(self.data, "sample_ids"):
            return tuple(self.data.sample_ids)
        return ()

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: Any) -> Any:
        return self.data[idx]

    def __iter__(self) -> Iterator[Any]:
        return iter(self.data)


def extract_provenance(obj: Any) -> PopulationProvenance | None:
    """Return attached PopulationProvenance if present on a data source or wrapper."""
    if isinstance(obj, ManagedPopulation):
        return obj.provenance
    prov = getattr(obj, "provenance", None)
    return prov if isinstance(prov, PopulationProvenance) else None


def validate_population_access(
    data: Any,
    *,
    operation: str,
    stage_id: str,
    declared_population: str | None = None,
    allowed_populations: Sequence[str] | frozenset[str] | None = None,
) -> PopulationProvenance | None:
    """Validate actual artifact provenance rather than trusting a stage's declared population label."""
    prov = extract_provenance(data)
    if prov is None:
        return None
    prov.check_operation(operation, stage_id=stage_id)
    if allowed_populations is not None and prov.population not in allowed_populations:
        raise LeakageError(
            f"Stage {stage_id!r} consumed artifact from disallowed population {prov.population!r} "
            f"(allowed: {sorted(allowed_populations)})",
            code="PROVENANCE_LEAKAGE",
        )
    if declared_population is not None and declared_population != prov.population:
        # Allow compatible train-family aliases only when operation is explicitly permitted
        train_family = {"train", "inner_train", "outer_train"}
        val_family = {"validation", "inner_validation"}
        if not (
            (declared_population in train_family and prov.population in train_family)
            or (declared_population in val_family and prov.population in val_family)
        ):
            raise LeakageError(
                f"Stage {stage_id!r} declared population={declared_population!r} but consumed artifact "
                f"with actual provenance population={prov.population!r}",
                code="POPULATION_ROLE_MISMATCH",
            )
    return prov
