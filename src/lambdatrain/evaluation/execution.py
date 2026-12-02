"""Portable execution descriptors, local executor, and verified identity-based result association."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from lambdatrain.core.errors import ContractError


def _freeze_portable_value(value: Any, path: str = "root") -> Any:
    """Defensively copy and deeply freeze JSON-portable values; reject non-portable objects."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ContractError(
                f"Non-finite float {value!r} at {path} is not allowed in PortableUnitDescriptor",
                code="NON_PORTABLE_UNIT_SPEC",
            )
        return value
    if isinstance(value, Mapping):
        frozen: dict[str, Any] = {}
        for k, v in value.items():
            if not isinstance(k, str):
                raise ContractError(
                    f"PortableUnitDescriptor mapping key at {path} must be str, got {type(k).__name__}",
                    code="NON_PORTABLE_UNIT_SPEC",
                )
            frozen[k] = _freeze_portable_value(v, f"{path}.{k}")
        return MappingProxyType(frozen)
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_portable_value(v, f"{path}[{i}]") for i, v in enumerate(value))
    raise ContractError(
        f"Non-portable value of type {type(value).__name__!r} at {path} cannot be placed in PortableUnitDescriptor",
        code="NON_PORTABLE_UNIT_SPEC",
    )


def _thaw_portable_value(value: Any) -> Any:
    """Convert deeply frozen MappingProxyType/tuple trees back to plain JSON-serializable dicts/lists."""
    if isinstance(value, Mapping):
        return {k: _thaw_portable_value(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return [_thaw_portable_value(v) for v in value]
    return value


def _compute_unit_spec_identity(desc: PortableUnitDescriptor) -> str:
    payload = {
        "version": "unit-spec:1",
        "unit_id": desc.unit_id,
        "kind": desc.kind,
        "seed": desc.seed,
        "train_members": [[type(x).__name__, x] for x in desc.train_members],
        "eval_members": [[type(x).__name__, x] for x in desc.eval_members],
        "plan_identity": desc.plan_identity,
        "fold_index": desc.fold_index,
        "repeat_index": desc.repeat_index,
        "candidate_id": desc.candidate_id,
        "procedure_id": desc.procedure_id,
        "config": _thaw_portable_value(desc.config),
        "dependencies": list(desc.dependencies),
        "input_artifacts": _thaw_portable_value(desc.input_artifacts),
        "population_identities": _thaw_portable_value(desc.population_identities),
        "expected_outputs": list(desc.expected_outputs),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return f"unit-spec:1:{hashlib.sha256(raw).hexdigest()[:24]}"


@dataclass(frozen=True)
class PortableUnitDescriptor:
    """Deeply immutable, JSON-serializable, closure-free descriptor for a managed execution unit."""

    unit_id: str
    kind: str  # "cv_fold" | "inner_candidate" | "outer_refit" | "stage"
    seed: int
    train_members: tuple[Any, ...]
    eval_members: tuple[Any, ...]
    plan_identity: str | None = None
    fold_index: int | None = None
    repeat_index: int = 0
    candidate_id: str | None = None
    procedure_id: str | None = None
    config: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    dependencies: tuple[str, ...] = ()
    input_artifacts: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))
    population_identities: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))
    expected_outputs: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    spec_identity: str = field(default="")

    def __post_init__(self) -> None:
        # Defensively copy and deeply freeze all container fields so external mutation is impossible!
        object.__setattr__(self, "train_members", _freeze_portable_value(tuple(self.train_members), "train_members"))
        object.__setattr__(self, "eval_members", _freeze_portable_value(tuple(self.eval_members), "eval_members"))
        object.__setattr__(self, "dependencies", tuple(str(x) for x in self.dependencies))
        object.__setattr__(self, "expected_outputs", tuple(str(x) for x in self.expected_outputs))
        object.__setattr__(self, "config", _freeze_portable_value(dict(self.config), "config"))
        object.__setattr__(self, "input_artifacts", _freeze_portable_value(dict(self.input_artifacts), "input_artifacts"))
        object.__setattr__(
            self,
            "population_identities",
            _freeze_portable_value(dict(self.population_identities), "population_identities"),
        )
        object.__setattr__(self, "metadata", _freeze_portable_value(dict(self.metadata), "metadata"))

        computed = _compute_unit_spec_identity(self)
        if self.spec_identity and self.spec_identity != computed:
            raise ContractError(
                f"PortableUnitDescriptor {self.unit_id!r} spec_identity mismatch: "
                f"declared {self.spec_identity!r} != computed {computed!r}",
                code="INCOMPATIBLE_UNIT_SPEC",
            )
        object.__setattr__(self, "spec_identity", computed)

    def to_dict(self) -> dict[str, Any]:
        return {
            "unit_id": self.unit_id,
            "kind": self.kind,
            "seed": self.seed,
            "train_members": _thaw_portable_value(self.train_members),
            "eval_members": _thaw_portable_value(self.eval_members),
            "plan_identity": self.plan_identity,
            "fold_index": self.fold_index,
            "repeat_index": self.repeat_index,
            "candidate_id": self.candidate_id,
            "procedure_id": self.procedure_id,
            "config": _thaw_portable_value(self.config),
            "dependencies": list(self.dependencies),
            "input_artifacts": _thaw_portable_value(self.input_artifacts),
            "population_identities": _thaw_portable_value(self.population_identities),
            "expected_outputs": list(self.expected_outputs),
            "metadata": _thaw_portable_value(self.metadata),
            "spec_identity": self.spec_identity,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PortableUnitDescriptor:
        return cls(
            unit_id=str(data["unit_id"]),
            kind=str(data["kind"]),
            seed=int(data["seed"]),
            train_members=tuple(data.get("train_members", ())),
            eval_members=tuple(data.get("eval_members", ())),
            plan_identity=data.get("plan_identity"),
            fold_index=data.get("fold_index"),
            repeat_index=int(data.get("repeat_index", 0)),
            candidate_id=data.get("candidate_id"),
            procedure_id=data.get("procedure_id"),
            config=dict(data.get("config", {})),
            dependencies=tuple(data.get("dependencies", ())),
            input_artifacts=dict(data.get("input_artifacts", {})),
            population_identities=dict(data.get("population_identities", {})),
            expected_outputs=tuple(data.get("expected_outputs", ())),
            metadata=dict(data.get("metadata", {})),
            spec_identity=str(data.get("spec_identity", "")),
        )


@dataclass(frozen=True)
class ExecutableUnit:
    """Local executable wrapper pairing a PortableUnitDescriptor with a local callable."""

    unit_id: str
    kind: str  # "cv_fold" | "inner_candidate" | "outer_refit" | "stage"
    seed: int
    train_members: tuple[Any, ...]
    eval_members: tuple[Any, ...]
    fn: Callable[[], Any] = field(repr=False)
    dependencies: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)
    descriptor: PortableUnitDescriptor | None = None

    def portable_descriptor(self) -> PortableUnitDescriptor:
        if self.descriptor is not None:
            return self.descriptor
        return PortableUnitDescriptor(
            unit_id=self.unit_id,
            kind=self.kind,
            seed=self.seed,
            train_members=self.train_members,
            eval_members=self.eval_members,
            plan_identity=self.metadata.get("plan_identity"),
            fold_index=self.metadata.get("fold_index", self.metadata.get("outer_fold")),
            repeat_index=int(self.metadata.get("repeat", 0)),
            candidate_id=self.metadata.get("candidate_id"),
            dependencies=self.dependencies,
            metadata=dict(self.metadata),
        )


@dataclass(frozen=True)
class UnitResult:
    """Typed outcome returned by a LocalExecutor or external execution adapter."""

    unit_id: str
    status: str  # "completed" | "failed"
    value: Any = None
    error: str | None = None
    plan_identity: str | None = None
    candidate_id: str | None = None
    fold_index: int | None = None
    seed: int | None = None
    spec_identity: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def associate_unit_results(
    units: Sequence[ExecutableUnit],
    results: Sequence[UnitResult],
    *,
    allow_partial: bool = False,
    require_identities: bool = False,
) -> dict[str, UnitResult]:
    """Associate external executor results strictly by verified unit_id (never list position).

    When ``require_identities=True``, returned UnitResults MUST carry matching
    ``plan_identity``, ``fold_index``, ``seed``, and ``candidate_id`` whenever defined
    on the unit's PortableUnitDescriptor (missing identity fields are rejected).
    """
    expected = {u.unit_id: u for u in units}
    associated: dict[str, UnitResult] = {}

    for res in results:
        uid = res.unit_id
        if uid not in expected:
            raise ContractError(
                f"External executor returned unexpected unit_id {uid!r}",
                code="UNEXPECTED_UNIT_RESULT",
            )
        if uid in associated:
            raise ContractError(
                f"External executor returned duplicate result for unit_id {uid!r}",
                code="DUPLICATE_UNIT_RESULT",
            )
        unit = expected[uid]
        desc = unit.portable_descriptor()
        if require_identities:
            if desc.plan_identity is not None and res.plan_identity is None:
                raise ContractError(f"UnitResult {uid!r} missing required plan_identity", code="MISSING_UNIT_IDENTITY")
            if desc.candidate_id is not None and res.candidate_id is None:
                raise ContractError(f"UnitResult {uid!r} missing required candidate_id", code="MISSING_UNIT_IDENTITY")
            if desc.fold_index is not None and res.fold_index is None:
                raise ContractError(f"UnitResult {uid!r} missing required fold_index", code="MISSING_UNIT_IDENTITY")
            if res.seed is None:
                raise ContractError(f"UnitResult {uid!r} missing required seed", code="MISSING_UNIT_IDENTITY")
            if res.spec_identity is None:
                raise ContractError(f"UnitResult {uid!r} missing required spec_identity", code="MISSING_UNIT_IDENTITY")

        if res.spec_identity is not None and res.spec_identity != desc.spec_identity:
            raise ContractError(
                f"UnitResult {uid!r} spec_identity {res.spec_identity!r} != expected {desc.spec_identity!r}",
                code="INCOMPATIBLE_UNIT_RESULT",
            )

        if res.plan_identity is not None and desc.plan_identity is not None and res.plan_identity != desc.plan_identity:
            raise ContractError(
                f"UnitResult {uid!r} plan_identity {res.plan_identity!r} != expected {desc.plan_identity!r}",
                code="INCOMPATIBLE_UNIT_RESULT",
            )
        if res.candidate_id is not None and desc.candidate_id is not None and res.candidate_id != desc.candidate_id:
            raise ContractError(
                f"UnitResult {uid!r} candidate_id {res.candidate_id!r} != expected {desc.candidate_id!r}",
                code="INCOMPATIBLE_UNIT_RESULT",
            )
        if res.fold_index is not None and desc.fold_index is not None and res.fold_index != desc.fold_index:
            raise ContractError(
                f"UnitResult {uid!r} fold_index {res.fold_index!r} != expected {desc.fold_index!r}",
                code="INCOMPATIBLE_UNIT_RESULT",
            )
        if res.seed is not None and res.seed != desc.seed:
            raise ContractError(
                f"UnitResult {uid!r} seed {res.seed!r} != expected {desc.seed!r}",
                code="INCOMPATIBLE_UNIT_RESULT",
            )
        associated[uid] = res

    if not allow_partial:
        missing = [uid for uid in expected if uid not in associated]
        if missing:
            raise ContractError(
                f"External executor omitted required unit results: {missing}",
                code="MISSING_UNIT_RESULT",
            )
    return associated


class LocalExecutor:
    """Default local synchronous executor for ExecutableUnit collections."""

    def execute(self, units: Sequence[ExecutableUnit]) -> list[UnitResult]:
        results: list[UnitResult] = []
        for unit in units:
            desc = unit.portable_descriptor()
            try:
                val = unit.fn()
                results.append(
                    UnitResult(
                        unit_id=unit.unit_id,
                        status="completed",
                        value=val,
                        plan_identity=desc.plan_identity,
                        candidate_id=desc.candidate_id,
                        fold_index=desc.fold_index,
                        seed=desc.seed,
                        spec_identity=desc.spec_identity,
                    )
                )
            except Exception as exc:
                results.append(
                    UnitResult(
                        unit_id=unit.unit_id,
                        status="failed",
                        error=f"{type(exc).__name__}: {exc}",
                        plan_identity=desc.plan_identity,
                        candidate_id=desc.candidate_id,
                        fold_index=desc.fold_index,
                        seed=desc.seed,
                        spec_identity=desc.spec_identity,
                    )
                )
        return results
