"""Structured sample schemas, observation domains, and multi-domain batch containers."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from lambdatrain.core.errors import ContractError

VALID_FIELD_ROLES = frozenset(
    {"input", "target", "loss", "metadata", "mask", "index", "coordinates", "vector"}
)
FORBIDDEN_MODEL_INPUT_ROLES = frozenset({"target", "loss", "metadata"})
VALID_COLLATE_MODES = frozenset({"stack", "pad", "concat", "list", "none"})


@dataclass(frozen=True)
class FieldSpec:
    """Declarative specification for a single sample field (migrated & generalized from Forge)."""

    name: str
    dtype: str | None = None
    shape: tuple[int | None, ...] | None = None
    axes: tuple[str, ...] | None = None
    units: str | None = None
    role: str = "input"
    required: bool = True
    default: Any = None
    collate: str = "stack"
    domain: str | None = None

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ContractError("FieldSpec.name must be non-empty", code="INVALID_FIELD_SPEC")
        if self.role not in VALID_FIELD_ROLES:
            raise ContractError(
                f"Invalid field role {self.role!r}; expected one of {sorted(VALID_FIELD_ROLES)}",
                code="INVALID_FIELD_ROLE",
            )
        if self.collate not in VALID_COLLATE_MODES:
            raise ContractError(
                f"Invalid collate mode {self.collate!r}; expected one of {sorted(VALID_COLLATE_MODES)}",
                code="INVALID_COLLATE_MODE",
            )
        if self.required and self.default is not None:
            raise ContractError(
                f"Required field {self.name!r} cannot specify a silent default value",
                code="REQUIRED_FIELD_DEFAULT",
            )
        if self.dtype is not None:
            dt = np.dtype(self.dtype)
            if dt.hasobject:
                raise ContractError(
                    f"Object/pickle dtype {self.dtype!r} is forbidden for field {self.name!r}",
                    code="OBJECT_DTYPE_FORBIDDEN",
                )

    def validate_value(self, value: Any) -> None:
        """Validate value dtype and shape strictly without silent casting or padding."""
        if value is None:
            if self.required:
                raise ContractError(
                    f"Required field {self.name!r} is missing (None)",
                    code="MISSING_REQUIRED_FIELD",
                )
            return
        if isinstance(value, np.ndarray):
            if value.dtype.hasobject:
                raise ContractError(
                    f"Object numpy arrays are forbidden for field {self.name!r}",
                    code="OBJECT_DTYPE_FORBIDDEN",
                )
            if self.dtype is not None and value.dtype != np.dtype(self.dtype):
                raise ContractError(
                    f"Field {self.name!r} expected dtype {self.dtype}, got {value.dtype}",
                    code="DTYPE_MISMATCH",
                )
            self._validate_shape(value.shape)
        elif hasattr(value, "shape") and hasattr(value, "dtype"):
            # PyTorch tensor or compatible array
            if self.dtype is not None:
                expected_name = np.dtype(self.dtype).name
                actual_name = str(value.dtype).replace("torch.", "")
                if actual_name != expected_name:
                    raise ContractError(
                        f"Field {self.name!r} expected dtype {expected_name}, got {actual_name}",
                        code="DTYPE_MISMATCH",
                    )
            self._validate_shape(tuple(int(d) for d in value.shape))

    def _validate_shape(self, actual: tuple[int, ...]) -> None:
        if self.shape is None:
            return
        if len(actual) != len(self.shape):
            raise ContractError(
                f"Field {self.name!r} expected rank {len(self.shape)}, got shape {actual}",
                code="SHAPE_MISMATCH",
            )
        for idx, (exp, got) in enumerate(zip(self.shape, actual, strict=False)):
            if exp is not None and got != exp:
                raise ContractError(
                    f"Field {self.name!r} axis {idx} expected {exp}, got {got}",
                    code="SHAPE_MISMATCH",
                )

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> FieldSpec:
        shape_raw = data.get("shape")
        shape = None if shape_raw is None else tuple(shape_raw)
        axes_raw = data.get("axes")
        axes = None if axes_raw is None else tuple(axes_raw)
        return cls(
            name=str(data["name"]),
            dtype=data.get("dtype"),
            shape=shape,
            axes=axes,
            units=data.get("units"),
            role=str(data.get("role", "input")),
            required=bool(data.get("required", True)),
            default=data.get("default"),
            collate=str(data.get("collate", "stack")),
            domain=data.get("domain"),
        )


@dataclass(frozen=True)
class SampleSchema:
    """Authoritative schema describing sample fields and leakage-safe model input bindings."""

    fields: tuple[FieldSpec, ...]
    model_inputs: dict[str, str] = field(default_factory=dict)
    schema_version: str = "sample-schema-v1"

    def __post_init__(self) -> None:
        seen: set[str] = set()
        by_name: dict[str, FieldSpec] = {}
        for f in self.fields:
            if f.name in seen:
                raise ContractError(f"Duplicate FieldSpec name: {f.name!r}", code="DUPLICATE_FIELD")
            seen.add(f.name)
            by_name[f.name] = f
        for arg_name, field_name in self.model_inputs.items():
            if field_name not in by_name:
                raise ContractError(
                    f"model_inputs[{arg_name!r}] references unknown field {field_name!r}",
                    code="UNKNOWN_BINDING_FIELD",
                )
            if by_name[field_name].role in FORBIDDEN_MODEL_INPUT_ROLES:
                raise ContractError(
                    f"Field {field_name!r} has role {by_name[field_name].role!r} and cannot be bound as a model input",
                    code="LEAKAGE_BINDING_FORBIDDEN",
                )

    def field_map(self) -> dict[str, FieldSpec]:
        return {f.name: f for f in self.fields}


@dataclass(frozen=True)
class ObservationDomain:
    """User-defined observation domain (e.g. sample, instance, node, surface, atom, pixel).

    Domains are open and extensible — LambdaTrain never hardcodes scientific domains.
    """

    name: str
    cardinality_field: str | None = None
    fields: tuple[str, ...] = ()
    mask_fields: tuple[str, ...] = ()
    id_field: str | None = None


@dataclass(frozen=True)
class DomainRelation:
    """Relation connecting a source observation domain to a target observation domain."""

    name: str
    source_domain: str
    target_domain: str
    index_field: str = "edge_index"
    attribute_fields: tuple[str, ...] = ()


class DomainBatch(Mapping[str, Any]):
    """Read-friendly mapping with attribute access for one observation domain inside a batch."""

    def __init__(self, data: Mapping[str, Any]) -> None:
        self._data = dict(data)

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        if name in self._data:
            return self._data[name]
        raise AttributeError(f"DomainBatch has no field {name!r}")

    def to_dict(self) -> dict[str, Any]:
        return dict(self._data)

    def __repr__(self) -> str:
        return f"DomainBatch(keys={sorted(self._data.keys())})"


class StructuredBatch(Mapping[str, Any]):
    """Multi-domain structured batch supporting dotted path and mapping access.

    Allows expressions like ``batch.surface.features``, ``batch.surface.owner``,
    ``batch.atoms.targets``, ``batch.relations.surface_to_atom.edge_index``,
    and ``batch.sample.targets``.
    """

    def __init__(
        self,
        *,
        sample: Mapping[str, Any] | None = None,
        domains: Mapping[str, Mapping[str, Any]] | None = None,
        relations: Mapping[str, Mapping[str, Any]] | None = None,
        masks: Mapping[str, Any] | None = None,
        sample_ids: Sequence[Any] = (),
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self.sample = DomainBatch(sample or {})
        self.domains: DomainBatch = DomainBatch(
            {
                k: v if isinstance(v, DomainBatch) else DomainBatch(v)
                for k, v in (domains or {}).items()
            }
        )
        self.relations: DomainBatch = DomainBatch(
            {
                k: v if isinstance(v, DomainBatch) else DomainBatch(v)
                for k, v in (relations or {}).items()
            }
        )
        self.masks: dict[str, Any] = dict(masks or {})
        self.sample_ids: tuple[Any, ...] = tuple(sample_ids)
        self.metadata: dict[str, Any] = dict(metadata or {})

    @property
    def batch_size(self) -> int:
        if self.sample_ids:
            return len(self.sample_ids)
        for v in self.sample.values():
            if hasattr(v, "shape") and len(v.shape) > 0:
                return int(v.shape[0])
            if isinstance(v, (list, tuple)):
                return len(v)
        for dom in self.domains.values():
            if "ptr" in dom and len(dom["ptr"]) > 0:
                return int(len(dom["ptr"]) - 1)
        return 0

    def _top_keys(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "sample": self.sample,
            "domains": self.domains,
            "relations": self.relations,
            "masks": self.masks,
            "sample_ids": self.sample_ids,
            "metadata": self.metadata,
        }
        for name, dom in self.domains.items():
            if name not in out:
                out[name] = dom
        for name, val in self.sample.items():
            if name not in out:
                out[name] = val
        return out

    def __getitem__(self, key: str) -> Any:
        top = self._top_keys()
        if key in top:
            return top[key]
        raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        return iter(self._top_keys())

    def __len__(self) -> int:
        return len(self._top_keys())

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        if name in self.domains:
            return self.domains[name]
        if name in self.relations:
            return self.relations[name]
        if name in self.sample:
            return self.sample[name]
        raise AttributeError(f"StructuredBatch has no field or domain {name!r}")
