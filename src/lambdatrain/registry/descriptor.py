"""Component descriptors and scientific metadata for the LambdaTrain registry."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ScientificReference:
    """Bibliographic or methodological reference for a component."""

    citation: str
    url: str | None = None
    notes: str | None = None


@dataclass(frozen=True)
class ComponentDescriptor:
    """Immutable metadata describing a registered LambdaTrain component."""

    id: str
    category: str
    name: str
    description: str
    target: str  # lazy "module:Attr" path or explicit registered callable key
    capabilities: tuple[str, ...] = ()
    required_inputs: tuple[str, ...] = ()
    output_semantics: str = ""
    optional_dependencies: tuple[str, ...] = ()
    references: tuple[ScientificReference, ...] = ()
    limitations: tuple[str, ...] = ()
    state_guarantees: str = ""
    config_schema: dict[str, Any] | None = None
    aliases: tuple[str, ...] = ()
    version: str = "1"
    factory: Any = field(default=None, repr=False, compare=False)

    def to_metadata_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "category": self.category,
            "name": self.name,
            "description": self.description,
            "capabilities": list(self.capabilities),
            "required_inputs": list(self.required_inputs),
            "output_semantics": self.output_semantics,
            "optional_dependencies": list(self.optional_dependencies),
            "references": [
                {"citation": r.citation, "url": r.url, "notes": r.notes}
                for r in self.references
            ],
            "limitations": list(self.limitations),
            "state_guarantees": self.state_guarantees,
            "aliases": list(self.aliases),
            "version": self.version,
        }
