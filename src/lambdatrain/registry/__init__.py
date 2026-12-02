"""Component catalog and descriptor registry."""

from lambdatrain.registry.catalog import ComponentCatalog, default_catalog
from lambdatrain.registry.descriptor import ComponentDescriptor, ScientificReference

__all__ = [
    "ComponentCatalog",
    "ComponentDescriptor",
    "ScientificReference",
    "default_catalog",
]
