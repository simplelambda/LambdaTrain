"""Structured data domains, collation, native adapters, and dynamic sampling."""

from lambdatrain.data.adapters import (
    ArrayDataAdapter,
    DataBundle,
    DataFactory,
    ReadOnlyView,
    build_dataloader,
)
from lambdatrain.data.batching import (
    collate_domains,
    collate_graphs,
    collate_samples,
    move_to_device,
)
from lambdatrain.data.domains import (
    DomainBatch,
    DomainRelation,
    FieldSpec,
    ObservationDomain,
    SampleSchema,
    StructuredBatch,
)
from lambdatrain.data.provenance import (
    ManagedPopulation,
    PopulationProvenance,
    extract_provenance,
    validate_population_access,
)
from lambdatrain.data.sampling import (
    DeterministicIndexSampler,
    DynamicBatchSampler,
    SamplerConfig,
    compute_class_balanced_weights,
    compute_group_balanced_weights,
)

__all__ = [
    "ArrayDataAdapter",
    "DataBundle",
    "DataFactory",
    "DeterministicIndexSampler",
    "DomainBatch",
    "DomainRelation",
    "DynamicBatchSampler",
    "FieldSpec",
    "ManagedPopulation",
    "ObservationDomain",
    "PopulationProvenance",
    "ReadOnlyView",
    "SampleSchema",
    "SamplerConfig",
    "StructuredBatch",
    "build_dataloader",
    "collate_domains",
    "collate_graphs",
    "collate_samples",
    "compute_class_balanced_weights",
    "compute_group_balanced_weights",
    "extract_provenance",
    "move_to_device",
    "validate_population_access",
]
