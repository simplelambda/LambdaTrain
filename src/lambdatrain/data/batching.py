"""Structured batching, graph collation, multi-domain collation, and device transfer."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from lambdatrain.core.errors import ContractError
from lambdatrain.data.domains import DomainBatch, DomainRelation, SampleSchema, StructuredBatch


def _is_torch_tensor(value: Any) -> bool:
    return type(value).__module__.startswith("torch") and hasattr(value, "ndim") and hasattr(value, "dtype")


def _as_array_or_tensor(value: Any) -> Any:
    if _is_torch_tensor(value) or isinstance(value, np.ndarray):
        return value
    return np.asarray(value)


def _stack_values(values: list[Any], field_name: str) -> Any:
    first = values[0]
    if _is_torch_tensor(first):
        import torch

        dtypes = {v.dtype for v in values}
        if len(dtypes) > 1:
            raise ContractError(
                f"Mixed dtypes in stacked field {field_name!r}: {dtypes}",
                code="DTYPE_MISMATCH",
            )
        shapes = {tuple(v.shape) for v in values}
        if len(shapes) > 1:
            raise ContractError(
                f"Ragged shapes in stacked field {field_name!r}: {shapes}; use collate='pad', 'concat', or 'list'",
                code="RAGGED_STACK_FORBIDDEN",
            )
        return torch.stack(values, dim=0)

    arrays = [np.asarray(v) for v in values]
    dtypes = {a.dtype for a in arrays}
    if len(dtypes) > 1:
        raise ContractError(
            f"Mixed dtypes in stacked field {field_name!r}: {dtypes}",
            code="DTYPE_MISMATCH",
        )
    shapes = {a.shape for a in arrays}
    if len(shapes) > 1:
        raise ContractError(
            f"Ragged shapes in stacked field {field_name!r}: {shapes}; use collate='pad', 'concat', or 'list'",
            code="RAGGED_STACK_FORBIDDEN",
        )
    return np.stack(arrays, axis=0)


def _pad_axis0_values(values: list[Any], field_name: str) -> tuple[Any, Any]:
    """Pad variable-length axis 0 while preserving trailing axes; emit boolean padding mask."""
    first = values[0]
    is_torch = _is_torch_tensor(first)
    if is_torch:
        import torch

        dtypes = {v.dtype for v in values}
        if len(dtypes) > 1:
            raise ContractError(f"Mixed dtypes in padded field {field_name!r}: {dtypes}", code="DTYPE_MISMATCH")
        trailing = {tuple(v.shape[1:]) for v in values}
        if len(trailing) > 1:
            raise ContractError(
                f"Inconsistent trailing shapes in padded field {field_name!r}: {trailing}",
                code="SHAPE_MISMATCH",
            )
        max_len = max(int(v.shape[0]) for v in values)
        out = torch.zeros((len(values), max_len, *first.shape[1:]), dtype=first.dtype, device=first.device)
        mask = torch.zeros((len(values), max_len), dtype=torch.bool, device=first.device)
        for i, v in enumerate(values):
            length = int(v.shape[0])
            if length > 0:
                out[i, :length] = v
                mask[i, :length] = True
        return out, mask

    arrays = [np.asarray(v) for v in values]
    dtypes = {a.dtype for a in arrays}
    if len(dtypes) > 1:
        raise ContractError(f"Mixed dtypes in padded field {field_name!r}: {dtypes}", code="DTYPE_MISMATCH")
    trailing = {a.shape[1:] for a in arrays}
    if len(trailing) > 1:
        raise ContractError(
            f"Inconsistent trailing shapes in padded field {field_name!r}: {trailing}",
            code="SHAPE_MISMATCH",
        )
    max_len = max(int(a.shape[0]) for a in arrays)
    out_np = np.zeros((len(arrays), max_len, *arrays[0].shape[1:]), dtype=arrays[0].dtype)
    mask_np = np.zeros((len(arrays), max_len), dtype=bool)
    for i, a in enumerate(arrays):
        length = int(a.shape[0])
        if length > 0:
            out_np[i, :length] = a
            mask_np[i, :length] = True
    return out_np, mask_np


def _concat_values(values: list[Any], field_name: str) -> Any:
    first = values[0]
    if _is_torch_tensor(first):
        import torch

        dtypes = {v.dtype for v in values}
        if len(dtypes) > 1:
            raise ContractError(f"Mixed dtypes in concatenated field {field_name!r}: {dtypes}", code="DTYPE_MISMATCH")
        trailing = {tuple(v.shape[1:]) for v in values}
        if len(trailing) > 1:
            raise ContractError(
                f"Inconsistent trailing shapes in concatenated field {field_name!r}: {trailing}",
                code="SHAPE_MISMATCH",
            )
        return torch.cat(values, dim=0)

    arrays = [np.asarray(v) for v in values]
    dtypes = {a.dtype for a in arrays}
    if len(dtypes) > 1:
        raise ContractError(f"Mixed dtypes in concatenated field {field_name!r}: {dtypes}", code="DTYPE_MISMATCH")
    trailing = {a.shape[1:] for a in arrays}
    if len(trailing) > 1:
        raise ContractError(
            f"Inconsistent trailing shapes in concatenated field {field_name!r}: {trailing}",
            code="SHAPE_MISMATCH",
        )
    return np.concatenate(arrays, axis=0)


def collate_samples(samples: Sequence[Mapping[str, Any]], schema: SampleSchema) -> dict[str, Any]:
    """Collate structured samples according to a SampleSchema (migrated from Forge)."""
    if not samples:
        raise ContractError("Cannot collate an empty sequence of samples", code="EMPTY_BATCH")

    batch: dict[str, Any] = {}
    masks: dict[str, Any] = {}
    for spec in schema.fields:
        raw_values: list[Any] = []
        present: list[bool] = []
        for sample in samples:
            val = sample.get(spec.name, spec.default)
            spec.validate_value(val)
            raw_values.append(val)
            present.append(val is not None)

        masks[spec.name] = np.asarray(present, dtype=bool)
        if spec.collate == "list" or spec.collate == "none":
            batch[spec.name] = raw_values
            continue

        if any(v is None for v in raw_values):
            raise ContractError(
                f"Field {spec.name!r} contains None values which cannot be collated with mode={spec.collate!r}",
                code="NULL_IN_COLLATE",
            )

        if spec.collate == "stack":
            batch[spec.name] = _stack_values(raw_values, spec.name)
        elif spec.collate == "pad":
            padded, pad_mask = _pad_axis0_values(raw_values, spec.name)
            batch[spec.name] = padded
            masks[f"{spec.name}:padding"] = pad_mask
        elif spec.collate == "concat":
            batch[spec.name] = _concat_values(raw_values, spec.name)

    batch["masks"] = masks
    return batch


def collate_graphs(
    graphs: Sequence[Mapping[str, Any]],
    *,
    node_fields: Sequence[str] = ("x",),
    edge_fields: Sequence[str] = (),
    edge_index: str = "edge_index",
    use_torch: bool | None = None,
) -> dict[str, Any]:
    """Disjoint sparse graph batching with explicit ptr, batch, and offset edge_index."""
    if not graphs:
        raise ContractError("Cannot collate an empty sequence of graphs", code="EMPTY_BATCH")

    reserved = {"batch", "ptr", edge_index}
    for nf in node_fields:
        if nf in reserved:
            raise ContractError(f"Node field {nf!r} collides with reserved graph batch key", code="RESERVED_KEY")
    for ef in edge_fields:
        if ef in reserved:
            raise ContractError(f"Edge field {ef!r} collides with reserved graph batch key", code="RESERVED_KEY")

    if use_torch is None:
        first_node_key = next((k for k in node_fields if k in graphs[0]), None)
        use_torch = bool(first_node_key is not None and _is_torch_tensor(graphs[0][first_node_key]))

    node_counts: list[int] = []
    edge_indices: list[np.ndarray] = []
    offset = 0
    ptr = [0]

    for g_idx, g in enumerate(graphs):
        counts_for_graph: set[int] = set()
        for nf in node_fields:
            if nf not in g:
                raise ContractError(f"Graph {g_idx} missing required node field {nf!r}", code="MISSING_FIELD")
            arr = g[nf]
            counts_for_graph.add(int(arr.shape[0]))
        if len(counts_for_graph) > 1:
            raise ContractError(
                f"Graph {g_idx} has inconsistent node counts across fields: {counts_for_graph}",
                code="INCONSISTENT_CARDINALITY",
            )
        n_nodes = next(iter(counts_for_graph)) if counts_for_graph else int(g.get("num_nodes", 0))
        node_counts.append(n_nodes)

        if edge_index in g and g[edge_index] is not None:
            ei_raw = g[edge_index]
            ei = ei_raw.detach().cpu().numpy() if _is_torch_tensor(ei_raw) else np.asarray(ei_raw)
            if ei.ndim != 2 or ei.shape[0] != 2:
                raise ContractError(
                    f"Graph {g_idx} edge_index must have shape [2, E], got {ei.shape}",
                    code="INVALID_EDGE_INDEX",
                )
            if not np.issubdtype(ei.dtype, np.integer):
                raise ContractError(
                    f"Graph {g_idx} edge_index must have integer dtype, got {ei.dtype}",
                    code="INVALID_EDGE_INDEX_DTYPE",
                )
            if ei.shape[1] > 0:
                if int(ei.min()) < 0 or int(ei.max()) >= n_nodes:
                    raise ContractError(
                        f"Graph {g_idx} edge_index out of bounds for {n_nodes} nodes",
                        code="EDGE_INDEX_OUT_OF_BOUNDS",
                    )
            ei_offset = ei.astype(np.int64, copy=True) + offset
            edge_indices.append(ei_offset)
            n_edges = int(ei.shape[1])
        else:
            edge_indices.append(np.zeros((2, 0), dtype=np.int64))
            n_edges = 0

        for ef in edge_fields:
            if ef in g and int(g[ef].shape[0]) != n_edges:
                raise ContractError(
                    f"Graph {g_idx} edge field {ef!r} length {g[ef].shape[0]} != num_edges {n_edges}",
                    code="INCONSISTENT_CARDINALITY",
                )

        offset += n_nodes
        ptr.append(offset)

    batch_vec = np.concatenate(
        [np.full(n, i, dtype=np.int64) for i, n in enumerate(node_counts)]
        if any(node_counts)
        else [np.zeros(0, dtype=np.int64)]
    )
    cat_ei = np.concatenate(edge_indices, axis=1) if edge_indices else np.zeros((2, 0), dtype=np.int64)
    ptr_arr = np.asarray(ptr, dtype=np.int64)

    result: dict[str, Any] = {}
    for nf in node_fields:
        result[nf] = _concat_values([g[nf] for g in graphs], nf)
    for ef in edge_fields:
        result[ef] = _concat_values([g[ef] for g in graphs], ef)

    if use_torch:
        import torch

        result[edge_index] = torch.from_numpy(cat_ei)
        result["batch"] = torch.from_numpy(batch_vec)
        result["ptr"] = torch.from_numpy(ptr_arr)
    else:
        result[edge_index] = cat_ei
        result["batch"] = batch_vec
        result["ptr"] = ptr_arr
    return result


def collate_domains(
    samples: Sequence[Mapping[str, Any]],
    *,
    domains: Sequence[str],
    relations: Sequence[DomainRelation] = (),
    sample_fields: Sequence[str] = (),
    id_key: str = "sample_id",
    use_torch: bool | None = None,
) -> StructuredBatch:
    """Collate samples containing multiple independent ragged domains and cross-domain relations.

    For every relation ``(source_domain -> target_domain)``, row 0 of ``edge_index`` is offset
    by ``source_domain.ptr`` and row 1 is offset by ``target_domain.ptr`` independently.
    """
    if not samples:
        raise ContractError("Cannot collate an empty sequence of samples", code="EMPTY_BATCH")

    if use_torch is None:
        # Detect if any sample field or domain field is a torch tensor
        use_torch = False
        for d in domains:
            dom_val = samples[0].get(d, {})
            if isinstance(dom_val, Mapping):
                if any(_is_torch_tensor(v) for v in dom_val.values()):
                    use_torch = True
                    break

    sample_ids = tuple(
        s.get(id_key, idx) for idx, s in enumerate(samples)
    )

    sample_out: dict[str, Any] = {}
    for sf in sample_fields:
        vals = []
        for s in samples:
            container = s.get("sample", s)
            if sf in container:
                vals.append(container[sf])
            elif sf in s:
                vals.append(s[sf])
            else:
                raise ContractError(f"Sample missing expected sample field {sf!r}", code="MISSING_FIELD")
        sample_out[sf] = _stack_values(vals, f"sample.{sf}")

    domain_ptrs: dict[str, list[int]] = {}
    domains_out: dict[str, DomainBatch] = {}

    for dom_name in domains:
        field_names: list[str] = []
        for s in samples:
            dom_obj = s.get(dom_name, {})
            if isinstance(dom_obj, Mapping):
                for k in dom_obj.keys():
                    if k not in field_names:
                        field_names.append(k)

        ptr = [0]
        counts: list[int] = []
        per_field: dict[str, list[Any]] = {k: [] for k in field_names}

        for s_idx, s in enumerate(samples):
            dom_obj = s.get(dom_name, {})
            if not isinstance(dom_obj, Mapping):
                raise ContractError(
                    f"Sample {s_idx} domain {dom_name!r} must be a mapping, got {type(dom_obj).__name__}",
                    code="INVALID_DOMAIN",
                )
            lengths: set[int] = set()
            for k in field_names:
                if k not in dom_obj:
                    raise ContractError(
                        f"Sample {s_idx} domain {dom_name!r} missing field {k!r}",
                        code="MISSING_FIELD",
                    )
                val = dom_obj[k]
                if hasattr(val, "shape") and len(val.shape) > 0:
                    lengths.add(int(val.shape[0]))
                elif isinstance(val, (list, tuple)):
                    lengths.add(len(val))
                per_field[k].append(val)
            if len(lengths) > 1:
                raise ContractError(
                    f"Sample {s_idx} domain {dom_name!r} has inconsistent field cardinalities: {lengths}",
                    code="INCONSISTENT_CARDINALITY",
                )
            n_obs = next(iter(lengths)) if lengths else 0
            counts.append(n_obs)
            ptr.append(ptr[-1] + n_obs)

        domain_ptrs[dom_name] = ptr
        owner_np = np.concatenate(
            [np.full(n, i, dtype=np.int64) for i, n in enumerate(counts)]
            if any(counts)
            else [np.zeros(0, dtype=np.int64)]
        )
        local_idx_np = np.concatenate(
            [np.arange(n, dtype=np.int64) for n in counts]
            if any(counts)
            else [np.zeros(0, dtype=np.int64)]
        )
        ptr_np = np.asarray(ptr, dtype=np.int64)

        dom_dict: dict[str, Any] = {}
        for k, vals in per_field.items():
            if vals and (isinstance(vals[0], np.ndarray) or _is_torch_tensor(vals[0])):
                dom_dict[k] = _concat_values(vals, f"{dom_name}.{k}")
            else:
                flat: list[Any] = []
                for v in vals:
                    flat.extend(v if isinstance(v, (list, tuple)) else [v])
                dom_dict[k] = flat

        if use_torch:
            import torch

            dom_dict["owner"] = torch.from_numpy(owner_np)
            dom_dict["batch"] = torch.from_numpy(owner_np)
            dom_dict["ptr"] = torch.from_numpy(ptr_np)
            dom_dict["local_index"] = torch.from_numpy(local_idx_np)
        else:
            dom_dict["owner"] = owner_np
            dom_dict["batch"] = owner_np
            dom_dict["ptr"] = ptr_np
            dom_dict["local_index"] = local_idx_np
        domains_out[dom_name] = DomainBatch(dom_dict)

    relations_out: dict[str, DomainBatch] = {}
    for rel in relations:
        if rel.source_domain not in domain_ptrs or rel.target_domain not in domain_ptrs:
            raise ContractError(
                f"Relation {rel.name!r} references unknown domain(s): {rel.source_domain!r} -> {rel.target_domain!r}",
                code="UNKNOWN_DOMAIN",
            )
        src_ptr = domain_ptrs[rel.source_domain]
        dst_ptr = domain_ptrs[rel.target_domain]
        rel_indices: list[np.ndarray] = []
        rel_attrs: dict[str, list[Any]] = {a: [] for a in rel.attribute_fields}
        rel_owners: list[np.ndarray] = []

        for s_idx, s in enumerate(samples):
            rel_container = s.get("relations", {})
            rel_obj = rel_container.get(rel.name, s.get(rel.name, {}))
            ei_raw = rel_obj.get(rel.index_field) if isinstance(rel_obj, Mapping) else None
            n_src = src_ptr[s_idx + 1] - src_ptr[s_idx]
            n_dst = dst_ptr[s_idx + 1] - dst_ptr[s_idx]
            if ei_raw is None:
                ei = np.zeros((2, 0), dtype=np.int64)
            else:
                ei = ei_raw.detach().cpu().numpy() if _is_torch_tensor(ei_raw) else np.asarray(ei_raw)
                if ei.ndim != 2 or ei.shape[0] != 2:
                    raise ContractError(
                        f"Relation {rel.name!r} sample {s_idx} expected [2, E] index, got {ei.shape}",
                        code="INVALID_EDGE_INDEX",
                    )
                if not np.issubdtype(ei.dtype, np.integer):
                    raise ContractError(
                        f"Relation {rel.name!r} sample {s_idx} requires integer indices, got {ei.dtype}",
                        code="INVALID_EDGE_INDEX_DTYPE",
                    )
                if ei.shape[1] > 0:
                    if int(ei[0].min()) < 0 or int(ei[0].max()) >= n_src:
                        raise ContractError(
                            f"Relation {rel.name!r} sample {s_idx} source index out of bounds [0, {n_src})",
                            code="EDGE_INDEX_OUT_OF_BOUNDS",
                        )
                    if int(ei[1].min()) < 0 or int(ei[1].max()) >= n_dst:
                        raise ContractError(
                            f"Relation {rel.name!r} sample {s_idx} target index out of bounds [0, {n_dst})",
                            code="EDGE_INDEX_OUT_OF_BOUNDS",
                        )
                ei = ei.astype(np.int64, copy=True)
                ei[0] += src_ptr[s_idx]
                ei[1] += dst_ptr[s_idx]
            rel_indices.append(ei)
            rel_owners.append(np.full(ei.shape[1], s_idx, dtype=np.int64))
            for attr in rel.attribute_fields:
                if attr not in rel_obj:
                    raise ContractError(
                        f"Relation {rel.name!r} sample {s_idx} missing attribute {attr!r}",
                        code="MISSING_FIELD",
                    )
                rel_attrs[attr].append(rel_obj[attr])

        cat_rel = np.concatenate(rel_indices, axis=1) if rel_indices else np.zeros((2, 0), dtype=np.int64)
        cat_owner = np.concatenate(rel_owners) if rel_owners else np.zeros(0, dtype=np.int64)
        rel_dict: dict[str, Any] = {}
        if use_torch:
            import torch

            rel_dict[rel.index_field] = torch.from_numpy(cat_rel)
            rel_dict["owner"] = torch.from_numpy(cat_owner)
        else:
            rel_dict[rel.index_field] = cat_rel
            rel_dict["owner"] = cat_owner
        for attr, vals in rel_attrs.items():
            rel_dict[attr] = _concat_values(vals, f"relations.{rel.name}.{attr}")
        relations_out[rel.name] = DomainBatch(rel_dict)

    return StructuredBatch(
        sample=sample_out,
        domains=domains_out,
        relations=relations_out,
        sample_ids=sample_ids,
    )


def move_to_device(
    obj: Any,
    device: Any,
    *,
    non_blocking: bool = False,
    float_dtype: Any = None,
) -> Any:
    """Recursively move tensors to device, optionally casting ONLY floating-point tensors.

    Integer labels, edge indices, owner indices, and boolean masks are never cast to float.
    """
    if _is_torch_tensor(obj):
        if float_dtype is not None and obj.is_floating_point():
            return obj.to(device=device, dtype=float_dtype, non_blocking=non_blocking)
        return obj.to(device=device, non_blocking=non_blocking)
    if isinstance(obj, StructuredBatch):
        return StructuredBatch(
            sample={k: move_to_device(v, device, non_blocking=non_blocking, float_dtype=float_dtype) for k, v in obj.sample.items()},
            domains={
                d: {k: move_to_device(v, device, non_blocking=non_blocking, float_dtype=float_dtype) for k, v in dom.items()}
                for d, dom in obj.domains.items()
            },
            relations={
                r: {k: move_to_device(v, device, non_blocking=non_blocking, float_dtype=float_dtype) for k, v in rel.items()}
                for r, rel in obj.relations.items()
            },
            masks={k: move_to_device(v, device, non_blocking=non_blocking, float_dtype=float_dtype) for k, v in obj.masks.items()},
            sample_ids=obj.sample_ids,
            metadata=obj.metadata,
        )
    if isinstance(obj, DomainBatch):
        return DomainBatch({k: move_to_device(v, device, non_blocking=non_blocking, float_dtype=float_dtype) for k, v in obj.items()})
    if isinstance(obj, dict):
        return {k: move_to_device(v, device, non_blocking=non_blocking, float_dtype=float_dtype) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return tuple(move_to_device(v, device, non_blocking=non_blocking, float_dtype=float_dtype) for v in obj)
    if isinstance(obj, list):
        return [move_to_device(v, device, non_blocking=non_blocking, float_dtype=float_dtype) for v in obj]
    return obj
