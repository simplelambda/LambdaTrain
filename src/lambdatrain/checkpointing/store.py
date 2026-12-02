"""Atomic generation-based checkpoint store with SHA-256 integrity and structural identity validation."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import uuid
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from lambdatrain.core.errors import CheckpointError, RecoveryError
from lambdatrain.core.types import RecoveryBoundary

CHECKPOINT_FORMAT_VERSION = "lambdatrain-checkpoint:2"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp_", suffix=".part")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    raw = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False).encode("utf-8")
    _atomic_write_bytes(path, raw)


def compute_model_fingerprint(model: Any) -> str:
    """Compute a structural & behavioral architecture fingerprint.

    Includes module classes, non-parametric module configuration (e.g. Dropout.p,
    Conv2d stride/padding/dilation, BatchNorm eps/momentum via ``extra_repr``),
    parameter/buffer shapes & dtypes, shared/tied parameter identity groups, and
    any explicit custom model identity attribute.
    """
    explicit_id = getattr(model, "_lambdatrain_model_id", None)
    if explicit_id is None and callable(getattr(model, "architecture_fingerprint", None)):
        try:
            explicit_id = str(model.architecture_fingerprint())
        except Exception:
            explicit_id = None

    modules: list[list[str]] = []
    if hasattr(model, "named_modules"):
        for name, mod in model.named_modules():
            cls = type(mod)
            extra = mod.extra_repr() if hasattr(mod, "extra_repr") else ""
            modules.append([name, f"{cls.__module__}.{cls.__qualname__}", str(extra)])
    else:
        cls = type(model)
        modules.append(["", f"{cls.__module__}.{cls.__qualname__}", ""])

    params: list[list[Any]] = []
    param_id_to_group: dict[int, int] = {}
    if hasattr(model, "named_parameters"):
        for name, p in model.named_parameters(remove_duplicate=False):
            pid = id(p)
            if pid not in param_id_to_group:
                param_id_to_group[pid] = len(param_id_to_group)
            params.append([name, list(p.shape), str(p.dtype), param_id_to_group[pid]])

    buffers: list[list[Any]] = []
    if hasattr(model, "named_buffers"):
        for name, b in model.named_buffers():
            buffers.append([name, list(b.shape), str(b.dtype)])

    canonical = json.dumps(
        {
            "version": "model-fp:2",
            "explicit_id": explicit_id,
            "modules": modules,
            "params": params,
            "buffers": buffers,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()[:24]


def _hash_tensor_bytes(t: Any) -> tuple[list[int], str, str]:
    t_cpu = t.detach().cpu().contiguous()
    raw = t_cpu.float().numpy().tobytes() if str(t_cpu.dtype) == "torch.bfloat16" else t_cpu.numpy().tobytes()
    return list(t_cpu.shape), str(t_cpu.dtype), hashlib.sha256(raw).hexdigest()


def _is_torch_module(obj: Any) -> bool:
    """Lazy check for native ``torch.nn.Module`` without importing torch at top level."""
    import sys

    if isinstance(obj, type):
        return False
    mod = sys.modules.get("torch.nn.modules.module")
    if mod is None:
        return False
    module_cls = getattr(mod, "Module", None)
    return module_cls is not None and isinstance(obj, module_cls)


def _hash_sample_element(elem: Any, hasher: Any, depth: int = 0) -> bool:
    """Recursive deterministic content hashing returning whether the identity is strictly verified.

    Supported canonical values (scalars, enums, tensors, non-object NumPy arrays, mappings,
    lists/tuples/sets of supported values, explicit identity providers, and known LambdaTrain
    result/module artifacts) return ``True``. Unknown nested objects hash ``repr`` only as a
    diagnostic hint and return ``False`` (propagating unverified status upward).
    """
    from enum import Enum

    if depth > 16:
        raise CheckpointError("Nested sample structure exceeded maximum hashing depth (16)", code="UNHASHABLE_DATA")
    if elem is None or isinstance(elem, (bool, int, float, str, bytes)):
        hasher.update(repr((type(elem).__name__, elem)).encode("utf-8"))
        return True
    if isinstance(elem, Enum):
        hasher.update(f"enum:{type(elem).__module__}.{type(elem).__qualname__}:{elem.value!r}".encode())
        return True
    if isinstance(elem, type):
        hasher.update(f"type:{elem.__module__}.{elem.__qualname__}".encode())
        return True
    # Explicit identity provider hook on any custom object
    explicit_id = getattr(elem, "_lambdatrain_content_id", None) or getattr(elem, "_lambdatrain_component_id", None)
    if explicit_id is None and callable(getattr(elem, "lambdatrain_content_id", None)):
        explicit_id = elem.lambdatrain_content_id()
    if explicit_id is None and callable(getattr(elem, "lambdatrain_identity", None)):
        explicit_id = elem.lambdatrain_identity()
    if explicit_id is not None:
        hasher.update(f"explicit:{type(elem).__qualname__}:{explicit_id}".encode())
        return True
    if type(elem).__module__.startswith("torch") and hasattr(elem, "detach") and hasattr(elem, "shape"):
        shape, dtype, digest = _hash_tensor_bytes(elem)
        hasher.update(f"tensor:{shape}:{dtype}:{digest}".encode())
        return True
    if hasattr(elem, "tobytes") and hasattr(elem, "shape") and hasattr(elem, "dtype"):
        if getattr(elem.dtype, "kind", None) == "O":
            # Object-valued NumPy arrays cannot be hashed safely via tobytes(); inspect elements recursively
            hasher.update(f"objarray:{list(elem.shape)}:".encode())
            all_ok = True
            for item in elem.flat:
                if not _hash_sample_element(item, hasher, depth + 1):
                    all_ok = False
            return all_ok
        raw = elem.tobytes()
        hasher.update(f"ndarray:{list(elem.shape)}:{elem.dtype}:{len(raw)}:".encode())
        hasher.update(raw)
        return True
    if _is_torch_module(elem):
        hasher.update(f"module:{compute_learned_state_fingerprint(elem)}".encode())
        return True
    if isinstance(elem, Mapping):
        hasher.update(f"map:{len(elem)}:".encode())
        all_ok = True
        for k in sorted(elem.keys(), key=lambda x: (type(x).__name__, str(x))):
            if not isinstance(k, (str, int, bool)):
                all_ok = False
            hasher.update(f"k:{type(k).__name__}:{k!r}:".encode())
            if not _hash_sample_element(elem[k], hasher, depth + 1):
                all_ok = False
        return all_ok
    if isinstance(elem, (list, tuple)):
        hasher.update(f"{type(elem).__name__}:{len(elem)}:".encode())
        all_ok = True
        for item in elem:
            if not _hash_sample_element(item, hasher, depth + 1):
                all_ok = False
        return all_ok
    if isinstance(elem, (set, frozenset)):
        hasher.update(f"{type(elem).__name__}:{len(elem)}:".encode())
        all_ok = True
        elem_hashes: list[str] = []
        for item in elem:
            sub = hashlib.sha256()
            if not _hash_sample_element(item, sub, depth + 1):
                all_ok = False
            elem_hashes.append(sub.hexdigest())
        for eh in sorted(elem_hashes):
            hasher.update(eh.encode())
        return all_ok
    # Unknown arbitrary Python object (including duck-typed state_dict objects): diagnostic ONLY!
    hasher.update(f"unverified-obj:{type(elem).__module__}.{type(elem).__qualname__}:{repr(elem)}".encode())
    return False


def compute_callable_identity(fn: Any, *, strict: bool = False) -> tuple[str, bool]:
    """Three-tier scientific identity for callables (factories, custom ops, conditions, objectives).

    1. Explicit externally asserted identity: ``_lambdatrain_component_id`` or ``lambdatrain_identity()``
       -> verified (``explicit-callable:...``). Callers are responsible for bumping their ID when
       scientifically relevant behavior changes.
    2. Canonical built-in identity: top-level functions defined in ``lambdatrain.*`` (non-closure).
    3. Approximate diagnostic identity: arbitrary user Python functions/lambdas/closures cannot be
       completely introspected (e.g. global variables, hidden state) -> ``approx-callable:...``,
       ``verified=False``. Allowed in unmanaged runs; rejected in strict recovery (``strict=True``).
    """
    if fn is None:
        return "callable:none", True
    explicit_id = getattr(fn, "_lambdatrain_component_id", None)
    if explicit_id is None and callable(getattr(fn, "lambdatrain_identity", None)):
        explicit_id = fn.lambdatrain_identity()
    if explicit_id is not None:
        return f"explicit-callable:{explicit_id}", True

    mod = getattr(fn, "__module__", "") or ""
    qual = getattr(fn, "__qualname__", type(fn).__qualname__) or ""
    closure = getattr(fn, "__closure__", None)

    # Built-in top-level LambdaTrain functions without closures are canonically identified
    if mod.startswith("lambdatrain.") and "<locals>" not in qual and not closure:
        digest = hashlib.sha256(f"builtin-callable:1:{mod}.{qual}".encode()).hexdigest()[:24]
        return f"callable:{digest}", True

    # Arbitrary user Python callables: diagnostic hint ONLY — never strictly verified!
    h = hashlib.sha256()
    h.update(f"approx-callable:1:{mod}.{qual}:".encode())
    fp = f"approx-callable:{h.hexdigest()[:24]}"
    if strict:
        raise RecoveryError(
            f"Callable {qual!r} lacks an explicit scientific identity ({fp}); "
            "attach '_lambdatrain_component_id' or implement 'lambdatrain_identity()' to authorize strict recovery",
            code="UNVERIFIED_CALLABLE_IDENTITY",
        )
    return fp, False


_TORCH_INTERNAL_ATTRS = frozenset(
    {
        "training",
        "last_stats",
        "_parameters",
        "_buffers",
        "_non_persistent_buffers_set",
        "_backward_pre_hooks",
        "_backward_hooks",
        "_is_full_backward_hook",
        "_forward_hooks",
        "_forward_hooks_with_kwargs",
        "_forward_hooks_always_called",
        "_forward_pre_hooks",
        "_forward_pre_hooks_with_kwargs",
        "_state_dict_hooks",
        "_state_dict_pre_hooks",
        "_load_state_dict_pre_hooks",
        "_load_state_dict_post_hooks",
        "_modules",
    }
)

_CANONICAL_COMPONENT_MODULE_PREFIXES = (
    "lambdatrain.",
    "torch.nn.modules.loss",
)


def compute_component_identity(comp: Any, *, depth: int = 0) -> dict[str, Any]:
    """Three-tier scientific identity for losses, metrics, persistence adapters, and auxiliary modules.

    - Tier 1 (canonical): built-in ``lambdatrain.*`` and native ``torch.nn.modules.loss.*``
      components, inspecting configuration attributes, all registered fixed buffers, trainable
      parameter shapes/dtypes (excluding mutable trained values), and child submodules.
    - Tier 2 (external_asserted): any custom component declaring ``_lambdatrain_component_id``,
      ``_lambdatrain_objective_id``, or ``lambdatrain_identity()``.
    - Tier 3 (approximate): arbitrary user-defined classes without an explicit identity contract
      (``verified=False``); cannot authorize strict recovery because private attributes or custom
      Python logic cannot be completely inferred automatically.
    """
    if depth > 8:
        return {"truncated": True, "verified": False, "identity_kind": "approximate"}
    if comp is None:
        return {"none": True, "verified": True, "identity_kind": "canonical"}
    explicit_id = (
        getattr(comp, "_lambdatrain_component_id", None)
        or getattr(comp, "_lambdatrain_objective_id", None)
    )
    if explicit_id is None and callable(getattr(comp, "lambdatrain_identity", None)):
        explicit_id = comp.lambdatrain_identity()
    cls = type(comp)
    cls_mod = cls.__module__ or ""
    desc: dict[str, Any] = {
        "class": f"{cls_mod}.{cls.__qualname__}",
    }
    if explicit_id is not None:
        desc["explicit_id"] = str(explicit_id)
        desc["identity_kind"] = "external_asserted"
        desc["verified"] = True
        return desc

    is_canonical_pkg = any(cls_mod.startswith(p) for p in _CANONICAL_COMPONENT_MODULE_PREFIXES)
    if not is_canonical_pkg:
        desc["identity_kind"] = "approximate"
        desc["verified"] = False
        return desc

    verified = True
    # Capture all non-private configuration attributes dynamically for canonical built-in components
    attrs: dict[str, Any] = {}
    if hasattr(comp, "__dict__"):
        for k, v in sorted(comp.__dict__.items()):
            if k in _TORCH_INTERNAL_ATTRS or k.startswith("_"):
                continue
            h = hashlib.sha256()
            if _hash_sample_element(v, h, depth=0):
                attrs[k] = h.hexdigest()[:16]
            else:
                verified = False
                attrs[k] = f"approx:{h.hexdigest()[:16]}"
    if attrs:
        desc["attrs"] = attrs

    # Capture ALL fixed registered buffers (e.g. CrossEntropyLoss.weight, pos_weight, raw_temperature)
    buffers = getattr(comp, "_buffers", None)
    if isinstance(buffers, Mapping) and buffers:
        buf_sigs: dict[str, Any] = {}
        for bname, bval in sorted(buffers.items()):
            if bval is None:
                buf_sigs[bname] = None
            elif hasattr(bval, "detach"):
                shape, dtype, digest = _hash_tensor_bytes(bval)
                buf_sigs[bname] = [shape, dtype, digest[:24]]
        if buf_sigs:
            desc["buffers"] = buf_sigs

    # Capture trainable parameter signatures (shape/dtype ONLY, never mutable trained values!)
    params = getattr(comp, "_parameters", None)
    if isinstance(params, Mapping) and params:
        param_sigs = {
            pname: [list(pval.shape), str(pval.dtype)]
            for pname, pval in sorted(params.items())
            if pval is not None and hasattr(pval, "shape")
        }
        if param_sigs:
            desc["params"] = param_sigs

    # Recurse into child submodules and propagate verification status
    modules = getattr(comp, "_modules", None)
    if isinstance(modules, Mapping) and modules:
        sub_sigs: dict[str, Any] = {}
        for mname, mval in sorted(modules.items()):
            if mval is not None:
                sub_desc = compute_component_identity(mval, depth=depth + 1)
                if not sub_desc.get("verified", False):
                    verified = False
                sub_sigs[mname] = sub_desc
        if sub_sigs:
            desc["modules"] = sub_sigs

    desc["identity_kind"] = "canonical" if verified else "approximate"
    desc["verified"] = verified
    return desc


def compute_metric_spec_fingerprint(metric_spec: Any, *, strict: bool = False) -> str:
    """Compute a complete scientific fingerprint for a MetricSpec or Metric instance."""
    from lambdatrain.config.loader import dump_config

    verified = True
    if hasattr(metric_spec, "schedule") and hasattr(metric_spec, "inputs"):
        m_field = getattr(metric_spec, "metric", None)
        if callable(m_field) and not hasattr(m_field, "update"):
            m_id, m_ok = compute_callable_identity(m_field, strict=strict)
            m_desc: Any = m_id
            verified = verified and m_ok
        else:
            m_desc = compute_component_identity(m_field)
            verified = verified and bool(m_desc.get("verified", False))
        payload = {
            "version": "metric-spec-fp:2",
            "name": getattr(metric_spec, "name", ""),
            "population": getattr(metric_spec, "population", ""),
            "inputs": dict(sorted(dict(getattr(metric_spec, "inputs", {})).items())),
            "optional_inputs": list(getattr(metric_spec, "optional_inputs", ())),
            "schedule": dump_config(metric_spec.schedule, format="json"),
            "metric": m_desc,
        }
    else:
        comp_desc = compute_component_identity(metric_spec)
        verified = bool(comp_desc.get("verified", False))
        payload = {"version": "metric-inst-fp:2", "component": comp_desc}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(canonical).hexdigest()[:24]
    if not verified:
        fp = f"approx-metric:{digest}"
        if strict:
            raise RecoveryError(
                f"Metric {getattr(metric_spec, 'name', type(metric_spec).__name__)!r} lacks a verified scientific identity ({fp}); "
                "use a built-in metric or attach '_lambdatrain_component_id' / 'lambdatrain_identity()' for strict recovery",
                code="UNVERIFIED_METRIC_IDENTITY",
            )
        return fp
    return digest


def compute_objective_fingerprint(objective: Any, *, strict: bool = False) -> str:
    """Compute a complete versioned scientific fingerprint for an Objective and all loss terms/modules."""
    explicit_id = getattr(objective, "_lambdatrain_objective_id", None) or getattr(
        objective, "_lambdatrain_component_id", None
    )
    if explicit_id is None and callable(getattr(objective, "lambdatrain_identity", None)):
        explicit_id = objective.lambdatrain_identity()
    cls = type(objective)
    if explicit_id is not None:
        return f"explicit-objective:{explicit_id}"

    verified = True
    desc: dict[str, Any] = {
        "version": "objective-fp:4",
        "class": f"{cls.__module__}.{cls.__qualname__}",
    }
    if hasattr(objective, "model_inputs") and objective.model_inputs is not None:
        mi_desc = compute_component_identity(objective.model_inputs)
        if not mi_desc.get("verified", False):
            verified = False
        desc["model_inputs"] = mi_desc
    if hasattr(objective, "terms"):
        terms = []
        for t in objective.terms:
            loss_desc = compute_component_identity(t.loss)
            if not loss_desc.get("verified", False):
                verified = False
            terms.append(
                {
                    "name": t.name,
                    "weight": float(t.weight),
                    "skip_on_empty": bool(t.skip_on_empty),
                    "inputs": dict(sorted(t.inputs.items())),
                    "optional_inputs": list(t.optional_inputs),
                    "loss": loss_desc,
                }
            )
        desc["terms"] = terms
    elif hasattr(objective, "loss"):
        loss_desc = compute_component_identity(objective.loss)
        if not loss_desc.get("verified", False):
            verified = False
        desc["loss"] = loss_desc
        for k in ("prediction_key", "target_key", "mask_key", "weight_key", "loss_name"):
            if hasattr(objective, k):
                desc[k] = getattr(objective, k)
    elif hasattr(objective, "fn") and callable(objective.fn):
        fn_fp, fn_ok = compute_callable_identity(objective.fn, strict=strict)
        if not fn_ok:
            verified = False
        desc["callable"] = fn_fp
    else:
        comp_desc = compute_component_identity(objective)
        if not comp_desc.get("verified", False):
            verified = False
        desc["component"] = comp_desc
    if hasattr(objective, "named_parameters"):
        desc["params"] = [[n, list(p.shape), str(p.dtype)] for n, p in objective.named_parameters()]
    canonical = json.dumps(desc, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(canonical).hexdigest()[:24]
    if not verified:
        fp = f"approx-objective:{digest}"
        if strict:
            raise RecoveryError(
                f"Objective {cls.__qualname__!r} contains unverified custom components ({fp}); "
                "attach '_lambdatrain_objective_id' / '_lambdatrain_component_id' or implement 'lambdatrain_identity()' for strict recovery",
                code="UNVERIFIED_OBJECTIVE_IDENTITY",
            )
        return fp
    return digest


@dataclass(frozen=True)
class DataIdentity:
    """Explicit scientific data identity separating verified content from approximate diagnostics."""

    fingerprint: str
    verified: bool
    kind: str  # "none" | "verified_content" | "verified_managed" | "external_asserted" | "approximate"


def compute_learned_state_fingerprint(model: Any) -> str:
    """Compute a deterministic fingerprint of a model's ACTUAL learned parameter & buffer values.

    Distinct from ``compute_model_fingerprint`` (architecture only): two models with identical
    architecture but different initial or trained weights ALWAYS produce distinct fingerprints.
    """
    if model is None:
        return "state:none"
    h = hashlib.sha256()
    cls = type(model)
    h.update(f"learned-state:1:{cls.__module__}.{cls.__qualname__}:".encode())
    if hasattr(model, "state_dict") and callable(model.state_dict):
        sd = model.state_dict()
        for k in sorted(sd.keys()):
            v = sd[k]
            h.update(f"k:{k}:".encode())
            if hasattr(v, "detach"):
                t = v.detach().cpu().contiguous()
                raw = t.float().numpy().tobytes() if str(t.dtype) == "torch.bfloat16" else t.numpy().tobytes()
                h.update(f"{list(t.shape)}:{t.dtype}:{len(raw)}:".encode())
                h.update(raw)
            else:
                _hash_sample_element(v, h)
        return f"state:{h.hexdigest()[:24]}"
    if hasattr(model, "get_params") and callable(model.get_params):
        _hash_sample_element(model.get_params(deep=True), h)
        for attr in sorted(k for k in vars(model) if k.endswith("_") and not k.startswith("__")):
            h.update(f"attr:{attr}:".encode())
            _hash_sample_element(getattr(model, attr), h)
        return f"state:{h.hexdigest()[:24]}"
    _hash_sample_element(repr(model), h)
    return f"state:{h.hexdigest()[:24]}"


def compute_data_identity(data: Any) -> DataIdentity:
    """Compute a structured DataIdentity separating verified content from approximate fingerprints.

    - ``None`` -> verified ``"none"``.
    - Explicit ``_lambdatrain_content_id`` or ``lambdatrain_content_id()`` -> verified external identity.
    - ``ManagedPopulation`` -> combines locally verified ``provenance.fingerprint`` (population +
      protocol + permitted operations) with the underlying data's ``DataIdentity``; remains
      unverified/approximate if the underlying dataset has only an approximate identity.
    - Supported in-memory structures (``TensorDataset``, ``as_arrays()``, array tuples, lists/tuples
      of tensors/arrays/mappings/scalars) -> complete deterministic content hash (verified=True).
    - Arbitrary custom ``Dataset`` without explicit identity -> does NOT iterate the dataset;
      returns an approximate diagnostic identity (``verified=False``, ``approx:...``) that cannot
      authorize strict recovery or committed-result reuse.
    """
    if data is None:
        return DataIdentity(fingerprint="none", verified=True, kind="none")
    explicit_cid = getattr(data, "_lambdatrain_content_id", None)
    if explicit_cid is None and callable(getattr(data, "lambdatrain_content_id", None)):
        explicit_cid = data.lambdatrain_content_id()
    if explicit_cid is not None:
        return DataIdentity(fingerprint=f"explicit:{explicit_cid}", verified=True, kind="external_asserted")
    if hasattr(data, "provenance") and hasattr(data, "data"):
        prov_fp = str(data.provenance.fingerprint)
        inner = compute_data_identity(data.data)
        combined = json.dumps(
            {
                "version": "managed-data-fp:3",
                "population": prov_fp,
                "content": inner.fingerprint,
                "verified": inner.verified,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        digest = hashlib.sha256(combined).hexdigest()[:24]
        if not inner.verified:
            return DataIdentity(fingerprint=f"approx-managed:{digest}", verified=False, kind="approximate")
        return DataIdentity(fingerprint=digest, verified=True, kind="verified_managed")

    info: dict[str, Any] = {"version": "data-fp:3", "type": f"{type(data).__module__}.{type(data).__qualname__}"}
    try:
        n = len(data)
        info["len"] = n
    except TypeError:
        n = None
        info["len"] = None
    if hasattr(data, "sample_ids"):
        ids = [[type(x).__name__, x] for x in data.sample_ids]
        info["sample_ids_sha256"] = hashlib.sha256(json.dumps(ids).encode("utf-8")).hexdigest()[:24]

    verified = False
    if hasattr(data, "tensors"):
        t_sigs = []
        for t in data.tensors:
            shape, dtype, digest = _hash_tensor_bytes(t)
            t_sigs.append([shape, dtype, digest])
        info["tensors"] = t_sigs
        verified = True
    elif hasattr(data, "as_arrays") and callable(data.as_arrays):
        h = hashlib.sha256()
        all_ok = True
        for arr in data.as_arrays():
            if not _hash_sample_element(arr, h):
                all_ok = False
        info["content_sha256"] = h.hexdigest()
        verified = all_ok
    elif isinstance(data, tuple) and len(data) in (2, 3) and hasattr(data[0], "shape"):
        h = hashlib.sha256()
        all_ok = True
        for item in data:
            if not _hash_sample_element(item, h):
                all_ok = False
        info["content_sha256"] = h.hexdigest()
        verified = all_ok
    elif isinstance(data, (list, tuple)) and n is not None:
        h = hashlib.sha256()
        all_ok = True
        for idx, item in enumerate(data):
            h.update(f"[{idx}]".encode())
            if not _hash_sample_element(item, h):
                all_ok = False
        info["content_sha256"] = h.hexdigest()
        verified = all_ok
    elif isinstance(data, (bool, int, float, str, bytes, Mapping, set, frozenset)) or (
        hasattr(data, "detach") and hasattr(data, "shape")
    ) or (hasattr(data, "tobytes") and hasattr(data, "shape") and hasattr(data, "dtype")) or (
        _is_torch_module(data)
    ):
        h = hashlib.sha256()
        verified = _hash_sample_element(data, h)
        info["content_sha256"] = h.hexdigest()

    canonical = json.dumps(info, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(canonical).hexdigest()[:24]
    if verified:
        return DataIdentity(fingerprint=digest, verified=True, kind="verified_content")
    return DataIdentity(fingerprint=f"approx:{digest}", verified=False, kind="approximate")


def compute_data_fingerprint(data: Any, *, strict: bool = False) -> str:
    """Return canonical data fingerprint string; raise RecoveryError when ``strict=True`` and unverified."""
    ident = compute_data_identity(data)
    if strict and not ident.verified:
        raise RecoveryError(
            f"Data source of type {type(data).__name__!r} only has an approximate diagnostic fingerprint "
            f"({ident.fingerprint}); strict recovery requires supported in-memory data or an explicit "
            f"'_lambdatrain_content_id' / 'lambdatrain_content_id()' provider",
            code="UNVERIFIED_DATA_IDENTITY",
        )
    return ident.fingerprint


def _validate_safe_payload(obj: Any, path: str = "root") -> None:
    """Reject arbitrary non-tensor Python objects before writing to a trusted weights-only file."""
    if obj is None or isinstance(obj, (bool, int, float, str, bytes)):
        return
    if type(obj).__module__.startswith("torch") and hasattr(obj, "dtype") and hasattr(obj, "shape"):
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            if not isinstance(k, (str, int)):
                raise CheckpointError(
                    f"Unsupported dict key type {type(k).__name__} at {path}",
                    code="UNSAFE_CHECKPOINT_PAYLOAD",
                )
            _validate_safe_payload(v, f"{path}.{k}")
        return
    if isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _validate_safe_payload(v, f"{path}[{i}]")
        return
    raise CheckpointError(
        f"Unsupported object type {type(obj).__name__} at {path}; arbitrary Python objects cannot be stored in safe checkpoints",
        code="UNSAFE_CHECKPOINT_PAYLOAD",
    )


@dataclass(frozen=True)
class CheckpointMetadata:
    """Authoritative metadata & integrity manifest for a committed checkpoint generation."""

    checkpoint_id: str
    kind: str  # "latest" | "best" | "candidate" | "accepted" | "init" | "exported"
    format_version: str = CHECKPOINT_FORMAT_VERSION
    recovery_boundary: str = RecoveryBoundary.EPOCH.value
    epoch: int = 0
    step: int = 0
    config_id: str | None = None
    model_fingerprint: str | None = None
    objective_fingerprint: str | None = None
    population_id: str | None = None
    stage_id: str | None = None
    iteration: int | None = None
    monitor_name: str | None = None
    monitor_value: float | None = None
    payload_sha256: str = ""
    payload_size_bytes: int = 0
    generation_id: str = ""
    immutable: bool = False
    extra: dict[str, Any] = field(default_factory=dict)


class LocalCheckpointStore:
    """Atomic generation-based local checkpoint store.

    Publication protocol:
    1. Stage ``state.pt`` and ``manifest.json`` into ``<id>/.staging_<gen>/``.
    2. Compute SHA-256 and byte size of ``state.pt`` and write ``manifest.json``.
    3. Rename staging directory to ``<id>/gen_<gen>/``.
    4. Atomically replace ``<id>/CURRENT.json`` pointing to ``gen_<gen>``.

    An interruption at any step before step 4 leaves the previous committed generation
    intact and recoverable.
    """

    def __init__(self, root_dir: str | Path) -> None:
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)

    def _entry_dir(self, checkpoint_id: str) -> Path:
        safe = checkpoint_id.replace("/", "_").replace("..", "_")
        return self.root_dir / safe

    def _current_gen_dir(self, checkpoint_id: str) -> Path | None:
        entry_dir = self._entry_dir(checkpoint_id)
        ptr_file = entry_dir / "CURRENT.json"
        if ptr_file.exists():
            try:
                ptr = json.loads(ptr_file.read_text(encoding="utf-8"))
                gen = str(ptr["generation"])
                gen_dir = entry_dir / gen
                if (gen_dir / "manifest.json").exists() and (gen_dir / "state.pt").exists():
                    return gen_dir
            except Exception:
                return None
        # Backward compatibility with flat v1 layout if present
        if (entry_dir / "manifest.json").exists() and (entry_dir / "state.pt").exists():
            return entry_dir
        return None

    def exists(self, checkpoint_id: str) -> bool:
        return self._current_gen_dir(checkpoint_id) is not None

    def save_torch(
        self,
        checkpoint_id: str,
        payload: Mapping[str, Any],
        *,
        kind: str = "latest",
        epoch: int = 0,
        step: int = 0,
        config_id: str | None = None,
        model_fingerprint: str | None = None,
        objective_fingerprint: str | None = None,
        population_id: str | None = None,
        stage_id: str | None = None,
        iteration: int | None = None,
        monitor_name: str | None = None,
        monitor_value: float | None = None,
        recovery_boundary: RecoveryBoundary = RecoveryBoundary.EPOCH,
        immutable: bool = False,
        extra: Mapping[str, Any] | None = None,
        _fault_before_commit: Any = None,
    ) -> CheckpointMetadata:
        """Atomically publish a new committed checkpoint generation."""
        import torch

        entry_dir = self._entry_dir(checkpoint_id)
        prev_gen = self._current_gen_dir(checkpoint_id)
        if prev_gen is not None:
            existing = json.loads((prev_gen / "manifest.json").read_text(encoding="utf-8"))
            if existing.get("immutable", False):
                raise CheckpointError(
                    f"Checkpoint {checkpoint_id!r} is immutable and cannot be overwritten",
                    code="IMMUTABLE_CHECKPOINT",
                )

        _validate_safe_payload(dict(payload))
        entry_dir.mkdir(parents=True, exist_ok=True)
        gen_token = uuid.uuid4().hex[:12]
        staging_dir = entry_dir / f".staging_{gen_token}"
        final_gen_name = f"gen_{gen_token}"
        final_gen_dir = entry_dir / final_gen_name
        staging_dir.mkdir(parents=True, exist_ok=False)

        try:
            state_path = staging_dir / "state.pt"
            torch.save(dict(payload), state_path)
            digest = _sha256_file(state_path)
            size_bytes = int(state_path.stat().st_size)

            meta = CheckpointMetadata(
                checkpoint_id=checkpoint_id,
                kind=kind,
                recovery_boundary=recovery_boundary.value,
                epoch=int(epoch),
                step=int(step),
                config_id=config_id,
                model_fingerprint=model_fingerprint,
                objective_fingerprint=objective_fingerprint,
                population_id=population_id,
                stage_id=stage_id,
                iteration=iteration,
                monitor_name=monitor_name,
                monitor_value=monitor_value,
                payload_sha256=digest,
                payload_size_bytes=size_bytes,
                generation_id=final_gen_name,
                immutable=immutable or (kind == "accepted"),
                extra=dict(extra or {}),
            )
            _atomic_write_json(staging_dir / "manifest.json", asdict(meta))
            os.replace(staging_dir, final_gen_dir)

            if _fault_before_commit is not None:
                _fault_before_commit()

            # Atomic single-pointer commit of the complete generation
            _atomic_write_json(
                entry_dir / "CURRENT.json",
                {"generation": final_gen_name, "payload_sha256": digest, "payload_size_bytes": size_bytes},
            )
        except Exception:
            if staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)
            raise

        # Clean up superseded previous generation only AFTER new generation is committed
        if prev_gen is not None and prev_gen != entry_dir and prev_gen != final_gen_dir:
            shutil.rmtree(prev_gen, ignore_errors=True)
        return meta

    def read_metadata(self, checkpoint_id: str) -> CheckpointMetadata:
        gen_dir = self._current_gen_dir(checkpoint_id)
        if gen_dir is None:
            raise CheckpointError(f"Checkpoint {checkpoint_id!r} not found", code="CHECKPOINT_NOT_FOUND")
        raw = json.loads((gen_dir / "manifest.json").read_text(encoding="utf-8"))
        return CheckpointMetadata(**raw)

    def load_torch(
        self,
        checkpoint_id: str,
        *,
        expected_config_id: str | None = None,
        expected_model_fingerprint: str | None = None,
        expected_objective_fingerprint: str | None = None,
        expected_population_id: str | None = None,
        expected_sha256: str | None = None,
        map_location: Any = "cpu",
    ) -> tuple[dict[str, Any], CheckpointMetadata]:
        """Verify integrity and scientific compatibility, then load safely with ``weights_only=True``."""
        import torch

        gen_dir = self._current_gen_dir(checkpoint_id)
        if gen_dir is None:
            raise CheckpointError(f"Checkpoint {checkpoint_id!r} not found", code="CHECKPOINT_NOT_FOUND")
        meta = self.read_metadata(checkpoint_id)
        if meta.format_version != CHECKPOINT_FORMAT_VERSION:
            raise RecoveryError(
                f"Incompatible checkpoint format version: {meta.format_version!r}",
                code="FORMAT_MISMATCH",
            )
        if expected_config_id is not None and meta.config_id is not None and meta.config_id != expected_config_id:
            raise RecoveryError(
                f"Checkpoint config_id {meta.config_id!r} != expected {expected_config_id!r}",
                code="CONFIG_MISMATCH",
            )
        if (
            expected_model_fingerprint is not None
            and meta.model_fingerprint is not None
            and meta.model_fingerprint != expected_model_fingerprint
        ):
            raise RecoveryError(
                f"Checkpoint model architecture fingerprint {meta.model_fingerprint!r} != expected {expected_model_fingerprint!r}",
                code="MODEL_ARCHITECTURE_MISMATCH",
            )
        if expected_objective_fingerprint is not None and expected_objective_fingerprint.startswith("approx"):
            raise RecoveryError(
                f"Cannot authorize strict checkpoint recovery with approximate objective identity {expected_objective_fingerprint!r}; "
                "attach '_lambdatrain_objective_id' / '_lambdatrain_component_id' or implement 'lambdatrain_identity()'",
                code="UNVERIFIED_OBJECTIVE_IDENTITY",
            )
        if (
            expected_objective_fingerprint is not None
            and meta.objective_fingerprint is not None
            and meta.objective_fingerprint.startswith("approx")
        ):
            raise RecoveryError(
                f"Stored checkpoint objective_fingerprint {meta.objective_fingerprint!r} is approximate and cannot authorize strict recovery",
                code="UNVERIFIED_OBJECTIVE_IDENTITY",
            )
        if (
            expected_objective_fingerprint is not None
            and meta.objective_fingerprint is not None
            and meta.objective_fingerprint != expected_objective_fingerprint
        ):
            raise RecoveryError(
                f"Checkpoint objective fingerprint {meta.objective_fingerprint!r} != expected {expected_objective_fingerprint!r}",
                code="OBJECTIVE_MISMATCH",
            )
        if expected_population_id is not None:
            parts = expected_population_id.split("|")
            if any(p.startswith("approx") for p in parts):
                raise RecoveryError(
                    f"Cannot authorize strict checkpoint recovery with approximate data identity {expected_population_id!r}; "
                    "use supported in-memory data or attach '_lambdatrain_content_id'",
                    code="UNVERIFIED_DATA_IDENTITY",
                )
        if meta.population_id is not None:
            meta_parts = meta.population_id.split("|")
            if expected_population_id is not None and any(p.startswith("approx") for p in meta_parts):
                raise RecoveryError(
                    f"Stored checkpoint population_id {meta.population_id!r} is approximate and cannot authorize strict recovery",
                    code="UNVERIFIED_DATA_IDENTITY",
                )
        if (
            expected_population_id is not None
            and meta.population_id is not None
            and meta.population_id != expected_population_id
        ):
            raise RecoveryError(
                f"Checkpoint population_id {meta.population_id!r} != expected {expected_population_id!r}",
                code="POPULATION_MISMATCH",
            )

        state_path = gen_dir / "state.pt"
        if not state_path.exists():
            raise CheckpointError(f"Checkpoint state file missing for {checkpoint_id!r}", code="CHECKPOINT_CORRUPT")
        actual_sha = _sha256_file(state_path)
        if actual_sha != meta.payload_sha256:
            raise CheckpointError(
                f"SHA-256 checksum mismatch for checkpoint {checkpoint_id!r}: expected {meta.payload_sha256}, got {actual_sha}",
                code="CHECKSUM_MISMATCH",
            )
        if expected_sha256 is not None and actual_sha != expected_sha256:
            raise CheckpointError(
                f"Checkpoint {checkpoint_id!r} content changed (expected {expected_sha256}, got {actual_sha})",
                code="CONTENT_MODIFIED",
            )

        try:
            payload = torch.load(state_path, map_location=map_location, weights_only=True)
        except Exception as exc:
            raise CheckpointError(
                f"Safe weights_only load failed for checkpoint {checkpoint_id!r}: {exc}",
                code="UNSAFE_LOAD_FAILED",
            ) from exc
        if not isinstance(payload, dict):
            raise CheckpointError("Checkpoint payload must deserialize to a dict", code="CHECKPOINT_CORRUPT")
        return payload, meta

    def save_json_receipt(self, receipt_name: str, payload: Mapping[str, Any]) -> Path:
        """Atomically persist a JSON stage/round receipt."""
        path = self.root_dir / f"{receipt_name}.json"
        _atomic_write_json(path, payload)
        return path

    def load_json_receipt(self, receipt_name: str) -> dict[str, Any] | None:
        path = self.root_dir / f"{receipt_name}.json"
        if not path.exists():
            return None
        return dict(json.loads(path.read_text(encoding="utf-8")))
