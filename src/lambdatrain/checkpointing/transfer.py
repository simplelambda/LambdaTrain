"""Transfer learning, partial state transfer, and explicit parameter/buffer freezing policies."""

from __future__ import annotations

import fnmatch
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from lambdatrain.core.errors import ContractError


@dataclass(frozen=True)
class FreezePolicy:
    """Explicit freezing policy distinguishing requires_grad from BatchNorm/module training mode."""

    patterns: tuple[str, ...] = ()
    freeze_batchnorm_stats: bool = True
    set_eval_mode: bool = True

    def matches(self, name: str) -> bool:
        return any(fnmatch.fnmatch(name, pat) or name.startswith(pat) for pat in self.patterns)


def apply_freeze_policy(model: Any, policy: FreezePolicy) -> dict[str, list[str]]:
    """Freeze matching parameters and optionally freeze BatchNorm running stats & module modes."""
    frozen_params: list[str] = []
    trainable_params: list[str] = []
    frozen_modules: list[str] = []

    for name, param in model.named_parameters():
        if policy.matches(name):
            param.requires_grad = False
            frozen_params.append(name)
        else:
            trainable_params.append(name)

    if policy.set_eval_mode or policy.freeze_batchnorm_stats:
        for mod_name, module in model.named_modules():
            if not mod_name:
                continue
            if policy.matches(mod_name):
                if policy.set_eval_mode:
                    module.eval()
                    frozen_modules.append(mod_name)
                if policy.freeze_batchnorm_stats and hasattr(module, "track_running_stats"):
                    module.eval()
    return {
        "frozen_parameters": frozen_params,
        "trainable_parameters": trainable_params,
        "frozen_modules": frozen_modules,
    }


def keep_frozen_modules_in_eval(model: Any, frozen_module_names: Sequence[str]) -> None:
    """Re-apply eval() on frozen submodules after ``model.train()`` so BatchNorm stats stay frozen."""
    if not frozen_module_names:
        return
    frozen_set = set(frozen_module_names)
    for mod_name, module in model.named_modules():
        if mod_name in frozen_set:
            module.eval()


@dataclass(frozen=True)
class TransferReport:
    """Auditable report of a learned-state transfer operation."""

    transferred_keys: tuple[str, ...]
    skipped_source_keys: tuple[str, ...]
    unmatched_target_keys: tuple[str, ...]
    remapped: dict[str, str] = field(default_factory=dict)


def transfer_state_dict(
    source: Any,
    target: Any,
    *,
    include: Sequence[str] = (),
    exclude: Sequence[str] = (),
    remap: Mapping[str, str] | None = None,
    strict_shapes: bool = True,
    allow_empty: bool = False,
    adapter: Callable[[Any, Any], Any] | None = None,
) -> TransferReport:
    """Transfer selected learned state from a source module/state_dict into a target nn.Module.

    Supports external transfer adapters (e.g. from LambdaModels) via ``adapter`` without
    requiring LambdaTrain to import external model libraries.
    """
    if adapter is not None:
        res = adapter(source, target)
        if isinstance(res, TransferReport):
            return res
        transferred = tuple(
            getattr(res, "transferred_keys", None)
            or getattr(res, "transferred", None)
            or getattr(res, "copied_keys", None)
            or ()
        )
        return TransferReport(transferred_keys=transferred, skipped_source_keys=(), unmatched_target_keys=())

    import torch

    src_sd = source.state_dict() if hasattr(source, "state_dict") else dict(source)
    tgt_sd = target.state_dict()
    remap_map = dict(remap or {})

    def _selected(key: str) -> bool:
        if include and not any(fnmatch.fnmatch(key, p) or key.startswith(p) for p in include):
            return False
        if exclude and any(fnmatch.fnmatch(key, p) or key.startswith(p) for p in exclude):
            return False
        return True

    def _remap_key(key: str) -> str:
        for old_prefix, new_prefix in remap_map.items():
            if key == old_prefix:
                return new_prefix
            if key.startswith(old_prefix):
                return new_prefix + key[len(old_prefix) :]
        return key

    to_copy: dict[str, torch.Tensor] = {}
    remapped_used: dict[str, str] = {}
    skipped: list[str] = []

    for src_key, src_val in src_sd.items():
        if not _selected(src_key):
            skipped.append(src_key)
            continue
        dst_key = _remap_key(src_key)
        if dst_key not in tgt_sd:
            skipped.append(src_key)
            continue
        dst_val = tgt_sd[dst_key]
        if tuple(src_val.shape) != tuple(dst_val.shape):
            if strict_shapes:
                raise ContractError(
                    f"Shape mismatch transferring {src_key!r} {tuple(src_val.shape)} -> {dst_key!r} {tuple(dst_val.shape)}",
                    code="TRANSFER_SHAPE_MISMATCH",
                )
            skipped.append(src_key)
            continue
        to_copy[dst_key] = src_val.detach().to(device=dst_val.device, dtype=dst_val.dtype)
        if dst_key != src_key:
            remapped_used[src_key] = dst_key

    if not to_copy and not allow_empty:
        raise ContractError("transfer_state_dict matched zero compatible keys", code="EMPTY_TRANSFER")

    with torch.no_grad():
        for dst_key, val in to_copy.items():
            tgt_sd[dst_key].copy_(val)

    unmatched_target = tuple(k for k in tgt_sd.keys() if k not in to_copy)
    return TransferReport(
        transferred_keys=tuple(sorted(to_copy.keys())),
        skipped_source_keys=tuple(sorted(skipped)),
        unmatched_target_keys=unmatched_target,
        remapped=remapped_used,
    )
