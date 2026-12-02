"""Polymorphic, catalog-driven optimizer and learning-rate scheduler construction."""

from __future__ import annotations

import fnmatch
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from lambdatrain.config.schema import ComponentSpec, OptimizerConfig, SchedulerConfig
from lambdatrain.core.errors import ConfigurationError, ContractError, UnknownComponentError
from lambdatrain.core.types import SchedulerInterval
from lambdatrain.registry import ComponentCatalog, default_catalog


@dataclass(frozen=True)
class SchedulerContext:
    """Explicit runtime construction context for catalog-registered learning-rate schedulers."""

    interval: SchedulerInterval = SchedulerInterval.EPOCH
    monitor: str | None = None
    total_steps: int | None = None
    max_epochs: int | None = None
    warmup_steps: int = 0


def estimate_total_optimizer_steps(
    data_or_loader: Any,
    *,
    max_epochs: int | None = None,
    max_steps: int | None = None,
    grad_accum_steps: int = 1,
    batch_size: int | None = None,
    drop_last: bool = False,
) -> int | None:
    """Estimate actual optimizer-step budget accounting for gradient accumulation and incomplete windows.

    Accepts either a ``DataLoader`` (when ``batch_size is None``) or a dataset + ``batch_size``.
    Returns ``None`` when neither ``max_steps`` nor a determinable batch count with ``max_epochs``
    is available (e.g. unsized ``IterableDataset`` without ``max_steps``).
    """
    accum = max(1, int(grad_accum_steps))
    epoch_budget: int | None = None
    if max_epochs is not None and max_epochs > 0:
        try:
            length = len(data_or_loader)
        except TypeError:
            length = None
        if length is not None and length > 0:
            if batch_size is not None and batch_size > 0:
                num_batches = length // batch_size if drop_last else math.ceil(length / batch_size)
            else:
                num_batches = length
            if num_batches > 0:
                opt_steps_per_epoch = math.ceil(num_batches / accum)
                epoch_budget = opt_steps_per_epoch * int(max_epochs)
    if max_steps is not None and max_steps > 0:
        return int(max_steps) if epoch_budget is None else min(int(max_steps), epoch_budget)
    return epoch_budget


def collect_trainable_named_parameters(
    model: Any,
    objective: Any = None,
) -> list[tuple[str, Any]]:
    """Collect unique trainable parameters from model and optional objective without duplication."""
    collected: list[tuple[str, Any]] = []
    seen: set[int] = set()
    if hasattr(model, "named_parameters"):
        for name, param in model.named_parameters():
            if getattr(param, "requires_grad", True) and id(param) not in seen:
                seen.add(id(param))
                collected.append((name, param))
    if objective is not None and hasattr(objective, "named_parameters"):
        for name, param in objective.named_parameters():
            if getattr(param, "requires_grad", True) and id(param) not in seen:
                seen.add(id(param))
                collected.append((name, param))
    return collected


def select_parameter_groups(
    model: Any,
    *,
    objective: Any = None,
    group_specs: Sequence[Mapping[str, Any]] = (),
    base_lr: float = 1e-3,
    base_weight_decay: float = 0.0,
) -> list[dict[str, Any]]:
    """Partition trainable parameters into non-overlapping optimizer parameter groups."""
    named_params = collect_trainable_named_parameters(model, objective)
    if not group_specs:
        return [
            {
                "name": "default",
                "params": [p for _, p in named_params],
                "lr": base_lr,
                "weight_decay": base_weight_decay,
            }
        ]

    assigned: dict[int, str] = {}
    groups: list[dict[str, Any]] = []

    for idx, spec in enumerate(group_specs):
        gname = str(spec.get("name", f"group_{idx}"))
        patterns = spec.get("patterns", spec.get("pattern", ()))
        if isinstance(patterns, str):
            patterns = (patterns,)
        predicate = spec.get("predicate")
        g_params: list[Any] = []
        for pname, param in named_params:
            matched = False
            if predicate is not None and callable(predicate):
                matched = bool(predicate(pname, param))
            elif patterns:
                matched = any(fnmatch.fnmatch(pname, pat) or pname.startswith(pat) for pat in patterns)
            if matched:
                if id(param) in assigned:
                    raise ContractError(
                        f"Parameter {pname!r} matched multiple optimizer groups: {assigned[id(param)]!r} and {gname!r}",
                        code="DUPLICATE_PARAMETER_GROUP",
                    )
                assigned[id(param)] = gname
                g_params.append(param)
        if g_params:
            group_dict: dict[str, Any] = {
                "name": gname,
                "params": g_params,
                "lr": float(spec.get("lr", base_lr)),
                "weight_decay": float(spec.get("weight_decay", base_weight_decay)),
            }
            for k, v in spec.items():
                if k not in {"name", "patterns", "pattern", "predicate", "lr", "weight_decay"}:
                    group_dict[k] = v
            groups.append(group_dict)

    remainder = [p for _, p in named_params if id(p) not in assigned]
    if remainder:
        groups.append(
            {
                "name": "default",
                "params": remainder,
                "lr": base_lr,
                "weight_decay": base_weight_decay,
            }
        )
    return groups


# ---------------------------------------------------------------------------
# Built-in registered optimizer factories (consumed via ComponentCatalog)
# ---------------------------------------------------------------------------
def make_adam(params: Any, *, lr: float = 1e-3, weight_decay: float = 0.0, **kwargs: Any) -> Any:
    import torch.optim as optim

    return optim.Adam(params, lr=lr, weight_decay=weight_decay, **kwargs)


def make_adamw(params: Any, *, lr: float = 1e-3, weight_decay: float = 0.0, **kwargs: Any) -> Any:
    import torch.optim as optim

    return optim.AdamW(params, lr=lr, weight_decay=weight_decay, **kwargs)


def make_sgd(params: Any, *, lr: float = 1e-3, weight_decay: float = 0.0, **kwargs: Any) -> Any:
    import torch.optim as optim

    return optim.SGD(params, lr=lr, weight_decay=weight_decay, **kwargs)


def make_rmsprop(params: Any, *, lr: float = 1e-3, weight_decay: float = 0.0, **kwargs: Any) -> Any:
    import torch.optim as optim

    return optim.RMSprop(params, lr=lr, weight_decay=weight_decay, **kwargs)


# ---------------------------------------------------------------------------
# Built-in registered scheduler factories (consumed via ComponentCatalog)
# ---------------------------------------------------------------------------
def make_step_lr(optimizer: Any, *, step_size: int = 10, gamma: float = 0.1, **kwargs: Any) -> Any:
    import torch.optim.lr_scheduler as lr_sched

    return lr_sched.StepLR(optimizer, step_size=int(step_size), gamma=float(gamma), **kwargs)


def make_cosine_lr(
    optimizer: Any,
    *,
    T_max: int | None = None,
    eta_min: float = 0.0,
    context: SchedulerContext | None = None,
    **kwargs: Any,
) -> Any:
    import torch.optim.lr_scheduler as lr_sched

    if T_max is not None:
        t_max = int(T_max)
    elif context is not None:
        if context.interval == SchedulerInterval.STEP:
            t_max_opt = context.total_steps
        else:
            t_max_opt = context.max_epochs if context.max_epochs is not None else context.total_steps
        if t_max_opt is None or t_max_opt < 1:
            raise ConfigurationError(
                "CosineAnnealingLR requires explicit 'T_max' or a determinable step/epoch budget",
                code="INDETERMINATE_SCHEDULER_BUDGET",
            )
        t_max = int(t_max_opt)
    else:
        raise ConfigurationError(
            "CosineAnnealingLR requires explicit 'T_max' or a SchedulerContext with a valid budget",
            code="INDETERMINATE_SCHEDULER_BUDGET",
        )
    return lr_sched.CosineAnnealingLR(optimizer, T_max=max(1, t_max), eta_min=float(eta_min), **kwargs)


def make_exponential_lr(optimizer: Any, *, gamma: float = 0.95, **kwargs: Any) -> Any:
    import torch.optim.lr_scheduler as lr_sched

    return lr_sched.ExponentialLR(optimizer, gamma=float(gamma), **kwargs)


def make_reduce_on_plateau(
    optimizer: Any,
    *,
    mode: Literal["min", "max"] = "min",
    factor: float = 0.1,
    patience: int = 10,
    **kwargs: Any,
) -> Any:
    import torch.optim.lr_scheduler as lr_sched

    if mode not in ("min", "max"):
        raise ConfigurationError(f"ReduceLROnPlateau mode must be 'min' or 'max', got {mode!r}")
    return lr_sched.ReduceLROnPlateau(
        optimizer,
        mode=mode,
        factor=float(factor),
        patience=int(patience),
        **kwargs,
    )


def make_warmup_cosine_lr(
    optimizer: Any,
    *,
    warmup_steps: int | None = None,
    total_steps: int | None = None,
    context: SchedulerContext | None = None,
    **kwargs: Any,
) -> Any:
    import torch.optim.lr_scheduler as lr_sched

    warmup = max(0, int(warmup_steps if warmup_steps is not None else (context.warmup_steps if context is not None else 0)))
    if total_steps is not None:
        tot_raw: int | None = int(total_steps)
    elif context is not None:
        tot_raw = context.total_steps if context.interval == SchedulerInterval.STEP else (context.max_epochs or context.total_steps)
    else:
        tot_raw = None
    if tot_raw is None or tot_raw < 1:
        raise ConfigurationError(
            "WarmupCosineLR requires explicit 'total_steps' or a determinable optimizer-step/epoch budget",
            code="INDETERMINATE_SCHEDULER_BUDGET",
        )
    tot = max(warmup + 1, int(tot_raw))

    def _lr_lambda(step: int) -> float:
        if warmup > 0 and step < warmup:
            return float(step + 1) / float(warmup)
        progress = min(1.0, float(step - warmup) / float(max(1, tot - warmup)))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return lr_sched.LambdaLR(optimizer, lr_lambda=_lr_lambda, **kwargs)


class SchedulerAdapter:
    """Polymorphic scheduler lifecycle adapter decoupling Trainer from concrete scheduler types.

    Wraps any native PyTorch or custom scheduler with a typed ``SchedulerInterval`` policy
    so training backends call ``on_optimizer_step()``, ``on_epoch_end()``, and
    ``on_metric_observed(scalars)`` without branching on concrete scheduler classes.
    """

    def __init__(
        self,
        scheduler: Any,
        *,
        interval: SchedulerInterval | str = SchedulerInterval.EPOCH,
        monitor: str | None = None,
    ) -> None:
        self.scheduler = scheduler
        self.interval = SchedulerInterval(interval)
        self.monitor = monitor
        if self.interval == SchedulerInterval.METRIC and not self.monitor:
            raise ConfigurationError("Metric-interval SchedulerAdapter requires a non-empty 'monitor'")

    def on_optimizer_step(self) -> bool:
        if self.interval == SchedulerInterval.STEP:
            self.scheduler.step()
            return True
        return False

    def on_epoch_end(self) -> bool:
        if self.interval == SchedulerInterval.EPOCH:
            self.scheduler.step()
            return True
        return False

    def on_metric_observed(self, scalars: Mapping[str, float]) -> bool:
        if self.interval == SchedulerInterval.METRIC and self.monitor is not None and self.monitor in scalars:
            self.scheduler.step(scalars[self.monitor])
            return True
        return False

    def state_dict(self) -> dict[str, Any]:
        return dict(self.scheduler.state_dict())

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.scheduler.load_state_dict(dict(state))


def build_optimizer(
    model: Any,
    config: OptimizerConfig | Callable[..., Any],
    *,
    objective: Any = None,
    catalog: ComponentCatalog | None = None,
) -> Any:
    """Build a native PyTorch or custom registered optimizer via ComponentCatalog (zero hardcoded branches)."""
    if callable(config) and not isinstance(config, OptimizerConfig):
        return config(model, objective)

    groups = select_parameter_groups(
        model,
        objective=objective,
        group_specs=config.param_groups,
        base_lr=config.lr,
        base_weight_decay=config.weight_decay,
    )
    if not any(len(g["params"]) > 0 for g in groups):
        raise ContractError("No trainable parameters found in model or objective", code="NO_TRAINABLE_PARAMETERS")

    cat = catalog or default_catalog()
    key = config.type.lower()
    try:
        desc = cat.get(key)
    except UnknownComponentError:
        try:
            desc = cat.get(f"optimizer.{key}")
        except UnknownComponentError as exc:
            raise ConfigurationError(
                f"Unsupported optimizer type {config.type!r}; register it in ComponentCatalog under category='optimizer'",
                code="UNKNOWN_OPTIMIZER",
            ) from exc

    return cat.build_with_context(
        ComponentSpec(type=desc.id, params=dict(config.params)),
        runtime_args=(groups,),
        runtime_kwargs={"lr": config.lr, "weight_decay": config.weight_decay},
    )


def build_scheduler(
    optimizer: Any,
    config: SchedulerConfig | Callable[[Any], Any] | None,
    *,
    total_steps: int | None = None,
    max_epochs: int | None = None,
    catalog: ComponentCatalog | None = None,
) -> SchedulerAdapter | None:
    """Build a polymorphic SchedulerAdapter via public ComponentCatalog API (zero hardcoded branches)."""
    if config is None:
        return None
    if callable(config) and not isinstance(config, SchedulerConfig):
        raw = config(optimizer)
        return raw if isinstance(raw, SchedulerAdapter) else SchedulerAdapter(raw, interval=SchedulerInterval.EPOCH)

    cat = catalog or default_catalog()
    key = config.type.lower()
    try:
        desc = cat.get(key)
    except UnknownComponentError:
        try:
            desc = cat.get(f"scheduler.{key}")
        except UnknownComponentError as exc:
            raise ConfigurationError(
                f"Unsupported scheduler type {config.type!r}; register it in ComponentCatalog under category='scheduler'",
                code="UNKNOWN_SCHEDULER",
            ) from exc

    interval = SchedulerInterval(config.interval)
    sched_ctx = SchedulerContext(
        interval=interval,
        monitor=config.monitor,
        total_steps=total_steps,
        max_epochs=max_epochs,
        warmup_steps=config.warmup_steps,
    )
    raw_sched = cat.build_with_context(
        ComponentSpec(type=desc.id, params=dict(config.params)),
        runtime_args=(optimizer,),
        context=sched_ctx,
    )
    if isinstance(raw_sched, SchedulerAdapter):
        return raw_sched
    return SchedulerAdapter(raw_sched, interval=interval, monitor=config.monitor)
