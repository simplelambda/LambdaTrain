"""Composable learning objectives connecting models, bindings, losses, and observations."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from lambdatrain.bindings import (
    ModelInputBinding,
    invoke_model,
    normalize_model_outputs,
    resolve_bindings,
)
from lambdatrain.core.errors import ContractError


def detach_tree(obj: Any) -> Any:
    """Detach tensors in nested structures so metrics/telemetry never retain autograd graphs."""
    if type(obj).__module__.startswith("torch") and hasattr(obj, "detach"):
        return obj.detach()
    if isinstance(obj, dict):
        return {k: detach_tree(v) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return tuple(detach_tree(v) for v in obj)
    if isinstance(obj, list):
        return [detach_tree(v) for v in obj]
    return obj


@dataclass
class ObjectiveResult:
    """Structured outcome of an Objective computation."""

    loss: Any  # differentiable scalar tensor or None when skip_step=True
    loss_components: dict[str, float] = field(default_factory=dict)
    term_losses: dict[str, Any] = field(default_factory=dict)
    term_weights: dict[str, float] = field(default_factory=dict)
    predictions: Any = None
    representations: dict[str, Any] = field(default_factory=dict)
    metric_observations: dict[str, Any] = field(default_factory=dict)
    valid: bool = True
    skip_step: bool = False
    reduction_stats: dict[str, Any] = field(default_factory=dict)


class LossAccumulator:
    """Scientifically exact numerator/denominator loss aggregator across batches.

    Guarantees that evaluation loss is invariant to batch partitioning for
    mean, weighted_mean, sum, and non-overlapping group reductions, and tracks
    independent denominators per loss term in composite objectives.
    """

    def __init__(self) -> None:
        self._numerators: dict[str, float] = {}
        self._denominators: dict[str, float] = {}
        self._weights: dict[str, float] = {}
        self._reductions: dict[str, str] = {}
        self._fallback_sum: float = 0.0
        self._fallback_batches: int = 0

    def update(self, result: ObjectiveResult) -> None:
        if result.skip_step or not result.valid:
            return
        if result.reduction_stats:
            for name, st in result.reduction_stats.items():
                self._numerators[name] = self._numerators.get(name, 0.0) + float(st.numerator)
                red = getattr(st, "reduction", "mean")
                self._reductions[name] = red
                if red == "sum":
                    self._denominators[name] = 1.0
                else:
                    self._denominators[name] = self._denominators.get(name, 0.0) + float(st.denominator)
                self._weights[name] = float(result.term_weights.get(name, 1.0))
        elif result.loss is not None:
            self._fallback_sum += float(result.loss.detach().item())
            self._fallback_batches += 1

    def compute(self) -> tuple[float | None, dict[str, float | None]]:
        if self._numerators:
            components: dict[str, float | None] = {}
            total = 0.0
            any_defined = False
            for name, num in self._numerators.items():
                denom = self._denominators.get(name, 0.0)
                if denom <= 0.0:
                    components[name] = None
                else:
                    val = num / denom
                    components[name] = val
                    total += self._weights.get(name, 1.0) * val
                    any_defined = True
            return (total if any_defined else None), components
        if self._fallback_batches > 0:
            return self._fallback_sum / self._fallback_batches, {}
        return None, {}


@dataclass(frozen=True)
class BoundLossTerm:
    """A single loss module/callable bound to dotted paths in ``{batch, outputs}``."""

    name: str
    loss: Any
    inputs: dict[str, str]
    weight: float = 1.0
    optional_inputs: tuple[str, ...] = ()
    skip_on_empty: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ContractError("BoundLossTerm.name must be non-empty")
        if self.weight < 0.0:
            raise ContractError("BoundLossTerm.weight must be >= 0")


class Objective:
    """Base learning objective interface.

    Objectives may own auxiliary trainable parameters (e.g. learnable temperature
    in InfoNCELoss or task uncertainty weights) via ``parameters()`` / ``named_parameters()``.
    """

    def parameters(self) -> list[Any]:
        return []

    def named_parameters(self) -> list[tuple[str, Any]]:
        return []

    def compute(self, model: Any, batch: Any, context: Any = None) -> ObjectiveResult:
        raise NotImplementedError


class DeclarativeObjective(Objective):
    """Declarative multi-term objective binding model inputs and one or more losses."""

    def __init__(
        self,
        terms: Sequence[BoundLossTerm],
        *,
        model_inputs: Any = None,
        default_output_key: str = "predictions",
    ) -> None:
        if not terms:
            raise ContractError("DeclarativeObjective requires at least one BoundLossTerm")
        names = [t.name for t in terms]
        if len(set(names)) != len(names):
            raise ContractError(f"Duplicate loss term names in DeclarativeObjective: {names}")
        self.terms = tuple(terms)
        self.model_inputs = ModelInputBinding.from_spec(model_inputs)
        self.default_output_key = default_output_key

    def parameters(self) -> list[Any]:
        params: list[Any] = []
        seen: set[int] = set()
        for term in self.terms:
            if hasattr(term.loss, "parameters"):
                for p in term.loss.parameters():
                    if id(p) not in seen:
                        seen.add(id(p))
                        params.append(p)
        return params

    def named_parameters(self) -> list[tuple[str, Any]]:
        named: list[tuple[str, Any]] = []
        seen: set[int] = set()
        for term in self.terms:
            if hasattr(term.loss, "named_parameters"):
                for pname, p in term.loss.named_parameters():
                    if id(p) not in seen:
                        seen.add(id(p))
                        named.append((f"objective.{term.name}.{pname}", p))
        return named

    def compute(self, model: Any, batch: Any, context: Any = None) -> ObjectiveResult:
        raw_outputs = invoke_model(model, batch, self.model_inputs)
        outputs_map = normalize_model_outputs(raw_outputs, default_key=self.default_output_key)
        ctx = {"batch": batch, "outputs": outputs_map, "raw_outputs": raw_outputs}

        total_loss: Any = None
        components: dict[str, float] = {}
        term_losses: dict[str, Any] = {}
        term_weights: dict[str, float] = {}
        stats: dict[str, Any] = {}
        active_terms = 0

        for term in self.terms:
            kwargs = resolve_bindings(ctx, term.inputs, optional=term.optional_inputs)
            try:
                term_loss = term.loss(**kwargs)
            except ContractError as exc:
                if term.skip_on_empty and exc.code == "EMPTY_SUPERVISION":
                    continue
                raise
            st = getattr(term.loss, "last_stats", None)
            if st is None:
                st = _infer_native_loss_stats(term.loss, term_loss, kwargs.get("targets"))
            if st is not None:
                stats[term.name] = st
                if st.valid_count == 0 and term.skip_on_empty:
                    continue
            term_losses[term.name] = term_loss
            term_weights[term.name] = float(term.weight)
            weighted = term_loss * term.weight if term.weight != 1.0 else term_loss
            components[term.name] = float(term_loss.detach().item())
            total_loss = weighted if total_loss is None else total_loss + weighted
            active_terms += 1

        if active_terms == 0:
            return ObjectiveResult(
                loss=None,
                loss_components=components,
                term_losses={},
                term_weights={},
                predictions=detach_tree(outputs_map),
                metric_observations={"batch": detach_tree(batch), "outputs": detach_tree(outputs_map)},
                valid=False,
                skip_step=True,
                reduction_stats=stats,
            )

        components["total"] = float(total_loss.detach().item())
        return ObjectiveResult(
            loss=total_loss,
            loss_components=components,
            term_losses=term_losses,
            term_weights=term_weights,
            predictions=detach_tree(outputs_map),
            metric_observations={"batch": detach_tree(batch), "outputs": detach_tree(outputs_map)},
            valid=True,
            skip_step=False,
            reduction_stats=stats,
        )


class SupervisedObjective(Objective):
    """Concise ordinary supervised objective supporting native PyTorch losses or LambdaTrain losses."""

    def __init__(
        self,
        loss: Any,
        *,
        model_inputs: Any = None,
        prediction_key: str | None = None,
        target_key: str | None = None,
        mask_key: str | None = None,
        weight_key: str | None = None,
        loss_name: str = "loss",
    ) -> None:
        self.loss = loss
        self.model_inputs = ModelInputBinding.from_spec(model_inputs)
        self.prediction_key = prediction_key
        self.target_key = target_key
        self.mask_key = mask_key
        self.weight_key = weight_key
        self.loss_name = loss_name

    def parameters(self) -> list[Any]:
        return list(self.loss.parameters()) if hasattr(self.loss, "parameters") else []

    def named_parameters(self) -> list[tuple[str, Any]]:
        if hasattr(self.loss, "named_parameters"):
            return [(f"objective.{n}", p) for n, p in self.loss.named_parameters()]
        return []

    def compute(self, model: Any, batch: Any, context: Any = None) -> ObjectiveResult:
        raw_outputs = invoke_model(model, batch, self.model_inputs)
        outputs_map = normalize_model_outputs(raw_outputs, default_key="predictions")

        if self.prediction_key is not None:
            from lambdatrain.bindings import resolve_path

            preds = resolve_path({"outputs": outputs_map, "batch": batch}, self.prediction_key)
        else:
            preds = outputs_map["predictions"] if "predictions" in outputs_map else raw_outputs

        if self.target_key is not None:
            from lambdatrain.bindings import resolve_path

            targets = resolve_path({"outputs": outputs_map, "batch": batch}, self.target_key)
        elif isinstance(batch, (tuple, list)) and len(batch) >= 2:
            targets = batch[1]
        elif isinstance(batch, Mapping):
            for key in ("y", "target", "targets", "label", "labels"):
                if key in batch:
                    targets = batch[key]
                    break
            else:
                raise ContractError(
                    "SupervisedObjective could not locate targets in batch mapping; specify 'target_key' explicitly."
                )
        else:
            raise ContractError(
                "SupervisedObjective requires (x, y) tuple, mapping with 'y'/'targets', or explicit 'target_key'."
            )

        extra_kwargs: dict[str, Any] = {}
        if self.mask_key is not None:
            from lambdatrain.bindings import resolve_path

            extra_kwargs["mask"] = resolve_path({"batch": batch, "outputs": outputs_map}, self.mask_key)
        if self.weight_key is not None:
            from lambdatrain.bindings import resolve_path

            extra_kwargs["weights"] = resolve_path({"batch": batch, "outputs": outputs_map}, self.weight_key)

        loss_val = self.loss(preds, targets, **extra_kwargs) if extra_kwargs else self.loss(preds, targets)
        scalar = float(loss_val.detach().item())
        st = getattr(self.loss, "last_stats", None)
        if st is None:
            st = _infer_native_loss_stats(self.loss, loss_val, targets)
        stats_map = {self.loss_name: st} if st is not None else {}
        return ObjectiveResult(
            loss=loss_val,
            loss_components={self.loss_name: scalar, "total": scalar},
            term_losses={self.loss_name: loss_val},
            term_weights={self.loss_name: 1.0},
            predictions=detach_tree(outputs_map),
            metric_observations={
                "batch": detach_tree(batch),
                "outputs": detach_tree(outputs_map),
                "predictions": detach_tree(preds),
                "targets": detach_tree(targets),
            },
            valid=True,
            skip_step=False,
            reduction_stats=stats_map,
        )


def _infer_native_loss_stats(loss_obj: Any, loss_val: Any, targets: Any) -> Any:
    """Infer ReductionStats for native PyTorch losses (e.g. nn.CrossEntropyLoss, nn.MSELoss)."""
    from lambdatrain.losses.base import ReductionStats

    red = str(getattr(loss_obj, "reduction", "mean")).lower()
    if red not in {"mean", "sum"}:
        return None
    val_f = float(loss_val.detach().item())
    if red == "sum":
        n = int(targets.numel()) if hasattr(targets, "numel") else 1
        return ReductionStats(numerator=val_f, denominator=1.0, valid_count=n, total_count=n, reduction="sum")
    if targets is None or not hasattr(targets, "numel"):
        return None
    ignore_idx = getattr(loss_obj, "ignore_index", None)
    if ignore_idx is not None and hasattr(targets, "ne"):
        valid = int(targets.ne(ignore_idx).sum().item())
    else:
        valid = int(targets.numel())
    total = int(targets.numel())
    return ReductionStats(
        numerator=val_f * float(valid),
        denominator=float(valid),
        valid_count=valid,
        total_count=total,
        reduction="mean",
    )


class CallableObjective(Objective):
    """Wrap an arbitrary user Python callable ``fn(model, batch, context) -> ObjectiveResult``.

    Optionally accepts ``manual_step(model, batch, optimizers, context) -> ObjectiveResult``
    for explicit manual / alternating optimization with one or more optimizers.
    """

    def __init__(
        self,
        fn: Callable[..., ObjectiveResult] | None = None,
        *,
        manual_step: Callable[..., ObjectiveResult] | None = None,
        modules: Sequence[Any] = (),
    ) -> None:
        if fn is None and manual_step is None:
            raise ContractError("CallableObjective requires 'fn' and/or 'manual_step'")
        if fn is not None and not callable(fn):
            raise ContractError("CallableObjective 'fn' must be callable")
        if manual_step is not None and not callable(manual_step):
            raise ContractError("CallableObjective 'manual_step' must be callable")
        self._fn = fn
        self._manual_step = manual_step
        self._modules = tuple(modules)

    @property
    def supports_manual_optimization(self) -> bool:
        return self._manual_step is not None

    def manual_step(self, model: Any, batch: Any, optimizers: Sequence[Any], context: Any = None) -> ObjectiveResult:
        if self._manual_step is None:
            raise ContractError("CallableObjective was not configured with a 'manual_step' callable")
        res = self._manual_step(model, batch, optimizers, context)
        if not isinstance(res, ObjectiveResult):
            raise ContractError(f"manual_step must return ObjectiveResult, got {type(res).__name__}")
        return res

    def parameters(self) -> list[Any]:
        params: list[Any] = []
        seen: set[int] = set()
        for m in self._modules:
            if hasattr(m, "parameters"):
                for p in m.parameters():
                    if id(p) not in seen:
                        seen.add(id(p))
                        params.append(p)
        return params

    def named_parameters(self) -> list[tuple[str, Any]]:
        named: list[tuple[str, Any]] = []
        seen: set[int] = set()
        for idx, m in enumerate(self._modules):
            if hasattr(m, "named_parameters"):
                for n, p in m.named_parameters():
                    if id(p) not in seen:
                        seen.add(id(p))
                        named.append((f"objective.mod{idx}.{n}", p))
        return named

    def compute(self, model: Any, batch: Any, context: Any = None) -> ObjectiveResult:
        if self._fn is None:
            raise ContractError("CallableObjective has no 'fn' for standard compute(); use manual_optimization=True")
        res = self._fn(model, batch, context)
        if not isinstance(res, ObjectiveResult):
            raise ContractError(
                f"Custom objective must return ObjectiveResult, got {type(res).__name__}"
            )
        return res
