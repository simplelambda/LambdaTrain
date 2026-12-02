"""Native PyTorch training, evaluation, and prediction backend with exact loss normalization."""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Mapping, Sequence
from typing import Any

from lambdatrain.backends.base import (
    BackendCapabilities,
    TrainingBackend,
    apply_cpu_thread_limit,
    effective_num_workers,
    resolve_torch_device,
)
from lambdatrain.bindings import invoke_model, normalize_model_outputs
from lambdatrain.checkpointing import (
    LocalCheckpointStore,
    compute_data_fingerprint,
    compute_model_fingerprint,
    compute_objective_fingerprint,
    keep_frozen_modules_in_eval,
)
from lambdatrain.config.loader import dump_config
from lambdatrain.config.schema import TrainerConfig
from lambdatrain.core.errors import BackendError, ConfigurationError, ContractError
from lambdatrain.core.lazy import require_dependency
from lambdatrain.core.reproducibility import capture_rng_state, restore_rng_state, seed_everything
from lambdatrain.core.types import (
    BackendKind,
    EvaluationResult,
    ExecutionContext,
    MetricStatus,
    PredictionResult,
    RecoveryBoundary,
    StopReason,
    TrainingResult,
)
from lambdatrain.data import StructuredBatch, build_dataloader, move_to_device
from lambdatrain.metrics import MetricScheduler
from lambdatrain.monitoring import CheckpointSelectionPolicy, EarlyStoppingPolicy
from lambdatrain.objectives import (
    LossAccumulator,
    Objective,
    ObjectiveResult,
    SupervisedObjective,
    detach_tree,
)
from lambdatrain.optimization import (
    build_optimizer,
    build_scheduler,
    estimate_total_optimizer_steps,
)
from lambdatrain.telemetry import EventKind, LearningEvent, emit_event


def _config_fingerprint(config: TrainerConfig) -> str:
    raw = dump_config(config, format="json").encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def _batch_size_of(batch: Any) -> int:
    if isinstance(batch, StructuredBatch):
        return batch.batch_size
    if isinstance(batch, (tuple, list)) and len(batch) > 0:
        first = batch[0]
        if hasattr(first, "shape") and len(first.shape) > 0:
            return int(first.shape[0])
        if isinstance(first, (list, tuple)):
            return len(first)
    if isinstance(batch, Mapping):
        for v in batch.values():
            if hasattr(v, "shape") and len(v.shape) > 0:
                return int(v.shape[0])
            if isinstance(v, (list, tuple)):
                return len(v)
    return 1


def _extract_sample_ids(batch: Any) -> list[Any]:
    if isinstance(batch, StructuredBatch):
        return list(batch.sample_ids)
    if isinstance(batch, Mapping):
        for k in ("sample_ids", "sample_id", "ids", "id"):
            if k in batch:
                v = batch[k]
                if hasattr(v, "tolist"):
                    return list(v.tolist())
                if isinstance(v, (list, tuple)):
                    return list(v)
    return []


def _snapshot_module_modes(model: Any) -> dict[str, bool]:
    if not hasattr(model, "named_modules"):
        return {}
    return {name: bool(mod.training) for name, mod in model.named_modules()}


def _restore_module_modes(model: Any, modes: Mapping[str, bool]) -> None:
    if not hasattr(model, "named_modules"):
        return
    for name, mod in model.named_modules():
        if name in modes:
            mod.train(modes[name])


class _GradWindowAccumulator:
    """Authoritative exact gradient accumulator across unequal microbatches & weighted composite losses.

    Single unified contract for 1 or N loss terms:
    - Always backpropagates UNWEIGHTED per-term loss tensors ``term_losses[tname]`` scaled by
      each term's local denominator (or 1.0 for ``sum`` reduction), freeing the autograd graph
      immediately after each microbatch.
    - Applies each objective coefficient ``term_weights[tname]`` EXACTLY ONCE in
      ``finalize_gradients()``: ``param.grad = sum_t (weight_t / window_denom_t) * sum_b grad(num_{b,t})``.
    - Handles unequal batch sizes, unequal valid observation counts, terms becoming active or
      inactive between microbatches, and incomplete final accumulation windows identically to
      a single combined batch.
    """

    def __init__(self, params: Sequence[Any], scaler: Any, *, accum_steps: int) -> None:
        self._params = list(params)
        self._scaler = scaler
        self._accum_steps = accum_steps
        self._microbatches = 0
        self._mode: str | None = None  # "direct" | "per_term" | "fallback"
        self._term_grads: dict[str, list[Any]] = {}
        self._term_denoms: dict[str, float] = {}
        self._term_weights: dict[str, float] = {}
        self._term_reductions: dict[str, str] = {}

    @property
    def count(self) -> int:
        return self._microbatches

    def reset(self) -> None:
        self._microbatches = 0
        self._mode = None
        self._term_grads.clear()
        self._term_denoms.clear()
        self._term_weights.clear()
        self._term_reductions.clear()

    def backward(self, obj_res: ObjectiveResult) -> None:
        if obj_res.skip_step or obj_res.loss is None:
            return

        if self._accum_steps == 1:
            self._mode = "direct"
            self._scaler.scale(obj_res.loss).backward()
            self._microbatches += 1
            return

        term_losses = obj_res.term_losses
        stats = obj_res.reduction_stats

        # Unified exact per-term numerator/denominator accumulation for 1 or N loss terms
        if term_losses and stats:
            self._mode = "per_term"
            active_items: list[tuple[str, Any, str, float]] = []
            for tname, tloss in term_losses.items():
                st = stats.get(tname)
                red = getattr(st, "reduction", "mean") if st is not None else "mean"
                denom = 1.0 if red == "sum" else (float(st.denominator) if st is not None else 1.0)
                if denom > 0.0:
                    active_items.append((tname, tloss, red, denom))

            if not active_items:
                return

            for idx, (tname, tloss, red, denom) in enumerate(active_items):
                for p in self._params:
                    p.grad = None
                # tloss is ALWAYS the UNWEIGHTED loss tensor; multiply by local denom to recover numerator
                scaled_num = tloss if red == "sum" else (tloss * denom)
                retain = idx < len(active_items) - 1
                self._scaler.scale(scaled_num).backward(retain_graph=retain)

                if tname not in self._term_grads:
                    self._term_grads[tname] = [
                        None if p.grad is None else p.grad.detach().clone() for p in self._params
                    ]
                    self._term_denoms[tname] = 0.0
                    self._term_weights[tname] = float(obj_res.term_weights.get(tname, 1.0))
                    self._term_reductions[tname] = red
                else:
                    buf = self._term_grads[tname]
                    for i, p in enumerate(self._params):
                        if p.grad is not None:
                            if buf[i] is None:
                                buf[i] = p.grad.detach().clone()
                            else:
                                buf[i].add_(p.grad.detach())
                if red == "sum":
                    self._term_denoms[tname] = 1.0
                else:
                    self._term_denoms[tname] += denom

            for p in self._params:
                p.grad = None
            self._microbatches += 1
            return

        # Fallback for custom objectives without ReductionStats: divide by actual microbatch count
        self._mode = "fallback"
        self._scaler.scale(obj_res.loss).backward()
        self._microbatches += 1

    def finalize_gradients(self) -> bool:
        """Finalize accumulated gradients into ``param.grad`` before clipping/stepping."""
        if self._microbatches == 0:
            return False
        if self._mode == "direct":
            return True
        if self._mode == "per_term":
            import torch

            for i, p in enumerate(self._params):
                acc: Any = None
                for tname, buf in self._term_grads.items():
                    g = buf[i]
                    denom = self._term_denoms.get(tname, 0.0)
                    if g is None or denom <= 0.0:
                        continue
                    # Objective coefficient applied EXACTLY ONCE here!
                    scale = self._term_weights.get(tname, 1.0) / denom
                    contrib = g * scale
                    acc = contrib if acc is None else (acc + contrib)
                p.grad = acc if isinstance(acc, torch.Tensor) else None
            return True
        if self._mode == "fallback" and self._microbatches > 1:
            inv = 1.0 / float(self._microbatches)
            for p in self._params:
                if p.grad is not None:
                    p.grad.mul_(inv)
        return True


class TorchTrainingBackend(TrainingBackend):
    """Primary native PyTorch backend supporting full scientific optimization semantics."""

    kind = BackendKind.TORCH

    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            kind=BackendKind.TORCH,
            recovery_boundary=RecoveryBoundary.EPOCH,
            supports_resume=True,
            supports_compile=True,
            supports_manual_optimization=True,
            supports_gradient_accumulation=True,
            supports_precisions=("32-true", "64-true", "16-mixed", "bf16-mixed"),
            supports_train_metrics=True,
            supports_step_scheduling=True,
            supports_cuda=True,
        )

    def _normalize_objective(self, objective: Any) -> Objective:
        if isinstance(objective, Objective):
            return objective
        if objective is None:
            raise ContractError("TorchTrainingBackend requires an explicit 'objective' or 'loss'")
        return SupervisedObjective(objective)

    def _move_objective_modules(self, obj: Any, device: Any, float_dtype: Any) -> None:
        import torch

        def _convert(mod: Any) -> None:
            if isinstance(mod, torch.nn.Module):
                mod.to(device=device)
                if float_dtype is not None:
                    mod.to(dtype=float_dtype)

        _convert(obj)
        if hasattr(obj, "terms"):
            for term in obj.terms:
                _convert(term.loss)
        if hasattr(obj, "loss"):
            _convert(obj.loss)
        if hasattr(obj, "_modules") and isinstance(obj._modules, tuple):
            for mod in obj._modules:
                _convert(mod)

    def fit(
        self,
        *,
        model: Any,
        train_data: Any,
        val_data: Any = None,
        objective: Any = None,
        metrics: Sequence[Any] = (),
        config: TrainerConfig | None = None,
        context: ExecutionContext | None = None,
        collate_fn: Any = None,
        train_sampler: Any = None,
        train_batch_sampler: Any = None,
        resume_from: str | None = None,
        frozen_modules: Sequence[str] = (),
        optimizers: Sequence[Any] | None = None,
        on_stage_end: bool = False,
        on_procedure_end: bool = False,
        **kwargs: Any,
    ) -> TrainingResult:
        torch = require_dependency("torch", extra="neural", feature="PyTorch training backend")
        cfg = config or TrainerConfig()
        ctx = context or ExecutionContext(seed=cfg.seed)
        obj = self._normalize_objective(objective)
        self.validate_fit_config(cfg, resume_from=resume_from, objective=obj)

        if cfg.manual_optimization and not getattr(obj, "supports_manual_optimization", False):
            raise ConfigurationError(
                "manual_optimization=True requires an Objective with 'manual_step(model, batch, optimizers, context)'",
                code="MISSING_MANUAL_STEP",
            )

        with apply_cpu_thread_limit(ctx.resources):
            device = resolve_torch_device(ctx.resources)
            repro_info = seed_everything(
                ctx.seed if ctx.seed != 0 else cfg.seed,
                include_torch=True,
                deterministic_algorithms=cfg.deterministic,
            )

            float_dtype = torch.float64 if cfg.precision == "64-true" else None
            model.to(device=device)
            if float_dtype is not None:
                model.to(dtype=float_dtype)
            self._move_objective_modules(obj, device, float_dtype)

            # Structural fingerprints computed BEFORE torch.compile wrapping
            model_fp = compute_model_fingerprint(model)
            obj_fp = compute_objective_fingerprint(obj)
            train_pop_fp = compute_data_fingerprint(train_data)
            val_pop_fp = compute_data_fingerprint(val_data)
            pop_fp = f"{train_pop_fp}|{val_pop_fp}"
            cfg_id = _config_fingerprint(cfg)

            run_model = model
            if cfg.compile_model:
                if not hasattr(torch, "compile"):
                    raise BackendError("compile_model=True requested but torch.compile is unavailable")
                run_model = torch.compile(model)

            if optimizers is not None:
                opt_list = list(optimizers)
                optimizer = opt_list[0]
            else:
                optimizer = build_optimizer(model, cfg.optimizer, objective=obj)
                opt_list = [optimizer]
            est_total_steps = estimate_total_optimizer_steps(
                train_batch_sampler if train_batch_sampler is not None else train_data,
                max_epochs=cfg.max_epochs,
                max_steps=cfg.max_steps,
                grad_accum_steps=cfg.gradient_accumulation_steps,
                batch_size=None if train_batch_sampler is not None else cfg.batch_size,
            )
            scheduler = build_scheduler(
                optimizer,
                cfg.scheduler,
                total_steps=est_total_steps,
                max_epochs=cfg.max_epochs,
            )

            use_amp = cfg.precision in ("16-mixed", "bf16-mixed")
            amp_dtype = torch.bfloat16 if cfg.precision == "bf16-mixed" else torch.float16
            scaler = torch.amp.GradScaler("cuda", enabled=(cfg.precision == "16-mixed" and device.type == "cuda"))

            train_scheduler = MetricScheduler(metrics, population="train")
            val_scheduler = MetricScheduler(metrics, population="validation")
            early_stopper = EarlyStoppingPolicy(cfg.early_stopping) if cfg.early_stopping else None

            ckpt_policy: CheckpointSelectionPolicy | None = None
            if cfg.checkpointing and cfg.checkpointing.save_best and cfg.checkpointing.monitor:
                ckpt_policy = CheckpointSelectionPolicy(
                    monitor=cfg.checkpointing.monitor,
                    mode=cfg.checkpointing.mode,
                )
            elif cfg.checkpointing and cfg.checkpointing.save_best and cfg.early_stopping:
                ckpt_policy = CheckpointSelectionPolicy(
                    monitor=cfg.early_stopping.monitor,
                    mode=cfg.early_stopping.mode,
                )

            store: LocalCheckpointStore | None = ctx.checkpoint_store
            if store is None and cfg.checkpointing and ctx.output_dir is not None:
                store = LocalCheckpointStore(ctx.output_dir / "checkpoints")

            start_epoch = 0
            completed_steps = 0
            train_history: list[dict[str, Any]] = []
            validation_history: list[dict[str, Any]] = []
            best_ckpt_id: str | None = None
            latest_ckpt_id: str | None = None

            loader_gen = torch.Generator()
            loader_gen.manual_seed(cfg.seed)
            named_generators = {"train_loader": loader_gen}

            if resume_from is not None:
                if store is None:
                    raise BackendError("resume_from specified but no checkpoint store or output_dir is available")
                payload, meta = store.load_torch(
                    resume_from,
                    expected_config_id=cfg_id,
                    expected_model_fingerprint=model_fp,
                    expected_objective_fingerprint=obj_fp,
                    expected_population_id=pop_fp,
                    map_location=device,
                )
                model.load_state_dict(payload["model_state_dict"])
                if "objective_state_dict" in payload and payload["objective_state_dict"]:
                    self._load_objective_state_dict(obj, payload["objective_state_dict"])
                if "optimizers_state_dict" in payload and payload["optimizers_state_dict"] is not None:
                    saved_opts = payload["optimizers_state_dict"]
                    if len(saved_opts) != len(opt_list):
                        raise BackendError(
                            f"Checkpoint has {len(saved_opts)} optimizers, expected {len(opt_list)}",
                            code="OPTIMIZER_COUNT_MISMATCH",
                        )
                    for opt_i, st_i in zip(opt_list, saved_opts, strict=True):
                        opt_i.load_state_dict(st_i)
                elif "optimizer_state_dict" in payload and payload["optimizer_state_dict"] is not None:
                    optimizer.load_state_dict(payload["optimizer_state_dict"])
                if scheduler is not None and "scheduler_state_dict" in payload and payload["scheduler_state_dict"] is not None:
                    scheduler.load_state_dict(payload["scheduler_state_dict"])
                if "scaler_state_dict" in payload and payload["scaler_state_dict"] is not None:
                    scaler.load_state_dict(payload["scaler_state_dict"])
                if early_stopper is not None and "early_stopping_state" in payload and payload["early_stopping_state"] is not None:
                    early_stopper.load_state_dict(payload["early_stopping_state"])
                if ckpt_policy is not None and "checkpoint_selection_state" in payload and payload["checkpoint_selection_state"] is not None:
                    ckpt_policy.load_state_dict(payload["checkpoint_selection_state"])
                if "val_scheduler_state" in payload and payload["val_scheduler_state"] is not None:
                    val_scheduler.load_state_dict(payload["val_scheduler_state"])
                if "train_scheduler_state" in payload and payload["train_scheduler_state"] is not None:
                    train_scheduler.load_state_dict(payload["train_scheduler_state"])
                start_epoch = int(meta.epoch)
                completed_steps = int(meta.step)
                best_ckpt_id = payload.get("best_checkpoint_id")
                latest_ckpt_id = resume_from
                if "rng_state_json" in payload and payload["rng_state_json"]:
                    restore_rng_state(
                        json.loads(payload["rng_state_json"]),
                        include_torch=True,
                        generators=named_generators,
                    )

            workers = effective_num_workers(cfg.num_workers, ctx.resources)
            train_loader = build_dataloader(
                train_data,
                batch_size=cfg.batch_size,
                shuffle=(train_sampler is None and train_batch_sampler is None),
                collate_fn=collate_fn,
                sampler=train_sampler,
                batch_sampler=train_batch_sampler,
                num_workers=workers,
                pin_memory=cfg.pin_memory and device.type == "cuda",
                seed=cfg.seed,
                generator=loader_gen,
            )

            emit_event(
                ctx.telemetry,
                LearningEvent(
                    kind=EventKind.FIT_STARTED,
                    operation_id=ctx.operation_id,
                    seed=cfg.seed,
                    payload={
                        "backend": self.kind.value,
                        "max_epochs": cfg.max_epochs,
                        "device": str(device),
                        "precision": cfg.precision,
                        "model_fingerprint": model_fp,
                    },
                ),
            )

            all_opt_params = [p for opt in opt_list for group in opt.param_groups for p in group["params"]]
            grad_acc = _GradWindowAccumulator(all_opt_params, scaler, accum_steps=cfg.gradient_accumulation_steps)

            stop_reason = StopReason.COMPLETED_BUDGET
            completed_epochs = start_epoch
            final_metrics: dict[str, Any] = {}
            final_scalars: dict[str, float] = {}
            step_metric_history: list[dict[str, Any]] = []
            last_validated_epoch: int | None = None
            ran_stage_end_eval = False
            ran_proc_end_eval = False

            def _on_optimizer_step_completed(
                *,
                epoch_idx: int,
                step_idx: int,
                loss_components: Mapping[str, float],
                step_only_train: list[str],
            ) -> None:
                if scheduler is not None:
                    scheduler.on_optimizer_step()
                emit_event(
                    ctx.telemetry,
                    LearningEvent(
                        kind=EventKind.STEP_COMPLETED,
                        operation_id=ctx.operation_id,
                        epoch=epoch_idx,
                        step=step_idx,
                        payload={"loss_components": dict(loss_components)},
                    ),
                )
                # Step-scheduled train metrics (computed over the step window and reset immediately!)
                due_train = train_scheduler.step_due_names(step_idx)
                if due_train:
                    t_res, t_scalars = train_scheduler.compute_subset(due_train, synchronize=True, reset_after=True)
                    step_metric_history.append({"epoch": epoch_idx, "step": step_idx, **t_scalars})
                    self._emit_metric_events(
                        ctx, t_res, epoch=epoch_idx, step=step_idx, population="train", window="step"
                    )
                # Step-scheduled validation metrics (complete validation pass)
                if val_data is not None:
                    due_val = val_scheduler.step_due_names(step_idx)
                    if due_val:
                        step_eval = self._run_validation_pass(
                            model=run_model,
                            val_data=val_data,
                            objective=obj,
                            scheduler=val_scheduler,
                            epoch=None,
                            step=step_idx,
                            device=device,
                            float_dtype=float_dtype,
                            cfg=cfg,
                            ctx=ctx,
                            collate_fn=collate_fn,
                            count_pass=False,
                        )
                        self._emit_metric_events(
                            ctx, step_eval["metrics"], epoch=epoch_idx, step=step_idx, population="validation", window="step"
                        )

            for epoch in range(start_epoch + 1, cfg.max_epochs + 1):
                if ctx.cancellation.is_cancelled:
                    stop_reason = StopReason.EXTERNAL_STOP
                    emit_event(
                        ctx.telemetry,
                        LearningEvent(
                            kind=EventKind.STOP_REQUESTED,
                            operation_id=ctx.operation_id,
                            epoch=completed_epochs,
                            step=completed_steps,
                            payload={"reason": ctx.cancellation.reason},
                        ),
                    )
                    break

                if hasattr(train_sampler, "set_epoch"):
                    train_sampler.set_epoch(epoch - 1)
                if hasattr(train_batch_sampler, "set_epoch"):
                    train_batch_sampler.set_epoch(epoch - 1)

                t_epoch_start = time.perf_counter()
                run_model.train()
                keep_frozen_modules_in_eval(model, frozen_modules)

                train_loss_acc = LossAccumulator()
                train_scheduler.begin_pass(epoch=epoch, step=None, count_pass=True)
                step_train_metrics = [
                    e.spec.name
                    for e in train_scheduler._entries
                    if e.spec.schedule.every_n_steps is not None
                ]
                step_only_train = [
                    e.spec.name
                    for e in train_scheduler._entries
                    if e.spec.schedule.every_n_steps is not None and e.spec.schedule.every_n_epochs is None
                ]
                if step_train_metrics:
                    train_scheduler.activate_for_names(step_train_metrics, keep_existing=True)

                accum = cfg.gradient_accumulation_steps
                optimizer.zero_grad(set_to_none=True)
                grad_acc.reset()
                epoch_samples = 0
                last_loss_components: dict[str, float] = {}

                for batch in train_loader:
                    if ctx.cancellation.is_cancelled:
                        stop_reason = StopReason.EXTERNAL_STOP
                        break

                    epoch_samples += _batch_size_of(batch)
                    batch_dev = move_to_device(
                        batch,
                        device,
                        non_blocking=cfg.pin_memory and device.type == "cuda",
                        float_dtype=float_dtype,
                    )

                    if cfg.manual_optimization:
                        obj_res = obj.manual_step(run_model, batch_dev, opt_list, ctx)  # type: ignore[attr-defined]
                        train_loss_acc.update(obj_res)
                        if train_scheduler.has_active_metrics() and obj_res.metric_observations:
                            train_scheduler.update(obj_res.metric_observations)
                        if not obj_res.skip_step:
                            completed_steps += 1
                            _on_optimizer_step_completed(
                                epoch_idx=epoch,
                                step_idx=completed_steps,
                                loss_components=obj_res.loss_components,
                                step_only_train=step_only_train,
                            )
                        if cfg.max_steps is not None and completed_steps >= cfg.max_steps:
                            break
                        continue

                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                        obj_res = obj.compute(run_model, batch_dev, context=ctx)

                    if obj_res.skip_step or obj_res.loss is None:
                        continue

                    train_loss_acc.update(obj_res)
                    last_loss_components = obj_res.loss_components
                    if train_scheduler.has_active_metrics() and obj_res.metric_observations:
                        train_scheduler.update(obj_res.metric_observations)

                    grad_acc.backward(obj_res)

                    if grad_acc.count >= accum:
                        if grad_acc.finalize_gradients():
                            did_step = self._optimizer_step(optimizer, scaler, cfg)
                            if did_step:
                                completed_steps += 1
                                _on_optimizer_step_completed(
                                    epoch_idx=epoch,
                                    step_idx=completed_steps,
                                    loss_components=last_loss_components,
                                    step_only_train=step_only_train,
                                )
                        optimizer.zero_grad(set_to_none=True)
                        grad_acc.reset()
                        if cfg.max_steps is not None and completed_steps >= cfg.max_steps:
                            break

                # Flush incomplete final accumulation window through the EXACT same step-completion path!
                if not cfg.manual_optimization and grad_acc.count > 0 and not ctx.cancellation.is_cancelled:
                    if grad_acc.finalize_gradients():
                        did_step = self._optimizer_step(optimizer, scaler, cfg)
                        if did_step:
                            completed_steps += 1
                            _on_optimizer_step_completed(
                                epoch_idx=epoch,
                                step_idx=completed_steps,
                                loss_components=last_loss_components,
                                step_only_train=step_only_train,
                            )
                    optimizer.zero_grad(set_to_none=True)
                    grad_acc.reset()

                if ctx.cancellation.is_cancelled:
                    stop_reason = StopReason.EXTERNAL_STOP
                    break

                completed_epochs = epoch
                epoch_elapsed = time.perf_counter() - t_epoch_start
                train_loss_val, train_comp = train_loss_acc.compute()
                train_metric_results, train_metric_scalars = train_scheduler.compute(
                    synchronize=True, exclude_names=step_only_train
                )
                self._emit_metric_events(ctx, train_metric_results, epoch=epoch, step=completed_steps, population="train")

                train_entry: dict[str, Any] = {"epoch": epoch, "step": completed_steps}
                if train_loss_val is not None:
                    train_entry["train.loss"] = train_loss_val
                for cname, cval in train_comp.items():
                    if cval is not None:
                        train_entry[f"train.loss.{cname}"] = cval
                train_entry.update(train_metric_scalars)
                train_history.append(train_entry)

                # Validation pass
                val_results: dict[str, Any] = dict(train_metric_results)
                val_scalars: dict[str, float] = {k: v for k, v in train_entry.items() if k not in ("epoch", "step") and isinstance(v, (int, float))}
                if val_data is not None and (epoch % cfg.val_check_interval_epochs == 0):
                    is_last_epoch_on_last_weights = (
                        epoch == cfg.max_epochs and not (cfg.checkpointing and cfg.checkpointing.load_best_on_fit_end)
                    )
                    val_eval = self._run_validation_pass(
                        model=run_model,
                        val_data=val_data,
                        objective=obj,
                        scheduler=val_scheduler,
                        epoch=epoch,
                        step=completed_steps,
                        device=device,
                        float_dtype=float_dtype,
                        cfg=cfg,
                        ctx=ctx,
                        collate_fn=collate_fn,
                        on_fit_end=is_last_epoch_on_last_weights,
                        on_stage_end=(is_last_epoch_on_last_weights and on_stage_end),
                        on_procedure_end=(is_last_epoch_on_last_weights and on_procedure_end),
                    )
                    last_validated_epoch = epoch
                    if is_last_epoch_on_last_weights:
                        ran_stage_end_eval = on_stage_end
                        ran_proc_end_eval = on_procedure_end
                    val_results.update(val_eval["metrics"])
                    val_scalars.update(val_eval["scalars"])
                    validation_history.append({"epoch": epoch, "step": completed_steps, **val_eval["scalars"]})
                    self._emit_metric_events(ctx, val_eval["metrics"], epoch=epoch, step=completed_steps, population="validation")
                    final_metrics = dict(val_results)
                    final_scalars = dict(val_scalars)
                else:
                    final_metrics.update(train_metric_results)
                    final_scalars.update(val_scalars)

                if scheduler is not None:
                    scheduler.on_epoch_end()
                    scheduler.on_metric_observed(val_scalars)

                emit_event(
                    ctx.telemetry,
                    LearningEvent(
                        kind=EventKind.RESOURCE_OBSERVATION,
                        operation_id=ctx.operation_id,
                        epoch=epoch,
                        step=completed_steps,
                        payload={
                            "epoch_seconds": epoch_elapsed,
                            "samples_per_second": epoch_samples / max(epoch_elapsed, 1e-9),
                            "device": str(device),
                            "measured": True,
                        },
                    ),
                )
                emit_event(
                    ctx.telemetry,
                    LearningEvent(
                        kind=EventKind.EPOCH_COMPLETED,
                        operation_id=ctx.operation_id,
                        epoch=epoch,
                        step=completed_steps,
                        payload={"scalars": val_scalars},
                    ),
                )

                # Best checkpoint selection
                if store is not None and cfg.checkpointing:
                    if ckpt_policy is not None and ckpt_policy.observe(
                        epoch=epoch, metric_results=val_results, scalars=val_scalars
                    ):
                        best_id = f"{ctx.operation_id}_best"
                        self._save_checkpoint(
                            store=store,
                            checkpoint_id=best_id,
                            kind="best",
                            model=model,
                            objective=obj,
                            optimizers=opt_list if cfg.checkpointing.save_optimizer_state else None,
                            scheduler=scheduler,
                            scaler=scaler,
                            early_stopper=early_stopper,
                            ckpt_policy=ckpt_policy,
                            val_scheduler=val_scheduler,
                            train_scheduler=train_scheduler,
                            epoch=epoch,
                            step=completed_steps,
                            cfg_id=cfg_id,
                            model_fp=model_fp,
                            obj_fp=obj_fp,
                            pop_fp=pop_fp,
                            save_rng=cfg.checkpointing.save_rng_state,
                            named_generators=named_generators,
                            best_ckpt_id=best_id,
                            monitor_name=ckpt_policy.monitor,
                            monitor_value=ckpt_policy.best_value,
                        )
                        best_ckpt_id = best_id
                        emit_event(
                            ctx.telemetry,
                            LearningEvent(
                                kind=EventKind.CHECKPOINT_PUBLISHED,
                                operation_id=ctx.operation_id,
                                epoch=epoch,
                                step=completed_steps,
                                payload={"checkpoint_id": best_id, "kind": "best"},
                            ),
                        )

                # Early stopping check
                should_stop = False
                if early_stopper is not None:
                    decision = early_stopper.observe(
                        epoch=epoch, metric_results=val_results, scalars=val_scalars
                    )
                    if decision.should_stop:
                        stop_reason = decision.stop_reason or StopReason.EARLY_STOPPING
                        should_stop = True

                # Save latest checkpoint at epoch boundary
                if (
                    store is not None
                    and cfg.checkpointing
                    and cfg.checkpointing.save_latest
                    and (epoch % cfg.checkpointing.every_n_epochs == 0 or should_stop or epoch == cfg.max_epochs)
                ):
                    latest_id = f"{ctx.operation_id}_latest"
                    self._save_checkpoint(
                        store=store,
                        checkpoint_id=latest_id,
                        kind="latest",
                        model=model,
                        objective=obj,
                        optimizers=opt_list if cfg.checkpointing.save_optimizer_state else None,
                        scheduler=scheduler,
                        scaler=scaler,
                        early_stopper=early_stopper,
                        ckpt_policy=ckpt_policy,
                        val_scheduler=val_scheduler,
                        train_scheduler=train_scheduler,
                        epoch=epoch,
                        step=completed_steps,
                        cfg_id=cfg_id,
                        model_fp=model_fp,
                        obj_fp=obj_fp,
                        pop_fp=pop_fp,
                        save_rng=cfg.checkpointing.save_rng_state,
                        named_generators=named_generators,
                        best_ckpt_id=best_ckpt_id,
                    )
                    latest_ckpt_id = latest_id
                    emit_event(
                        ctx.telemetry,
                        LearningEvent(
                            kind=EventKind.CHECKPOINT_PUBLISHED,
                            operation_id=ctx.operation_id,
                            epoch=epoch,
                            step=completed_steps,
                            payload={"checkpoint_id": latest_id, "kind": "latest"},
                        ),
                    )

                if should_stop or (cfg.max_steps is not None and completed_steps >= cfg.max_steps):
                    break

            # Load best checkpoint BEFORE fit-end evaluation if requested
            loaded_best = False
            if (
                cfg.checkpointing
                and cfg.checkpointing.load_best_on_fit_end
                and best_ckpt_id is not None
                and store is not None
            ):
                best_payload, _ = store.load_torch(best_ckpt_id, map_location=device)
                model.load_state_dict(best_payload["model_state_dict"])
                loaded_best = True

            # Guarantee on_fit_end / on_stage_end / on_procedure_end metrics run on the selected model state
            # without redundant inference when already evaluated on the final epoch with the same weights.
            need_end_eval = (
                val_data is not None
                and stop_reason not in (StopReason.EXTERNAL_STOP, StopReason.INTERRUPTED, StopReason.FAILED)
                and val_scheduler.has_lifecycle_end_metrics(
                    on_fit_end=True,
                    on_stage_end=on_stage_end,
                    on_procedure_end=on_procedure_end,
                )
                and (
                    loaded_best
                    or last_validated_epoch != completed_epochs
                    or (on_stage_end and not ran_stage_end_eval)
                    or (on_procedure_end and not ran_proc_end_eval)
                )
            )
            if need_end_eval:
                fit_end_active = val_scheduler.begin_pass(
                    epoch=None,
                    on_fit_end=True,
                    on_stage_end=on_stage_end,
                    on_procedure_end=on_procedure_end,
                    count_pass=False,
                )
                if fit_end_active:
                    val_eval = self._run_validation_pass(
                        model=run_model,
                        val_data=val_data,
                        objective=obj,
                        scheduler=val_scheduler,
                        epoch=completed_epochs,
                        step=completed_steps,
                        device=device,
                        float_dtype=float_dtype,
                        cfg=cfg,
                        ctx=ctx,
                        collate_fn=collate_fn,
                        on_fit_end=True,
                        on_stage_end=on_stage_end,
                        on_procedure_end=on_procedure_end,
                        already_begun=True,
                    )
                    # Merge only freshly computed lifecycle metrics so earlier epoch metrics stay intact
                    for mk, mv in val_eval["metrics"].items():
                        if mv.status.value != "not_scheduled" or mk not in final_metrics:
                            final_metrics[mk] = mv
                    final_scalars.update(val_eval["scalars"])
                    self._emit_metric_events(
                        ctx,
                        val_eval["metrics"],
                        epoch=completed_epochs,
                        step=completed_steps,
                        population="validation",
                    )
                    final_scalars.update(val_eval["scalars"])
                    self._emit_metric_events(ctx, val_eval["metrics"], epoch=completed_epochs, step=completed_steps, population="validation")

            emit_event(
                ctx.telemetry,
                LearningEvent(
                    kind=EventKind.STOPPED if stop_reason == StopReason.EXTERNAL_STOP else EventKind.FIT_COMPLETED,
                    operation_id=ctx.operation_id,
                    epoch=completed_epochs,
                    step=completed_steps,
                    payload={"stop_reason": stop_reason.value, "final_scalars": final_scalars},
                ),
            )

            all_counts = {**train_scheduler.compute_counts, **val_scheduler.compute_counts}
            return TrainingResult(
                model=model,
                backend=self.kind,
                stop_reason=stop_reason,
                completed_epochs=completed_epochs,
                completed_steps=completed_steps,
                train_history=train_history,
                validation_history=validation_history,
                final_metrics=final_metrics,
                final_scalars=final_scalars,
                best_checkpoint_id=best_ckpt_id,
                latest_checkpoint_id=latest_ckpt_id,
                best_monitor_value=ckpt_policy.best_value if ckpt_policy else (early_stopper.best_value if early_stopper else None),
                best_monitor_epoch=ckpt_policy.best_epoch if ckpt_policy else (early_stopper.best_epoch if early_stopper else None),
                recovery_boundary=RecoveryBoundary.EPOCH,
                reproducibility=repro_info,
                metadata={
                    "metric_compute_counts": all_counts,
                    "step_metric_history": step_metric_history,
                    "device": str(device),
                    "precision": cfg.precision,
                    "model_fingerprint": model_fp,
                    "evaluated_state": "best" if loaded_best else "last",
                },
            )

    def _emit_metric_events(
        self,
        ctx: ExecutionContext,
        metric_results: Mapping[str, Any],
        *,
        epoch: int | None,
        step: int | None,
        population: str,
        window: str = "epoch",
    ) -> None:
        if ctx.telemetry is None:
            return
        for name, res in metric_results.items():
            if getattr(res, "status", None) == MetricStatus.NOT_SCHEDULED:
                continue
            emit_event(
                ctx.telemetry,
                LearningEvent(
                    kind=EventKind.METRIC_OBSERVED,
                    operation_id=ctx.operation_id,
                    epoch=epoch,
                    step=step,
                    population=population,
                    payload={
                        "metric": name,
                        "status": res.status.value,
                        "scalar": res.scalar,
                        "valid_support": res.valid_support,
                        "total_support": res.total_support,
                        "undefined_reason": res.undefined_reason,
                        "window": window,
                    },
                ),
            )

    def _collect_objective_state_dict(self, obj: Any) -> dict[str, Any]:
        import torch

        out: dict[str, Any] = {}
        if isinstance(obj, torch.nn.Module):
            out["root"] = {k: v.detach().cpu() for k, v in obj.state_dict().items()}
        if hasattr(obj, "terms"):
            for term in obj.terms:
                if isinstance(term.loss, torch.nn.Module) and len(term.loss.state_dict()) > 0:
                    out[f"term:{term.name}"] = {k: v.detach().cpu() for k, v in term.loss.state_dict().items()}
        if hasattr(obj, "loss") and isinstance(obj.loss, torch.nn.Module) and len(obj.loss.state_dict()) > 0:
            out["loss"] = {k: v.detach().cpu() for k, v in obj.loss.state_dict().items()}
        if hasattr(obj, "_modules") and isinstance(obj._modules, tuple):
            for idx, mod in enumerate(obj._modules):
                if isinstance(mod, torch.nn.Module) and len(mod.state_dict()) > 0:
                    out[f"mod:{idx}"] = {k: v.detach().cpu() for k, v in mod.state_dict().items()}
        return out

    def _load_objective_state_dict(self, obj: Any, state: Mapping[str, Any]) -> None:
        import torch

        if "root" in state and isinstance(obj, torch.nn.Module):
            obj.load_state_dict(state["root"])
        if hasattr(obj, "terms"):
            for term in obj.terms:
                key = f"term:{term.name}"
                if key in state and isinstance(term.loss, torch.nn.Module):
                    term.loss.load_state_dict(state[key])
        if "loss" in state and hasattr(obj, "loss") and isinstance(obj.loss, torch.nn.Module):
            obj.loss.load_state_dict(state["loss"])
        if hasattr(obj, "_modules") and isinstance(obj._modules, tuple):
            for idx, mod in enumerate(obj._modules):
                key = f"mod:{idx}"
                if key in state and isinstance(mod, torch.nn.Module):
                    mod.load_state_dict(state[key])

    def _optimizer_step(self, optimizer: Any, scaler: Any, cfg: TrainerConfig) -> bool:
        """Execute optimizer step; return False if GradScaler skipped the update due to inf/NaN."""
        import torch

        if cfg.gradient_clip_norm is not None or cfg.gradient_clip_value is not None:
            scaler.unscale_(optimizer)
            all_params = [p for group in optimizer.param_groups for p in group["params"] if p.grad is not None]
            if cfg.gradient_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(all_params, cfg.gradient_clip_norm)
            if cfg.gradient_clip_value is not None:
                torch.nn.utils.clip_grad_value_(all_params, cfg.gradient_clip_value)
        scale_before = float(scaler.get_scale()) if scaler.is_enabled() else None
        scaler.step(optimizer)
        scaler.update()
        if scale_before is not None:
            return float(scaler.get_scale()) >= scale_before
        return True

    def _save_checkpoint(
        self,
        *,
        store: LocalCheckpointStore,
        checkpoint_id: str,
        kind: str,
        model: Any,
        objective: Any,
        optimizers: Sequence[Any] | None,
        scheduler: Any,
        scaler: Any,
        early_stopper: EarlyStoppingPolicy | None,
        ckpt_policy: CheckpointSelectionPolicy | None,
        val_scheduler: MetricScheduler,
        train_scheduler: MetricScheduler,
        epoch: int,
        step: int,
        cfg_id: str,
        model_fp: str,
        obj_fp: str,
        pop_fp: str,
        save_rng: bool,
        named_generators: dict[str, Any] | None = None,
        best_ckpt_id: str | None = None,
        monitor_name: str | None = None,
        monitor_value: float | None = None,
    ) -> None:
        opts_sd = [opt.state_dict() for opt in optimizers] if optimizers else None
        payload: dict[str, Any] = {
            "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "objective_state_dict": self._collect_objective_state_dict(objective),
            "optimizer_state_dict": opts_sd[0] if opts_sd else None,
            "optimizers_state_dict": opts_sd,
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
            "early_stopping_state": early_stopper.state_dict() if early_stopper is not None else None,
            "checkpoint_selection_state": ckpt_policy.state_dict() if ckpt_policy is not None else None,
            "val_scheduler_state": val_scheduler.state_dict(),
            "train_scheduler_state": train_scheduler.state_dict(),
            "best_checkpoint_id": best_ckpt_id,
            "rng_state_json": json.dumps(capture_rng_state(include_torch=True, generators=named_generators)) if save_rng else None,
        }
        store.save_torch(
            checkpoint_id,
            payload,
            kind=kind,
            epoch=epoch,
            step=step,
            config_id=cfg_id,
            model_fingerprint=model_fp,
            objective_fingerprint=obj_fp,
            population_id=pop_fp,
            monitor_name=monitor_name,
            monitor_value=monitor_value,
            recovery_boundary=RecoveryBoundary.EPOCH,
        )

    def _run_validation_pass(
        self,
        *,
        model: Any,
        val_data: Any,
        objective: Objective,
        scheduler: MetricScheduler,
        epoch: int | None,
        step: int | None,
        device: Any,
        float_dtype: Any,
        cfg: TrainerConfig,
        ctx: ExecutionContext,
        collate_fn: Any,
        on_fit_end: bool = False,
        on_stage_end: bool = False,
        on_procedure_end: bool = False,
        already_begun: bool = False,
        count_pass: bool = True,
    ) -> dict[str, Any]:
        import torch

        if not already_begun:
            scheduler.begin_pass(
                epoch=epoch,
                step=step,
                on_fit_end=on_fit_end,
                on_stage_end=on_stage_end,
                on_procedure_end=on_procedure_end,
                count_pass=count_pass,
            )

        workers = effective_num_workers(cfg.num_workers, ctx.resources)
        val_loader = build_dataloader(
            val_data,
            batch_size=cfg.eval_batch_size or cfg.batch_size,
            shuffle=False,
            collate_fn=collate_fn,
            num_workers=workers,
            pin_memory=cfg.pin_memory and device.type == "cuda",
        )
        modes = _snapshot_module_modes(model)
        model.eval()
        loss_acc = LossAccumulator()
        try:
            with torch.inference_mode():
                for batch in val_loader:
                    batch_dev = move_to_device(batch, device, float_dtype=float_dtype)
                    obj_res = objective.compute(model, batch_dev, context=ctx)
                    loss_acc.update(obj_res)
                    if scheduler.has_active_metrics():
                        scheduler.update(obj_res.metric_observations)
        finally:
            _restore_module_modes(model, modes)

        metric_results, scalars = scheduler.compute(synchronize=True)
        scalars = dict(scalars)
        agg_loss, comp_losses = loss_acc.compute()
        if agg_loss is not None:
            scalars["val.loss"] = agg_loss
        for cname, cval in comp_losses.items():
            if cval is not None:
                scalars[f"val.loss.{cname}"] = cval
        return {"metrics": metric_results, "scalars": scalars}

    def evaluate(
        self,
        *,
        model: Any,
        data: Any,
        metrics: Sequence[Any] = (),
        objective: Any = None,
        model_inputs: Any = None,
        config: TrainerConfig | None = None,
        context: ExecutionContext | None = None,
        collate_fn: Any = None,
        population: str = "evaluation",
        on_final_evaluation: bool = True,
        on_stage_end: bool = False,
        on_procedure_end: bool = False,
        **kwargs: Any,
    ) -> EvaluationResult:
        torch = require_dependency("torch", extra="neural", feature="PyTorch evaluation")
        cfg = config or TrainerConfig()
        ctx = context or ExecutionContext(seed=cfg.seed)

        with apply_cpu_thread_limit(ctx.resources):
            device = resolve_torch_device(ctx.resources)
            float_dtype = torch.float64 if cfg.precision == "64-true" else None
            model.to(device=device)
            if float_dtype is not None:
                model.to(dtype=float_dtype)

            # Strict population matching: never fall back to unrelated populations!
            scheduler = MetricScheduler(metrics, population=population)
            scheduler.begin_pass(
                on_final_evaluation=on_final_evaluation,
                on_stage_end=on_stage_end,
                on_procedure_end=on_procedure_end,
            )

            workers = effective_num_workers(cfg.num_workers, ctx.resources)
            loader = build_dataloader(
                data,
                batch_size=cfg.eval_batch_size or cfg.batch_size,
                shuffle=False,
                collate_fn=collate_fn,
                num_workers=workers,
            )

            obj = self._normalize_objective(objective) if objective is not None else None
            if obj is not None:
                self._move_objective_modules(obj, device, float_dtype)
            modes = _snapshot_module_modes(model)
            model.eval()
            n_samples = 0
            n_batches = 0
            loss_acc = LossAccumulator()
            try:
                with torch.inference_mode():
                    for batch in loader:
                        batch_dev = move_to_device(batch, device, float_dtype=float_dtype)
                        n_samples += _batch_size_of(batch)
                        n_batches += 1
                        if obj is not None:
                            obj_res = obj.compute(model, batch_dev, context=ctx)
                            loss_acc.update(obj_res)
                            obs = obj_res.metric_observations
                        else:
                            raw_out = invoke_model(model, batch_dev, model_inputs)
                            out_map = normalize_model_outputs(raw_out)
                            obs = {
                                "batch": detach_tree(batch_dev),
                                "outputs": detach_tree(out_map),
                                "predictions": detach_tree(out_map.get("predictions", raw_out)),
                            }
                            if isinstance(batch_dev, (tuple, list)) and len(batch_dev) >= 2:
                                obs["targets"] = detach_tree(batch_dev[1])
                            elif isinstance(batch_dev, Mapping) and "y" in batch_dev:
                                obs["targets"] = detach_tree(batch_dev["y"])
                        if scheduler.has_active_metrics():
                            scheduler.update(obs)
            finally:
                _restore_module_modes(model, modes)

            metric_results, scalars = scheduler.compute(synchronize=True)
            scalars = dict(scalars)
            if obj is not None:
                agg_loss, comp_losses = loss_acc.compute()
                if agg_loss is not None:
                    scalars["loss"] = agg_loss
                for cname, cval in comp_losses.items():
                    if cval is not None:
                        scalars[f"loss.{cname}"] = cval

            emit_event(
                ctx.telemetry,
                LearningEvent(
                    kind=EventKind.EVALUATION_COMPLETED,
                    operation_id=ctx.operation_id,
                    population=population,
                    payload={"scalars": scalars, "num_samples": n_samples},
                ),
            )
            return EvaluationResult(
                metrics=metric_results,
                scalars=scalars,
                population=population,
                num_samples=n_samples,
                num_batches=n_batches,
            )

    def predict(
        self,
        *,
        model: Any,
        data: Any,
        model_inputs: Any = None,
        config: TrainerConfig | None = None,
        context: ExecutionContext | None = None,
        collate_fn: Any = None,
        sink: Any = None,
        return_representations: bool = False,
        **kwargs: Any,
    ) -> PredictionResult:
        torch = require_dependency("torch", extra="neural", feature="PyTorch prediction")
        cfg = config or TrainerConfig()
        ctx = context or ExecutionContext(seed=cfg.seed)

        with apply_cpu_thread_limit(ctx.resources):
            device = resolve_torch_device(ctx.resources)
            float_dtype = torch.float64 if cfg.precision == "64-true" else None
            model.to(device=device)
            if float_dtype is not None:
                model.to(dtype=float_dtype)
            workers = effective_num_workers(cfg.num_workers, ctx.resources)
            loader = build_dataloader(
                data,
                batch_size=cfg.eval_batch_size or cfg.batch_size,
                shuffle=False,
                collate_fn=collate_fn,
                num_workers=workers,
            )

            modes = _snapshot_module_modes(model)
            model.eval()
            collected: list[Any] = []
            sample_ids: list[Any] = []
            n_samples = 0
            n_batches = 0
            try:
                with torch.inference_mode():
                    for batch in loader:
                        batch_dev = move_to_device(batch, device, float_dtype=float_dtype)
                        out = invoke_model(model, batch_dev, model_inputs)
                        out_cpu = move_to_device(detach_tree(out), "cpu")
                        ids = _extract_sample_ids(batch)
                        sample_ids.extend(ids)
                        n_samples += _batch_size_of(batch)
                        n_batches += 1
                        if sink is not None:
                            sink(out_cpu, ids, batch)
                        else:
                            collected.append(out_cpu)
            finally:
                _restore_module_modes(model, modes)

            if sink is not None:
                return PredictionResult(
                    predictions=None,
                    sample_ids=tuple(sample_ids),
                    num_samples=n_samples,
                    num_batches=n_batches,
                    streamed=True,
                )

            merged: Any
            if not collected:
                merged = []
            elif isinstance(collected[0], torch.Tensor):
                merged = torch.cat(collected, dim=0)
            elif isinstance(collected[0], Mapping):
                merged = {}
                for k in collected[0]:
                    vals = [c[k] for c in collected]
                    if isinstance(vals[0], torch.Tensor):
                        merged[k] = torch.cat(vals, dim=0)
                    else:
                        merged[k] = vals
            else:
                merged = collected

            return PredictionResult(
                predictions=merged,
                sample_ids=tuple(sample_ids),
                num_samples=n_samples,
                num_batches=n_batches,
                streamed=False,
            )
