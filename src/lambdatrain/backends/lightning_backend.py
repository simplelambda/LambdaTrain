"""PyTorch Lightning secondary backend with explicit capability validation and LossAccumulator."""

from __future__ import annotations

import importlib
from collections.abc import Sequence
from typing import Any

from lambdatrain.backends.base import (
    BackendCapabilities,
    TrainingBackend,
    apply_cpu_thread_limit,
    effective_num_workers,
)
from lambdatrain.backends.torch_backend import TorchTrainingBackend
from lambdatrain.config.schema import TrainerConfig
from lambdatrain.core.errors import MissingDependencyError
from lambdatrain.core.reproducibility import seed_everything
from lambdatrain.core.types import (
    BackendKind,
    EvaluationResult,
    ExecutionContext,
    PredictionResult,
    RecoveryBoundary,
    StopReason,
    TrainingResult,
)
from lambdatrain.data import build_dataloader
from lambdatrain.metrics import MetricScheduler
from lambdatrain.monitoring import EarlyStoppingPolicy
from lambdatrain.objectives import LossAccumulator, Objective, SupervisedObjective
from lambdatrain.optimization import build_optimizer, build_scheduler
from lambdatrain.telemetry import EventKind, LearningEvent, emit_event


def import_lightning() -> Any:
    """Import lightning.pytorch (preferred) or pytorch_lightning without masking transitive errors."""
    for mod_name in ("lightning.pytorch", "pytorch_lightning"):
        try:
            return importlib.import_module(mod_name)
        except ModuleNotFoundError as exc:
            top = mod_name.split(".")[0]
            if exc.name in (mod_name, top):
                continue
            raise
    raise MissingDependencyError("lightning", extra="lightning", feature="Lightning training backend")


class LightningTrainingBackend(TrainingBackend):
    """Secondary Lightning backend delegating scientific policies to shared LambdaTrain primitives.

    Explicitly declares ``supports_resume=False`` and ``recovery_boundary=RecoveryBoundary.NONE``
    so unsupported resume requests fail before fitting rather than being silently ignored.
    """

    kind = BackendKind.LIGHTNING

    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            kind=BackendKind.LIGHTNING,
            recovery_boundary=RecoveryBoundary.NONE,
            supports_resume=False,
            supports_compile=False,
            supports_manual_optimization=False,
            supports_gradient_accumulation=False,
            supports_precisions=("32-true", "64-true", "16-mixed", "bf16-mixed"),
            supports_train_metrics=False,
            supports_step_scheduling=False,
            supports_cuda=True,
        )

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
        **kwargs: Any,
    ) -> TrainingResult:
        cfg = config or TrainerConfig(backend="lightning")
        obj: Objective = objective if isinstance(objective, Objective) else SupervisedObjective(objective)
        # Validate capabilities BEFORE importing/fitting (rejects resume_from, compile_model, manual_opt)
        self.validate_fit_config(cfg, resume_from=resume_from, objective=obj)

        pl = import_lightning()
        ctx = context or ExecutionContext(seed=cfg.seed)

        with apply_cpu_thread_limit(ctx.resources):
            repro = seed_everything(ctx.seed if ctx.seed != 0 else cfg.seed, include_torch=True)
            val_scheduler = MetricScheduler(metrics, population="validation")
            early_stopper = EarlyStoppingPolicy(cfg.early_stopping) if cfg.early_stopping else None
            train_history: list[dict[str, Any]] = []
            val_history: list[dict[str, Any]] = []
            state: dict[str, Any] = {
                "stop_reason": StopReason.COMPLETED_BUDGET,
                "final_metrics": {},
                "final_scalars": {},
                "train_loss_acc": LossAccumulator(),
                "val_loss_acc": LossAccumulator(),
            }

            base_pl_module: Any = pl.LightningModule

            class _LambdaLightningModule(base_pl_module):
                def __init__(self) -> None:
                    super().__init__()
                    self.model = model
                    self._obj = obj

                def training_step(self, batch: Any, batch_idx: int) -> Any:
                    if ctx.cancellation.is_cancelled:
                        state["stop_reason"] = StopReason.EXTERNAL_STOP
                        self.trainer.should_stop = True
                        return None
                    res = self._obj.compute(self.model, batch, context=ctx)
                    if res.skip_step or res.loss is None:
                        return None
                    state["train_loss_acc"].update(res)
                    self.log("train.loss", res.loss, prog_bar=False, on_epoch=True, on_step=False)
                    return res.loss

                def on_train_epoch_end(self) -> None:
                    avg, _ = state["train_loss_acc"].compute()
                    entry: dict[str, Any] = {"epoch": self.current_epoch + 1}
                    if avg is not None:
                        entry["train.loss"] = avg
                    train_history.append(entry)
                    state["train_loss_acc"] = LossAccumulator()

                def on_validation_epoch_start(self) -> None:
                    if self.trainer.sanity_checking:
                        return
                    val_scheduler.begin_pass(epoch=self.current_epoch + 1, step=self.global_step)
                    state["val_loss_acc"] = LossAccumulator()

                def validation_step(self, batch: Any, batch_idx: int) -> Any:
                    res = self._obj.compute(self.model, batch, context=ctx)
                    if self.trainer.sanity_checking:
                        return None
                    state["val_loss_acc"].update(res)
                    if val_scheduler.has_active_metrics():
                        val_scheduler.update(res.metric_observations)
                    return None

                def on_validation_epoch_end(self) -> None:
                    if self.trainer.sanity_checking:
                        return
                    m_res, scalars = val_scheduler.compute(synchronize=True)
                    scalars = dict(scalars)
                    agg_loss, comp = state["val_loss_acc"].compute()
                    if agg_loss is not None:
                        scalars["val.loss"] = agg_loss
                    for cname, cval in comp.items():
                        if cval is not None:
                            scalars[f"val.loss.{cname}"] = cval
                    for k, v in scalars.items():
                        self.log(k, v, prog_bar=False)
                    val_history.append({"epoch": self.current_epoch + 1, **scalars})
                    state["final_metrics"] = m_res
                    state["final_scalars"] = scalars
                    if early_stopper is not None:
                        dec = early_stopper.observe(
                            epoch=self.current_epoch + 1,
                            metric_results=m_res,
                            scalars=scalars,
                        )
                        if dec.should_stop:
                            state["stop_reason"] = dec.stop_reason or StopReason.EARLY_STOPPING
                            self.trainer.should_stop = True

                def configure_optimizers(self) -> Any:
                    opt = build_optimizer(self.model, cfg.optimizer, objective=self._obj)
                    sched_adapter = build_scheduler(
                        opt,
                        cfg.scheduler,
                        total_steps=cfg.max_steps,
                        max_epochs=cfg.max_epochs,
                    )
                    if sched_adapter is None:
                        return opt
                    return {"optimizer": opt, "lr_scheduler": {"scheduler": sched_adapter.scheduler, "interval": "epoch"}}

            workers = effective_num_workers(cfg.num_workers, ctx.resources)
            train_loader = build_dataloader(
                train_data,
                batch_size=cfg.batch_size,
                shuffle=(train_sampler is None and train_batch_sampler is None),
                collate_fn=collate_fn,
                sampler=train_sampler,
                batch_sampler=train_batch_sampler,
                num_workers=workers,
                seed=cfg.seed,
            )
            val_loader = (
                build_dataloader(
                    val_data,
                    batch_size=cfg.eval_batch_size or cfg.batch_size,
                    shuffle=False,
                    collate_fn=collate_fn,
                    num_workers=workers,
                )
                if val_data is not None
                else None
            )

            accel = "cpu" if ctx.resources.accelerator == "cpu" else ("gpu" if ctx.resources.accelerator == "cuda" else "auto")
            devices: Any = list(ctx.resources.visible_devices) if ctx.resources.visible_devices is not None else 1

            pl_trainer = pl.Trainer(
                max_epochs=cfg.max_epochs,
                max_steps=cfg.max_steps if cfg.max_steps is not None else -1,
                accelerator=accel,
                devices=devices,
                precision=cfg.precision,
                accumulate_grad_batches=cfg.gradient_accumulation_steps,
                gradient_clip_val=cfg.gradient_clip_norm,
                check_val_every_n_epoch=cfg.val_check_interval_epochs,
                logger=False,
                enable_checkpointing=False,
                enable_progress_bar=False,
                enable_model_summary=False,
                num_sanity_val_steps=0,
            )

            emit_event(
                ctx.telemetry,
                LearningEvent(kind=EventKind.FIT_STARTED, operation_id=ctx.operation_id, payload={"backend": "lightning"}),
            )
            module = _LambdaLightningModule()
            pl_trainer.fit(module, train_dataloaders=train_loader, val_dataloaders=val_loader)

            completed_epochs = int(pl_trainer.current_epoch)
            completed_steps = int(pl_trainer.global_step)
            emit_event(
                ctx.telemetry,
                LearningEvent(
                    kind=EventKind.FIT_COMPLETED,
                    operation_id=ctx.operation_id,
                    epoch=completed_epochs,
                    step=completed_steps,
                    payload={"stop_reason": state["stop_reason"].value},
                ),
            )
            return TrainingResult(
                model=model,
                backend=self.kind,
                stop_reason=state["stop_reason"],
                completed_epochs=completed_epochs,
                completed_steps=completed_steps,
                train_history=train_history,
                validation_history=val_history,
                final_metrics=state["final_metrics"],
                final_scalars=state["final_scalars"],
                recovery_boundary=RecoveryBoundary.NONE,
                reproducibility=repro,
                metadata={"metric_compute_counts": val_scheduler.compute_counts},
            )

    def evaluate(self, **kwargs: Any) -> EvaluationResult:
        return TorchTrainingBackend().evaluate(**kwargs)

    def predict(self, **kwargs: Any) -> PredictionResult:
        return TorchTrainingBackend().predict(**kwargs)
