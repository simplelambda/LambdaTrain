"""Composable pretraining and fine-tuning strategy built over LearningProcedure primitives."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from lambdatrain.checkpointing import FreezePolicy
from lambdatrain.config.schema import TrainerConfig
from lambdatrain.procedures import (
    EvaluateStage,
    FitStage,
    LearningProcedure,
    ProcedureState,
    Stage,
    TransferStage,
)


def build_pretrain_finetune_procedure(
    *,
    pretrain_model_factory: Callable[[ProcedureState], Any],
    pretrain_objective: Any,
    pretrain_config: TrainerConfig,
    finetune_model_factory: Callable[[ProcedureState], Any],
    finetune_objective: Any,
    finetune_config: TrainerConfig,
    transfer_include: Sequence[str] = (),
    transfer_exclude: Sequence[str] = (),
    transfer_remap: Mapping[str, str] | None = None,
    transfer_adapter: Callable[[Any, Any], Any] | None = None,
    freeze_policy: FreezePolicy | None = None,
    finetune_metrics: Sequence[Any] = (),
    eval_metrics: Sequence[Any] = (),
    pretrain_population: str = "train",
    finetune_population: str = "train",
    eval_population: str | None = None,
    procedure_id: str = "pretrain_finetune",
) -> LearningProcedure:
    """Compose pretraining -> partial state transfer -> freezing -> fine-tuning -> optional eval."""
    stages: list[Stage] = [
        FitStage(
            "pretrain",
            model_factory=pretrain_model_factory,
            train_data_key="pretrain_data",
            objective=pretrain_objective,
            config=pretrain_config,
            output_model_key="pretrained_model",
            population=pretrain_population,
        ),
        TransferStage(
            "transfer_weights",
            source_model_key="pretrained_model",
            target_model_factory=finetune_model_factory,
            output_model_key="finetune_model",
            include=transfer_include,
            exclude=transfer_exclude,
            remap=transfer_remap,
            freeze_policy=freeze_policy,
            frozen_modules_output_key="frozen_modules",
            transfer_adapter=transfer_adapter,
        ),
        FitStage(
            "finetune",
            model_key="finetune_model",
            train_data_key="train_data",
            val_data_key="val_data",
            objective=finetune_objective,
            metrics=finetune_metrics,
            config=finetune_config,
            output_model_key="model",
            frozen_modules_key="frozen_modules",
            population=finetune_population,
        ),
    ]
    if eval_population is not None:
        stages.append(
            EvaluateStage(
                "final_eval",
                model_key="model",
                data_key="eval_data",
                metrics=eval_metrics,
                objective=finetune_objective,
                config=finetune_config,
                population=eval_population,
            )
        )
    return LearningProcedure(stages, procedure_id=procedure_id)
