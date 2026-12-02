"""Polymorphic, catalog-driven optimizer and learning-rate scheduler builders."""

from lambdatrain.optimization.builders import (
    SchedulerAdapter,
    SchedulerContext,
    build_optimizer,
    build_scheduler,
    collect_trainable_named_parameters,
    estimate_total_optimizer_steps,
    make_adam,
    make_adamw,
    make_cosine_lr,
    make_exponential_lr,
    make_reduce_on_plateau,
    make_rmsprop,
    make_sgd,
    make_step_lr,
    make_warmup_cosine_lr,
    select_parameter_groups,
)

__all__ = [
    "SchedulerAdapter",
    "SchedulerContext",
    "build_optimizer",
    "build_scheduler",
    "collect_trainable_named_parameters",
    "estimate_total_optimizer_steps",
    "make_adam",
    "make_adamw",
    "make_cosine_lr",
    "make_exponential_lr",
    "make_reduce_on_plateau",
    "make_rmsprop",
    "make_sgd",
    "make_step_lr",
    "make_warmup_cosine_lr",
    "select_parameter_groups",
]
