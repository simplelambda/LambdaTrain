"""Base TrainingBackend interface, explicit BackendCapabilities, and ResourceGrant enforcement."""

from __future__ import annotations

import contextlib
from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

from lambdatrain.config.schema import TrainerConfig
from lambdatrain.core.errors import BackendError, ConfigurationError
from lambdatrain.core.types import (
    BackendKind,
    EvaluationResult,
    ExecutionContext,
    PredictionResult,
    RecoveryBoundary,
    ResourceGrant,
    TrainingResult,
)


@dataclass(frozen=True)
class BackendCapabilities:
    """Explicit capability profile declared and enforced by every TrainingBackend."""

    kind: BackendKind
    recovery_boundary: RecoveryBoundary
    supports_resume: bool = False
    supports_compile: bool = False
    supports_manual_optimization: bool = False
    supports_gradient_accumulation: bool = False
    supports_precisions: tuple[str, ...] = ("32-true",)
    supports_train_metrics: bool = False
    supports_step_scheduling: bool = False
    supports_cuda: bool = False


def resolve_torch_device(resources: ResourceGrant) -> Any:
    """Resolve a PyTorch device strictly within the granted ResourceGrant."""
    import torch

    if resources.accelerator == "cpu":
        return torch.device("cpu")
    if resources.accelerator == "cuda":
        if not torch.cuda.is_available():
            raise BackendError("CUDA requested in ResourceGrant but no CUDA device is available", code="CUDA_UNAVAILABLE")
        count = torch.cuda.device_count()
        if resources.visible_devices is not None:
            idx = resources.visible_devices[0]
            if idx >= count:
                raise BackendError(
                    f"Requested local visible device {idx} exceeds locally visible CUDA count ({count})",
                    code="DEVICE_OUT_OF_RANGE",
                )
            return torch.device(f"cuda:{idx}")
        return torch.device("cuda:0")
    if torch.cuda.is_available():
        if resources.visible_devices is not None:
            idx = resources.visible_devices[0]
            if idx < torch.cuda.device_count():
                return torch.device(f"cuda:{idx}")
            raise BackendError(
                f"Requested local visible device {idx} exceeds locally visible CUDA count ({torch.cuda.device_count()})",
                code="DEVICE_OUT_OF_RANGE",
            )
        return torch.device("cuda:0")
    return torch.device("cpu")


def effective_num_workers(requested: int, resources: ResourceGrant) -> int:
    """Clamp DataLoader workers to the granted ceiling to prevent hidden oversubscription."""
    if resources.max_dataloader_workers is not None:
        return min(requested, resources.max_dataloader_workers)
    return requested


@contextlib.contextmanager
def apply_cpu_thread_limit(resources: ResourceGrant) -> Iterator[None]:
    """Temporarily apply torch CPU thread limits and restore on exit."""
    if resources.max_cpu_threads is None:
        yield
        return
    try:
        import torch

        prev = torch.get_num_threads()
        torch.set_num_threads(resources.max_cpu_threads)
        try:
            yield
        finally:
            torch.set_num_threads(prev)
    except ModuleNotFoundError:
        yield


class TrainingBackend(ABC):
    """Abstract computational backend for fitting, evaluating, and predicting."""

    kind: BackendKind

    @abstractmethod
    def capabilities(self) -> BackendCapabilities:
        """Return this backend's verified capability profile."""

    def validate_fit_config(
        self,
        config: TrainerConfig,
        *,
        resume_from: str | None = None,
        objective: Any = None,
    ) -> None:
        """Fail explicitly before fitting if any requested option is unsupported by this backend."""
        caps = self.capabilities()
        if resume_from is not None and not caps.supports_resume:
            raise BackendError(
                f"Backend {caps.kind.value!r} does not support checkpoint resume (resume_from={resume_from!r})",
                code="UNSUPPORTED_RESUME",
            )
        if config.compile_model and not caps.supports_compile:
            raise BackendError(
                f"Backend {caps.kind.value!r} does not support compile_model=True",
                code="UNSUPPORTED_OPTION",
            )
        if config.manual_optimization and not caps.supports_manual_optimization:
            raise BackendError(
                f"Backend {caps.kind.value!r} does not support manual_optimization=True",
                code="UNSUPPORTED_OPTION",
            )
        if config.gradient_accumulation_steps > 1 and not caps.supports_gradient_accumulation:
            raise BackendError(
                f"Backend {caps.kind.value!r} does not support gradient_accumulation_steps > 1",
                code="UNSUPPORTED_OPTION",
            )
        if config.precision not in caps.supports_precisions:
            raise ConfigurationError(
                f"Backend {caps.kind.value!r} does not support precision={config.precision!r}; "
                f"supported: {caps.supports_precisions}",
                code="UNSUPPORTED_PRECISION",
            )

    @abstractmethod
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
        """Fit a model and return a typed TrainingResult."""

    @abstractmethod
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
        **kwargs: Any,
    ) -> EvaluationResult:
        """Evaluate a model without mutating parameters."""

    @abstractmethod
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
        """Run batched inference or representation extraction."""


def get_backend(kind: BackendKind | str) -> TrainingBackend:
    """Instantiate a training backend lazily by kind."""
    resolved = BackendKind(kind) if not isinstance(kind, BackendKind) else kind
    if resolved == BackendKind.TORCH:
        from lambdatrain.backends.torch_backend import TorchTrainingBackend

        return TorchTrainingBackend()
    if resolved == BackendKind.LIGHTNING:
        from lambdatrain.backends.lightning_backend import LightningTrainingBackend

        return LightningTrainingBackend()
    if resolved == BackendKind.CLASSICAL:
        from lambdatrain.backends.classical_backend import ClassicalTrainingBackend

        return ClassicalTrainingBackend()
    raise BackendError(f"Unsupported backend kind: {resolved!r}")
