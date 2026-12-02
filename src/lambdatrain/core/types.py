"""Core backend-neutral value types, enums, results, and execution context."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any


class BackendKind(str, Enum):
    """Supported execution backend families."""

    TORCH = "torch"
    LIGHTNING = "lightning"
    CLASSICAL = "classical"
    CUSTOM = "custom"


class StopReason(str, Enum):
    """Structured termination reason for a learning operation."""

    COMPLETED_BUDGET = "completed_budget"
    EARLY_STOPPING = "early_stopping"
    TARGET_REACHED = "target_reached"
    EXTERNAL_STOP = "external_stop"
    CONVERGED = "converged"
    REJECTED = "rejected"
    UNIFORM_WEIGHTS = "uniform_weights"
    INTERRUPTED = "interrupted"
    FAILED = "failed"


class MetricStatus(str, Enum):
    """Explicit lifecycle status of a metric observation."""

    COMPUTED = "computed"
    NOT_SCHEDULED = "not_scheduled"
    UNDEFINED = "undefined"
    UNAVAILABLE = "unavailable"
    FAILED = "failed"


class PredictionFormat(str, Enum):
    """Explicit semantic format of predictions."""

    LOGITS = "logits"
    PROBABILITIES = "probabilities"
    CLASS_INDICES = "class_indices"
    BINARY_LABELS = "binary_labels"
    CONTINUOUS = "continuous"
    EMBEDDINGS = "embeddings"
    COORDINATES = "coordinates"
    STRUCTURED = "structured"


class TargetKind(str, Enum):
    """Explicit semantic kind of supervision targets."""

    BINARY = "binary"
    MULTICLASS = "multiclass"
    ONE_HOT = "one_hot"
    MULTILABEL = "multilabel"
    CONTINUOUS = "continuous"
    SEGMENTATION = "segmentation"
    COORDINATES = "coordinates"
    VECTOR_FIELD = "vector_field"
    SEQUENCE = "sequence"
    RECONSTRUCTION = "reconstruction"
    RANKING = "ranking"
    SELF_SUPERVISED = "self_supervised"
    UNSUPERVISED = "unsupervised"
    STRUCTURED = "structured"


class SplitPopulation(str, Enum):
    """Named experimental data populations."""

    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"
    INNER_TRAIN = "inner_train"
    INNER_VALIDATION = "inner_validation"
    OUTER_TRAIN = "outer_train"
    OUTER_EVAL = "outer_eval"
    EXTERNAL_PRETRAIN = "external_pretrain"
    UNLABELED = "unlabeled"


class RecoveryBoundary(str, Enum):
    """Supported training/procedure recovery granularity."""

    NONE = "none"
    EPOCH = "epoch"
    OPTIMIZER_STEP = "optimizer_step"
    STAGE = "stage"
    ROUND = "round"


class StageStatus(str, Enum):
    """Explicit lifecycle status of a stage or procedure execution."""

    COMPLETED = "completed"
    RECOVERED = "recovered"
    SKIPPED = "skipped"
    CANCELLED = "cancelled"
    INTERRUPTED = "interrupted"
    FAILED = "failed"


class SchedulerInterval(str, Enum):
    """Lifecycle trigger governing when a learning-rate scheduler steps."""

    EPOCH = "epoch"
    STEP = "step"
    METRIC = "metric"


class MonitorMode(str, Enum):
    """Optimization direction for monitored scalar metrics."""

    MIN = "min"
    MAX = "max"


class CheckpointKind(str, Enum):
    """Explicit semantic role of a persisted training checkpoint."""

    LATEST = "latest"
    BEST = "best"
    CANDIDATE = "candidate"
    ACCEPTED = "accepted"
    INIT = "init"
    EXPORTED = "exported"


class CancellationToken:
    """Thread-safe cooperative cancellation signal."""

    def __init__(self, event: threading.Event | None = None) -> None:
        self._event = event or threading.Event()
        self._reason: str | None = None
        self._lock = threading.Lock()

    def cancel(self, reason: str = "external_stop") -> None:
        with self._lock:
            if not self._event.is_set():
                self._reason = reason
                self._event.set()

    @property
    def is_cancelled(self) -> bool:
        return self._event.is_set()

    @property
    def reason(self) -> str | None:
        with self._lock:
            return self._reason

    def reset(self) -> None:
        with self._lock:
            self._reason = None
            self._event.clear()


@dataclass(frozen=True)
class ResourceGrant:
    """Permitted computational resources granted to a learning operation.

    LambdaTrain consumes grants and never expands device allocations or
    assumes physical GPU indices match locally visible indices.
    """

    accelerator: str = "auto"  # "auto" | "cpu" | "cuda"
    visible_devices: tuple[int, ...] | None = None
    max_cpu_threads: int | None = None
    max_dataloader_workers: int | None = None
    memory_limit_mb: int | None = None

    def __post_init__(self) -> None:
        if self.accelerator not in {"auto", "cpu", "cuda"}:
            raise ValueError(f"Unsupported accelerator: {self.accelerator!r}")
        if self.max_cpu_threads is not None and self.max_cpu_threads < 1:
            raise ValueError("max_cpu_threads must be >= 1")
        if self.max_dataloader_workers is not None and self.max_dataloader_workers < 0:
            raise ValueError("max_dataloader_workers must be >= 0")
        if self.visible_devices is not None:
            if len(self.visible_devices) == 0:
                raise ValueError("visible_devices cannot be empty when specified")
            if any(d < 0 for d in self.visible_devices):
                raise ValueError("visible_devices indices must be >= 0")


@dataclass
class ExecutionContext:
    """Neutral execution context connecting resource limits, cancellation, telemetry, and storage."""

    operation_id: str = "default"
    resources: ResourceGrant = field(default_factory=ResourceGrant)
    output_dir: Path | None = None
    cancellation: CancellationToken = field(default_factory=CancellationToken)
    telemetry: Any = None
    checkpoint_store: Any = None
    seed: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def child(
        self,
        *,
        operation_id: str | None = None,
        output_dir: Path | None = None,
        seed: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ExecutionContext:
        merged = dict(self.metadata)
        if metadata:
            merged.update(metadata)
        return ExecutionContext(
            operation_id=operation_id or self.operation_id,
            resources=self.resources,
            output_dir=output_dir if output_dir is not None else self.output_dir,
            cancellation=self.cancellation,
            telemetry=self.telemetry,
            checkpoint_store=self.checkpoint_store,
            seed=self.seed if seed is None else seed,
            metadata=merged,
        )


@dataclass(frozen=True)
class EvaluationResult:
    """Scientifically interpretable outcome of an evaluation operation."""

    metrics: dict[str, Any]
    scalars: dict[str, float]
    population: str = "evaluation"
    num_samples: int = 0
    num_batches: int = 0
    step: int | None = None
    epoch: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PredictionResult:
    """Structured outcome of a prediction or representation-extraction pass."""

    predictions: Any
    sample_ids: tuple[Any, ...] = ()
    representations: dict[str, Any] = field(default_factory=dict)
    num_samples: int = 0
    num_batches: int = 0
    streamed: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class TrainingResult:
    """Typed outcome of an individual model fitting operation."""

    model: Any
    backend: BackendKind
    stop_reason: StopReason
    completed_epochs: int
    completed_steps: int
    train_history: list[dict[str, Any]] = field(default_factory=list)
    validation_history: list[dict[str, Any]] = field(default_factory=list)
    final_metrics: dict[str, Any] = field(default_factory=dict)
    final_scalars: dict[str, float] = field(default_factory=dict)
    best_checkpoint_id: str | None = None
    latest_checkpoint_id: str | None = None
    best_monitor_value: float | None = None
    best_monitor_epoch: int | None = None
    recovery_boundary: RecoveryBoundary = RecoveryBoundary.EPOCH
    reproducibility: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class StageResult:
    """Typed outcome of a single stage within a LearningProcedure."""

    stage_id: str
    stage_type: str
    status: str  # "completed" | "skipped" | "failed" | "stopped"
    outputs: dict[str, Any] = field(default_factory=dict)
    population: str | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    checkpoint_id: str | None = None
    provenance: dict[str, Any] = field(default_factory=dict)


@dataclass
class ProcedureResult:
    """Typed outcome of a composable LearningProcedure."""

    procedure_id: str
    status: str  # "completed" | "stopped" | "failed"
    stop_reason: StopReason
    stage_results: list[StageResult] = field(default_factory=list)
    artifacts: dict[str, Any] = field(default_factory=dict)
    accepted_state: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)
