"""Structural protocols for backend-neutral interoperability."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class NativeNeuralModuleProtocol(Protocol):
    """Structural contract matching native torch.nn.Module without importing torch."""

    def __call__(self, *args: Any, **kwargs: Any) -> Any: ...
    def parameters(self, recurse: bool = True) -> Iterator[Any]: ...
    def named_parameters(self, prefix: str = "", recurse: bool = True) -> Iterator[tuple[str, Any]]: ...
    def state_dict(self) -> Mapping[str, Any]: ...
    def load_state_dict(self, state_dict: Mapping[str, Any], strict: bool = True) -> Any: ...
    def train(self, mode: bool = True) -> Any: ...
    def eval(self) -> Any: ...


@runtime_checkable
class ClassicalEstimatorProtocol(Protocol):
    """Structural contract matching native scikit-learn compatible estimators."""

    def fit(self, X: Any, y: Any = None, **kwargs: Any) -> Any: ...
    def predict(self, X: Any) -> Any: ...


@runtime_checkable
class ProbabilisticEstimatorProtocol(ClassicalEstimatorProtocol, Protocol):
    """Classical estimator that explicitly exposes predict_proba."""

    def predict_proba(self, X: Any) -> Any: ...


@runtime_checkable
class MetricProtocol(Protocol):
    """Stateful scientific metric contract."""

    @property
    def name(self) -> str: ...
    def update(self, *args: Any, **kwargs: Any) -> None: ...
    def compute(self) -> Any: ...
    def reset(self) -> None: ...


@runtime_checkable
class ObjectiveProtocol(Protocol):
    """Learning objective contract producing optimization signals and observations."""

    def compute(self, model: Any, batch: Any, context: Any = None) -> Any: ...


@runtime_checkable
class DataAdapterProtocol(Protocol):
    """Adapter exposing a native data source to learning operations."""

    def iter_batches(self, **kwargs: Any) -> Iterable[Any]: ...


@runtime_checkable
class SplitterProtocol(Protocol):
    """Protocol for experimental data splitters."""

    def split(self, members: Sequence[Any], **kwargs: Any) -> Any: ...


@runtime_checkable
class TelemetrySinkProtocol(Protocol):
    """Sink receiving structured LearningEvent instances."""

    def emit(self, event: Any) -> None: ...


@runtime_checkable
class ExternalExecutorProtocol(Protocol):
    """Neutral extension point allowing external systems to execute independent units."""

    def execute(self, units: Sequence[Any]) -> Sequence[Any]: ...
