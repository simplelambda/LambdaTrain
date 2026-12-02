"""Structured exception hierarchy for LambdaTrain."""

from __future__ import annotations

from typing import Any


class LambdaTrainError(Exception):
    """Base exception for all LambdaTrain errors."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "LAMBDATRAIN_ERROR",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.details = dict(details or {})


class ConfigurationError(LambdaTrainError, ValueError):
    """Raised when a configuration mapping, dataclass, or schema is invalid."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "CONFIGURATION_ERROR",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, code=code, details=details)


class ContractError(LambdaTrainError, ValueError):
    """Raised when a scientific, data, metric, or procedure contract is violated."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "CONTRACT_ERROR",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, code=code, details=details)


class BindingError(ContractError):
    """Raised when a field binding cannot be resolved or is incompatible."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "BINDING_ERROR",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, code=code, details=details)


class BackendError(LambdaTrainError, RuntimeError):
    """Raised when a training or evaluation backend encounters an unsupported or invalid operation."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "BACKEND_ERROR",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, code=code, details=details)


class CheckpointError(LambdaTrainError, RuntimeError):
    """Raised when checkpoint writing, validation, or loading fails."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "CHECKPOINT_ERROR",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, code=code, details=details)


class RecoveryError(CheckpointError):
    """Raised when training or procedure recovery violates compatibility guarantees."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "RECOVERY_ERROR",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, code=code, details=details)


class LeakageError(ContractError):
    """Raised when a managed evaluation protocol detects disallowed population access."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "LEAKAGE_ERROR",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, code=code, details=details)


class MissingDependencyError(LambdaTrainError, ImportError):
    """Raised when an optional computational backend dependency is not installed."""

    def __init__(
        self,
        package: str,
        *,
        extra: str | None = None,
        feature: str | None = None,
    ) -> None:
        parts = [f"Optional dependency '{package}' is required"]
        if feature:
            parts.append(f"for {feature}")
        if extra:
            parts.append(f"(install with: pip install 'lambdatrain[{extra}]')")
        super().__init__(
            " ".join(parts) + ".",
            code="MISSING_DEPENDENCY",
            details={"package": package, "extra": extra, "feature": feature},
        )


class UnknownComponentError(LambdaTrainError, KeyError):
    """Raised when looking up an unregistered component identifier."""

    def __init__(self, component_id: str) -> None:
        super().__init__(
            f"Unknown LambdaTrain component: {component_id!r}.",
            code="UNKNOWN_COMPONENT",
            details={"component_id": component_id},
        )
