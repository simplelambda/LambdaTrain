"""Configurable samplers and reproducible cost-based dynamic batching."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from lambdatrain.core.errors import ConfigurationError, ContractError


@dataclass(frozen=True)
class SamplerConfig:
    """Declarative sampler configuration.

    Explicitly separates sampling probability from objective sample weighting.
    """

    strategy: str = "sequential"  # "sequential"|"random"|"weighted"|"class_balanced"|"group_balanced"|"repeated"
    seed: int = 0
    replacement: bool = True
    num_samples: int | None = None
    repeats: int = 1

    def __post_init__(self) -> None:
        valid = {"sequential", "random", "weighted", "class_balanced", "group_balanced", "repeated"}
        if self.strategy not in valid:
            raise ConfigurationError(f"Unsupported sampler strategy {self.strategy!r}; expected one of {sorted(valid)}")
        if self.repeats < 1:
            raise ConfigurationError("SamplerConfig.repeats must be >= 1")
        if self.num_samples is not None and self.num_samples < 1:
            raise ConfigurationError("SamplerConfig.num_samples must be >= 1")


def compute_class_balanced_weights(labels: Sequence[Any]) -> np.ndarray:
    """Compute inverse-frequency sampling weights for class-balanced sampling."""
    if not labels:
        raise ContractError("labels cannot be empty")
    counts = Counter(labels)
    weights = np.asarray([1.0 / counts[y] for y in labels], dtype=np.float64)
    return weights / weights.mean()


def compute_group_balanced_weights(groups: Sequence[Any]) -> np.ndarray:
    """Compute inverse-frequency sampling weights for group-balanced sampling."""
    return compute_class_balanced_weights(groups)


class DeterministicIndexSampler:
    """Backend-neutral, reproducible index sampler compatible with PyTorch DataLoader."""

    def __init__(
        self,
        n_samples: int,
        *,
        config: SamplerConfig | None = None,
        weights: Sequence[float] | np.ndarray | None = None,
        labels: Sequence[Any] | None = None,
        groups: Sequence[Any] | None = None,
    ) -> None:
        if n_samples < 0:
            raise ContractError("n_samples must be >= 0")
        self._n = int(n_samples)
        self._config = config or SamplerConfig()
        self._epoch = 0

        if self._config.strategy == "weighted":
            if weights is None:
                raise ContractError("Weighted sampler requires explicit 'weights'")
            w = np.asarray(weights, dtype=np.float64)
            if w.shape != (self._n,) or not np.all(np.isfinite(w)) or np.any(w < 0) or float(w.sum()) <= 0:
                raise ContractError("Sampler weights must be finite, non-negative, with positive sum")
            self._probs: np.ndarray | None = w / w.sum()
        elif self._config.strategy == "class_balanced":
            if labels is None or len(labels) != self._n:
                raise ContractError("class_balanced sampler requires 'labels' matching dataset size")
            w = compute_class_balanced_weights(labels)
            self._probs = w / w.sum()
        elif self._config.strategy == "group_balanced":
            if groups is None or len(groups) != self._n:
                raise ContractError("group_balanced sampler requires 'groups' matching dataset size")
            w = compute_group_balanced_weights(groups)
            self._probs = w / w.sum()
        else:
            self._probs = None

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def __len__(self) -> int:
        if self._config.num_samples is not None:
            return self._config.num_samples
        if self._config.strategy == "repeated":
            return self._n * self._config.repeats
        return self._n

    def __iter__(self) -> Iterator[int]:
        rng = np.random.default_rng(self._config.seed + self._epoch)
        self._epoch += 1
        strategy = self._config.strategy
        if strategy == "sequential":
            yield from range(self._n)
            return
        if strategy == "random":
            order = rng.permutation(self._n).tolist()
            yield from order
            return
        if strategy == "repeated":
            base = list(range(self._n)) * self._config.repeats
            rng.shuffle(base)
            yield from base
            return
        # weighted / class_balanced / group_balanced
        assert self._probs is not None
        size = self._config.num_samples if self._config.num_samples is not None else self._n
        chosen = rng.choice(self._n, size=size, replace=self._config.replacement, p=self._probs)
        yield from (int(i) for i in chosen.tolist())


class DynamicBatchSampler:
    """Reproducible cost-based dynamic batch sampler supporting multi-limit budgets.

    Each sample's cost can be a scalar (e.g. number of tokens/nodes) or a mapping of
    named costs (e.g. ``{"surface": 120, "atoms": 40}``) checked against ``max_costs``.
    """

    def __init__(
        self,
        costs: Sequence[int | float | Mapping[str, int | float]],
        *,
        max_cost: int | float | Mapping[str, int | float],
        max_samples: int | None = None,
        shuffle: bool = True,
        seed: int = 0,
        oversized_policy: str = "error",  # "error" | "singleton" | "drop"
    ) -> None:
        if oversized_policy not in {"error", "singleton", "drop"}:
            raise ConfigurationError(f"Invalid oversized_policy: {oversized_policy!r}")
        if max_samples is not None and max_samples < 1:
            raise ConfigurationError("max_samples must be >= 1")
        self._costs = [self._normalize_cost(c) for c in costs]
        self._max_costs = self._normalize_cost(max_cost)
        self._max_samples = max_samples
        self._shuffle = shuffle
        self._seed = seed
        self._oversized_policy = oversized_policy
        self._epoch = 0

    @staticmethod
    def _normalize_cost(cost: int | float | Mapping[str, int | float]) -> dict[str, float]:
        if isinstance(cost, Mapping):
            return {str(k): float(v) for k, v in cost.items()}
        return {"cost": float(cost)}

    @classmethod
    def from_dataset(
        cls,
        dataset: Sequence[Any],
        cost_fn: Callable[[Any], int | float | Mapping[str, int | float]],
        *,
        max_cost: int | float | Mapping[str, int | float],
        max_samples: int | None = None,
        shuffle: bool = True,
        seed: int = 0,
        oversized_policy: str = "error",
    ) -> DynamicBatchSampler:
        costs = [cost_fn(dataset[i]) for i in range(len(dataset))]
        return cls(
            costs,
            max_cost=max_cost,
            max_samples=max_samples,
            shuffle=shuffle,
            seed=seed,
            oversized_policy=oversized_policy,
        )

    def _is_oversized(self, cost: dict[str, float]) -> bool:
        return any(cost.get(k, 0.0) > limit for k, limit in self._max_costs.items())

    def _fits(self, current: dict[str, float], addition: dict[str, float], current_len: int) -> bool:
        if self._max_samples is not None and current_len + 1 > self._max_samples:
            return False
        for k, limit in self._max_costs.items():
            if current.get(k, 0.0) + addition.get(k, 0.0) > limit:
                return False
        return True

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def _build_batches(self, epoch: int) -> list[list[int]]:
        n = len(self._costs)
        indices = list(range(n))
        if self._shuffle:
            rng = np.random.default_rng(self._seed + epoch)
            rng.shuffle(indices)

        batches: list[list[int]] = []
        current_batch: list[int] = []
        current_cost: dict[str, float] = {k: 0.0 for k in self._max_costs}

        for idx in indices:
            sample_cost = self._costs[idx]
            if self._is_oversized(sample_cost):
                if self._oversized_policy == "error":
                    raise ContractError(
                        f"Sample {idx} cost {sample_cost} exceeds dynamic batch budget {self._max_costs}",
                        code="OVERSIZED_SAMPLE",
                    )
                if self._oversized_policy == "drop":
                    continue
                # singleton
                if current_batch:
                    batches.append(current_batch)
                    current_batch = []
                    current_cost = {k: 0.0 for k in self._max_costs}
                batches.append([idx])
                continue

            if current_batch and not self._fits(current_cost, sample_cost, len(current_batch)):
                batches.append(current_batch)
                current_batch = []
                current_cost = {k: 0.0 for k in self._max_costs}

            current_batch.append(idx)
            for k in self._max_costs:
                current_cost[k] += sample_cost.get(k, 0.0)

        if current_batch:
            batches.append(current_batch)
        return batches

    def __iter__(self) -> Iterator[list[int]]:
        batches = self._build_batches(self._epoch)
        self._epoch += 1
        yield from batches

    def __len__(self) -> int:
        return len(self._build_batches(self._epoch))
