"""Native data adapters, factories, and read-only views (zero mandatory Dataset inheritance)."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from lambdatrain.core.errors import ContractError


class ReadOnlyView(Sequence[Any]):
    """Read-only indexable view over a sequence or dataset subset preserving sample IDs."""

    def __init__(
        self,
        source: Any,
        indices: Sequence[int] | None = None,
        *,
        sample_ids: Sequence[Any] | None = None,
        population: str | None = None,
    ) -> None:
        self._source = source
        self._indices = tuple(range(len(source))) if indices is None else tuple(int(i) for i in indices)
        self._sample_ids = tuple(sample_ids) if sample_ids is not None else self._indices
        if len(self._sample_ids) != len(self._indices):
            raise ContractError(
                f"sample_ids length ({len(self._sample_ids)}) != indices length ({len(self._indices)})"
            )
        self.population = population

    @property
    def sample_ids(self) -> tuple[Any, ...]:
        return self._sample_ids

    def __len__(self) -> int:
        return len(self._indices)

    def __getitem__(self, idx: int | slice) -> Any:
        if isinstance(idx, slice):
            return ReadOnlyView(
                self._source,
                self._indices[idx],
                sample_ids=self._sample_ids[idx],
                population=self.population,
            )
        return self._source[self._indices[idx]]


class DataFactory:
    """Explicit factory constructing fresh data sources per fit, fold, or stage."""

    def __init__(self, builder: Callable[..., Any], *, population: str | None = None) -> None:
        if not callable(builder):
            raise ContractError("DataFactory requires a callable builder")
        self._builder = builder
        self.population = population

    def build(self, **kwargs: Any) -> Any:
        return self._builder(**kwargs)


@dataclass
class DataBundle:
    """Optional container pairing train, validation, and test data sources."""

    train: Any = None
    val: Any = None
    test: Any = None
    collate_fn: Callable[[Sequence[Any]], Any] | None = None
    metadata: dict[str, Any] | None = None


class ArrayDataAdapter:
    """Lightweight adapter for NumPy array / tensor tuples ``(X, y)`` or dicts."""

    def __init__(
        self,
        X: Any,
        y: Any = None,
        *,
        sample_weight: Any = None,
        sample_ids: Sequence[Any] | None = None,
    ) -> None:
        self.X = X
        self.y = y
        self.sample_weight = sample_weight
        n = int(X.shape[0]) if hasattr(X, "shape") else len(X)
        self.sample_ids = tuple(sample_ids) if sample_ids is not None else tuple(range(n))
        if len(self.sample_ids) != n:
            raise ContractError("sample_ids length must match number of samples")

    def __len__(self) -> int:
        return len(self.sample_ids)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item: dict[str, Any] = {"x": self.X[idx], "sample_id": self.sample_ids[idx]}
        if self.y is not None:
            item["y"] = self.y[idx]
        if self.sample_weight is not None:
            item["sample_weight"] = self.sample_weight[idx]
        return item

    def as_arrays(self) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
        X_arr = np.asarray(self.X)
        y_arr = None if self.y is None else np.asarray(self.y)
        w_arr = None if self.sample_weight is None else np.asarray(self.sample_weight)
        return X_arr, y_arr, w_arr


def _is_torch_dataloader(obj: Any) -> bool:
    return type(obj).__name__ == "DataLoader" and type(obj).__module__.startswith("torch.utils.data")


def _is_torch_iterable_dataset(obj: Any) -> bool:
    try:
        from torch.utils.data import IterableDataset

        return isinstance(obj, IterableDataset)
    except ModuleNotFoundError:
        return False


def build_dataloader(
    source: Any,
    *,
    batch_size: int = 32,
    shuffle: bool = False,
    collate_fn: Callable[[Sequence[Any]], Any] | None = None,
    sampler: Any = None,
    batch_sampler: Any = None,
    num_workers: int = 0,
    pin_memory: bool = False,
    seed: int | None = None,
    generator: Any = None,
    drop_last: bool = False,
) -> Iterable[Any]:
    """Adapt a native PyTorch DataLoader, Dataset, IterableDataset, ArrayDataAdapter, or sequence."""
    if isinstance(source, DataFactory):
        source = source.build()
    if hasattr(source, "provenance") and hasattr(source, "data"):
        source = source.data
    if _is_torch_dataloader(source):
        return source

    try:
        import torch
        from torch.utils.data import DataLoader

        is_iter_ds = _is_torch_iterable_dataset(source)
        if generator is None and seed is not None and not is_iter_ds and sampler is None and batch_sampler is None:
            generator = torch.Generator()
            generator.manual_seed(seed)

        kwargs: dict[str, Any] = {
            "num_workers": num_workers,
            "pin_memory": pin_memory,
        }
        if collate_fn is not None:
            kwargs["collate_fn"] = collate_fn
        if batch_sampler is not None:
            kwargs["batch_sampler"] = batch_sampler
        else:
            kwargs["batch_size"] = batch_size
            kwargs["drop_last"] = drop_last
            if sampler is not None:
                kwargs["sampler"] = sampler
            elif not is_iter_ds:
                kwargs["shuffle"] = shuffle
            if generator is not None:
                kwargs["generator"] = generator

        return DataLoader(source, **kwargs)
    except ModuleNotFoundError:
        # Pure-NumPy fallback iterable batcher when PyTorch is not installed
        return _PurePythonBatchLoader(
            source,
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=collate_fn,
            batch_sampler=batch_sampler,
            seed=seed,
        )


class _PurePythonBatchLoader:
    """Deterministic batch iterator usable without PyTorch."""

    def __init__(
        self,
        source: Any,
        *,
        batch_size: int = 32,
        shuffle: bool = False,
        collate_fn: Callable[[Sequence[Any]], Any] | None = None,
        batch_sampler: Any = None,
        seed: int | None = None,
    ) -> None:
        self._source = source
        self._batch_size = batch_size
        self._shuffle = shuffle
        self._collate_fn = collate_fn
        self._batch_sampler = batch_sampler
        self._seed = seed
        self._epoch = 0

    def __iter__(self) -> Iterator[Any]:
        if self._batch_sampler is not None:
            batches = list(self._batch_sampler)
        else:
            n = len(self._source)
            indices = list(range(n))
            if self._shuffle:
                rng = np.random.default_rng((self._seed or 0) + self._epoch)
                rng.shuffle(indices)
            batches = [
                indices[i : i + self._batch_size]
                for i in range(0, n, self._batch_size)
            ]
        self._epoch += 1
        for idxs in batches:
            items = [self._source[i] for i in idxs]
            if self._collate_fn is not None:
                yield self._collate_fn(items)
            else:
                yield _default_numpy_collate(items)


def _default_numpy_collate(items: list[Any]) -> Any:
    first = items[0]
    if isinstance(first, Mapping):
        out: dict[str, Any] = {}
        for k in first:
            vals = [it[k] for it in items]
            if isinstance(vals[0], (np.ndarray, int, float, np.number)):
                try:
                    out[k] = np.stack(vals, axis=0)
                except ValueError:
                    out[k] = vals
            else:
                out[k] = vals
        return out
    if isinstance(first, tuple):
        return tuple(_default_numpy_collate([it[i] for it in items]) for i in range(len(first)))
    if isinstance(first, (np.ndarray, int, float, np.number)):
        return np.stack(items, axis=0)
    return items
