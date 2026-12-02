"""Reproducible random-state management and deterministic seed derivation."""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ReproducibilityConfig:
    """Explicit reproducibility settings recorded alongside training results."""

    seed: int = 0
    deterministic_algorithms: bool = False
    cudnn_deterministic: bool = False
    cudnn_benchmark: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.seed, int) or isinstance(self.seed, bool) or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")


def derive_seed(base_seed: int, *components: Any, namespace: str = "lambdatrain-seed:1") -> int:
    """Derive a deterministic 31-bit non-negative seed independent of execution order."""
    if not isinstance(base_seed, int) or isinstance(base_seed, bool) or base_seed < 0:
        raise ValueError("base_seed must be a non-negative integer")
    hasher = hashlib.sha256()
    hasher.update(namespace.encode("utf-8"))
    hasher.update(b"\x00")
    hasher.update(str(base_seed).encode("utf-8"))
    for comp in components:
        hasher.update(b"\x00")
        hasher.update(str(comp).encode("utf-8"))
    return int.from_bytes(hasher.digest()[:4], "big") & 0x7FFFFFFF


def seed_everything(
    seed: int,
    *,
    include_torch: bool = True,
    deterministic_algorithms: bool = False,
) -> dict[str, Any]:
    """Seed Python, NumPy, and optionally PyTorch RNGs; return recorded settings."""
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    random.seed(seed)
    np.random.seed(seed % (2**32))
    info: dict[str, Any] = {
        "seed": seed,
        "python_seeded": True,
        "numpy_seeded": True,
        "torch_seeded": False,
        "deterministic_algorithms": deterministic_algorithms,
    }
    if include_torch:
        try:
            import torch

            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            if deterministic_algorithms:
                torch.use_deterministic_algorithms(True, warn_only=True)
            info["torch_seeded"] = True
            info["cuda_available"] = bool(torch.cuda.is_available())
        except ModuleNotFoundError:
            pass
    return info


def capture_rng_state(
    *,
    include_torch: bool = True,
    generators: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Capture Python, NumPy, and optionally PyTorch CPU/CUDA/named Generator RNG states."""
    py_version, py_state, py_gauss = random.getstate()
    np_state: Any = np.random.get_state()
    payload: dict[str, Any] = {
        "python": {
            "version": int(py_version),
            "state": [int(x) for x in py_state],
            "gauss": None if py_gauss is None else float(py_gauss),
        },
        "numpy": {
            "bit_generator": str(np_state[0]),
            "key": np_state[1].tolist(),
            "pos": int(np_state[2]),
            "has_gauss": int(np_state[3]),
            "cached_gaussian": float(np_state[4]),
        },
    }
    if include_torch:
        try:
            import torch

            payload["torch_cpu"] = torch.get_rng_state().cpu().tolist()
            if torch.cuda.is_available():
                cuda_states: dict[str, list[int]] = {}
                for idx in range(torch.cuda.device_count()):
                    cuda_states[str(idx)] = torch.cuda.get_rng_state(idx).cpu().tolist()
                payload["torch_cuda"] = cuda_states
            if generators:
                gen_states: dict[str, list[int]] = {}
                for name, gen in generators.items():
                    gen_states[name] = gen.get_state().cpu().tolist()
                payload["torch_generators"] = gen_states
        except ModuleNotFoundError:
            pass
    return payload


def restore_rng_state(
    state: dict[str, Any],
    *,
    include_torch: bool = True,
    generators: dict[str, Any] | None = None,
) -> None:
    """Restore previously captured RNG state safely without pickle."""
    if "python" in state:
        py = state["python"]
        random.setstate((int(py["version"]), tuple(int(x) for x in py["state"]), py["gauss"]))
    if "numpy" in state:
        np_st = state["numpy"]
        np.random.set_state(
            (
                str(np_st["bit_generator"]),
                np.asarray(np_st["key"], dtype=np.uint32),
                int(np_st["pos"]),
                int(np_st["has_gauss"]),
                float(np_st["cached_gaussian"]),
            )
        )
    if include_torch and "torch_cpu" in state:
        import torch

        torch.set_rng_state(torch.tensor(state["torch_cpu"], dtype=torch.uint8))
        cuda_states = state.get("torch_cuda")
        if cuda_states and torch.cuda.is_available():
            device_count = torch.cuda.device_count()
            for idx_str, raw in cuda_states.items():
                idx = int(idx_str)
                if idx < device_count:
                    torch.cuda.set_rng_state(torch.tensor(raw, dtype=torch.uint8), idx)
        gen_states = state.get("torch_generators")
        if gen_states and generators:
            for name, raw in gen_states.items():
                if name in generators:
                    generators[name].set_state(torch.tensor(raw, dtype=torch.uint8))
