"""Phase 1 tests: core types, lazy import isolation, config validation, and registry."""

from __future__ import annotations

import subprocess
import sys

import pytest

import lambdatrain as lt
from lambdatrain.config import (
    EarlyStoppingConfig,
    OptimizerConfig,
    TrainerConfig,
    dump_config,
    parse_config,
)
from lambdatrain.core import ConfigurationError, derive_seed
from lambdatrain.registry import ComponentDescriptor


def test_top_level_import_is_lightweight() -> None:
    code = (
        "import sys, lambdatrain as lt; "
        "cat = lt.default_catalog(); "
        "assert len(cat.list()) >= 40; "
        "heavy = [m for m in ('torch', 'sklearn', 'scipy', 'lightning', 'torchmetrics') if m in sys.modules]; "
        "assert not heavy, f'Unexpected heavy imports: {heavy}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_config_roundtrip_and_strict_unknown_rejection() -> None:
    cfg = TrainerConfig.from_mapping(
        {
            "max_epochs": 12,
            "batch_size": 16,
            "optimizer": {"type": "adamw", "lr": 3e-4, "weight_decay": 1e-2},
            "early_stopping": {"monitor": "val.auroc", "mode": "max", "patience": 3},
        }
    )
    assert cfg.max_epochs == 12
    assert isinstance(cfg.optimizer, OptimizerConfig)
    assert isinstance(cfg.early_stopping, EarlyStoppingConfig)
    assert cfg.early_stopping.mode == "max"

    dumped = dump_config(cfg, format="yaml")
    reparsed = parse_config(dumped, TrainerConfig)
    assert reparsed == cfg

    with pytest.raises(ConfigurationError) as exc_info:
        TrainerConfig.from_mapping({"max_epochs": 5, "unknown_flag": True})
    assert exc_info.value.code == "UNKNOWN_CONFIG_FIELD"


def test_deterministic_seed_derivation() -> None:
    s1 = derive_seed(42, "fold", 0, "stage", "pretrain")
    s2 = derive_seed(42, "fold", 0, "stage", "pretrain")
    s3 = derive_seed(42, "fold", 1, "stage", "pretrain")
    assert s1 == s2
    assert s1 != s3
    assert 0 <= s1 < 2**31


def test_custom_component_registration() -> None:
    catalog = lt.ComponentCatalog()

    def make_custom(scale: float = 1.0) -> dict[str, float]:
        return {"scale": scale}

    catalog.register(
        ComponentDescriptor(
            id="custom.example",
            category="objective",
            name="Example",
            description="Test custom component",
            target="tests:make_custom",
            factory=make_custom,
            aliases=("example_alias",),
        )
    )
    assert catalog.resolve_id("example_alias") == "custom.example"
    built = catalog.build({"type": "example_alias", "scale": 2.5})
    assert built == {"scale": 2.5}
    with pytest.raises(ConfigurationError):
        catalog.validate({"type": "custom.example", "scale": "not-a-number"})
