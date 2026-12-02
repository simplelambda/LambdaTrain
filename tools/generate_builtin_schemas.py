"""Deterministic JSON Schema bundle generator and drift checker for LambdaTrain."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path
from typing import Any

from lambdatrain.config.schema import schema_from_callable
from lambdatrain.registry import default_catalog

SCHEMA_BUNDLE_VERSION = "lambdatrain-schemas-v1"
TARGET_PATH = Path(__file__).resolve().parents[1] / "src" / "lambdatrain" / "registry" / "builtin_schemas.json"


def generate_bundle() -> dict[str, Any]:
    catalog = default_catalog()
    schemas: dict[str, Any] = {}
    for desc in catalog.list():
        if desc.config_schema is not None:
            schemas[desc.id] = desc.config_schema
            continue
        mod_name, attr_name = desc.target.split(":", 1)
        target = getattr(importlib.import_module(mod_name), attr_name)
        schemas[desc.id] = schema_from_callable(target)
    return {
        "schema_bundle_version": SCHEMA_BUNDLE_VERSION,
        "count": len(schemas),
        "schemas": dict(sorted(schemas.items())),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate or check LambdaTrain builtin JSON schemas.")
    parser.add_argument("--check", action="store_true", help="Fail if builtin_schemas.json drifts from live code.")
    args = parser.parse_args(argv)

    bundle = generate_bundle()
    rendered = json.dumps(bundle, indent=2, sort_keys=True) + "\n"

    if args.check:
        if not TARGET_PATH.exists():
            print(f"MISSING: {TARGET_PATH}", file=sys.stderr)
            return 1
        current = TARGET_PATH.read_text(encoding="utf-8")
        if current != rendered:
            print(f"SCHEMA DRIFT DETECTED in {TARGET_PATH}; re-run tools/generate_builtin_schemas.py", file=sys.stderr)
            return 1
        print(f"OK: {bundle['count']} schemas verified in {TARGET_PATH}")
        return 0

    TARGET_PATH.parent.mkdir(parents=True, exist_ok=True)
    TARGET_PATH.write_text(rendered, encoding="utf-8")
    print(f"Wrote {bundle['count']} schemas to {TARGET_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
