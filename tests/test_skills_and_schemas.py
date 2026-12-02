"""Verify repository-local skills, AGENTS.md routing links, and packaged schema integrity."""

from __future__ import annotations

import json
import re
from pathlib import Path

import lambdatrain as lt

ROOT = Path(__file__).resolve().parents[1]


def test_agents_md_skill_links_and_frontmatter() -> None:
    agents_text = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    skill_paths = re.findall(r"`(\.agents/skills/[a-z0-9\-]+/SKILL\.md)`", agents_text)
    assert len(skill_paths) == 12
    for rel in skill_paths:
        p = ROOT / rel
        assert p.exists(), f"Missing skill file referenced in AGENTS.md: {rel}"
        content = p.read_text(encoding="utf-8")
        assert content.startswith("---\n"), f"Skill {rel} missing YAML frontmatter"
        assert "name:" in content and "description:" in content


def test_packaged_builtin_schemas_cover_all_registered_components() -> None:
    schema_file = ROOT / "src" / "lambdatrain" / "registry" / "builtin_schemas.json"
    assert schema_file.exists()
    bundle = json.loads(schema_file.read_text(encoding="utf-8"))
    catalog = lt.default_catalog()
    expected_ids = {d.id for d in catalog.list()}
    assert set(bundle["schemas"].keys()) == expected_ids
    for cid in expected_ids:
        schema = catalog.schema(cid)
        assert isinstance(schema, dict)
        assert schema.get("type") == "object"
