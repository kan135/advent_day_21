from __future__ import annotations

import json
from pathlib import Path


def write_corpus(root: Path, sources: list[dict[str, object]]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "name": "test-corpus",
        "created_by": "tests",
        "theme": "test",
        "totals": {},
        "sources": sources,
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return root


def write_text(root: Path, relative_path: str, text: str) -> Path:
    path = root / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path
