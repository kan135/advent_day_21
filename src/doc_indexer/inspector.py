from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class DatabaseSnapshot:
    exists: bool
    path: str
    counts: dict[str, int] = field(default_factory=dict)
    run_metadata: dict[str, Any] = field(default_factory=dict)
    model_names: list[str] = field(default_factory=list)


@dataclass(slots=True)
class ArtifactSnapshot:
    corpus_root: str
    output_dir: str
    corpus_summary: dict[str, Any] | None
    databases: dict[str, DatabaseSnapshot]
    metrics: dict[str, Any] | None
    report_text: str | None
    artifacts: dict[str, bool]


class IndexArtifactsInspector:
    def __init__(self, *, corpus_root: Path, output_dir: Path) -> None:
        self.corpus_root = Path(corpus_root)
        self.output_dir = Path(output_dir)

    @property
    def manifest_path(self) -> Path:
        return self.corpus_root / "manifest.json"

    @property
    def metrics_path(self) -> Path:
        return self.output_dir / "comparison_metrics.json"

    @property
    def report_path(self) -> Path:
        return self.output_dir / "comparison_report.md"

    @property
    def fixed_db_path(self) -> Path:
        return self.output_dir / "index_fixed.sqlite"

    @property
    def structural_db_path(self) -> Path:
        return self.output_dir / "index_structural.sqlite"

    def snapshot(self) -> ArtifactSnapshot:
        return ArtifactSnapshot(
            corpus_root=str(self.corpus_root),
            output_dir=str(self.output_dir),
            corpus_summary=self.read_corpus_summary(),
            databases={
                "fixed": self.read_database_snapshot("fixed"),
                "structural": self.read_database_snapshot("structural"),
            },
            metrics=self.read_json(self.metrics_path),
            report_text=self.read_text(self.report_path),
            artifacts={
                "manifest": self.manifest_path.exists(),
                "metrics": self.metrics_path.exists(),
                "report": self.report_path.exists(),
                "fixed_db": self.fixed_db_path.exists(),
                "structural_db": self.structural_db_path.exists(),
            },
        )

    def read_corpus_summary(self) -> dict[str, Any] | None:
        data = self.read_json(self.manifest_path)
        if data is None:
            return None
        sources = data.get("sources") or []
        return {
            "path": str(self.manifest_path),
            "name": data.get("name"),
            "created_by": data.get("created_by"),
            "theme": data.get("theme"),
            "source_count": len(sources),
            "totals": data.get("totals") or {},
            "sample_sources": [
                {
                    "slug": str(source.get("slug", "")),
                    "title": str(source.get("title", "")),
                    "kind": str(source.get("kind", "")),
                }
                for source in sources[:5]
                if isinstance(source, dict)
            ],
        }

    def read_database_snapshot(self, strategy: str) -> DatabaseSnapshot:
        db_path = self._db_path(strategy)
        if not db_path.exists():
            return DatabaseSnapshot(exists=False, path=str(db_path))
        try:
            counts = self.read_counts(db_path)
            run_metadata = self.read_run_metadata(db_path)
            model_names = self.read_model_names(db_path)
        except sqlite3.Error:
            return DatabaseSnapshot(exists=True, path=str(db_path))
        return DatabaseSnapshot(
            exists=True,
            path=str(db_path),
            counts=counts,
            run_metadata=run_metadata,
            model_names=model_names,
        )

    def fetch_chunks(self, strategy: str, *, query: str = "", limit: int = 20) -> list[dict[str, Any]]:
        db_path = self._db_path(strategy)
        if not db_path.exists():
            return []
        safe_limit = max(1, min(int(limit), 100))
        query_text = (query or "").strip()
        like = f"%{query_text.lower()}%"
        sql = [
            "SELECT chunk_id, document_id, title, section, word_count, text, file, strategy, chunk_index",
            "FROM chunks",
        ]
        params: list[Any] = []
        if query_text:
            sql.append(
                "WHERE LOWER(title) LIKE ? OR LOWER(section) LIKE ? OR LOWER(text) LIKE ?"
            )
            params.extend([like, like, like])
        sql.append("ORDER BY document_id, chunk_index, chunk_id LIMIT ?")
        params.append(safe_limit)

        try:
            with sqlite3.connect(str(db_path)) as connection:
                connection.row_factory = sqlite3.Row
                rows = connection.execute(" ".join(sql), params).fetchall()
        except sqlite3.Error:
            return []
        chunks: list[dict[str, Any]] = []
        for row in rows:
            chunk = self._chunk_row_to_dict(row)
            if chunk is not None:
                chunks.append(chunk)
        return chunks

    def read_json(self, path: Path) -> dict[str, Any] | None:
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def read_text(self, path: Path) -> str | None:
        if not path.exists():
            return None
        try:
            return path.read_text(encoding="utf-8")
        except OSError:
            return None

    def read_counts(self, db_path: Path) -> dict[str, int]:
        counts = {"documents": 0, "chunks": 0, "embeddings": 0, "run_metadata": 0}
        with sqlite3.connect(str(db_path)) as connection:
            for table in counts:
                try:
                    counts[table] = self._count_rows(connection, table)
                except sqlite3.Error:
                    counts[table] = 0
        return counts

    def read_run_metadata(self, db_path: Path) -> dict[str, Any]:
        with sqlite3.connect(str(db_path)) as connection:
            connection.row_factory = sqlite3.Row
            try:
                rows = connection.execute("SELECT key, value_json FROM run_metadata ORDER BY key").fetchall()
            except sqlite3.Error:
                return {}
        metadata: dict[str, Any] = {}
        for row in rows:
            try:
                metadata[str(row["key"])] = json.loads(row["value_json"])
            except (KeyError, TypeError, ValueError, json.JSONDecodeError):
                continue
        return metadata

    def read_model_names(self, db_path: Path) -> list[str]:
        with sqlite3.connect(str(db_path)) as connection:
            try:
                rows = connection.execute(
                    "SELECT DISTINCT model_name FROM embeddings ORDER BY model_name"
                ).fetchall()
            except sqlite3.Error:
                return []
        return [str(row[0]) for row in rows]

    def _db_path(self, strategy: str) -> Path:
        if strategy == "fixed":
            return self.fixed_db_path
        if strategy == "structural":
            return self.structural_db_path
        raise ValueError(f"Unknown strategy: {strategy}")

    def _count_rows(self, connection: sqlite3.Connection, table: str) -> int:
        row = connection.execute(f"SELECT COUNT(*) AS count FROM {table}").fetchone()
        return int(row["count"] if isinstance(row, sqlite3.Row) else row[0])

    def _chunk_row_to_dict(self, row: sqlite3.Row) -> dict[str, Any] | None:
        try:
            text = str(row["text"])
            return {
                "chunk_id": str(row["chunk_id"]),
                "document_id": str(row["document_id"]),
                "title": str(row["title"]),
                "section": str(row["section"]),
                "word_count": int(row["word_count"]),
                "text": text,
                "text_preview": self._preview_text(text),
                "file": str(row["file"]),
                "strategy": str(row["strategy"]),
                "chunk_index": int(row["chunk_index"]),
            }
        except (KeyError, TypeError, ValueError):
            return None

    def _preview_text(self, text: str, limit: int = 280) -> str:
        collapsed = " ".join(text.split())
        if len(collapsed) <= limit:
            return collapsed
        return f"{collapsed[: limit - 1].rstrip()}…"
