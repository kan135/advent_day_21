from __future__ import annotations

import json
import sqlite3
import struct
from pathlib import Path
from typing import Any, Sequence

from .interfaces import IndexStorage
from .models import Chunk, ChunkEmbedding, Document


class SQLiteIndexStorage(IndexStorage):
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(str(self.db_path))
        self.connection.row_factory = sqlite3.Row
        self._create_schema()

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> "SQLiteIndexStorage":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _create_schema(self) -> None:
        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS documents (
                document_id TEXT PRIMARY KEY,
                slug TEXT NOT NULL,
                kind TEXT NOT NULL,
                title TEXT NOT NULL,
                url TEXT NOT NULL,
                text_path TEXT NOT NULL,
                raw_path TEXT,
                word_count INTEGER NOT NULL,
                char_count INTEGER NOT NULL,
                load_status TEXT NOT NULL,
                text TEXT NOT NULL,
                manifest_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id TEXT PRIMARY KEY,
                document_id TEXT NOT NULL,
                slug TEXT NOT NULL,
                kind TEXT NOT NULL,
                title TEXT NOT NULL,
                source TEXT NOT NULL,
                file TEXT NOT NULL,
                strategy TEXT NOT NULL,
                section TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                start_word INTEGER NOT NULL,
                end_word INTEGER NOT NULL,
                word_count INTEGER NOT NULL,
                text TEXT NOT NULL,
                metadata_json TEXT NOT NULL,
                FOREIGN KEY(document_id) REFERENCES documents(document_id)
            );

            CREATE TABLE IF NOT EXISTS embeddings (
                chunk_id TEXT PRIMARY KEY,
                model_name TEXT NOT NULL,
                dimension INTEGER NOT NULL,
                vector_blob BLOB NOT NULL,
                FOREIGN KEY(chunk_id) REFERENCES chunks(chunk_id)
            );

            CREATE TABLE IF NOT EXISTS run_metadata (
                key TEXT PRIMARY KEY,
                value_json TEXT NOT NULL
            );
            """
        )
        self.connection.commit()

    def save_documents(self, documents: Sequence[Document]) -> None:
        rows = [
            (
                document.document_id,
                document.slug,
                document.kind,
                document.title,
                document.url,
                document.text_path,
                document.raw_path,
                document.word_count,
                document.char_count,
                document.load_status,
                document.text,
                json.dumps(document.manifest_extra, sort_keys=True),
            )
            for document in documents
        ]
        self.connection.executemany(
            """
            INSERT OR REPLACE INTO documents (
                document_id, slug, kind, title, url, text_path, raw_path,
                word_count, char_count, load_status, text, manifest_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        self.connection.commit()

    def save_chunks(self, chunks: Sequence[Chunk]) -> None:
        rows = [
            (
                chunk.chunk_id,
                chunk.document_id,
                chunk.slug,
                chunk.kind,
                chunk.title,
                chunk.source,
                chunk.file,
                chunk.strategy,
                chunk.section,
                chunk.chunk_index,
                chunk.start_word,
                chunk.end_word,
                chunk.word_count,
                chunk.text,
                json.dumps(chunk.metadata, sort_keys=True),
            )
            for chunk in chunks
        ]
        self.connection.executemany(
            """
            INSERT OR REPLACE INTO chunks (
                chunk_id, document_id, slug, kind, title, source, file,
                strategy, section, chunk_index, start_word, end_word,
                word_count, text, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        self.connection.commit()

    def save_embeddings(self, embeddings: Sequence[ChunkEmbedding]) -> None:
        rows = []
        for embedding in embeddings:
            vector_blob = struct.pack(
                f"<{len(embedding.vector)}f",
                *embedding.vector,
            )
            rows.append(
                (
                    embedding.chunk_id,
                    embedding.model_name,
                    len(embedding.vector),
                    vector_blob,
                )
            )
        self.connection.executemany(
            """
            INSERT OR REPLACE INTO embeddings (
                chunk_id, model_name, dimension, vector_blob
            ) VALUES (?, ?, ?, ?)
            """,
            rows,
        )
        self.connection.commit()

    def save_run_metadata(self, metadata: dict[str, object]) -> None:
        rows = [(key, json.dumps(value, sort_keys=True)) for key, value in metadata.items()]
        self.connection.executemany(
            "INSERT OR REPLACE INTO run_metadata (key, value_json) VALUES (?, ?)",
            rows,
        )
        self.connection.commit()

    def export_chunks_jsonl(self, output_path: Path) -> None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        rows = self.connection.execute(
            "SELECT * FROM chunks ORDER BY document_id, chunk_index, chunk_id"
        ).fetchall()
        with output_path.open("w", encoding="utf-8") as handle:
            for row in rows:
                payload = dict(row)
                payload["metadata"] = json.loads(payload.pop("metadata_json"))
                handle.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")

    def fetch_documents(self) -> list[dict[str, Any]]:
        rows = self.connection.execute("SELECT * FROM documents ORDER BY document_id").fetchall()
        result: list[dict[str, Any]] = []
        for row in rows:
            payload = dict(row)
            payload["manifest_extra"] = json.loads(payload.pop("manifest_json"))
            result.append(payload)
        return result

    def fetch_chunks(self) -> list[dict[str, Any]]:
        rows = self.connection.execute("SELECT * FROM chunks ORDER BY document_id, chunk_index").fetchall()
        result: list[dict[str, Any]] = []
        for row in rows:
            payload = dict(row)
            payload["metadata"] = json.loads(payload.pop("metadata_json"))
            result.append(payload)
        return result

    def fetch_embeddings(self) -> list[dict[str, Any]]:
        rows = self.connection.execute("SELECT * FROM embeddings ORDER BY chunk_id").fetchall()
        result: list[dict[str, Any]] = []
        for row in rows:
            payload = dict(row)
            blob = payload.pop("vector_blob")
            count = payload["dimension"]
            payload["vector"] = list(struct.unpack(f"<{count}f", blob)) if count else []
            result.append(payload)
        return result

    def fetch_run_metadata(self) -> dict[str, Any]:
        rows = self.connection.execute("SELECT * FROM run_metadata ORDER BY key").fetchall()
        return {row["key"]: json.loads(row["value_json"]) for row in rows}
