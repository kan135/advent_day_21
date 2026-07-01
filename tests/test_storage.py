from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from doc_indexer.models import Chunk, ChunkEmbedding, Document
from doc_indexer.storage import SQLiteIndexStorage


class SQLiteIndexStorageTests(unittest.TestCase):
    def test_roundtrip_and_jsonl_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "index.sqlite"
            jsonl_path = Path(tmp) / "chunks.jsonl"
            with SQLiteIndexStorage(db_path) as storage:
                document = Document(
                    document_id="doc-1",
                    slug="slug",
                    kind="markdown",
                    title="Title",
                    url="https://example.com",
                    text_path="text/doc.txt",
                    word_count=2,
                    char_count=10,
                    text="alpha beta",
                )
                chunk = Chunk(
                    chunk_id="chunk-1",
                    document_id="doc-1",
                    slug="slug",
                    kind="markdown",
                    title="Title",
                    source="https://example.com",
                    file="text/doc.txt",
                    strategy="fixed_window",
                    section="file",
                    chunk_index=0,
                    start_word=0,
                    end_word=2,
                    word_count=2,
                    text="alpha beta",
                    metadata={"source": "https://example.com"},
                )
                embedding = ChunkEmbedding(chunk_id="chunk-1", model_name="fake", vector=[0.1, -0.2, 0.3])
                storage.save_documents([document])
                storage.save_chunks([chunk])
                storage.save_embeddings([embedding])
                storage.save_run_metadata({"strategy": "fixed", "count": 1})
                storage.export_chunks_jsonl(jsonl_path)

                self.assertEqual(1, len(storage.fetch_documents()))
                self.assertEqual(1, len(storage.fetch_chunks()))
                self.assertEqual(1, len(storage.fetch_embeddings()))
                self.assertEqual({"strategy": "fixed", "count": 1}, storage.fetch_run_metadata())

            jsonl_lines = jsonl_path.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(1, len(jsonl_lines))
            self.assertIn('"chunk_id": "chunk-1"', jsonl_lines[0])
