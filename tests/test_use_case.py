from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from doc_indexer.chunkers import FixedWindowChunker, StructuralChunker
from doc_indexer.embedders import FakeDeterministicEmbedder
from doc_indexer.loader import ManifestDocumentLoader
from doc_indexer.storage import SQLiteIndexStorage
from doc_indexer.use_case import BuildIndexUseCase

from tests.helpers import write_corpus, write_text


class BuildIndexUseCaseTests(unittest.TestCase):
    def test_builds_both_indexes_with_fake_embedder(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "corpus"
            out = Path(tmp) / "out"
            write_text(root, "text/doc1.txt", "# Heading\n" + " ".join(f"w{i}" for i in range(80)))
            write_text(root, "text/doc2.txt", "package com.example\nclass Foo\nfun bar() = 1\n")
            write_corpus(
                root,
                [
                    {
                        "slug": "doc1",
                        "kind": "markdown",
                        "title": "Doc 1",
                        "url": "https://example.com/doc1",
                        "text_path": "text/doc1.txt",
                        "word_count": 81,
                        "char_count": 400,
                    },
                    {
                        "slug": "doc2",
                        "kind": "kotlin",
                        "title": "Doc 2",
                        "url": "https://example.com/doc2",
                        "text_path": "text/doc2.txt",
                        "word_count": 7,
                        "char_count": 40,
                    },
                ],
            )

            use_case = BuildIndexUseCase(
                loader=ManifestDocumentLoader(),
                fixed_chunker=FixedWindowChunker(window_words=20, overlap_words=5),
                structural_chunker=StructuralChunker(max_section_words=15, overlap_words=3),
                embedder=FakeDeterministicEmbedder(),
            )
            result = use_case.build(
                corpus_root=root,
                output_dir=out,
                batch_size=3,
                model_name="fake",
                overwrite=True,
            )

            self.assertTrue(result.fixed_db.exists())
            self.assertTrue(result.structural_db.exists())
            self.assertTrue(result.fixed_chunks_jsonl.exists())
            self.assertTrue(result.structural_chunks_jsonl.exists())
            self.assertTrue(result.metrics_json.exists())
            self.assertTrue(result.report_md.exists())

            metrics = json.loads(result.metrics_json.read_text(encoding="utf-8"))
            self.assertEqual(2, metrics["fixed"]["documents_total"])
            self.assertGreater(metrics["fixed"]["chunks_total"], 0)
            self.assertGreater(metrics["structural"]["chunks_total"], 0)
            self.assertEqual("fake-deterministic-12d", metrics["model_name"])

            with SQLiteIndexStorage(result.fixed_db) as storage:
                embedding_model_names = {row["model_name"] for row in storage.fetch_embeddings()}
                self.assertEqual({"fake-deterministic-12d"}, embedding_model_names)
                self.assertEqual("fake-deterministic-12d", storage.fetch_run_metadata()["model_name"])
