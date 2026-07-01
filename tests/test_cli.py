from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tests.helpers import write_corpus, write_text


class CLISmokeTests(unittest.TestCase):
    def test_build_command_smoke_with_fake_embedder(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / "corpus"
            out = root / "out"
            write_text(corpus, "text/doc.txt", "# Title\nalpha beta gamma delta")
            write_corpus(
                corpus,
                [
                    {
                        "slug": "doc",
                        "kind": "markdown",
                        "title": "Doc",
                        "url": "https://example.com/doc",
                        "text_path": "text/doc.txt",
                        "word_count": 5,
                        "char_count": 30,
                    }
                ],
            )
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "doc_indexer",
                    "build",
                    "--corpus",
                    str(corpus),
                    "--out",
                    str(out),
                    "--overwrite",
                    "--fake-embedder",
                ],
                cwd=Path(__file__).resolve().parents[1],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(0, proc.returncode, msg=proc.stderr)
            self.assertTrue((out / "index_fixed.sqlite").exists())
            self.assertTrue((out / "comparison_report.md").exists())

    def test_invalid_batch_size_fails_before_overwrite_mutation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / "corpus"
            out = root / "out"
            out.mkdir(parents=True, exist_ok=True)
            marker = out / "marker.txt"
            marker.write_text("keep", encoding="utf-8")
            write_text(corpus, "text/doc.txt", "alpha beta")
            write_corpus(
                corpus,
                [
                    {
                        "slug": "doc",
                        "kind": "markdown",
                        "title": "Doc",
                        "url": "https://example.com/doc",
                        "text_path": "text/doc.txt",
                        "word_count": 2,
                        "char_count": 10,
                    }
                ],
            )
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "doc_indexer",
                    "build",
                    "--corpus",
                    str(corpus),
                    "--out",
                    str(out),
                    "--overwrite",
                    "--fake-embedder",
                    "--batch-size",
                    "0",
                ],
                cwd=Path(__file__).resolve().parents[1],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(0, proc.returncode)
            self.assertIn("batch-size must be greater than 0", proc.stderr)
            self.assertNotIn("Traceback", proc.stderr)
            self.assertTrue(marker.exists())

    def test_invalid_overlap_fails_before_overwrite_mutation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / "corpus"
            out = root / "out"
            out.mkdir(parents=True, exist_ok=True)
            marker = out / "marker.txt"
            marker.write_text("keep", encoding="utf-8")
            write_text(corpus, "text/doc.txt", "alpha beta")
            write_corpus(
                corpus,
                [
                    {
                        "slug": "doc",
                        "kind": "markdown",
                        "title": "Doc",
                        "url": "https://example.com/doc",
                        "text_path": "text/doc.txt",
                        "word_count": 2,
                        "char_count": 10,
                    }
                ],
            )
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "doc_indexer",
                    "build",
                    "--corpus",
                    str(corpus),
                    "--out",
                    str(out),
                    "--overwrite",
                    "--fake-embedder",
                    "--fixed-window-words",
                    "10",
                    "--fixed-overlap-words",
                    "10",
                ],
                cwd=Path(__file__).resolve().parents[1],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(0, proc.returncode)
            self.assertIn("fixed-overlap-words must be smaller than fixed-window-words", proc.stderr)
            self.assertNotIn("Traceback", proc.stderr)
            self.assertTrue(marker.exists())
