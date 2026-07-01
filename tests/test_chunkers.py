from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from doc_indexer.chunkers import FixedWindowChunker, StructuralChunker, tokenize_words
from doc_indexer.models import Document


class FixedWindowChunkerTests(unittest.TestCase):
    def test_chunk_size_overlap_stable_ids_and_no_dropped_text(self) -> None:
        words = [f"w{i}" for i in range(1, 21)]
        document = Document(
            document_id="doc-1",
            slug="doc-1",
            kind="markdown",
            title="Doc",
            url="https://example.com/doc",
            text_path="text/doc.txt",
            word_count=len(words),
            char_count=100,
            text=" ".join(words),
        )

        chunker = FixedWindowChunker(window_words=6, overlap_words=2)
        chunks = chunker.chunk(document)
        repeat_chunks = chunker.chunk(document)

        self.assertEqual([c.chunk_id for c in chunks], [c.chunk_id for c in repeat_chunks])
        self.assertEqual([6, 6, 6, 6, 4], [c.word_count for c in chunks])
        for left, right in zip(chunks, chunks[1:]):
            self.assertEqual(left.text.split()[-2:], right.text.split()[:2])

        recovered = chunks[0].text.split()
        for chunk in chunks[1:]:
            recovered.extend(chunk.text.split()[2:])
        self.assertEqual(words, recovered)
        self.assertEqual("file", chunks[0].section)
        self.assertEqual("fixed_window", chunks[0].strategy)


class StructuralChunkerTests(unittest.TestCase):
    def test_markdown_headings_use_sections(self) -> None:
        document = Document(
            document_id="doc-2",
            slug="doc-2",
            kind="article_html",
            title="Doc",
            url="https://example.com/doc",
            text_path="text/doc.txt",
            word_count=16,
            char_count=100,
            text="# Title\nintro one two\n## Section A\nalpha beta\n### Detail\nx y",
        )
        chunker = StructuralChunker(max_section_words=50, overlap_words=10)
        chunks = chunker.chunk(document)
        sections = [chunk.section for chunk in chunks]
        self.assertIn("Title", sections[0])
        self.assertTrue(any("Title / Section A" in section for section in sections))
        self.assertTrue(any("Title / Section A / Detail" in section for section in sections))

    def test_kotlin_declarations_and_fallback(self) -> None:
        kotlin_doc = Document(
            document_id="doc-3",
            slug="doc-3",
            kind="kotlin",
            title="Kotlin",
            url="https://example.com/kotlin",
            text_path="text/code.kt",
            word_count=30,
            char_count=200,
            text=(
                "package com.example\n\n"
                "class Foo {\n"
                "  fun bar() = 1\n"
                "}\n\n"
                "fun topLevel() = 2\n"
            ),
        )
        chunker = StructuralChunker(max_section_words=20, overlap_words=5)
        chunks = chunker.chunk(kotlin_doc)
        self.assertTrue(any(chunk.section.startswith("package com.example") for chunk in chunks))
        self.assertTrue(any(chunk.section.startswith("class Foo") for chunk in chunks))
        self.assertTrue(any(chunk.section.startswith("fun topLevel") for chunk in chunks))

        plain_doc = Document(
            document_id="doc-4",
            slug="doc-4",
            kind="notes",
            title="Notes",
            url="https://example.com/notes",
            text_path="text/notes.txt",
            word_count=5,
            char_count=20,
            text="one two three four five",
        )
        fallback_chunks = chunker.chunk(plain_doc)
        self.assertTrue(all(chunk.section == "file" for chunk in fallback_chunks))

    def test_long_section_splits_without_dropping_text(self) -> None:
        words = [f"w{i}" for i in range(1, 181)]
        text = "# Heading\n" + " ".join(words)
        document = Document(
            document_id="doc-5",
            slug="doc-5",
            kind="markdown",
            title="Long",
            url="https://example.com/long",
            text_path="text/long.md",
            word_count=len(words) + 1,
            char_count=1000,
            text=text,
        )
        chunker = StructuralChunker(max_section_words=60, overlap_words=15)
        chunks = chunker.chunk(document)
        self.assertGreater(len(chunks), 1)
        recovered = chunks[0].text.split()
        for chunk in chunks[1:]:
            recovered.extend(chunk.text.split()[15:])
        self.assertEqual(tokenize_words(text), recovered)
