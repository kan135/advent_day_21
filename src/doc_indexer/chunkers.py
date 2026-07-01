from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from .interfaces import Chunker
from .models import Chunk, Document

WORD_RE = re.compile(r"\S+")
MARKDOWN_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
KOTLIN_DECLARATION_RE = re.compile(
    r"^\s*(?:@[A-Za-z0-9_./(),\"' -]+\s*)*"
    r"(?:(?:public|private|internal|protected|final|open|abstract|data|sealed|inner|external|override|const|lateinit|suspend|operator|infix|tailrec|inline|value)\s+)*"
    r"(?:(?:package\s+\S+)|(?:enum\s+class\s+\w+)|(?:(?:class|interface|object|fun)\s+\w+))"
)


def tokenize_words(text: str) -> list[str]:
    return WORD_RE.findall(text)


def stable_chunk_id(*parts: object) -> str:
    joined = "|".join(str(part) for part in parts)
    return hashlib.sha1(joined.encode("utf-8")).hexdigest()[:16]


def chunk_words(
    *,
    words: list[str],
    document: Document,
    strategy: str,
    section: str,
    file_path: str,
    max_words: int,
    overlap_words: int,
    start_chunk_index: int = 0,
) -> list[Chunk]:
    if max_words <= 0:
        raise ValueError("max_words must be positive")
    if overlap_words < 0:
        raise ValueError("overlap_words cannot be negative")
    if max_words <= overlap_words:
        raise ValueError("max_words must be larger than overlap_words")

    chunks: list[Chunk] = []
    step = max_words - overlap_words
    start = 0
    chunk_index = start_chunk_index
    while start < len(words):
        end = min(start + max_words, len(words))
        chunk_tokens = words[start:end]
        if not chunk_tokens:
            break
        text = " ".join(chunk_tokens)
        chunk_id = stable_chunk_id(
            document.slug,
            strategy,
            section,
            chunk_index,
            start,
            end,
            chunk_tokens[0],
            chunk_tokens[-1],
        )
        chunks.append(
            Chunk(
                chunk_id=chunk_id,
                document_id=document.document_id,
                slug=document.slug,
                kind=document.kind,
                title=document.title,
                source=document.url,
                file=file_path,
                strategy=strategy,
                section=section or "file",
                chunk_index=chunk_index,
                start_word=start,
                end_word=end,
                word_count=len(chunk_tokens),
                text=text,
                metadata={
                    "source": document.url,
                    "title": document.title,
                    "kind": document.kind,
                    "strategy": strategy,
                    "section": section or "file",
                    "file": file_path,
                    "chunk_index": chunk_index,
                    "start_word": start,
                    "end_word": end,
                },
            )
        )
        chunk_index += 1
        if end >= len(words):
            break
        start += step
    return chunks


@dataclass(slots=True)
class _SectionBlock:
    section: str
    lines: list[str]


class FixedWindowChunker(Chunker):
    def __init__(self, window_words: int = 220, overlap_words: int = 40) -> None:
        self.window_words = window_words
        self.overlap_words = overlap_words

    def chunk(self, document: Document) -> list[Chunk]:
        if not document.text.strip():
            return []
        words = tokenize_words(document.text)
        return chunk_words(
            words=words,
            document=document,
            strategy="fixed_window",
            section="file",
            file_path=document.text_path,
            max_words=self.window_words,
            overlap_words=self.overlap_words,
        )


class StructuralChunker(Chunker):
    def __init__(self, max_section_words: int = 260, overlap_words: int = 30) -> None:
        self.max_section_words = max_section_words
        self.overlap_words = overlap_words

    def chunk(self, document: Document) -> list[Chunk]:
        if not document.text.strip():
            return []
        section_blocks = self._section_blocks(document)
        chunks: list[Chunk] = []
        chunk_index = 0
        for block in section_blocks:
            words = tokenize_words("\n".join(block.lines))
            if not words:
                continue
            section_chunks = chunk_words(
                words=words,
                document=document,
                strategy="structural",
                section=block.section,
                file_path=document.text_path,
                max_words=self.max_section_words,
                overlap_words=self.overlap_words,
                start_chunk_index=chunk_index,
            )
            chunks.extend(section_chunks)
            chunk_index += len(section_chunks)
        return chunks

    def _section_blocks(self, document: Document) -> list[_SectionBlock]:
        if document.kind in {"article_html", "markdown", "docs", "pdf"}:
            return self._markdown_blocks(document)
        if document.kind == "kotlin":
            return self._kotlin_blocks(document)
        return [_SectionBlock(section="file", lines=document.text.splitlines() or [document.text])]

    def _markdown_blocks(self, document: Document) -> list[_SectionBlock]:
        blocks: list[_SectionBlock] = []
        stack: list[str] = []
        current_section = "file"
        current_lines: list[str] = []
        for line in document.text.splitlines():
            match = MARKDOWN_HEADING_RE.match(line)
            if match:
                if current_lines:
                    blocks.append(_SectionBlock(section=current_section, lines=current_lines))
                level = len(match.group(1))
                title = match.group(2).strip()
                stack = stack[: max(0, level - 1)] + [title]
                current_section = " / ".join(stack) if stack else title
                current_lines = [line]
                continue
            current_lines.append(line)
        if current_lines:
            blocks.append(_SectionBlock(section=current_section, lines=current_lines))
        return blocks or [_SectionBlock(section="file", lines=document.text.splitlines() or [document.text])]

    def _kotlin_blocks(self, document: Document) -> list[_SectionBlock]:
        blocks: list[_SectionBlock] = []
        current_section = "file"
        current_lines: list[str] = []
        saw_declaration = False
        for line in document.text.splitlines():
            if self._is_kotlin_declaration(line):
                if current_lines:
                    blocks.append(_SectionBlock(section=current_section, lines=current_lines))
                current_section = line.strip()
                current_lines = [line]
                saw_declaration = True
                continue
            current_lines.append(line)
        if current_lines:
            blocks.append(_SectionBlock(section=current_section, lines=current_lines))
        if not saw_declaration:
            return [_SectionBlock(section="file", lines=document.text.splitlines() or [document.text])]
        return blocks

    def _is_kotlin_declaration(self, line: str) -> bool:
        stripped = line.strip()
        if not stripped or stripped.startswith("//") or stripped.startswith("*") or stripped.startswith("/*"):
            return False
        return bool(KOTLIN_DECLARATION_RE.match(stripped))
