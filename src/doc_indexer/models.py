from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class Document:
    document_id: str
    slug: str
    kind: str
    title: str
    url: str
    text_path: str
    word_count: int
    char_count: int
    text: str
    raw_path: str | None = None
    load_status: str = "loaded"
    manifest_extra: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class Chunk:
    chunk_id: str
    document_id: str
    slug: str
    kind: str
    title: str
    source: str
    file: str
    strategy: str
    section: str
    chunk_index: int
    start_word: int
    end_word: int
    word_count: int
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ChunkEmbedding:
    chunk_id: str
    model_name: str
    vector: list[float]
