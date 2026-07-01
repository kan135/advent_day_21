from __future__ import annotations

from pathlib import Path
from typing import Protocol, Sequence

from .models import Chunk, ChunkEmbedding, Document


class DocumentLoader(Protocol):
    def load(self, corpus_root: Path) -> list[Document]:
        raise NotImplementedError


class Chunker(Protocol):
    def chunk(self, document: Document) -> list[Chunk]:
        raise NotImplementedError


class Embedder(Protocol):
    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        raise NotImplementedError


class IndexStorage(Protocol):
    def save_documents(self, documents: Sequence[Document]) -> None:
        raise NotImplementedError

    def save_chunks(self, chunks: Sequence[Chunk]) -> None:
        raise NotImplementedError

    def save_embeddings(self, embeddings: Sequence[ChunkEmbedding]) -> None:
        raise NotImplementedError

    def save_run_metadata(self, metadata: dict[str, object]) -> None:
        raise NotImplementedError

    def export_chunks_jsonl(self, output_path: Path) -> None:
        raise NotImplementedError
