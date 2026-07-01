from __future__ import annotations

from pathlib import Path

_package_root = Path(__file__).resolve().parent
_src_package = _package_root.parent / "src" / "doc_indexer"
if _src_package.exists():
    __path__.append(str(_src_package))

from .chunkers import FixedWindowChunker, StructuralChunker
from .embedders import FakeDeterministicEmbedder, SentenceTransformerEmbedder
from .loader import ManifestDocumentLoader
from .models import Chunk, ChunkEmbedding, Document
from .storage import SQLiteIndexStorage
from .use_case import BuildIndexUseCase

__all__ = [
    "BuildIndexUseCase",
    "Chunk",
    "ChunkEmbedding",
    "Document",
    "FakeDeterministicEmbedder",
    "FixedWindowChunker",
    "ManifestDocumentLoader",
    "SentenceTransformerEmbedder",
    "SQLiteIndexStorage",
    "StructuralChunker",
]
