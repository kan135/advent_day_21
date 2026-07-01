from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from .chunkers import FixedWindowChunker, StructuralChunker
from .embedders import SentenceTransformerEmbedder
from .interfaces import Chunker, DocumentLoader, Embedder, IndexStorage
from .loader import ManifestDocumentLoader
from .models import Chunk, ChunkEmbedding, Document
from .reporting import build_strategy_metrics, render_comparison_report
from .storage import SQLiteIndexStorage


@dataclass(slots=True)
class BuildResult:
    output_dir: Path
    fixed_db: Path
    structural_db: Path
    fixed_chunks_jsonl: Path
    structural_chunks_jsonl: Path
    metrics_json: Path
    report_md: Path


class BuildIndexUseCase:
    def __init__(
        self,
        *,
        loader: DocumentLoader | None = None,
        fixed_chunker: Chunker | None = None,
        structural_chunker: Chunker | None = None,
        embedder: Embedder | None = None,
    ) -> None:
        self.loader = loader or ManifestDocumentLoader()
        self.fixed_chunker = fixed_chunker or FixedWindowChunker()
        self.structural_chunker = structural_chunker or StructuralChunker()
        self.embedder = embedder or SentenceTransformerEmbedder()

    def build(
        self,
        *,
        corpus_root: Path,
        output_dir: Path,
        batch_size: int = 32,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        overwrite: bool = False,
    ) -> BuildResult:
        if output_dir.exists():
            if not overwrite:
                raise FileExistsError(f"Output directory already exists: {output_dir}")
            shutil.rmtree(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        model_name = getattr(self.embedder, "model_name", model_name)

        documents = self.loader.load(corpus_root)
        fixed_chunks = self._chunk_all(documents, self.fixed_chunker)
        structural_chunks = self._chunk_all(documents, self.structural_chunker)

        fixed_db = output_dir / "index_fixed.sqlite"
        structural_db = output_dir / "index_structural.sqlite"
        fixed_jsonl = output_dir / "chunks_fixed.jsonl"
        structural_jsonl = output_dir / "chunks_structural.jsonl"
        metrics_json = output_dir / "comparison_metrics.json"
        report_md = output_dir / "comparison_report.md"

        with SQLiteIndexStorage(fixed_db) as fixed_storage:
            self._persist_index(
                storage=fixed_storage,
                documents=documents,
                chunks=fixed_chunks,
                batch_size=batch_size,
                model_name=model_name,
                strategy_name="fixed",
                corpus_root=corpus_root,
            )
            fixed_storage.export_chunks_jsonl(fixed_jsonl)

        with SQLiteIndexStorage(structural_db) as structural_storage:
            self._persist_index(
                storage=structural_storage,
                documents=documents,
                chunks=structural_chunks,
                batch_size=batch_size,
                model_name=model_name,
                strategy_name="structural",
                corpus_root=corpus_root,
            )
            structural_storage.export_chunks_jsonl(structural_jsonl)

        fixed_metrics = build_strategy_metrics("fixed", documents, fixed_chunks)
        structural_metrics = build_strategy_metrics("structural", documents, structural_chunks)
        metrics_payload = {
            "corpus_root": str(corpus_root),
            "model_name": model_name,
            "batch_size": batch_size,
            "fixed": fixed_metrics.to_dict(),
            "structural": structural_metrics.to_dict(),
        }
        metrics_json.write_text(json.dumps(metrics_payload, indent=2, sort_keys=True), encoding="utf-8")
        report_md.write_text(
            render_comparison_report(
                corpus_root=str(corpus_root),
                fixed=fixed_metrics,
                structural=structural_metrics,
            ),
            encoding="utf-8",
        )

        return BuildResult(
            output_dir=output_dir,
            fixed_db=fixed_db,
            structural_db=structural_db,
            fixed_chunks_jsonl=fixed_jsonl,
            structural_chunks_jsonl=structural_jsonl,
            metrics_json=metrics_json,
            report_md=report_md,
        )

    def _chunk_all(self, documents: Sequence[Document], chunker: Chunker) -> list[Chunk]:
        chunks: list[Chunk] = []
        for document in documents:
            chunks.extend(chunker.chunk(document))
        return chunks

    def _persist_index(
        self,
        *,
        storage: IndexStorage,
        documents: Sequence[Document],
        chunks: Sequence[Chunk],
        batch_size: int,
        model_name: str,
        strategy_name: str,
        corpus_root: Path,
    ) -> None:
        storage.save_documents(documents)
        storage.save_chunks(chunks)
        storage.save_run_metadata(
            {
                "strategy": strategy_name,
                "corpus_root": str(corpus_root),
                "documents": len(documents),
                "chunks": len(chunks),
                "model_name": model_name,
                "batch_size": batch_size,
            }
        )
        for start in range(0, len(chunks), batch_size):
            batch = list(chunks[start : start + batch_size])
            if not batch:
                continue
            vectors = self.embedder.embed([chunk.text for chunk in batch])
            storage.save_embeddings(
                [
                    ChunkEmbedding(
                        chunk_id=chunk.chunk_id,
                        model_name=getattr(self.embedder, "model_name", model_name),
                        vector=vector,
                    )
                    for chunk, vector in zip(batch, vectors, strict=True)
                ]
            )
