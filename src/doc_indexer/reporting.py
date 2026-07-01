from __future__ import annotations

import json
from dataclasses import dataclass
from statistics import mean
from typing import Sequence

from .models import Chunk, Document


@dataclass(slots=True)
class StrategyMetrics:
    strategy: str
    documents_total: int
    documents_loaded: int
    documents_missing: int
    documents_empty: int
    chunks_total: int
    avg_words_per_chunk: float
    min_words_per_chunk: int
    max_words_per_chunk: int
    section_metadata_coverage: float
    non_file_section_coverage: float
    top_largest_chunks: list[dict[str, object]]

    def to_dict(self) -> dict[str, object]:
        return {
            "strategy": self.strategy,
            "documents_total": self.documents_total,
            "documents_loaded": self.documents_loaded,
            "documents_missing": self.documents_missing,
            "documents_empty": self.documents_empty,
            "chunks_total": self.chunks_total,
            "avg_words_per_chunk": self.avg_words_per_chunk,
            "min_words_per_chunk": self.min_words_per_chunk,
            "max_words_per_chunk": self.max_words_per_chunk,
            "section_metadata_coverage": self.section_metadata_coverage,
            "non_file_section_coverage": self.non_file_section_coverage,
            "top_largest_chunks": self.top_largest_chunks,
        }


def build_strategy_metrics(strategy: str, documents: Sequence[Document], chunks: Sequence[Chunk]) -> StrategyMetrics:
    total_documents = len(documents)
    loaded_documents = sum(1 for document in documents if document.load_status == "loaded")
    missing_documents = sum(1 for document in documents if document.load_status == "missing")
    empty_documents = sum(1 for document in documents if document.load_status == "empty")
    chunk_word_counts = [chunk.word_count for chunk in chunks]
    chunk_count = len(chunks)
    section_covered = sum(1 for chunk in chunks if chunk.section.strip())
    non_file_covered = sum(1 for chunk in chunks if chunk.section.strip() and chunk.section.strip() != "file")
    largest = sorted(chunks, key=lambda chunk: chunk.word_count, reverse=True)[:10]
    return StrategyMetrics(
        strategy=strategy,
        documents_total=total_documents,
        documents_loaded=loaded_documents,
        documents_missing=missing_documents,
        documents_empty=empty_documents,
        chunks_total=chunk_count,
        avg_words_per_chunk=mean(chunk_word_counts) if chunk_word_counts else 0.0,
        min_words_per_chunk=min(chunk_word_counts) if chunk_word_counts else 0,
        max_words_per_chunk=max(chunk_word_counts) if chunk_word_counts else 0,
        section_metadata_coverage=(section_covered / chunk_count) if chunk_count else 0.0,
        non_file_section_coverage=(non_file_covered / chunk_count) if chunk_count else 0.0,
        top_largest_chunks=[
            {
                "chunk_id": chunk.chunk_id,
                "document_id": chunk.document_id,
                "title": chunk.title,
                "section": chunk.section,
                "word_count": chunk.word_count,
            }
            for chunk in largest
        ],
    )


def render_comparison_report(
    *,
    corpus_root: str,
    fixed: StrategyMetrics,
    structural: StrategyMetrics,
) -> str:
    payload = {
        "corpus_root": corpus_root,
        "fixed": fixed.to_dict(),
        "structural": structural.to_dict(),
    }
    lines = [
        "# Comparison Report",
        "",
        f"- Corpus: `{corpus_root}`",
        f"- Fixed chunks: `{fixed.chunks_total}`",
        f"- Structural chunks: `{structural.chunks_total}`",
        "",
        "## Summary",
        "",
        "| Metric | Fixed | Structural |",
        "| --- | ---: | ---: |",
        f"| Documents | {fixed.documents_total} | {structural.documents_total} |",
        f"| Loaded docs | {fixed.documents_loaded} | {structural.documents_loaded} |",
        f"| Missing docs | {fixed.documents_missing} | {structural.documents_missing} |",
        f"| Empty docs | {fixed.documents_empty} | {structural.documents_empty} |",
        f"| Chunks | {fixed.chunks_total} | {structural.chunks_total} |",
        f"| Avg words/chunk | {fixed.avg_words_per_chunk:.2f} | {structural.avg_words_per_chunk:.2f} |",
        f"| Min words/chunk | {fixed.min_words_per_chunk} | {structural.min_words_per_chunk} |",
        f"| Max words/chunk | {fixed.max_words_per_chunk} | {structural.max_words_per_chunk} |",
        f"| Section metadata coverage | {fixed.section_metadata_coverage:.1%} | {structural.section_metadata_coverage:.1%} |",
        f"| Non-file section coverage | {fixed.non_file_section_coverage:.1%} | {structural.non_file_section_coverage:.1%} |",
        "",
        "## Largest Fixed Chunks",
    ]
    for row in fixed.top_largest_chunks:
        lines.append(
            f"- `{row['chunk_id']}` | `{row['title']}` | `{row['section']}` | {row['word_count']} words"
        )
    lines.extend(["", "## Largest Structural Chunks"])
    for row in structural.top_largest_chunks:
        lines.append(
            f"- `{row['chunk_id']}` | `{row['title']}` | `{row['section']}` | {row['word_count']} words"
        )
    lines.extend(["", "## Metrics JSON", "", "```json", json.dumps(payload, indent=2, sort_keys=True), "```", ""])
    return "\n".join(lines)
