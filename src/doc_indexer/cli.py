from __future__ import annotations

import argparse
from pathlib import Path

from .build_settings import BuildSettings
from .chunkers import FixedWindowChunker, StructuralChunker
from .embedders import FakeDeterministicEmbedder, SentenceTransformerEmbedder
from .loader import ManifestDocumentLoader
from .use_case import BuildIndexUseCase


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="doc_indexer")
    subparsers = parser.add_subparsers(dest="command", required=True)

    build = subparsers.add_parser("build", help="Build both indexes from a corpus.")
    build.add_argument("--corpus", required=True, type=Path)
    build.add_argument("--out", required=True, type=Path)
    build.add_argument("--model-name", default="sentence-transformers/all-MiniLM-L6-v2")
    defaults = BuildSettings()
    build.add_argument("--batch-size", type=int, default=defaults.batch_size)
    build.add_argument("--fixed-window-words", type=int, default=defaults.fixed_window_words)
    build.add_argument("--fixed-overlap-words", type=int, default=defaults.fixed_overlap_words)
    build.add_argument("--structural-max-section-words", type=int, default=defaults.structural_max_section_words)
    build.add_argument("--structural-overlap-words", type=int, default=defaults.structural_overlap_words)
    build.add_argument("--overwrite", action="store_true")
    build.add_argument("--fake-embedder", action="store_true")
    return parser


def validate_build_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    checks = [
        ("batch-size", args.batch_size > 0, "batch-size must be greater than 0"),
        (
            "fixed-window-words",
            args.fixed_window_words > 0,
            "fixed-window-words must be greater than 0",
        ),
        (
            "fixed-overlap-words",
            args.fixed_overlap_words >= 0,
            "fixed-overlap-words must be greater than or equal to 0",
        ),
        (
            "fixed-overlap-words",
            args.fixed_overlap_words < args.fixed_window_words,
            "fixed-overlap-words must be smaller than fixed-window-words",
        ),
        (
            "structural-max-section-words",
            args.structural_max_section_words > 0,
            "structural-max-section-words must be greater than 0",
        ),
        (
            "structural-overlap-words",
            args.structural_overlap_words >= 0,
            "structural-overlap-words must be greater than or equal to 0",
        ),
        (
            "structural-overlap-words",
            args.structural_overlap_words < args.structural_max_section_words,
            "structural-overlap-words must be smaller than structural-max-section-words",
        ),
    ]
    for field_name, condition, message in checks:
        if not condition:
            parser.error(f"{field_name}: {message}")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "build":
        validate_build_args(parser, args)
        loader = ManifestDocumentLoader()
        fixed_chunker = FixedWindowChunker(
            window_words=args.fixed_window_words,
            overlap_words=args.fixed_overlap_words,
        )
        structural_chunker = StructuralChunker(
            max_section_words=args.structural_max_section_words,
            overlap_words=args.structural_overlap_words,
        )
        embedder = (
            FakeDeterministicEmbedder()
            if args.fake_embedder
            else SentenceTransformerEmbedder(model_name=args.model_name)
        )
        use_case = BuildIndexUseCase(
            loader=loader,
            fixed_chunker=fixed_chunker,
            structural_chunker=structural_chunker,
            embedder=embedder,
        )
        result = use_case.build(
            corpus_root=args.corpus,
            output_dir=args.out,
            batch_size=args.batch_size,
            model_name=args.model_name,
            overwrite=args.overwrite,
        )
        print(result.output_dir)
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2
