from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .interfaces import DocumentLoader
from .models import Document


class ManifestDocumentLoader(DocumentLoader):
    def load(self, corpus_root: Path) -> list[Document]:
        manifest_path = corpus_root / "manifest.json"
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        documents: list[Document] = []
        for source in data.get("sources", []):
            text_rel = source["text_path"]
            text_path = corpus_root / text_rel
            text = ""
            load_status = "missing"
            if text_path.exists():
                text = text_path.read_text(encoding="utf-8", errors="replace")
                load_status = "empty" if not text.strip() else "loaded"
            document_id = str(source["slug"])
            documents.append(
                Document(
                    document_id=document_id,
                    slug=str(source["slug"]),
                    kind=str(source["kind"]),
                    title=str(source["title"]),
                    url=str(source["url"]),
                    text_path=text_rel,
                    raw_path=str(source.get("raw_path")) if source.get("raw_path") else None,
                    word_count=int(source.get("word_count") or 0),
                    char_count=int(source.get("char_count") or 0),
                    text=text,
                    load_status=load_status,
                    manifest_extra=self._extra_fields(source),
                )
            )
        return documents

    def _extra_fields(self, source: dict[str, Any]) -> dict[str, Any]:
        core_keys = {
            "slug",
            "kind",
            "title",
            "url",
            "raw_path",
            "text_path",
            "word_count",
            "char_count",
        }
        return {key: value for key, value in source.items() if key not in core_keys}
