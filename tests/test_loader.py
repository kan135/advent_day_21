from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from doc_indexer.loader import ManifestDocumentLoader

from tests.helpers import write_corpus, write_text


class ManifestDocumentLoaderTests(unittest.TestCase):
    def test_loads_loaded_missing_and_empty_documents(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_text(root, "text/loaded.txt", "alpha beta gamma")
            write_text(root, "text/empty.txt", "   \n\t")
            write_corpus(
                root,
                [
                    {
                        "slug": "loaded",
                        "kind": "markdown",
                        "title": "Loaded",
                        "url": "https://example.com/loaded",
                        "text_path": "text/loaded.txt",
                        "word_count": 3,
                        "char_count": 16,
                    },
                    {
                        "slug": "missing",
                        "kind": "pdf",
                        "title": "Missing",
                        "url": "https://example.com/missing",
                        "text_path": "text/missing.txt",
                        "word_count": 0,
                        "char_count": 0,
                    },
                    {
                        "slug": "empty",
                        "kind": "kotlin",
                        "title": "Empty",
                        "url": "https://example.com/empty",
                        "text_path": "text/empty.txt",
                        "word_count": 0,
                        "char_count": 4,
                    },
                ],
            )

            documents = ManifestDocumentLoader().load(root)
            self.assertEqual(["loaded", "missing", "empty"], [doc.slug for doc in documents])
            self.assertEqual("loaded", documents[0].load_status)
            self.assertEqual("missing", documents[1].load_status)
            self.assertEqual("empty", documents[2].load_status)
            self.assertEqual("alpha beta gamma", documents[0].text)
