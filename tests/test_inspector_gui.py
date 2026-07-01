from __future__ import annotations

import json
import os
import sqlite3
import tempfile
import threading
import time
import unittest
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from unittest import mock

from doc_indexer.chunkers import FixedWindowChunker, StructuralChunker
from doc_indexer.embedders import FakeDeterministicEmbedder
from doc_indexer.gui import DashboardConfig, DashboardHTTPServer
from doc_indexer.inspector import IndexArtifactsInspector
from doc_indexer.loader import ManifestDocumentLoader
from doc_indexer.use_case import BuildIndexUseCase

from tests.helpers import write_corpus, write_text


def _request(
    url: str,
    method: str = "GET",
    data: dict[str, object] | None = None,
) -> tuple[int, str, str]:
    payload = None if data is None else json.dumps(data).encode("utf-8")
    request = Request(url, data=payload, method=method)
    request.add_header("Content-Type", "application/json")
    try:
        with urlopen(request, timeout=10) as response:
            body = response.read().decode("utf-8")
            return response.status, response.headers.get_content_type(), body
    except HTTPError as error:
        body = error.read().decode("utf-8")
        return error.code, error.headers.get_content_type(), body


def _json_request(
    url: str,
    method: str = "GET",
    data: dict[str, object] | None = None,
) -> tuple[int, dict[str, object], str]:
    status, content_type, body = _request(url, method=method, data=data)
    if "json" not in content_type:
        raise AssertionError(f"Expected JSON response from {url}, got {content_type}: {body[:120]}")
    return status, json.loads(body), body


def _wait_for_build_terminal(base_url: str, timeout: float = 20.0) -> dict[str, object]:
    deadline = time.time() + timeout
    while time.time() < deadline:
        status, payload, _ = _json_request(f"{base_url}/api/build/status")
        if status != 200:
            raise AssertionError(f"Unexpected status polling build: {status}")
        if payload["status"] in {"succeeded", "failed", "reset"}:
            return payload
        time.sleep(0.1)
    raise AssertionError("Build did not reach a terminal state in time")


def _start_server(corpus: Path, out: Path, *, fake_embedder: bool) -> tuple[DashboardHTTPServer, threading.Thread, str]:
    server = DashboardHTTPServer(
        ("127.0.0.1", 0),
        DashboardConfig(corpus_root=corpus, output_dir=out, port=0, fake_embedder=fake_embedder),
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_address[1]}"
    for _ in range(50):
        try:
            _json_request(f"{base_url}/api/state")
            break
        except Exception:
            time.sleep(0.05)
    return server, thread, base_url


def _write_corrupted_index_db(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(db_path)) as connection:
        connection.execute(
            """
            CREATE TABLE documents (
                document_id TEXT PRIMARY KEY,
                slug TEXT NOT NULL,
                kind TEXT NOT NULL,
                title TEXT NOT NULL,
                url TEXT NOT NULL,
                text_path TEXT NOT NULL,
                raw_path TEXT,
                word_count INTEGER NOT NULL,
                char_count INTEGER NOT NULL,
                load_status TEXT NOT NULL,
                text TEXT NOT NULL,
                manifest_json TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE chunks (
                chunk_id TEXT PRIMARY KEY,
                document_id TEXT NOT NULL,
                slug TEXT NOT NULL,
                kind TEXT NOT NULL,
                title TEXT NOT NULL,
                source TEXT NOT NULL,
                file TEXT NOT NULL,
                strategy TEXT NOT NULL,
                section TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                start_word INTEGER NOT NULL,
                end_word INTEGER NOT NULL,
                word_count INTEGER NOT NULL,
                text TEXT NOT NULL,
                metadata_json TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE embeddings (
                chunk_id TEXT PRIMARY KEY,
                model_name TEXT NOT NULL,
                dimension INTEGER NOT NULL,
                vector_blob BLOB NOT NULL
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE run_metadata (
                key TEXT PRIMARY KEY,
                value_json TEXT NOT NULL
            )
            """
        )
        connection.execute(
            "INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "doc-1",
                "doc-1",
                "markdown",
                "Doc 1",
                "https://example.com/doc1",
                "text/doc1.txt",
                None,
                3,
                12,
                "loaded",
                "alpha beta gamma",
                "{}",
            ),
        )
        connection.execute(
            "INSERT INTO run_metadata VALUES (?, ?)",
            ("strategy", "not-json"),
        )
        connection.execute(
            "INSERT INTO run_metadata VALUES (?, ?)",
            ("model_name", '"fake-model"'),
        )
        connection.execute(
            "INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "chunk-good",
                "doc-1",
                "doc-1",
                "markdown",
                "Good <img src=x onerror=alert(1)>",
                "source",
                "file://doc1",
                "fixed",
                "intro",
                0,
                0,
                3,
                3,
                "alpha beta gamma",
                "{}",
            ),
        )
        connection.execute(
            "INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "chunk-bad",
                "doc-1",
                "doc-1",
                "markdown",
                "Bad",
                "source",
                "file://doc1",
                "fixed",
                "intro",
                "bad-index",
                0,
                3,
                "bad-words",
                "delta epsilon zeta",
                "{}",
            ),
        )
        connection.commit()


class InspectorTests(unittest.TestCase):
    def test_missing_artifacts_are_handled_gracefully(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "corpus"
            out = Path(tmp) / "out"
            write_text(corpus, "text/doc.txt", "alpha beta gamma")
            write_corpus(
                corpus,
                [
                    {
                        "slug": "doc",
                        "kind": "markdown",
                        "title": "Doc",
                        "url": "https://example.com/doc",
                        "text_path": "text/doc.txt",
                        "word_count": 3,
                        "char_count": 16,
                    }
                ],
            )

            snapshot = IndexArtifactsInspector(corpus_root=corpus, output_dir=out).snapshot()

            self.assertEqual(1, snapshot.corpus_summary["source_count"])
            self.assertFalse(snapshot.artifacts["fixed_db"])
            self.assertFalse(snapshot.artifacts["structural_db"])
            self.assertIsNone(snapshot.metrics)
            self.assertIsNone(snapshot.report_text)
            self.assertFalse(snapshot.databases["fixed"].exists)
            self.assertFalse(snapshot.databases["structural"].exists)

    def test_reads_counts_metrics_and_chunk_samples_from_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "corpus"
            out = Path(tmp) / "out"
            write_text(corpus, "text/doc.txt", "# Title\nalpha beta gamma delta epsilon zeta eta theta")
            write_corpus(
                corpus,
                [
                    {
                        "slug": "doc",
                        "kind": "markdown",
                        "title": "Doc",
                        "url": "https://example.com/doc",
                        "text_path": "text/doc.txt",
                        "word_count": 9,
                        "char_count": 64,
                    }
                ],
            )

            use_case = BuildIndexUseCase(
                loader=ManifestDocumentLoader(),
                fixed_chunker=FixedWindowChunker(window_words=4, overlap_words=1),
                structural_chunker=StructuralChunker(max_section_words=4, overlap_words=1),
                embedder=FakeDeterministicEmbedder(),
            )
            use_case.build(corpus_root=corpus, output_dir=out, overwrite=True, batch_size=2)

            inspector = IndexArtifactsInspector(corpus_root=corpus, output_dir=out)
            snapshot = inspector.snapshot()

            self.assertTrue(snapshot.artifacts["fixed_db"])
            self.assertTrue(snapshot.artifacts["report"])
            self.assertEqual(1, snapshot.databases["fixed"].counts["documents"])
            self.assertGreater(snapshot.databases["fixed"].counts["chunks"], 0)
            self.assertEqual("fake-deterministic-12d", snapshot.databases["fixed"].run_metadata["model_name"])
            self.assertEqual("fake-deterministic-12d", snapshot.metrics["model_name"])
            self.assertEqual("fake-deterministic-12d", snapshot.databases["structural"].run_metadata["model_name"])
            self.assertIn("# Comparison Report", snapshot.report_text)

            chunks = inspector.fetch_chunks("fixed", query="alpha", limit=2)
            self.assertGreaterEqual(len(chunks), 1)
            self.assertLessEqual(len(chunks), 2)
            self.assertIn("alpha", chunks[0]["text_preview"].lower())


class DashboardApiTests(unittest.TestCase):
    def test_http_dashboard_serves_state_and_chunks_and_builds_in_background(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / "corpus"
            out = root / "out"
            write_text(corpus, "text/doc1.txt", "# Architecture\nalpha beta gamma delta epsilon")
            write_text(corpus, "text/doc2.txt", "package example\nclass Sample\nfun alpha() = 1")
            write_corpus(
                corpus,
                [
                    {
                        "slug": "doc1",
                        "kind": "markdown",
                        "title": "Doc 1",
                        "url": "https://example.com/doc1",
                        "text_path": "text/doc1.txt",
                        "word_count": 6,
                        "char_count": 48,
                    },
                    {
                        "slug": "doc2",
                        "kind": "kotlin",
                        "title": "Doc 2",
                        "url": "https://example.com/doc2",
                        "text_path": "text/doc2.txt",
                        "word_count": 5,
                        "char_count": 40,
                    },
                ],
            )

            server, thread, base_url = _start_server(corpus, out, fake_embedder=True)
            try:
                status, content_type, html = _request(f"{base_url}/")
                self.assertEqual(200, status)
                self.assertEqual("text/html", content_type)
                self.assertIn("Document Indexer Dashboard", html)

                status, state, _ = _json_request(f"{base_url}/api/state")
                self.assertEqual(200, status)
                self.assertEqual(str(corpus), state["corpus_root"])
                self.assertEqual("idle", state["build_status"]["status"])
                self.assertFalse(state["artifacts"]["fixed_db"])
                self.assertIn("model_metadata", state)
                self.assertIn("textContent = item.title || '';", html)
                self.assertIn("container.appendChild(createChunkItem(item));", html)
                self.assertNotIn("payload.items.map", html)
                self.assertIn("let settingsDirty = false;", html)
                self.assertIn("function populateSettings(state, options = {})", html)
                self.assertIn("if (settingsDirty && !force) {", html)
                self.assertIn("elements.fixedWindowWords.addEventListener('input', markSettingsDirty);", html)
                self.assertIn("loadState({ forceSettings: true }).catch", html)

                status, payload, _ = _json_request(f"{base_url}/api/chunks?strategy=fixed&limit=2&query=alpha")
                self.assertEqual(200, status)
                self.assertLessEqual(payload["limit"], 2)
                self.assertLessEqual(len(payload["items"]), 2)

                status, error_payload, _ = _json_request(f"{base_url}/api/chunks?strategy=unknown")
                self.assertEqual(400, status)
                self.assertIn("strategy", error_payload["error"])

                status, build_payload, _ = _json_request(f"{base_url}/api/build", method="POST", data={})
                self.assertEqual(202, status)
                self.assertEqual("running", build_payload["build_status"]["status"])

                deadline = time.time() + 20
                while time.time() < deadline:
                    status, build_status, _ = _json_request(f"{base_url}/api/build/status")
                    self.assertEqual(200, status)
                    if build_status["status"] in {"succeeded", "failed"}:
                        break
                    time.sleep(0.2)

                self.assertEqual("succeeded", build_status["status"])

                status, state, _ = _json_request(f"{base_url}/api/state")
                self.assertEqual(200, status)
                self.assertEqual("succeeded", state["build_status"]["status"])
                self.assertTrue(state["artifacts"]["fixed_db"])
                self.assertGreater(state["databases"]["fixed"]["counts"]["chunks"], 0)

                status, payload, _ = _json_request(f"{base_url}/api/chunks?strategy=structural&limit=1&query=alpha")
                self.assertEqual(200, status)
                self.assertLessEqual(len(payload["items"]), 1)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)

    def test_failed_rebuild_preserves_last_good_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / "corpus"
            out = root / "out"
            out.mkdir(parents=True, exist_ok=True)
            (out / "keep.txt").write_text("keep", encoding="utf-8")
            write_text(corpus, "text/doc1.txt", "# Architecture\nalpha beta gamma delta epsilon")
            write_corpus(
                corpus,
                [
                    {
                        "slug": "doc1",
                        "kind": "markdown",
                        "title": "Doc 1",
                        "url": "https://example.com/doc1",
                        "text_path": "text/doc1.txt",
                        "word_count": 6,
                        "char_count": 48,
                    }
                ],
            )

            server, thread, base_url = _start_server(corpus, out, fake_embedder=True)
            built_output_dirs: list[Path] = []
            received_batch_sizes: list[int] = []

            def failing_build(
                self,
                *,
                corpus_root,
                output_dir,
                overwrite=False,
                batch_size=32,
                model_name="sentence-transformers/all-MiniLM-L6-v2",
            ):
                built_output_dirs.append(Path(output_dir))
                received_batch_sizes.append(batch_size)
                Path(output_dir).mkdir(parents=True, exist_ok=True)
                Path(output_dir, "temp.marker").write_text("temporary", encoding="utf-8")
                raise RuntimeError("simulated failure")

            try:
                with mock.patch("doc_indexer.gui.BuildIndexUseCase.build", new=failing_build):
                    status, build_payload, _ = _json_request(
                        f"{base_url}/api/build",
                        method="POST",
                        data={
                            "batch_size": 7,
                            "fixed_window_words": 3,
                            "fixed_overlap_words": 1,
                            "structural_max_section_words": 4,
                            "structural_overlap_words": 1,
                        },
                    )
                    self.assertEqual(202, status)
                    self.assertEqual("running", build_payload["build_status"]["status"])

                    build_status = _wait_for_build_terminal(base_url)

                self.assertEqual("failed", build_status["status"])
                self.assertIn("RuntimeError: simulated failure", build_status["error"])
                self.assertTrue((out / "keep.txt").exists())
                self.assertEqual("keep", (out / "keep.txt").read_text(encoding="utf-8"))
                self.assertFalse((out / "temp.marker").exists())
                self.assertFalse(any(out.parent.glob(f"{out.name}.building-*")))
                self.assertEqual(1, len(built_output_dirs))
                self.assertNotEqual(out, built_output_dirs[0])
                self.assertEqual([7], received_batch_sizes)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)

    def test_corrupted_sqlite_is_ignored_by_inspector_and_api(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / "corpus"
            out = root / "out"
            write_corpus(
                corpus,
                [
                    {
                        "slug": "doc1",
                        "kind": "markdown",
                        "title": "Doc 1",
                        "url": "https://example.com/doc1",
                        "text_path": "text/doc1.txt",
                        "word_count": 3,
                        "char_count": 12,
                    }
                ],
            )
            _write_corrupted_index_db(out / "index_fixed.sqlite")

            server, thread, base_url = _start_server(corpus, out, fake_embedder=True)
            try:
                status, state, _ = _json_request(f"{base_url}/api/state")
                self.assertEqual(200, status)
                self.assertNotIn("strategy", state["databases"]["fixed"]["run_metadata"])
                self.assertEqual("fake-model", state["databases"]["fixed"]["run_metadata"]["model_name"])
                self.assertEqual("fake-model", state["model_metadata"]["model_name"])

                status, payload, _ = _json_request(f"{base_url}/api/chunks?strategy=fixed&limit=20&query=alpha")
                self.assertEqual(200, status)
                self.assertEqual(1, len(payload["items"]))
                self.assertEqual("Good <img src=x onerror=alert(1)>", payload["items"][0]["title"])
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)

    def test_reset_deletes_generated_output_and_keeps_corpus(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / "corpus"
            out = root / "out"
            write_text(corpus, "text/doc1.txt", "# Architecture\nalpha beta gamma delta epsilon")
            write_corpus(
                corpus,
                [
                    {
                        "slug": "doc1",
                        "kind": "markdown",
                        "title": "Doc 1",
                        "url": "https://example.com/doc1",
                        "text_path": "text/doc1.txt",
                        "word_count": 6,
                        "char_count": 48,
                    }
                ],
            )

            server, thread, base_url = _start_server(corpus, out, fake_embedder=True)
            try:
                status, build_payload, _ = _json_request(f"{base_url}/api/build", method="POST", data={})
                self.assertEqual(202, status)
                self.assertEqual("running", build_payload["build_status"]["status"])
                build_status = _wait_for_build_terminal(base_url)
                self.assertEqual("succeeded", build_status["status"])

                self.assertTrue(out.exists())
                self.assertTrue((out / "index_fixed.sqlite").exists())

                status, payload, _ = _json_request(
                    f"{base_url}/api/reset",
                    method="POST",
                    data={"confirm": "delete-results"},
                )
                self.assertEqual(200, status)
                self.assertEqual("reset", payload["status"])
                self.assertEqual("Generated output deleted.", payload["message"])

                state_status, state, _ = _json_request(f"{base_url}/api/state")
                self.assertEqual(200, state_status)
                self.assertEqual("reset", state["build_status"]["status"])
                self.assertEqual("Generated output deleted.", state["build_status"]["message"])
                self.assertFalse(state["artifacts"]["fixed_db"])
                self.assertFalse(out.exists())
                self.assertTrue((corpus / "manifest.json").exists())
                self.assertTrue((corpus / "text/doc1.txt").exists())
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)

    def test_reset_on_missing_output_succeeds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / "corpus"
            out = root / "out"
            write_text(corpus, "text/doc.txt", "alpha beta gamma")
            write_corpus(
                corpus,
                [
                    {
                        "slug": "doc",
                        "kind": "markdown",
                        "title": "Doc",
                        "url": "https://example.com/doc",
                        "text_path": "text/doc.txt",
                        "word_count": 3,
                        "char_count": 16,
                    }
                ],
            )

            server, thread, base_url = _start_server(corpus, out, fake_embedder=True)
            try:
                status, payload, _ = _json_request(
                    f"{base_url}/api/reset",
                    method="POST",
                    data={"confirm": "delete-results"},
                )
                self.assertEqual(200, status)
                self.assertEqual("reset", payload["status"])
                self.assertEqual("No generated output to delete.", payload["message"])
                self.assertFalse(out.exists())

                state_status, state, _ = _json_request(f"{base_url}/api/state")
                self.assertEqual(200, state_status)
                self.assertEqual("reset", state["build_status"]["status"])
                self.assertEqual("No generated output to delete.", state["build_status"]["message"])
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)

    def test_reset_while_build_running_returns_409(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / "corpus"
            out = root / "out"
            write_text(corpus, "text/doc1.txt", "# Architecture\nalpha beta gamma delta epsilon")
            write_corpus(
                corpus,
                [
                    {
                        "slug": "doc1",
                        "kind": "markdown",
                        "title": "Doc 1",
                        "url": "https://example.com/doc1",
                        "text_path": "text/doc1.txt",
                        "word_count": 6,
                        "char_count": 48,
                    }
                ],
            )

            server, thread, base_url = _start_server(corpus, out, fake_embedder=True)
            build_started = threading.Event()
            build_release = threading.Event()

            def blocking_build(self, *, corpus_root, output_dir, overwrite=False, batch_size=32, model_name="sentence-transformers/all-MiniLM-L6-v2"):
                build_started.set()
                build_release.wait(timeout=5)
                raise RuntimeError("simulated failure")

            try:
                with mock.patch("doc_indexer.gui.BuildIndexUseCase.build", new=blocking_build):
                    status, build_payload, _ = _json_request(f"{base_url}/api/build", method="POST", data={})
                    self.assertEqual(202, status)
                    self.assertEqual("running", build_payload["build_status"]["status"])
                    self.assertTrue(build_started.wait(timeout=5))

                    status, payload, _ = _json_request(
                        f"{base_url}/api/reset",
                        method="POST",
                        data={"confirm": "delete-results"},
                    )
                    self.assertEqual(409, status)
                    self.assertEqual("build already running", payload["error"])
                    self.assertEqual("running", payload["build_status"]["status"])

                    build_release.set()
                    build_status = _wait_for_build_terminal(base_url)
                    self.assertEqual("failed", build_status["status"])
                    self.assertIn("RuntimeError: simulated failure", build_status["error"])
            finally:
                build_release.set()
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)

    def test_reset_without_confirmation_payload_returns_400_and_preserves_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / "corpus"
            out = root / "out"
            write_text(corpus, "text/doc1.txt", "# Architecture\nalpha beta gamma delta epsilon")
            write_corpus(
                corpus,
                [
                    {
                        "slug": "doc1",
                        "kind": "markdown",
                        "title": "Doc 1",
                        "url": "https://example.com/doc1",
                        "text_path": "text/doc1.txt",
                        "word_count": 6,
                        "char_count": 48,
                    }
                ],
            )

            server, thread, base_url = _start_server(corpus, out, fake_embedder=True)
            try:
                status, build_payload, _ = _json_request(f"{base_url}/api/build", method="POST", data={})
                self.assertEqual(202, status)
                build_status = _wait_for_build_terminal(base_url)
                self.assertEqual("succeeded", build_status["status"])
                self.assertTrue(out.exists())

                status, payload, _ = _json_request(f"{base_url}/api/reset", method="POST", data={})
                self.assertEqual(400, status)
                self.assertEqual("confirmation required", payload["error"])
                self.assertTrue(out.exists())

                state_status, state, _ = _json_request(f"{base_url}/api/state")
                self.assertEqual(200, state_status)
                self.assertEqual("succeeded", state["build_status"]["status"])
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)

    def test_unsafe_output_paths_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / "corpus"
            out = corpus / "generated"
            write_text(corpus, "text/doc1.txt", "alpha beta gamma")
            write_corpus(
                corpus,
                [
                    {
                        "slug": "doc1",
                        "kind": "markdown",
                        "title": "Doc 1",
                        "url": "https://example.com/doc1",
                        "text_path": "text/doc1.txt",
                        "word_count": 3,
                        "char_count": 16,
                    }
                ],
            )

            server, thread, base_url = _start_server(corpus, out, fake_embedder=True)
            try:
                status, payload, _ = _json_request(
                    f"{base_url}/api/reset",
                    method="POST",
                    data={"confirm": "delete-results"},
                )
                self.assertEqual(400, status)
                self.assertEqual("unsafe output_dir", payload["error"])
                self.assertTrue((corpus / "manifest.json").exists())
                self.assertTrue((corpus / "text/doc1.txt").exists())
                self.assertFalse(out.exists())
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)

    def test_reset_rejects_home_cache_and_temp_root_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / "corpus"
            write_text(corpus, "text/doc.txt", "alpha beta gamma")
            write_corpus(
                corpus,
                [
                    {
                        "slug": "doc",
                        "kind": "markdown",
                        "title": "Doc",
                        "url": "https://example.com/doc",
                        "text_path": "text/doc.txt",
                        "word_count": 3,
                        "char_count": 16,
                    }
                ],
            )

            fake_home = root / "home"
            hf_root = fake_home / ".cache" / "huggingface"
            hf_descendant = hf_root / "hub"
            hf_root.mkdir(parents=True, exist_ok=True)
            hf_descendant.mkdir(parents=True, exist_ok=True)
            (hf_root / "marker.txt").write_text("keep", encoding="utf-8")
            (hf_descendant / "marker.txt").write_text("keep", encoding="utf-8")

            temp_root = root / "temp-root"
            temp_root.mkdir(parents=True, exist_ok=True)
            (temp_root / "marker.txt").write_text("keep", encoding="utf-8")

            cases = [
                (hf_root, fake_home, None, "home cache root"),
                (hf_descendant, fake_home, None, "home cache descendant"),
                (temp_root, None, temp_root, "temp root"),
            ]
            for out, patched_home, patched_temp_root, label in cases:
                server = thread = None
                patchers = []
                if patched_home is not None:
                    patchers.append(mock.patch("doc_indexer.gui.Path.home", return_value=patched_home))
                if patched_temp_root is not None:
                    patchers.append(mock.patch("doc_indexer.gui.tempfile.gettempdir", return_value=str(patched_temp_root)))
                for patcher in patchers:
                    patcher.start()
                try:
                    server, thread, base_url = _start_server(corpus, out, fake_embedder=True)
                    status, payload, _ = _json_request(
                        f"{base_url}/api/reset",
                        method="POST",
                        data={"confirm": "delete-results"},
                    )
                    self.assertEqual(400, status, msg=label)
                    self.assertEqual("unsafe output_dir", payload["error"], msg=label)
                    self.assertTrue((out / "marker.txt").exists(), msg=label)
                finally:
                    if server is not None:
                        server.shutdown()
                        server.server_close()
                    if thread is not None:
                        thread.join(timeout=5)
                    for patcher in reversed(patchers):
                        patcher.stop()

    def test_reset_removes_symlink_output_entry_without_touching_target(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / "corpus"
            target = root / "target"
            out = root / "out-link"
            write_text(corpus, "text/doc.txt", "alpha beta gamma")
            write_corpus(
                corpus,
                [
                    {
                        "slug": "doc",
                        "kind": "markdown",
                        "title": "Doc",
                        "url": "https://example.com/doc",
                        "text_path": "text/doc.txt",
                        "word_count": 3,
                        "char_count": 16,
                    }
                ],
            )
            target.mkdir(parents=True, exist_ok=True)
            (target / "marker.txt").write_text("keep", encoding="utf-8")
            os.symlink(target, out)

            server, thread, base_url = _start_server(corpus, out, fake_embedder=True)
            try:
                status, payload, _ = _json_request(
                    f"{base_url}/api/reset",
                    method="POST",
                    data={"confirm": "delete-results"},
                )
                self.assertEqual(200, status)
                self.assertEqual("Generated output deleted.", payload["message"])
                self.assertFalse(out.exists())
                self.assertTrue((target / "marker.txt").exists())
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)

    def test_reset_rejects_symlink_parent_ancestor_into_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / "corpus"
            outputs_root = root / "outputs"
            fake_home = root / "home"
            hf_root = fake_home / ".cache" / "huggingface"
            symlink_parent = outputs_root / "review-symlink-parent"
            out = symlink_parent / "hub"

            write_text(corpus, "text/doc.txt", "alpha beta gamma")
            write_corpus(
                corpus,
                [
                    {
                        "slug": "doc",
                        "kind": "markdown",
                        "title": "Doc",
                        "url": "https://example.com/doc",
                        "text_path": "text/doc.txt",
                        "word_count": 3,
                        "char_count": 16,
                    }
                ],
            )
            hf_root.mkdir(parents=True, exist_ok=True)
            (hf_root / "marker.txt").write_text("keep", encoding="utf-8")
            outputs_root.mkdir(parents=True, exist_ok=True)
            os.symlink(hf_root, symlink_parent)

            server, thread, base_url = _start_server(corpus, out, fake_embedder=True)
            try:
                status, payload, _ = _json_request(
                    f"{base_url}/api/reset",
                    method="POST",
                    data={"confirm": "delete-results"},
                )
                self.assertEqual(400, status)
                self.assertEqual("unsafe output_dir", payload["error"])
                self.assertTrue((hf_root / "marker.txt").exists())
                self.assertTrue(symlink_parent.is_symlink())
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)

    def test_custom_chunk_settings_affect_resulting_metrics_and_chunk_counts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / "corpus"
            out = root / "out"
            write_text(corpus, "text/doc.txt", "one two three four five six seven eight")
            write_corpus(
                corpus,
                [
                    {
                        "slug": "doc",
                        "kind": "markdown",
                        "title": "Doc",
                        "url": "https://example.com/doc",
                        "text_path": "text/doc.txt",
                        "word_count": 8,
                        "char_count": 39,
                    }
                ],
            )

            server, thread, base_url = _start_server(corpus, out, fake_embedder=True)
            try:
                status, build_payload, _ = _json_request(
                    f"{base_url}/api/build",
                    method="POST",
                    data={
                        "batch_size": 3,
                        "fixed_window_words": 3,
                        "fixed_overlap_words": 1,
                        "structural_max_section_words": 4,
                        "structural_overlap_words": 1,
                    },
                )
                self.assertEqual(202, status)
                self.assertEqual(3, build_payload["build_settings"]["batch_size"])
                build_status = _wait_for_build_terminal(base_url)
                self.assertEqual("succeeded", build_status["status"])

                state_status, state, _ = _json_request(f"{base_url}/api/state")
                self.assertEqual(200, state_status)
                self.assertEqual(3, state["metrics"]["batch_size"])
                self.assertEqual(4, state["metrics"]["fixed"]["chunks_total"])
                self.assertEqual(3, state["metrics"]["structural"]["chunks_total"])
                self.assertEqual(4, state["databases"]["fixed"]["counts"]["chunks"])
                self.assertEqual(3, state["databases"]["structural"]["counts"]["chunks"])
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)

    def test_invalid_numeric_settings_return_clean_400_and_preserve_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / "corpus"
            out = root / "out"
            write_text(corpus, "text/doc.txt", "alpha beta gamma delta")
            write_corpus(
                corpus,
                [
                    {
                        "slug": "doc",
                        "kind": "markdown",
                        "title": "Doc",
                        "url": "https://example.com/doc",
                        "text_path": "text/doc.txt",
                        "word_count": 4,
                        "char_count": 23,
                    }
                ],
            )

            server, thread, base_url = _start_server(corpus, out, fake_embedder=True)
            try:
                status, build_payload, _ = _json_request(f"{base_url}/api/build", method="POST", data={})
                self.assertEqual(202, status)
                build_status = _wait_for_build_terminal(base_url)
                self.assertEqual("succeeded", build_status["status"])
                self.assertTrue(out.exists())

                status, payload, _ = _json_request(
                    f"{base_url}/api/build",
                    method="POST",
                    data={
                        "batch_size": 0,
                        "fixed_window_words": 3,
                        "fixed_overlap_words": 1,
                        "structural_max_section_words": 4,
                        "structural_overlap_words": 1,
                    },
                )
                self.assertEqual(400, status)
                self.assertIn("batch_size", payload["error"])

                state_status, state, _ = _json_request(f"{base_url}/api/state")
                self.assertEqual(200, state_status)
                self.assertEqual("succeeded", state["build_status"]["status"])
                self.assertTrue((out / "index_fixed.sqlite").exists())
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)
