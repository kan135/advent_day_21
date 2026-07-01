from __future__ import annotations

import argparse
import html
import json
import os
import tempfile
import shutil
import threading
import time
import webbrowser
from dataclasses import dataclass, field
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from .build_settings import BuildSettings, build_settings_from_mapping, validate_build_settings
from .embedders import FakeDeterministicEmbedder, SentenceTransformerEmbedder
from .chunkers import FixedWindowChunker, StructuralChunker
from .inspector import IndexArtifactsInspector
from .loader import ManifestDocumentLoader
from .use_case import BuildIndexUseCase


@dataclass(slots=True)
class BuildState:
    status: str = "idle"
    started_at: str | None = None
    completed_at: str | None = None
    elapsed_seconds: float | None = None
    message: str | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "elapsed_seconds": self.elapsed_seconds,
            "message": self.message,
            "error": self.error,
        }


@dataclass(slots=True)
class DashboardConfig:
    corpus_root: Path
    output_dir: Path
    host: str = "127.0.0.1"
    port: int = 8765
    fake_embedder: bool = False
    open_browser: bool = False
    build_settings: BuildSettings = field(default_factory=BuildSettings)


@dataclass(slots=True)
class DashboardController:
    config: DashboardConfig
    inspector: IndexArtifactsInspector = field(init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False)
    _build_state: BuildState = field(default_factory=BuildState, init=False)
    _build_thread: threading.Thread | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        self.inspector = IndexArtifactsInspector(
            corpus_root=self.config.corpus_root,
            output_dir=self.config.output_dir,
        )

    def state_payload(self) -> dict[str, Any]:
        snapshot = self.inspector.snapshot()
        db_fixed = snapshot.databases["fixed"]
        db_structural = snapshot.databases["structural"]
        return {
            "corpus_root": snapshot.corpus_root,
            "output_dir": snapshot.output_dir,
            "build_settings": self.config.build_settings.to_dict(),
            "artifacts": snapshot.artifacts,
            "corpus_summary": snapshot.corpus_summary,
            "databases": {
                name: {
                    "exists": database.exists,
                    "path": database.path,
                    "counts": database.counts,
                    "run_metadata": database.run_metadata,
                    "model_names": database.model_names,
                }
                for name, database in snapshot.databases.items()
            },
            "model_metadata": self._model_metadata(snapshot.metrics, db_fixed, db_structural),
            "metrics": snapshot.metrics,
            "report_text": snapshot.report_text,
            "build_status": self.build_status(),
        }

    def build_status(self) -> dict[str, Any]:
        with self._lock:
            payload = self._build_state.to_dict()
            if payload["status"] == "running" and self._build_thread is not None:
                payload["elapsed_seconds"] = self._elapsed_seconds(payload["started_at"])
            return payload

    def start_build(self, *, build_settings: BuildSettings | None = None) -> bool:
        with self._lock:
            if self._build_state.status == "running":
                return False
            self._build_state = BuildState(status="running", started_at=self._now_iso())
            if build_settings is not None:
                self.config.build_settings = build_settings
            worker = threading.Thread(target=self._run_build, name="doc-indexer-build", daemon=True)
            self._build_thread = worker
            worker.start()
            return True

    def reset_output(self) -> tuple[bool, str]:
        with self._lock:
            if self._build_state.status == "running":
                return False, "build already running"
            output_dir = self.config.output_dir
            if not self._is_safe_reset_target(output_dir):
                return False, "unsafe output_dir"
            if output_dir.exists() or output_dir.is_symlink():
                try:
                    self._delete_reset_output(output_dir)
                except OSError as exc:
                    return False, f"reset deletion failed: {exc}"
                message = "Generated output deleted."
            else:
                message = "No generated output to delete."
            self._build_state = BuildState(
                status="reset",
                completed_at=self._now_iso(),
                elapsed_seconds=0.0,
                message=message,
            )
        return True, message

    def chunks_payload(self, *, strategy: str, query: str, limit: int) -> dict[str, Any]:
        if strategy not in {"fixed", "structural"}:
            raise ValueError("strategy must be either 'fixed' or 'structural'")
        safe_limit = max(1, min(int(limit), 100))
        items = self.inspector.fetch_chunks(strategy, query=query, limit=safe_limit)
        return {
            "strategy": strategy,
            "query": query,
            "limit": safe_limit,
            "count": len(items),
            "items": items,
        }

    def _run_build(self) -> None:
        started = time.monotonic()
        error_message: str | None = None
        build_output_dir = self._build_output_dir()
        try:
            settings = self.config.build_settings
            use_case = BuildIndexUseCase(
                loader=ManifestDocumentLoader(),
                fixed_chunker=FixedWindowChunker(
                    window_words=settings.fixed_window_words,
                    overlap_words=settings.fixed_overlap_words,
                ),
                structural_chunker=StructuralChunker(
                    max_section_words=settings.structural_max_section_words,
                    overlap_words=settings.structural_overlap_words,
                ),
                embedder=self._make_embedder(),
            )
            use_case.build(
                corpus_root=self.config.corpus_root,
                output_dir=build_output_dir,
                batch_size=settings.batch_size,
                overwrite=True,
            )
            self._promote_build_output(build_output_dir)
        except Exception as exc:  # pragma: no cover - exercised by API tests only on failure paths
            error_message = f"{type(exc).__name__}: {exc}"
            self._cleanup_path(build_output_dir)
        finally:
            with self._lock:
                self._build_state.completed_at = self._now_iso()
                self._build_state.elapsed_seconds = round(time.monotonic() - started, 3)
                if error_message is None:
                    self._build_state.status = "succeeded"
                    self._build_state.message = "Build completed successfully."
                    self._build_state.error = None
                else:
                    self._build_state.status = "failed"
                    self._build_state.message = "Build failed."
                    self._build_state.error = error_message
                self._build_thread = None

    def _make_embedder(self):
        if self.config.fake_embedder:
            return FakeDeterministicEmbedder()
        return SentenceTransformerEmbedder()

    def _now_iso(self) -> str:
        return datetime.now(timezone.utc).isoformat()

    def _elapsed_seconds(self, started_at: str | None) -> float | None:
        if started_at is None:
            return None
        try:
            started = datetime.fromisoformat(started_at)
        except ValueError:
            return None
        return round((datetime.now(timezone.utc) - started).total_seconds(), 3)

    def _build_output_dir(self) -> Path:
        parent = self.config.output_dir.parent
        parent.mkdir(parents=True, exist_ok=True)
        stamp = time.time_ns()
        return parent / f"{self.config.output_dir.name}.building-{os.getpid()}-{stamp}"

    def _promote_build_output(self, build_output_dir: Path) -> None:
        target = self.config.output_dir
        backup = target.with_name(f"{target.name}.previous-{os.getpid()}-{time.time_ns()}")
        target_existed = target.exists()
        if target_existed:
            os.replace(target, backup)
        try:
            os.replace(build_output_dir, target)
        except Exception:
            if target_existed and backup.exists():
                os.replace(backup, target)
            raise
        else:
            if backup.exists():
                shutil.rmtree(backup, ignore_errors=True)

    def _cleanup_path(self, path: Path) -> None:
        if not path.exists():
            return
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)
        else:
            try:
                path.unlink()
            except OSError:
                pass

    def _delete_reset_output(self, path: Path) -> None:
        if path.is_symlink() or path.is_file():
            path.unlink()
        elif path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
        if path.exists() or path.is_symlink():
            raise OSError(f"failed to delete {path}")

    def _is_safe_reset_target(self, output_dir: Path) -> bool:
        raw = str(output_dir).strip()
        if len(raw) < 3 or raw in {".", ".."}:
            return False
        try:
            candidate = Path(output_dir).expanduser().absolute()
            project_root = Path.cwd().resolve()
            output_root = (project_root / "outputs").resolve()
            home_root = Path.home().expanduser().absolute()
            cache_root = home_root / ".cache"
            huggingface_root = cache_root / "huggingface"
            temp_root = Path(tempfile.gettempdir()).expanduser().absolute()
            corpus_root = self.config.corpus_root.expanduser().absolute()
        except OSError:
            return False
        if not self._is_reset_lexically_allowed(candidate, output_root=output_root, temp_root=temp_root):
            return False
        if self._has_symlink_ancestor(candidate, stop_at={project_root, output_root, temp_root, home_root}):
            return False
        try:
            resolved_candidate = candidate.resolve(strict=False)
            if candidate.is_symlink():
                return True
            if resolved_candidate.is_relative_to(corpus_root):
                return False
            if resolved_candidate.is_relative_to(cache_root):
                return False
            if resolved_candidate.is_relative_to(huggingface_root):
                return False
            if resolved_candidate in {
                Path("/").resolve(),
                Path("/tmp").absolute(),
                Path("/var").absolute(),
                Path("/private").absolute(),
                Path("/private/tmp").absolute(),
                Path("/Users").absolute(),
                home_root,
                cache_root,
                huggingface_root,
                temp_root,
                project_root,
                corpus_root,
            }:
                return False
        except AttributeError:  # pragma: no cover - py<3.9 fallback not expected
            resolved_candidate = candidate
            candidate_str = str(resolved_candidate)
            corpus_prefix = str(corpus_root).rstrip("/") + "/"
            cache_prefix = str(cache_root).rstrip("/") + "/"
            hf_prefix = str(huggingface_root).rstrip("/") + "/"
            if candidate.is_symlink():
                return True
            if candidate_str.startswith(corpus_prefix) or candidate_str.startswith(cache_prefix) or candidate_str.startswith(hf_prefix):
                return False
            if candidate_str in {
                str(Path("/").resolve()),
                str(Path("/tmp").absolute()),
                str(Path("/var").absolute()),
                str(Path("/private").absolute()),
                str(Path("/private/tmp").absolute()),
                str(Path("/Users").absolute()),
                str(home_root),
                str(cache_root),
                str(huggingface_root),
                str(temp_root),
                str(project_root),
                str(corpus_root),
            }:
                return False
        return True

    def _is_reset_lexically_allowed(self, candidate: Path, *, output_root: Path, temp_root: Path) -> bool:
        try:
            resolved_home = Path.home().expanduser().absolute()
            project_root = Path.cwd().resolve()
            corpus_root = self.config.corpus_root.expanduser().absolute()
        except OSError:
            return False
        forbidden_exact = {
            Path("/").resolve(),
            Path("/tmp").absolute(),
            Path("/var").absolute(),
            Path("/private").absolute(),
            Path("/private/tmp").absolute(),
            Path("/Users").absolute(),
            resolved_home,
            resolved_home / ".cache",
            resolved_home / ".cache" / "huggingface",
            temp_root,
            project_root,
            corpus_root,
        }
        if candidate in forbidden_exact:
            return False
        candidate_text = str(candidate)
        output_text = str(output_root).rstrip("/") + "/"
        temp_text = str(temp_root).rstrip("/") + "/"
        corpus_text = str(corpus_root).rstrip("/") + "/"
        home_cache_text = str(resolved_home / ".cache").rstrip("/") + "/"
        hf_text = str(resolved_home / ".cache" / "huggingface").rstrip("/") + "/"
        if candidate_text.startswith(corpus_text):
            return False
        if candidate_text.startswith(home_cache_text) or candidate_text.startswith(hf_text):
            return False
        if candidate_text.startswith(output_text):
            return True
        if candidate_text.startswith(temp_text) and candidate != temp_root:
            return True
        return False

    def _has_symlink_ancestor(self, candidate: Path, *, stop_at: set[Path]) -> bool:
        for ancestor in candidate.parents:
            if ancestor in stop_at:
                return False
            if ancestor.exists() and ancestor.is_symlink():
                return True
        return False

    def _model_metadata(
        self,
        metrics: dict[str, Any] | None,
        fixed_db: Any,
        structural_db: Any,
    ) -> dict[str, Any]:
        fixed_run = fixed_db.run_metadata if fixed_db else {}
        structural_run = structural_db.run_metadata if structural_db else {}
        fixed_models = fixed_db.model_names if fixed_db else []
        structural_models = structural_db.model_names if structural_db else []
        model_name = None
        batch_size = None
        if isinstance(metrics, dict):
            model_name = metrics.get("model_name")
            batch_size = metrics.get("batch_size")
        if model_name is None:
            for candidate in (
                fixed_run.get("model_name"),
                structural_run.get("model_name"),
                fixed_models[0] if fixed_models else None,
                structural_models[0] if structural_models else None,
            ):
                if candidate:
                    model_name = candidate
                    break
        return {
            "model_name": model_name,
            "batch_size": batch_size,
            "fixed": {
                "run_metadata": fixed_run,
                "model_names": fixed_models,
            },
            "structural": {
                "run_metadata": structural_run,
                "model_names": structural_models,
            },
        }


class DashboardHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], config: DashboardConfig) -> None:
        self.controller = DashboardController(config=config)
        super().__init__(server_address, DashboardRequestHandler)


class DashboardRequestHandler(BaseHTTPRequestHandler):
    server: DashboardHTTPServer

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self._send_html(HTTPStatus.OK, self._render_dashboard_html())
            return
        if parsed.path == "/api/state":
            self._send_json(HTTPStatus.OK, self.server.controller.state_payload())
            return
        if parsed.path == "/api/build/status":
            self._send_json(HTTPStatus.OK, self.server.controller.build_status())
            return
        if parsed.path == "/api/chunks":
            self._handle_chunks(parsed)
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found"})

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path == "/api/build":
            self._handle_build()
            return
        if parsed.path == "/api/reset":
            self._handle_reset()
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found"})

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A003
        return

    def _handle_chunks(self, parsed) -> None:
        params = parse_qs(parsed.query)
        strategy = params.get("strategy", ["fixed"])[0]
        query = params.get("query", [""])[0]
        limit_raw = params.get("limit", ["20"])[0]
        try:
            limit = int(limit_raw)
            payload = self.server.controller.chunks_payload(strategy=strategy, query=query, limit=limit)
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return
        self._send_json(HTTPStatus.OK, payload)

    def _handle_build(self) -> None:
        payload, error = self._read_json_body()
        if error is not None:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": error})
            return
        try:
            settings = build_settings_from_mapping(payload, defaults=BuildSettings())
            validate_build_settings(settings)
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return
        if not self.server.controller.start_build(build_settings=settings):
            self._send_json(
                HTTPStatus.CONFLICT,
                {"error": "build already running", "build_status": self.server.controller.build_status()},
            )
            return
        self._send_json(
            HTTPStatus.ACCEPTED,
            {
                "status": "running",
                "build_status": self.server.controller.build_status(),
                "build_settings": settings.to_dict(),
            },
        )

    def _handle_reset(self) -> None:
        payload, error = self._read_json_body()
        if error is not None:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": error})
            return
        if payload.get("confirm") != "delete-results":
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "confirmation required", "expected": {"confirm": "delete-results"}},
            )
            return
        reset_ok, message = self.server.controller.reset_output()
        if not reset_ok:
            status = HTTPStatus.CONFLICT if message == "build already running" else HTTPStatus.BAD_REQUEST
            self._send_json(
                status,
                {
                    "error": message,
                    "build_status": self.server.controller.build_status() if message == "build already running" else None,
                    "output_dir": str(self.server.controller.config.output_dir),
                },
            )
            return
        self._send_json(
            HTTPStatus.OK,
            {
                "status": "reset",
                "message": message,
                "build_status": self.server.controller.build_status(),
            },
        )

    def _read_json_body(self) -> tuple[dict[str, Any], str | None]:
        content_length = self.headers.get("Content-Length")
        if not content_length:
            return {}, None
        try:
            length = int(content_length)
        except ValueError:
            return {}, "invalid content length"
        raw = self.rfile.read(length) if length > 0 else b""
        if not raw:
            return {}, None
        try:
            payload = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError:
            return {}, "invalid JSON payload"
        if not isinstance(payload, dict):
            return {}, "JSON body must be an object"
        return payload, None

    def _render_dashboard_html(self) -> str:
        config = self.server.controller.config
        title = "Document Indexer Dashboard"
        return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{html.escape(title)}</title>
  <style>
    :root {{
      color-scheme: light;
      --bg: #f5f7fb;
      --panel: #ffffff;
      --text: #17212b;
      --muted: #5d6b7a;
      --line: #d7ddea;
      --accent: #1f6feb;
      --accent-soft: #e9f2ff;
      --success: #0f7b6c;
      --danger: #b42318;
      --warn: #8a4b00;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.4;
    }}
    header {{
      display: flex;
      gap: 16px;
      align-items: flex-start;
      justify-content: space-between;
      padding: 20px 24px 12px;
      border-bottom: 1px solid var(--line);
      background: rgba(255,255,255,0.86);
      position: sticky;
      top: 0;
      backdrop-filter: blur(8px);
      z-index: 10;
    }}
    h1, h2, h3, p {{ margin: 0; }}
    h1 {{ font-size: 20px; margin-bottom: 4px; }}
    h2 {{ font-size: 15px; margin-bottom: 8px; }}
    h3 {{ font-size: 13px; margin-bottom: 6px; color: var(--muted); text-transform: uppercase; letter-spacing: 0; }}
    .subtitle {{ color: var(--muted); font-size: 13px; max-width: 80ch; }}
    .actions {{ display: flex; gap: 10px; align-items: center; flex-wrap: wrap; justify-content: flex-end; }}
    button {{
      border: 1px solid var(--line);
      background: var(--panel);
      color: var(--text);
      border-radius: 8px;
      padding: 10px 14px;
      font: inherit;
      cursor: pointer;
    }}
    button.primary {{
      background: var(--accent);
      border-color: var(--accent);
      color: white;
      font-weight: 600;
    }}
    button.secondary {{
      background: #f8fafc;
    }}
    button:disabled {{ opacity: 0.6; cursor: default; }}
    main {{ padding: 18px 24px 28px; display: grid; gap: 18px; }}
    .status-grid, .metric-grid {{ display: grid; gap: 12px; grid-template-columns: repeat(4, minmax(0, 1fr)); }}
    .panel {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 14px;
      min-width: 0;
    }}
    .panel.muted {{ background: #fbfcfe; }}
    .label {{ color: var(--muted); font-size: 12px; margin-bottom: 6px; }}
    .value {{ font-size: 16px; font-weight: 600; word-break: break-word; }}
    .value.small {{ font-size: 13px; font-weight: 500; color: var(--muted); }}
    .status-pill {{
      display: inline-flex;
      align-items: center;
      gap: 8px;
      border-radius: 999px;
      padding: 6px 10px;
      font-size: 12px;
      font-weight: 600;
      background: var(--accent-soft);
      color: var(--accent);
    }}
    .status-pill.running {{ background: #fff4db; color: var(--warn); }}
    .status-pill.failed {{ background: #fdecec; color: var(--danger); }}
    .status-pill.succeeded {{ background: #eaf7f0; color: var(--success); }}
    .section {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 14px;
      min-width: 0;
    }}
    .grid-2 {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; }}
    .settings-grid {{ display: grid; gap: 12px; grid-template-columns: repeat(5, minmax(0, 1fr)); }}
    .field {{ display: grid; gap: 6px; min-width: 0; }}
    .field label {{ font-size: 12px; color: var(--muted); }}
    table {{ width: 100%; border-collapse: collapse; }}
    th, td {{
      text-align: left;
      padding: 8px 10px;
      border-bottom: 1px solid var(--line);
      vertical-align: top;
      font-size: 13px;
    }}
    th {{ color: var(--muted); font-size: 12px; font-weight: 600; }}
    .toolbar {{
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      align-items: center;
      margin-bottom: 12px;
    }}
    input, select {{
      border: 1px solid var(--line);
      border-radius: 8px;
      background: white;
      padding: 9px 10px;
      font: inherit;
      min-width: 0;
    }}
    input[type="search"] {{ min-width: 260px; flex: 1; }}
    .columns {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; }}
    .chunk-list {{ display: grid; gap: 10px; }}
    .chunk-item {{
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 10px;
      background: #fff;
      min-width: 0;
    }}
    .chunk-head {{
      display: flex;
      gap: 8px;
      align-items: baseline;
      justify-content: space-between;
      margin-bottom: 4px;
    }}
    .chunk-title {{ font-weight: 600; font-size: 13px; }}
    .chunk-meta {{ color: var(--muted); font-size: 12px; }}
    .chunk-preview {{ white-space: pre-wrap; font-size: 12px; color: #243142; }}
    pre {{
      margin: 0;
      padding: 12px;
      border-radius: 8px;
      border: 1px solid var(--line);
      background: #fbfcfe;
      overflow: auto;
      max-height: 340px;
      white-space: pre-wrap;
      word-break: break-word;
      font-size: 12px;
    }}
    .message {{ font-size: 13px; color: var(--muted); }}
    .message.error {{ color: var(--danger); }}
    .message.success {{ color: var(--success); }}
    @media (max-width: 1100px) {{
      .status-grid, .metric-grid, .columns, .grid-2, .settings-grid {{ grid-template-columns: 1fr; }}
      header {{ flex-direction: column; }}
    }}
  </style>
</head>
<body>
  <header>
    <div>
      <h1>{html.escape(title)}</h1>
      <p class="subtitle">Corpus: <span id="corpusPath">{html.escape(str(config.corpus_root))}</span> · Output: <span id="outputPath">{html.escape(str(config.output_dir))}</span></p>
    </div>
    <div class="actions">
      <span id="buildPill" class="status-pill">idle</span>
      <button id="buildButton" class="primary">Build / Rebuild</button>
      <button id="resetButton" class="secondary">Reset Results</button>
    </div>
  </header>
  <main>
    <section class="status-grid" id="statusGrid">
      <div class="panel"><div class="label">Corpus</div><div class="value" id="corpusValue">-</div><div class="value small" id="corpusDetail">-</div></div>
      <div class="panel"><div class="label">Output</div><div class="value" id="outputValue">-</div><div class="value small" id="outputDetail">-</div></div>
      <div class="panel"><div class="label">Model</div><div class="value" id="modelValue">-</div><div class="value small" id="modelDetail">-</div></div>
      <div class="panel"><div class="label">Build</div><div class="value" id="buildValue">-</div><div class="value small" id="buildDetail">-</div></div>
    </section>

    <section class="section">
      <h2>Build Settings</h2>
      <div class="settings-grid">
        <div class="field">
          <label for="fixedWindowWords">Fixed window words</label>
          <input id="fixedWindowWords" type="number" min="1" step="1">
        </div>
        <div class="field">
          <label for="fixedOverlapWords">Fixed overlap words</label>
          <input id="fixedOverlapWords" type="number" min="0" step="1">
        </div>
        <div class="field">
          <label for="structuralMaxSectionWords">Structural max section words</label>
          <input id="structuralMaxSectionWords" type="number" min="1" step="1">
        </div>
        <div class="field">
          <label for="structuralOverlapWords">Structural overlap words</label>
          <input id="structuralOverlapWords" type="number" min="0" step="1">
        </div>
        <div class="field">
          <label for="batchSize">Batch size</label>
          <input id="batchSize" type="number" min="1" step="1">
        </div>
      </div>
    </section>

    <section class="section">
      <h2>Metrics</h2>
      <div class="metric-grid" id="metricGrid"></div>
    </section>

    <section class="section">
      <h2>Comparison</h2>
      <div class="grid-2">
        <div>
          <h3>Fixed vs Structural</h3>
          <table>
            <thead>
              <tr><th>Metric</th><th>Fixed</th><th>Structural</th></tr>
            </thead>
            <tbody id="comparisonTable"></tbody>
          </table>
        </div>
        <div>
          <h3>Status</h3>
          <div id="buildMessage" class="message">Loading latest state…</div>
          <div style="height: 10px"></div>
          <table>
            <thead>
              <tr><th>Artifact</th><th>Present</th></tr>
            </thead>
            <tbody id="artifactTable"></tbody>
          </table>
        </div>
      </div>
    </section>

    <section class="section">
      <h2>Chunk Explorer</h2>
      <div class="toolbar">
        <input id="searchInput" type="search" placeholder="Search title, section, or text">
        <label>Limit <select id="limitSelect">
          <option>5</option><option selected>10</option><option>20</option><option>50</option><option>100</option>
        </select></label>
        <button id="refreshChunks">Refresh</button>
      </div>
      <div class="columns">
        <div class="panel muted">
          <h3>Fixed</h3>
          <div class="chunk-list" id="fixedChunks"></div>
        </div>
        <div class="panel muted">
          <h3>Structural</h3>
          <div class="chunk-list" id="structuralChunks"></div>
        </div>
      </div>
    </section>

    <section class="section">
      <h2>Report Preview</h2>
      <pre id="reportPreview">Loading…</pre>
    </section>
  </main>
  <script>
    const stateUrl = '/api/state';
    const buildStatusUrl = '/api/build/status';
    const resetConfirmText = 'Reset results? This permanently deletes generated indexes and reports only. The corpus and model cache are not affected.';
    let currentState = null;
    let settingsDirty = false;

    const elements = {{
      buildPill: document.getElementById('buildPill'),
      buildButton: document.getElementById('buildButton'),
      resetButton: document.getElementById('resetButton'),
      buildValue: document.getElementById('buildValue'),
      buildDetail: document.getElementById('buildDetail'),
      corpusValue: document.getElementById('corpusValue'),
      corpusDetail: document.getElementById('corpusDetail'),
      outputValue: document.getElementById('outputValue'),
      outputDetail: document.getElementById('outputDetail'),
      modelValue: document.getElementById('modelValue'),
      modelDetail: document.getElementById('modelDetail'),
      metricGrid: document.getElementById('metricGrid'),
      comparisonTable: document.getElementById('comparisonTable'),
      artifactTable: document.getElementById('artifactTable'),
      buildMessage: document.getElementById('buildMessage'),
      searchInput: document.getElementById('searchInput'),
      limitSelect: document.getElementById('limitSelect'),
      fixedChunks: document.getElementById('fixedChunks'),
      structuralChunks: document.getElementById('structuralChunks'),
      reportPreview: document.getElementById('reportPreview'),
      refreshChunks: document.getElementById('refreshChunks'),
      fixedWindowWords: document.getElementById('fixedWindowWords'),
      fixedOverlapWords: document.getElementById('fixedOverlapWords'),
      structuralMaxSectionWords: document.getElementById('structuralMaxSectionWords'),
      structuralOverlapWords: document.getElementById('structuralOverlapWords'),
      batchSize: document.getElementById('batchSize'),
    }};

    function formatCount(value) {{
      if (value === null || value === undefined) return '-';
      return String(value);
    }}

    function formatPercent(value) {{
      if (value === null || value === undefined) return '-';
      return (value * 100).toFixed(1) + '%';
    }}

    function formatStatus(status) {{
      return String(status || 'idle');
    }}

    function setBuildPill(status) {{
      elements.buildPill.className = 'status-pill ' + status;
      elements.buildPill.textContent = status;
    }}

    function markSettingsDirty() {{
      settingsDirty = true;
    }}

    function populateSettings(state, options = {{}}) {{
      const force = options.force === true;
      if (settingsDirty && !force) {{
        return;
      }}
      const settings = state.build_settings || {{}};
      elements.fixedWindowWords.value = settings.fixed_window_words ?? 220;
      elements.fixedOverlapWords.value = settings.fixed_overlap_words ?? 40;
      elements.structuralMaxSectionWords.value = settings.structural_max_section_words ?? 260;
      elements.structuralOverlapWords.value = settings.structural_overlap_words ?? 30;
      elements.batchSize.value = settings.batch_size ?? 32;
      settingsDirty = false;
    }}

    function readSettings() {{
      return {{
        fixed_window_words: Number(elements.fixedWindowWords.value),
        fixed_overlap_words: Number(elements.fixedOverlapWords.value),
        structural_max_section_words: Number(elements.structuralMaxSectionWords.value),
        structural_overlap_words: Number(elements.structuralOverlapWords.value),
        batch_size: Number(elements.batchSize.value),
      }};
    }}

    function renderStatus(state) {{
      const build = state.build_status || {{}};
      setBuildPill(build.status || 'idle');
      elements.buildValue.textContent = formatStatus(build.status);
      const parts = [];
      if (build.started_at) parts.push('started ' + build.started_at);
      if (build.completed_at) parts.push('completed ' + build.completed_at);
      if (build.elapsed_seconds !== null && build.elapsed_seconds !== undefined) parts.push(build.elapsed_seconds + 's');
      elements.buildDetail.textContent = parts.length ? parts.join(' · ') : 'No build in progress';
      elements.buildButton.disabled = build.status === 'running';
      elements.resetButton.disabled = build.status === 'running';

      const corpus = state.corpus_summary || {{}};
      elements.corpusValue.textContent = corpus.name || state.corpus_root;
      elements.corpusDetail.textContent = [corpus.source_count ? corpus.source_count + ' sources' : null, corpus.theme, corpus.created_by].filter(Boolean).join(' · ') || 'Manifest not found';

      const dbFixed = state.databases && state.databases.fixed || {{}};
      const modelNames = dbFixed.model_names || [];
      elements.outputValue.textContent = state.output_dir;
      elements.outputDetail.textContent = [dbFixed.counts ? dbFixed.counts.chunks + ' fixed chunks' : null, modelNames.length ? modelNames.join(', ') : null].filter(Boolean).join(' · ') || 'No database yet';

      const metrics = state.metrics || {{}};
      elements.modelValue.textContent = metrics.model_name || modelNames[0] || '-';
      elements.modelDetail.textContent = metrics.batch_size ? ('batch size ' + metrics.batch_size) : 'No metrics yet';

      elements.buildMessage.textContent = build.error || build.message || (build.status === 'succeeded' ? 'Build completed successfully.' : (build.status === 'running' ? 'Build is running.' : 'Ready to build.'));
      elements.buildMessage.className = 'message ' + (build.status === 'failed' ? 'error' : (build.status === 'succeeded' || build.status === 'reset') ? 'success' : '');

      const artifacts = state.artifacts || {{}};
      const rows = [
        ['manifest', artifacts.manifest],
        ['metrics', artifacts.metrics],
        ['report', artifacts.report],
        ['fixed_db', artifacts.fixed_db],
        ['structural_db', artifacts.structural_db],
      ];
      elements.artifactTable.innerHTML = rows.map(([name, present]) => '<tr><td>' + name + '</td><td>' + (present ? 'yes' : 'no') + '</td></tr>').join('');
    }}

    function renderMetrics(state) {{
      const metrics = state.metrics || {{}};
      const fixed = metrics.fixed || {{}};
      const structural = metrics.structural || {{}};
      const tiles = [
        ['Documents', fixed.documents_total ?? structural.documents_total, 'Loaded: ' + formatCount(fixed.documents_loaded ?? structural.documents_loaded)],
        ['Fixed chunks', fixed.chunks_total, 'Average words: ' + (fixed.avg_words_per_chunk ? fixed.avg_words_per_chunk.toFixed(2) : '-')],
        ['Structural chunks', structural.chunks_total, 'Average words: ' + (structural.avg_words_per_chunk ? structural.avg_words_per_chunk.toFixed(2) : '-')],
        ['Embeddings', (state.databases && state.databases.fixed && state.databases.fixed.counts ? state.databases.fixed.counts.embeddings : null), 'One vector per chunk'],
      ];
      elements.metricGrid.innerHTML = tiles.map(([label, value, detail]) => (
        '<div class="panel"><div class="label">' + label + '</div><div class="value">' + formatCount(value) + '</div><div class="value small">' + detail + '</div></div>'
      )).join('');

      const rows = [
        ['Documents', fixed.documents_total, structural.documents_total],
        ['Loaded docs', fixed.documents_loaded, structural.documents_loaded],
        ['Missing docs', fixed.documents_missing, structural.documents_missing],
        ['Empty docs', fixed.documents_empty, structural.documents_empty],
        ['Chunks', fixed.chunks_total, structural.chunks_total],
        ['Avg words/chunk', fixed.avg_words_per_chunk ? fixed.avg_words_per_chunk.toFixed(2) : '-', structural.avg_words_per_chunk ? structural.avg_words_per_chunk.toFixed(2) : '-'],
        ['Min words/chunk', fixed.min_words_per_chunk, structural.min_words_per_chunk],
        ['Max words/chunk', fixed.max_words_per_chunk, structural.max_words_per_chunk],
        ['Section coverage', formatPercent(fixed.section_metadata_coverage), formatPercent(structural.section_metadata_coverage)],
        ['Non-file section coverage', formatPercent(fixed.non_file_section_coverage), formatPercent(structural.non_file_section_coverage)],
      ];
      elements.comparisonTable.innerHTML = rows.map(([metric, left, right]) => (
        '<tr><td>' + metric + '</td><td>' + formatCount(left) + '</td><td>' + formatCount(right) + '</td></tr>'
      )).join('');

      elements.reportPreview.textContent = state.report_text || 'No report found.';
    }}

    function renderChunks(strategy, payload) {{
      const container = strategy === 'fixed' ? elements.fixedChunks : elements.structuralChunks;
      container.replaceChildren();
      if (!payload || !payload.items || !payload.items.length) {{
        const empty = document.createElement('div');
        empty.className = 'chunk-item';
        const message = document.createElement('div');
        message.className = 'chunk-meta';
        message.textContent = 'No chunks match the current filter.';
        empty.appendChild(message);
        container.appendChild(empty);
        return;
      }}
      for (const item of payload.items) {{
        container.appendChild(createChunkItem(item));
      }}
    }}

    function createChunkItem(item) {{
      const card = document.createElement('div');
      card.className = 'chunk-item';

      const head = document.createElement('div');
      head.className = 'chunk-head';

      const title = document.createElement('div');
      title.className = 'chunk-title';
      title.textContent = item.title || '';

      const meta = document.createElement('div');
      meta.className = 'chunk-meta';
      meta.textContent = formatCount(item.word_count) + ' words';

      head.appendChild(title);
      head.appendChild(meta);

      const section = document.createElement('div');
      section.className = 'chunk-meta';
      section.textContent = [item.section, item.file].filter(Boolean).join(' · ');

      const preview = document.createElement('div');
      preview.className = 'chunk-preview';
      preview.textContent = item.text_preview || '';

      card.appendChild(head);
      card.appendChild(section);
      card.appendChild(preview);
      return card;
    }}

    async function loadState(options = {{}}) {{
      const forceSettings = options.forceSettings === true;
      const response = await fetch(stateUrl, {{ cache: 'no-store' }});
      currentState = await response.json();
      populateSettings(currentState, {{ force: forceSettings }});
      renderStatus(currentState);
      renderMetrics(currentState);
      await loadChunks();
    }}

    async function loadChunks() {{
      const query = elements.searchInput.value.trim();
      const limit = elements.limitSelect.value;
      for (const strategy of ['fixed', 'structural']) {{
        const url = new URL('/api/chunks', window.location.origin);
        url.searchParams.set('strategy', strategy);
        url.searchParams.set('query', query);
        url.searchParams.set('limit', limit);
        const response = await fetch(url, {{ cache: 'no-store' }});
        const payload = await response.json();
        renderChunks(strategy, payload);
      }}
    }}

    async function startBuild() {{
      elements.buildButton.disabled = true;
      elements.resetButton.disabled = true;
      try {{
        const response = await fetch('/api/build', {{
          method: 'POST',
          headers: {{ 'Content-Type': 'application/json' }},
          body: JSON.stringify(readSettings()),
        }});
        const payload = await response.json();
        if (response.status === 202) {{
          currentState = Object.assign({{}}, currentState || {{}}, {{ build_status: payload.build_status || payload }});
          renderStatus(currentState);
          pollBuildStatus();
        }} else {{
          renderStatus(currentState || {{}});
          elements.buildMessage.textContent = payload.error || 'Build failed.';
          elements.buildMessage.className = 'message error';
        }}
      }} finally {{
        const build = currentState && currentState.build_status ? currentState.build_status : {{}};
        elements.buildButton.disabled = build.status === 'running';
        elements.resetButton.disabled = build.status === 'running';
      }}
    }}

    async function resetResults() {{
      if (!window.confirm(resetConfirmText)) {{
        return;
      }}
      elements.buildButton.disabled = true;
      elements.resetButton.disabled = true;
      try {{
        const response = await fetch('/api/reset', {{
          method: 'POST',
          headers: {{ 'Content-Type': 'application/json' }},
          body: JSON.stringify({{ confirm: 'delete-results' }}),
        }});
        const payload = await response.json();
        if (response.ok) {{
          await loadState({{ forceSettings: !settingsDirty }});
          elements.buildMessage.textContent = payload.message || 'Results deleted.';
          elements.buildMessage.className = 'message success';
        }} else {{
          if (payload.build_status) {{
            currentState = Object.assign({{}}, currentState || {{}}, {{ build_status: payload.build_status }});
            renderStatus(currentState);
          }} else if (currentState) {{
            renderStatus(currentState);
          }}
          elements.buildMessage.textContent = payload.error || 'Reset failed.';
          elements.buildMessage.className = 'message error';
        }}
      }} finally {{
        const build = currentState && currentState.build_status ? currentState.build_status : {{}};
        elements.buildButton.disabled = build.status === 'running';
        elements.resetButton.disabled = build.status === 'running';
      }}
    }}

    async function pollBuildStatus() {{
      const response = await fetch(buildStatusUrl, {{ cache: 'no-store' }});
      const payload = await response.json();
      if (currentState) {{
        currentState.build_status = payload;
        renderStatus(currentState);
      }}
      if (payload.status === 'running') {{
        window.setTimeout(pollBuildStatus, 1500);
      }} else {{
        await loadState({{ forceSettings: !settingsDirty }});
      }}
    }}

    elements.buildButton.addEventListener('click', startBuild);
    elements.resetButton.addEventListener('click', resetResults);
    elements.refreshChunks.addEventListener('click', loadChunks);
    elements.searchInput.addEventListener('change', loadChunks);
    elements.limitSelect.addEventListener('change', loadChunks);
    elements.fixedWindowWords.addEventListener('input', markSettingsDirty);
    elements.fixedWindowWords.addEventListener('change', markSettingsDirty);
    elements.fixedOverlapWords.addEventListener('input', markSettingsDirty);
    elements.fixedOverlapWords.addEventListener('change', markSettingsDirty);
    elements.structuralMaxSectionWords.addEventListener('input', markSettingsDirty);
    elements.structuralMaxSectionWords.addEventListener('change', markSettingsDirty);
    elements.structuralOverlapWords.addEventListener('input', markSettingsDirty);
    elements.structuralOverlapWords.addEventListener('change', markSettingsDirty);
    elements.batchSize.addEventListener('input', markSettingsDirty);
    elements.batchSize.addEventListener('change', markSettingsDirty);
    loadState({{ forceSettings: true }}).catch((error) => {{
      elements.buildMessage.textContent = String(error);
      elements.buildMessage.className = 'message error';
    }});
    window.setInterval(() => loadState().catch(() => {{}}), 10000);
  </script>
</body>
</html>"""

    def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, status: HTTPStatus, html_text: str) -> None:
        body = html_text.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="doc_indexer.gui", description="Local dashboard for document index artifacts.")
    parser.add_argument(
        "--corpus",
        type=Path,
        default=Path("/Users/artemkolganov/Desktop/android_architecture_corpus"),
        help="Path to the corpus root that contains manifest.json.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("outputs/android_architecture"),
        help="Path to the output directory with build artifacts.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind the dashboard to.")
    parser.add_argument("--port", type=int, default=8765, help="Port to bind the dashboard to.")
    parser.add_argument("--fake-embedder", action="store_true", help="Use the deterministic fake embedder for rebuilds.")
    parser.add_argument("--open-browser", action="store_true", help="Open the dashboard in a browser after startup.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    config = DashboardConfig(
        corpus_root=args.corpus,
        output_dir=args.out,
        host=args.host,
        port=args.port,
        fake_embedder=args.fake_embedder,
        open_browser=args.open_browser,
    )

    try:
        server = DashboardHTTPServer((config.host, config.port), config)
    except OSError as exc:
        parser.exit(1, f"{parser.prog}: cannot bind {config.host}:{config.port}: {exc}\n")

    url = f"http://{server.server_address[0]}:{server.server_address[1]}/"
    print(url)
    if config.open_browser:
        webbrowser.open(url)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        return 130
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
