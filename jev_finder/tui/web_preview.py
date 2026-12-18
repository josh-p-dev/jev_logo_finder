"""Localhost-hardened 60 FPS GPU-Accelerated HTML5 <canvas> Server for *typesafe logo finder.

Modular Studio architecture:
  - `jev_finder/tui/static/studio.{html,css,js}` -> Self-contained 60 FPS darkroom CV Studio UI
  - `jev_finder/tui/hunt_codec.py`               -> Epistemic classification, metrics, and match codec
  - `jev_finder/tui/hunt_runner.py`              -> SSE job execution, cancellation, coalescing prep
  - `jev_finder/tui/library_store.py`            -> Path-contained persistent library & run replays
  - `jev_finder/tui/web_preview.py`              -> Slim HTTP/SSE router + localhost security guards
"""

from __future__ import annotations

import contextlib
import hmac
import io
import json
import mimetypes
import os
import re
import secrets
import tempfile
import threading
import webbrowser
from collections.abc import Callable
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

import cv2
import numpy as np
from PIL import Image

from jev_finder.pyramid import parse_find_queries as _parse_find_queries
from jev_finder.tui.audio import (
    DEFAULT_YOUTUBE_ID,
    discover_local_audio,
    iter_file_range,
    parse_http_byte_range,
)
from jev_finder.tui.compositor import DEFAULT_CONTEST_BOARD, DEFAULT_LOGO
from jev_finder.tui.engine import (
    ABSENT_JSON,
    AUTO_JSON,
    BLIND_LOCAL_JSON,
    BLIND_WIDE_JSON,
    PURE_JSON,
    RANK_JSON,
    run_live_search,
    save_live_run_artifacts,
)
from jev_finder.tui.hunt_codec import (
    decode_data_url as _decode_data_url,
)
from jev_finder.tui.hunt_codec import (
    decode_data_url_bytes as _decode_data_url_bytes,
)
from jev_finder.tui.hunt_codec import (
    decode_image_bgr as _decode_image_bgr,
)
from jev_finder.tui.hunt_codec import (
    enrich_metrics as _enrich_metrics,
)
from jev_finder.tui.hunt_codec import (
    logo_screen as _logo_screen,
)
from jev_finder.tui.hunt_codec import (
    lookup_hidden_from_checks as _lookup_hidden_from_checks,
)
from jev_finder.tui.hunt_codec import (
    match_audit as _match_audit,
)
from jev_finder.tui.hunt_codec import (
    normalize_categories_and_matches as _normalize_categories_and_matches,
)
from jev_finder.tui.hunt_codec import (
    normalize_matches as _normalize_matches,
)
from jev_finder.tui.hunt_codec import (
    sanitize_hunt_event as _sanitize_hunt_event,
)
from jev_finder.tui.hunt_codec import (
    scrub_error_message,
)
from jev_finder.tui.hunt_codec import (
    scrub_secret as _scrub_secret,
)
from jev_finder.tui.hunt_runner import HuntRunner, _HuntJob, parse_strict_bool
from jev_finder.tui.library_store import LibraryStore

REPO_ROOT = Path(__file__).resolve().parents[2]
TOYS_BOARD_PATH = REPO_ROOT / "assets" / "toys_spread.jpg"
TOYS_BATCH_JSON = REPO_ROOT / "example" / "toys_batch.json"

MAX_UPLOAD_BYTES = 28 * 1024 * 1024
_MAX_CONTROL_BYTES = 4096

STUDIO_CSP = (
    "default-src 'self'; "
    "img-src 'self' data: blob:; "
    "media-src 'self' blob:; "
    "connect-src 'self'; "
    "frame-src https://www.youtube.com https://www.youtube-nocookie.com; "
    "style-src 'self' 'unsafe-inline'; "
    "script-src 'self' 'unsafe-inline'; "
    "frame-ancestors 'none'; "
    "base-uri 'none'"
)

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_IPV6_LOOPBACK_HOST_RE = re.compile(r"^\[::1\](?::(\d{1,5}))?$")
_STATIC_DIR = Path(__file__).with_name("static")

__all__ = [
    "MAX_UPLOAD_BYTES",
    "STUDIO_CSP",
    "WebPreviewServer",
    "_HTML_PAGE",
    "_HuntJob",
    "_decode_data_url",
    "_decode_data_url_bytes",
    "_decode_image_bgr",
    "_enrich_metrics",
    "_logo_screen",
    "_lookup_hidden_from_checks",
    "_match_audit",
    "_normalize_categories_and_matches",
    "_normalize_matches",
    "_parse_find_queries",
    "_sanitize_hunt_event",
    "_scrub_secret",
    "save_live_run_artifacts",
]


def _load_studio_template() -> str:
    html_tpl = (_STATIC_DIR / "studio.html").read_text(encoding="utf-8")
    css_text = (_STATIC_DIR / "studio.css").read_text(encoding="utf-8")
    js_text = (_STATIC_DIR / "studio.js").read_text(encoding="utf-8")
    return (
        html_tpl.replace("__STUDIO_CSS__", css_text)
        .replace("__STUDIO_JS__", js_text)
        .replace("__DEFAULT_YOUTUBE_ID__", DEFAULT_YOUTUBE_ID)
    )


_STUDIO_TEMPLATE = _load_studio_template()
_HTML_PAGE = _STUDIO_TEMPLATE.replace("%%JEV_CSRF_TOKEN%%", "")


def _render_html_page(csrf_token: str) -> str:
    return _STUDIO_TEMPLATE.replace("%%JEV_CSRF_TOKEN%%", csrf_token)


def _has_toys_batch_assets() -> bool:
    """Return True when #56's multi-category board + receipt exist in the repo."""
    return TOYS_BOARD_PATH.is_file() and TOYS_BATCH_JSON.is_file()


def _read_json_safe(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _build_receipts_bundle() -> dict[str, Any]:
    bundle: dict[str, Any] = {
        "auto": _read_json_safe(AUTO_JSON),
        "rank": _read_json_safe(RANK_JSON),
        "absent": _read_json_safe(ABSENT_JSON),
        "pure": _read_json_safe(PURE_JSON),
        "blind_local": _read_json_safe(BLIND_LOCAL_JSON),
        "blind_wide": _read_json_safe(BLIND_WIDE_JSON),
    }
    if _has_toys_batch_assets():
        bundle["toys_batch"] = _read_json_safe(TOYS_BATCH_JSON)
    return bundle


def _is_valid_port(port_text: str) -> bool:
    if not port_text.isascii() or not port_text.isdigit():
        return False
    port = int(port_text)
    return 1 <= port <= 65535


def _is_allowed_loopback_host(host_header: str | None) -> bool:
    """Strictly validate HTTP Host header against loopback hosts (blocks DNS rebinding)."""
    if not host_header:
        return False
    raw = host_header.strip()
    if not raw or any(ch in raw for ch in (" ", "\t", "\r", "\n", "/", "@", "\\")):
        return False
    if raw.startswith("["):
        match = _IPV6_LOOPBACK_HOST_RE.match(raw)
        if match is None:
            return False
        port_part = match.group(1)
        return port_part is None or _is_valid_port(port_part)
    parts = raw.split(":")
    if len(parts) > 2:
        return False
    hostname = parts[0].lower()
    if hostname not in ("127.0.0.1", "localhost"):
        return False
    if len(parts) == 2 and not _is_valid_port(parts[1]):
        return False
    return True


def _is_allowed_loopback_origin(url_value: str | None) -> bool:
    """Strictly validate HTTP Origin or Referer against loopback URLs."""
    if not url_value:
        return False
    raw = url_value.strip()
    if not raw or raw.lower() == "null":
        return False
    try:
        parsed = urlsplit(raw)
    except ValueError:
        return False
    if parsed.scheme.lower() not in ("http", "https"):
        return False
    if parsed.username is not None or parsed.password is not None:
        return False
    hostname = (parsed.hostname or "").lower()
    return hostname in _LOOPBACK_HOSTS


class WebPreviewServer:
    """Localhost-hardened 60 FPS GPU HTML5 Canvas server with chunked audio & SSE hunt API."""

    def __init__(
        self,
        *,
        on_key: Callable[[str], None] | None = None,
        audio_path_getter: Callable[[], Path | None] | None = None,
        board_path: Path | None = None,
        logo_path: Path | None = None,
        data_dir: Path | None = None,
        host: str = "127.0.0.1",
        port: int = 0,
    ) -> None:
        self._host = host
        self._port = port
        self._on_key = on_key
        self._audio_path_getter = audio_path_getter
        self._board_path = board_path or DEFAULT_CONTEST_BOARD
        self._logo_path = logo_path or DEFAULT_LOGO
        self._csrf_token: str = secrets.token_urlsafe(32)
        self._store = LibraryStore(
            data_dir=data_dir,
            default_board_path=self._board_path,
            default_logo_path=self._logo_path,
            toys_board_path=TOYS_BOARD_PATH,
        )
        self._lock = threading.Lock()
        self._runner = HuntRunner(
            store=self._store,
            board_path=self._board_path,
            logo_path=self._logo_path,
            toys_board_path=TOYS_BOARD_PATH,
            toys_batch_json=TOYS_BATCH_JSON,
            # Late-bound module lookups keep mock.patch.object(web_preview, ...) working cleanly.
            decode_image_fn=lambda raw, **kw: _decode_image_bgr(raw, **kw),
            save_artifacts_fn=lambda *args, **kw: save_live_run_artifacts(*args, **kw),
        )
        self._state: dict[str, object] = {}
        self._latest_jpeg: bytes = b""
        self._receipts_bytes: bytes = json.dumps(_build_receipts_bundle()).encode("utf-8")
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    # Backward-compatible attribute & method delegations for direct callers & tests
    @property
    def csrf_token(self) -> str:
        return self._csrf_token

    @property
    def _proposal_cache(self) -> Any:
        return self._runner.proposal_cache

    @property
    def _preview_lock(self) -> threading.Lock:
        return self._runner.preview_lock

    @property
    def _jobs(self) -> dict[str, _HuntJob]:
        return self._runner.jobs

    @property
    def _live_boards(self) -> dict[str, tuple[bytes, str]]:
        return self._runner.live_boards

    def _decode_board(self, raw: bytes) -> np.ndarray:
        return self._runner.decode_board(raw)

    def _prepare_logo_preview(self, board_id: str, logo_id: str) -> bool:
        return self._runner.prepare_logo_preview(board_id, logo_id)

    def _create_hunt_job(self, req: dict[str, Any]) -> _HuntJob:
        return self._runner.create_hunt_job(req)

    def _run_hunt_job(self, *args: Any, **kwargs: Any) -> None:
        self._runner.run_hunt_job(*args, **kwargs)

    @property
    def url(self) -> str:
        if self._server is None:
            return ""
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}/"

    @property
    def browser_url(self) -> str:
        """Browser-facing URL using `localhost` so YouTube embeds avoid IP-literal Error 150."""
        if self._server is None:
            return ""
        host, port = self._server.server_address[:2]
        display_host = "localhost" if host in ("127.0.0.1", "0.0.0.0") else host
        return f"http://{display_host}:{port}/"

    def _current_audio_path(self) -> Path | None:
        if self._audio_path_getter is not None:
            p = self._audio_path_getter()
            if p is not None and p.is_file():
                return p
        return discover_local_audio()

    def update_state(self, state: dict[str, object]) -> None:
        """Update lightweight control state without encoding any PNG/JPEG frames."""
        with self._lock:
            self._state.update(state)

    def update_frame(self, image: Image.Image, state: dict[str, object] | None = None) -> None:
        """Optional fallback snapshot update (state-only updates keep 60 FPS zero-cost)."""
        buf = io.BytesIO()
        image.convert("RGB").save(buf, format="JPEG", quality=86, optimize=False)
        raw = buf.getvalue()
        with self._lock:
            self._latest_jpeg = raw
            if state is not None:
                self._state.update(state)

    def start(self, *, open_browser: bool = True) -> str:
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def _send_bytes(
                self,
                body: bytes,
                ctype: str,
                *,
                status: HTTPStatus = HTTPStatus.OK,
                cache: str = "no-store",
                extra_headers: dict[str, str] | None = None,
            ) -> None:
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", cache)
                self.send_header("X-Content-Type-Options", "nosniff")
                if extra_headers:
                    for hk, hv in extra_headers.items():
                        self.send_header(hk, hv)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _send_json(
                self,
                payload: dict[str, Any],
                *,
                status: HTTPStatus = HTTPStatus.OK,
                cache: str = "no-store",
            ) -> None:
                self._send_bytes(
                    json.dumps(payload).encode("utf-8"),
                    "application/json",
                    status=status,
                    cache=cache,
                )

            def _check_security(self, *, require_csrf: bool) -> bool:
                if not _is_allowed_loopback_host(self.headers.get("Host")):
                    self._send_json(
                        {"ok": False, "error": "Forbidden: invalid Host header."},
                        status=HTTPStatus.FORBIDDEN,
                    )
                    return False
                origin = self.headers.get("Origin")
                if origin is not None and not _is_allowed_loopback_origin(origin):
                    self._send_json(
                        {"ok": False, "error": "Forbidden: invalid Origin header."},
                        status=HTTPStatus.FORBIDDEN,
                    )
                    return False
                referer = self.headers.get("Referer")
                if referer is not None and referer.strip() and not _is_allowed_loopback_origin(referer):
                    self._send_json(
                        {"ok": False, "error": "Forbidden: invalid Referer header."},
                        status=HTTPStatus.FORBIDDEN,
                    )
                    return False
                if require_csrf:
                    provided = (self.headers.get("X-Jev-CSRF") or "").strip()
                    if not provided or not hmac.compare_digest(provided, parent._csrf_token):
                        self._send_json(
                            {"ok": False, "error": "Forbidden: missing or invalid X-Jev-CSRF token."},
                            status=HTTPStatus.FORBIDDEN,
                        )
                        return False
                return True

            def _read_body(self, *, max_bytes: int = MAX_UPLOAD_BYTES) -> bytes | None:
                raw_cl = self.headers.get("Content-Length")
                if raw_cl is None or not raw_cl.strip():
                    self._send_json(
                        {"ok": False, "error": "Missing Content-Length header."},
                        status=HTTPStatus.BAD_REQUEST,
                    )
                    return None
                stripped = raw_cl.strip()
                if not stripped.isascii() or not stripped.isdigit():
                    self._send_json(
                        {"ok": False, "error": "Invalid Content-Length header."},
                        status=HTTPStatus.BAD_REQUEST,
                    )
                    return None
                length = int(stripped)
                if length > max_bytes or length > MAX_UPLOAD_BYTES:
                    self._send_json(
                        {"ok": False, "error": "Request body exceeds maximum allowed size."},
                        status=HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                    )
                    return None
                return self.rfile.read(length) if length > 0 else b""

            def _serve_audio(self) -> None:
                ap = parent._current_audio_path()
                if ap is None or not ap.is_file():
                    self.send_response(HTTPStatus.NOT_FOUND)
                    self.send_header("X-Content-Type-Options", "nosniff")
                    self.end_headers()
                    return
                try:
                    total_size = ap.stat().st_size
                except OSError:
                    self.send_response(HTTPStatus.NOT_FOUND)
                    self.send_header("X-Content-Type-Options", "nosniff")
                    self.end_headers()
                    return
                ctype = (
                    "audio/wav"
                    if ap.suffix.lower() == ".wav"
                    else (mimetypes.guess_type(str(ap))[0] or "audio/wav")
                )
                range_hdr = self.headers.get("Range")
                try:
                    byte_range = parse_http_byte_range(range_hdr, total_size)
                except ValueError:
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header("Content-Range", f"bytes */{total_size}")
                    self.send_header("X-Content-Type-Options", "nosniff")
                    self.end_headers()
                    return

                if byte_range is not None:
                    start, end = byte_range
                    self.send_response(HTTPStatus.PARTIAL_CONTENT)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Range", f"bytes {start}-{end}/{total_size}")
                    self.send_header("Content-Length", str(end - start + 1))
                    self.send_header("X-Content-Type-Options", "nosniff")
                    self.end_headers()
                else:
                    start, end = 0, total_size - 1
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Length", str(total_size))
                    self.send_header("X-Content-Type-Options", "nosniff")
                    self.end_headers()

                with contextlib.suppress(BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                    for chunk in iter_file_range(ap, start, end):
                        self.wfile.write(chunk)

            def _stream_sse_job(self, job: _HuntJob) -> None:
                """Stream Server-Sent Events (`text/event-stream`) from `job` until complete or cancelled."""
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("X-Accel-Buffering", "no")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                cursor = 0
                try:
                    while True:
                        with job.cond:
                            while cursor >= len(job.events) and not job.done:
                                job.cond.wait(timeout=1.0)
                            batch = job.events[cursor:]
                            cursor = len(job.events)
                            is_done = job.done
                        for ev in batch:
                            chunk = f"data: {json.dumps(ev)}\n\n".encode()
                            self.wfile.write(chunk)
                            self.wfile.flush()
                        if is_done and cursor >= len(job.events):
                            break
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                    job.cancel()
                    return

            def do_GET(self) -> None:
                if not self._check_security(require_csrf=False):
                    return
                path = self.path.split("?", 1)[0]
                if path in ("/", "/index.html"):
                    html_bytes = _render_html_page(parent._csrf_token).encode("utf-8")
                    self._send_bytes(
                        html_bytes,
                        "text/html; charset=utf-8",
                        extra_headers={"Content-Security-Policy": STUDIO_CSP},
                    )
                elif path.startswith("/api/search/events/"):
                    job_id = path.rsplit("/", 1)[-1].strip()
                    job = parent._runner.get_job(job_id)
                    if job is None:
                        self.send_response(HTTPStatus.NOT_FOUND)
                        self.send_header("X-Content-Type-Options", "nosniff")
                        self.end_headers()
                        return
                    self._stream_sse_job(job)
                elif path == "/api/board":
                    if parent._board_path.is_file():
                        self._send_bytes(
                            parent._board_path.read_bytes(),
                            "image/jpeg",
                            cache="public, max-age=3600",
                        )
                    else:
                        self.send_response(HTTPStatus.NOT_FOUND)
                        self.end_headers()
                elif path == "/api/logo":
                    if parent._logo_path.is_file():
                        self._send_bytes(
                            parent._logo_path.read_bytes(),
                            "image/png",
                            cache="public, max-age=3600",
                        )
                    else:
                        self.send_response(HTTPStatus.NOT_FOUND)
                        self.end_headers()
                elif path == "/api/receipts":
                    self._send_bytes(parent._receipts_bytes, "application/json", cache="public, max-age=60")
                elif path in ("/api/audio", "/audio"):
                    self._serve_audio()
                elif path == "/api/live-board":
                    q_str = self.path.split("?", 1)[1] if "?" in self.path else ""
                    qs = parse_qs(q_str)
                    req_job = (qs.get("job") or [""])[0].strip()
                    resolved_live = parent._runner.get_live_board(req_job)
                    if resolved_live is None:
                        self.send_response(HTTPStatus.NOT_FOUND)
                        self.send_header("X-Content-Type-Options", "nosniff")
                        self.end_headers()
                        return
                    self._send_bytes(resolved_live[0], resolved_live[1])
                elif path == "/api/preset-board/toys":
                    if TOYS_BOARD_PATH.is_file():
                        self._send_bytes(
                            TOYS_BOARD_PATH.read_bytes(),
                            "image/jpeg",
                            cache="public, max-age=3600",
                        )
                    else:
                        self.send_response(HTTPStatus.NOT_FOUND)
                        self.end_headers()
                elif path == "/frame.jpg":
                    with parent._lock:
                        body = parent._latest_jpeg
                    if not body:
                        self.send_response(HTTPStatus.NO_CONTENT)
                        self.end_headers()
                        return
                    self._send_bytes(body, "image/jpeg")
                elif path == "/favicon.ico":
                    self.send_response(HTTPStatus.NO_CONTENT)
                    self.end_headers()
                elif path == "/api/library":
                    snap = parent._store.get_snapshot()
                    self._send_json(snap)
                elif path.startswith("/api/library/thumb/"):
                    rest = path[len("/api/library/thumb/") :].strip("/")
                    if "/" not in rest:
                        self.send_response(HTTPStatus.NOT_FOUND)
                        self.end_headers()
                        return
                    kind, raw_id = rest.split("/", 1)
                    thumb = parent._store.resolve_thumbnail_bytes(kind.strip(), unquote(raw_id).strip())
                    if thumb is None:
                        self.send_response(HTTPStatus.NOT_FOUND)
                        self.end_headers()
                        return
                    self._send_bytes(thumb[0], thumb[1], cache="public, max-age=3600")
                elif path.startswith("/api/library/image/board/"):
                    item_id = unquote(path[len("/api/library/image/board/") :]).strip()
                    resolved = parent._store.resolve_board_bytes(item_id)
                    if resolved is None:
                        self.send_response(HTTPStatus.NOT_FOUND)
                        self.end_headers()
                        return
                    self._send_bytes(resolved[0], resolved[2], cache="public, max-age=3600")
                elif path.startswith("/api/library/image/logo/"):
                    item_id = unquote(path[len("/api/library/image/logo/") :]).strip()
                    resolved = parent._store.resolve_logo_bytes(item_id)
                    if resolved is None:
                        self.send_response(HTTPStatus.NOT_FOUND)
                        self.end_headers()
                        return
                    self._send_bytes(resolved[0], resolved[2], cache="public, max-age=3600")
                elif path.startswith("/api/runs/"):
                    rest = path[len("/api/runs/") :].strip("/")
                    if rest.endswith("/board"):
                        run_id = unquote(rest[: -len("/board")]).strip()
                        rb = parent._store.get_run_board(run_id)
                        if rb is None:
                            self.send_response(HTTPStatus.NOT_FOUND)
                            self.end_headers()
                            return
                        self._send_bytes(rb[0], rb[1], cache="public, max-age=3600")
                    elif rest.endswith("/replay"):
                        run_id = unquote(rest[: -len("/replay")]).strip()
                        replay_bytes = parent._store.get_run_replay_html(run_id)
                        if replay_bytes is None:
                            self.send_response(HTTPStatus.NOT_FOUND)
                            self.end_headers()
                            return
                        self._send_bytes(
                            replay_bytes,
                            "text/html; charset=utf-8",
                            extra_headers={"Referrer-Policy": "no-referrer"},
                        )
                    else:
                        run_id = unquote(rest).strip()
                        rec = parent._store.get_run(run_id)
                        if rec is None:
                            self._send_json(
                                {"ok": False, "error": "Saved run not found."},
                                status=HTTPStatus.NOT_FOUND,
                            )
                            return
                        self._send_json({"ok": True, **rec})
                elif path == "/api/state":
                    with parent._lock:
                        st = dict(parent._state)
                    st["has_local_audio"] = parent._current_audio_path() is not None
                    st["has_env_key"] = bool(os.environ.get("TYPESAFE_API_KEY", "").strip())
                    st.update(parent._store.saved_key_summary())
                    st["has_toys_batch"] = _has_toys_batch_assets()
                    st["has_terminal_host"] = parent._on_key is not None
                    self._send_json(st)
                else:
                    self.send_response(HTTPStatus.NOT_FOUND)
                    self.end_headers()

            def do_DELETE(self) -> None:
                if not self._check_security(require_csrf=True):
                    return
                self._send_json(
                    {"ok": False, "error": "Method not allowed."},
                    status=HTTPStatus.METHOD_NOT_ALLOWED,
                )

            def do_POST(self) -> None:
                if not self._check_security(require_csrf=True):
                    return
                path = self.path.split("?", 1)[0]

                if path == "/api/key":
                    raw = self._read_body(max_bytes=_MAX_CONTROL_BYTES)
                    if raw is None:
                        return
                    try:
                        payload = json.loads(raw.decode("utf-8")) if raw else {}
                        key = str(payload.get("key", "")) if isinstance(payload, dict) else ""
                    except (json.JSONDecodeError, UnicodeDecodeError, AttributeError):
                        key = ""
                    if key:
                        scene_map = {"0": "title", "1": "auto", "2": "rank", "3": "absent", "4": "pure", "5": "exam"}
                        with parent._lock:
                            if key in scene_map:
                                parent._state["scene"] = scene_map[key]
                            elif key == "m":
                                parent._state["muted"] = not bool(parent._state.get("muted", False))
                            elif key == "space":
                                parent._state["paused"] = not bool(parent._state.get("paused", False))
                        if parent._on_key is not None:
                            parent._on_key(key)
                    self._send_json({"ok": True})
                    return

                if path == "/api/search/prepare":
                    raw = self._read_body(max_bytes=_MAX_CONTROL_BYTES)
                    if raw is None:
                        return
                    prep_resp: dict[str, Any] = {"ready": False}
                    with contextlib.suppress(OSError, ValueError, RuntimeError, cv2.error, json.JSONDecodeError):
                        req = json.loads(raw.decode("utf-8")) if raw else {}
                        if isinstance(req, dict):
                            prep_resp = parent._runner.schedule_logo_preview(
                                str(req.get("board_id") or ""),
                                str(req.get("logo_id") or ""),
                                where=str(req.get("where") or ""),
                                mode=str(req.get("mode") or "logo"),
                                cancel=bool(req.get("cancel", False)),
                            )
                    self._send_json(prep_resp)
                    return

                if path == "/api/search/cancel":
                    raw = self._read_body(max_bytes=_MAX_CONTROL_BYTES)
                    if raw is None:
                        return
                    req_job_id = ""
                    with contextlib.suppress(json.JSONDecodeError, UnicodeDecodeError, AttributeError):
                        req = json.loads(raw.decode("utf-8")) if raw else {}
                        if isinstance(req, dict):
                            req_job_id = str(req.get("job_id") or "").strip()
                    cancelled, target_id = parent._runner.cancel_job(req_job_id or None)
                    self._send_json({"ok": True, "cancelled": cancelled, "job_id": target_id})
                    return

                if path in ("/api/search/start", "/api/search/stream"):
                    raw = self._read_body(max_bytes=MAX_UPLOAD_BYTES)
                    if raw is None:
                        return
                    secret_for_scrub = ""
                    try:
                        req = json.loads(raw.decode("utf-8")) if raw else {}
                        if not isinstance(req, dict):
                            raise TypeError("Expected JSON object.")
                        secret_for_scrub = str(req.get("api_key") or "").strip()
                        job = parent._create_hunt_job(req)
                    except (
                        OSError,
                        RuntimeError,
                        ValueError,
                        TypeError,
                        KeyError,
                        cv2.error,
                        json.JSONDecodeError,
                        UnicodeDecodeError,
                    ) as exc:
                        self._send_json(
                            {"ok": False, "error": scrub_error_message(exc, secret_for_scrub)},
                            status=HTTPStatus.BAD_REQUEST,
                        )
                        return
                    if path == "/api/search/stream":
                        self._stream_sse_job(job)
                    else:
                        resp_body: dict[str, Any] = {
                            "ok": True,
                            "job_id": job.job_id,
                            "stream_url": f"/api/search/events/{job.job_id}",
                        }
                        if job.has_live_board:
                            resp_body["board_url"] = f"/api/live-board?job={job.job_id}"
                        self._send_json(resp_body)
                    return

                if path in (
                    "/api/library/boards",
                    "/api/library/boards/select",
                    "/api/library/boards/delete",
                    "/api/library/logos",
                    "/api/library/logos/select",
                    "/api/library/logos/delete",
                    "/api/library/find-ref/select",
                    "/api/library/find-all-refs/set",
                    "/api/library/restore-defaults",
                    "/api/saved-key",
                    "/api/saved-key/delete",
                    "/api/runs/delete",
                ):
                    raw = self._read_body(max_bytes=MAX_UPLOAD_BYTES)
                    if raw is None:
                        return
                    secret_for_scrub = ""
                    try:
                        req = json.loads(raw.decode("utf-8")) if raw else {}
                        if not isinstance(req, dict):
                            raise TypeError("Expected JSON object.")
                        secret_for_scrub = str(req.get("api_key") or "").strip()
                        resp: dict[str, Any] = {"ok": True}
                        if path == "/api/library/boards":
                            du = str(req.get("data_url") or "").strip()
                            if not du:
                                raise ValueError("Missing image payload.")
                            raw_img, ext, _ctype = _decode_data_url_bytes(du, ".jpg")
                            parent._decode_board(raw_img)
                            select_board = parse_strict_bool(req.get("select"), field="select", default=True)
                            resp["item"] = parent._store.add_board(
                                str(req.get("name") or "image"),
                                raw_img,
                                ext,
                                select=select_board,
                            )
                        elif path == "/api/library/boards/select":
                            raw_sgen = req.get("selection_gen")
                            if raw_sgen is not None and (
                                isinstance(raw_sgen, bool) or not isinstance(raw_sgen, int)
                            ):
                                raise ValueError("Invalid selection_gen: expected integer.")
                            parent._store.select_board(
                                str(req.get("id") or "").strip(),
                                client_id=str(req.get("client_id") or "").strip()[:64],
                                selection_gen=int(raw_sgen) if raw_sgen is not None else None,
                            )
                        elif path == "/api/library/boards/delete":
                            parent._store.remove_board(str(req.get("id") or "").strip())
                        elif path == "/api/library/logos":
                            du = str(req.get("data_url") or "").strip()
                            if not du:
                                raise ValueError("Missing logo image payload.")
                            raw_img, ext, _ctype = _decode_data_url_bytes(du, ".png")
                            _decode_image_bgr(raw_img)
                            add_mode = str(req.get("mode") or "logo").strip().lower()
                            resp["item"] = parent._store.add_logo(
                                str(req.get("name") or "logo"),
                                raw_img,
                                ext,
                                mode=add_mode,
                            )
                        elif path == "/api/library/logos/select":
                            parent._store.select_logo(str(req.get("id") or "").strip())
                        elif path == "/api/library/logos/delete":
                            parent._store.remove_logo(str(req.get("id") or "").strip())
                        elif path == "/api/library/find-ref/select":
                            parent._store.select_find_ref(str(req.get("id") or "").strip())
                        elif path == "/api/library/find-all-refs/set":
                            raw_ids = req.get("ids")
                            if raw_ids is None:
                                ids_list: list[str] = []
                            elif isinstance(raw_ids, list):
                                ids_list = [str(item or "").strip() for item in raw_ids]
                            else:
                                raise TypeError("Expected 'ids' to be a list of target image IDs.")
                            parent._store.set_find_all_refs(ids_list)
                        elif path == "/api/library/restore-defaults":
                            parent._store.restore_defaults(str(req.get("kind") or "all").strip())
                        elif path == "/api/saved-key":
                            if not parent._store.save_api_key(str(req.get("api_key") or "")):
                                raise ValueError("API key cannot be empty.")
                        elif path == "/api/saved-key/delete":
                            parent._store.delete_api_key()
                        elif path == "/api/runs/delete":
                            parent._store.delete_run(str(req.get("id") or "").strip())
                        resp["library"] = parent._store.get_snapshot()
                        self._send_json(resp)
                    except (
                        OSError,
                        RuntimeError,
                        ValueError,
                        TypeError,
                        KeyError,
                        cv2.error,
                        json.JSONDecodeError,
                        UnicodeDecodeError,
                    ) as exc:
                        self._send_json(
                            {"ok": False, "error": scrub_error_message(exc, secret_for_scrub)},
                            status=HTTPStatus.BAD_REQUEST,
                        )
                    return

                if path == "/api/search":
                    raw = self._read_body(max_bytes=MAX_UPLOAD_BYTES)
                    if raw is None:
                        return
                    secret_for_scrub = ""
                    try:
                        req = json.loads(raw.decode("utf-8"))
                        if not isinstance(req, dict):
                            raise TypeError("Expected JSON object.")
                        raw_mode_val = req.get("mode")
                        raw_mode = str(raw_mode_val).strip().lower() if raw_mode_val is not None else ""
                        offline_req = (
                            parse_strict_bool(req.get("offline"), field="offline") or raw_mode == "offline"
                        )
                        demo_req = parse_strict_bool(req.get("demo"), field="demo") or raw_mode == "demo"
                        if demo_req:
                            raise ValueError(
                                "Demo playback is only supported on /api/search/start or /api/search/stream."
                            )
                        board_du = str(req.get("board_data_url") or "")
                        logo_du = req.get("logo_data_url")
                        prompt = str(req.get("prompt") or req.get("query") or "").strip()
                        if offline_req:
                            if raw_mode not in ("", "logo", "offline"):
                                raise ValueError(
                                    f"Offline mode only supports Logo Match (got mode={raw_mode!r})."
                                )
                            if not board_du:
                                raise ValueError("Missing scene image.")
                            if not logo_du:
                                raise ValueError(
                                    "Offline mode requires a target logo image; live text search cannot run offline."
                                )
                            if prompt:
                                raise ValueError("Offline logo match does not support text prompt or --where filters.")
                            from jev_finder import finder

                            raw_board, board_ext, ctype = _decode_data_url_bytes(board_du, ".jpg")
                            raw_logo, logo_ext, _ = _decode_data_url_bytes(str(logo_du), ".png")
                            board_bgr = _decode_image_bgr(raw_board, suffix=board_ext)
                            logo_bgr = _decode_image_bgr(raw_logo, suffix=logo_ext)
                            result = finder.find(board_bgr, logo_bgr, key=None)
                            parent._runner.set_latest_live_board(raw_board, ctype)
                            self._send_json({"ok": True, "result": result, "saved_dir": ""})
                            return

                        if raw_mode and raw_mode not in ("logo", "find", "find_all"):
                            raise ValueError(
                                f"Unsupported search mode {raw_mode!r}. Expected 'logo', 'find', or 'find_all'."
                            )
                        if raw_mode == "logo" and not logo_du:
                            raise ValueError("Logo mode requires a target logo image.")
                        if raw_mode in ("find", "find_all") and logo_du:
                            raise ValueError("Cannot combine logo_data_url with find mode.")

                        secret_for_scrub = str(req.get("api_key") or "").strip()
                        api_key = secret_for_scrub or os.environ.get("TYPESAFE_API_KEY", "").strip()
                        if not board_du:
                            raise ValueError("Missing scene image.")
                        if not api_key:
                            raise ValueError("TYPESAFE_API_KEY required (enter in box or set env var).")
                        with tempfile.TemporaryDirectory(prefix="jev_web_") as td:
                            tdir = Path(td)
                            bp = _decode_data_url(board_du, ".jpg", tdir, "board")
                            lp = _decode_data_url(str(logo_du), ".png", tdir, "logo") if logo_du else None
                            payload, result = run_live_search(
                                bp,
                                lp,
                                api_key,
                                where=(prompt or None) if lp is not None else None,
                                find_query=(prompt or None) if lp is None else None,
                                save_artifacts=True,
                            )
                            raw_board = bp.read_bytes()
                            ctype = mimetypes.guess_type(str(bp))[0] or "image/jpeg"
                            parent._runner.set_latest_live_board(raw_board, ctype)
                        saved = next(
                            (n.split("::", 1)[1].strip() for n in payload.extra_notes if n.startswith("SAVED")),
                            "",
                        )
                        self._send_json({"ok": True, "result": result, "saved_dir": saved})
                    except (
                        OSError,
                        RuntimeError,
                        ValueError,
                        TypeError,
                        KeyError,
                        cv2.error,
                        json.JSONDecodeError,
                        UnicodeDecodeError,
                    ) as exc:
                        # Scrubbed error only: NEVER echo raw tracebacks, filesystem paths, or secrets!
                        self._send_json(
                            {
                                "ok": False,
                                "error": scrub_error_message(
                                    exc,
                                    secret_for_scrub,
                                    fallback="Live search failed.",
                                ),
                            },
                            status=HTTPStatus.BAD_REQUEST,
                        )
                    return

                self.send_response(HTTPStatus.NOT_FOUND)
                self.end_headers()

        self._server = ThreadingHTTPServer((self._host, self._port), _Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        url = self.url
        if open_browser:
            with contextlib.suppress(OSError, webbrowser.Error):
                webbrowser.open(self.browser_url, new=2)
        return url

    def stop(self) -> None:
        self._runner.stop()
        if self._server is not None:
            try:
                self._server.shutdown()
                self._server.server_close()
            finally:
                self._server = None
                self._thread = None
