"""Frameless interactive 60fps local browser mirror (--web / --browser).

Serves the exact same 1280x720 HD compositor frames over a localhost-only
127.0.0.1 HTTP server with real-time keyboard control forwarding into the
running launcher session (zero external dependencies, stdlib http.server only).
"""

from __future__ import annotations

import contextlib
import io
import json
import threading
import webbrowser
from collections.abc import Callable
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from PIL import Image

_HTML_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>JEV // HYPERVISUAL LAUNCHER</title>
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    width: 100%; height: 100%; overflow: hidden;
    background: #05060A; color: #EAF0F8;
    font-family: "Cascadia Mono", Consolas, ui-monospace, monospace;
    display: flex; flex-direction: column; align-items: center; justify-content: center;
  }
  #stage {
    position: relative;
    width: min(100vw, calc(100vh * 16 / 9));
    height: min(100vh, calc(100vw * 9 / 16));
    box-shadow: 0 0 60px rgba(255, 30, 138, 0.22), 0 0 1px rgba(234, 240, 248, 0.35);
    border: 1px solid rgba(255, 30, 138, 0.38);
    background: #05060A;
  }
  #frame {
    width: 100%; height: 100%; display: block; object-fit: contain;
    image-rendering: auto;
  }
  #hud {
    position: fixed; bottom: 10px; right: 14px;
    font-size: 11px; letter-spacing: 0.06em;
    background: rgba(5, 6, 10, 0.82);
    border: 1px solid rgba(125, 249, 255, 0.35);
    padding: 5px 10px; color: #7DF9FF;
    backdrop-filter: blur(8px);
  }
  #hud button {
    background: #141824; color: #EAF0F8; border: 1px solid rgba(255, 30, 138, 0.6);
    padding: 2px 7px; margin-left: 6px; cursor: pointer;
    font: inherit; font-size: 10px;
  }
  #hud button:hover { background: #FF1E8A; color: #05060A; }
</style>
</head>
<body>
  <div id="stage">
    <img id="frame" src="/frame.jpg" alt="JEV HD Launcher Frame" />
  </div>
  <div id="hud">
    <span>JEV HD CANVAS · KEYS ACTIVE</span>
    <button onclick="sendKey('1')">1:SEMANTIC</button>
    <button onclick="sendKey('left')">&lt;-</button>
    <button onclick="sendKey('right')">-&gt;</button>
    <button onclick="sendKey('2')">2:AUTO</button>
    <button onclick="sendKey('4')">4:VETO</button>
    <button onclick="sendKey('m')">M:MUTE</button>
    <button onclick="sendKey('q')">Q:QUIT</button>
  </div>
<script>
  const img = document.getElementById('frame');
  let inflight = false;
  function poll() {
    if (inflight) return;
    inflight = true;
    const next = new Image();
    next.onload = () => { img.src = next.src; inflight = false; };
    next.onerror = () => { inflight = false; };
    next.src = '/frame.jpg?t=' + Date.now();
  }
  setInterval(poll, 80);

  async function sendKey(k) {
    try {
      await fetch('/api/key', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({key: k})
      });
    } catch (_) {}
  }

  window.addEventListener('keydown', (ev) => {
    const map = {
      'ArrowLeft': 'left',
      'ArrowRight': 'right',
      'Enter': 'enter',
      ' ': 'space',
      'Tab': 'tab',
      'Escape': 'q',
    };
    const k = map[ev.key] || (ev.key.length === 1 ? ev.key.toLowerCase() : null);
    if (k) {
      ev.preventDefault();
      sendKey(k);
    }
  });
</script>
</body>
</html>
"""


class WebPreviewServer:
    """Localhost-only interactive HD browser mirror for terminals without Sixel/Kitty."""

    def __init__(
        self,
        *,
        on_key: Callable[[str], None] | None = None,
        host: str = "127.0.0.1",
        port: int = 0,
    ) -> None:
        self._host = host
        self._port = port
        self._on_key = on_key
        self._lock = threading.Lock()
        self._latest_jpeg: bytes = b""
        self._state: dict[str, object] = {}
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        if self._server is None:
            return ""
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}/"

    def update_frame(self, image: Image.Image, state: dict[str, object] | None = None) -> None:
        buf = io.BytesIO()
        image.convert("RGB").save(buf, format="JPEG", quality=92, optimize=False)
        raw = buf.getvalue()
        with self._lock:
            self._latest_jpeg = raw
            if state is not None:
                self._state = dict(state)

    def start(self, *, open_browser: bool = True) -> str:
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args) -> None:
                return  # Keep terminal spotless

            def do_GET(self) -> None:
                path = self.path.split("?", 1)[0]
                if path in ("/", "/index.html"):
                    body = _HTML_PAGE.encode("utf-8")
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif path == "/frame.jpg":
                    with parent._lock:
                        body = parent._latest_jpeg
                    if not body:
                        self.send_response(HTTPStatus.NO_CONTENT)
                        self.end_headers()
                        return
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif path == "/api/state":
                    with parent._lock:
                        body = json.dumps(parent._state).encode("utf-8")
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(HTTPStatus.NOT_FOUND)
                    self.end_headers()

            def do_POST(self) -> None:
                if self.path != "/api/key":
                    self.send_response(HTTPStatus.NOT_FOUND)
                    self.end_headers()
                    return
                length = int(self.headers.get("Content-Length", "0") or "0")
                raw = self.rfile.read(min(length, 1024))
                try:
                    data = json.loads(raw.decode("utf-8"))
                    key = str(data.get("key", ""))
                except (UnicodeDecodeError, json.JSONDecodeError, ValueError, AttributeError):
                    key = ""
                if key and parent._on_key is not None:
                    parent._on_key(key)
                resp = b'{"ok":true}'
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

        self._server = ThreadingHTTPServer((self._host, self._port), _Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        url = self.url
        if open_browser:
            with contextlib.suppress(OSError, webbrowser.Error):
                webbrowser.open(url, new=2)
        return url

    def stop(self) -> None:
        if self._server is not None:
            try:
                self._server.shutdown()
                self._server.server_close()
            finally:
                self._server = None
                self._thread = None
