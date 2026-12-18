"""Comprehensive offline stdlib unittest suite for launch.py and tui/**."""

from __future__ import annotations

import base64
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
import urllib.request
import wave
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from jev_finder import launch
from jev_finder.tui.app import AppConfig, LauncherApp
from jev_finder.tui.audio import (
    DEFAULT_YOUTUBE_ID,
    AudioEngine,
    discover_local_audio,
    load_wav_pcm,
)
from jev_finder.tui.compositor import HDCompositor
from jev_finder.tui.engine import (
    AUTO_JSON,
    RANK_JSON,
    SceneLibrary,
    clean_user_path,
    payload_from_live_result,
    resolve_byo_api_key,
    run_live_search,
)
from jev_finder.tui.renderer import (
    SYNC_END,
    SYNC_START,
    TerminalDisplay,
    detect_renderer,
    encode_braille,
    encode_kitty,
    encode_sixel,
    render_text_console,
)
from jev_finder.tui.shaders import (
    LiveGlitchBackdrop,
    cubic_bezier_y,
    ease_expo_out,
    render_glitch_wipe_transition,
    spring_step,
)
from jev_finder.tui.web_preview import WebPreviewServer, _decode_image_bgr


def _make_sample_wav_bytes(*, sample_rate: int = 16000, duration_s: float = 0.25) -> bytes:
    """Create a tiny deterministic 16-bit PCM stereo WAV fixture strictly for unit testing."""
    n = int(sample_rate * duration_s)
    t = np.arange(n, dtype=np.float32) / float(sample_rate)
    tone = (0.4 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    stereo = np.stack([tone, tone], axis=1)
    pcm16 = (stereo * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


class TestLauncherTui(unittest.TestCase):
    def setUp(self) -> None:
        self._data_tmp = tempfile.TemporaryDirectory(prefix="jev_tui_data_")
        self._env_patch = mock.patch.dict(os.environ, {"TYPESAFE_LOGO_FINDER_DATA_DIR": self._data_tmp.name})
        self._env_patch.start()
        self.addCleanup(self._env_patch.stop)
        self.addCleanup(self._data_tmp.cleanup)

    def _fetch_csrf(self, base_url: str) -> str:
        with urllib.request.urlopen(base_url, timeout=3) as resp:
            html = resp.read().decode("utf-8")
        m_meta = re.search(r'<meta name="jev-csrf" content="([^"]+)"', html)
        self.assertIsNotNone(m_meta, "Expected <meta name=\"jev-csrf\"> in GET / HTML")
        assert m_meta is not None
        token = m_meta.group(1)
        self.assertIn(f'window.__JEV_CSRF__ = "{token}"', html)
        return token

    def _json_post_req(
        self,
        base_url: str,
        path: str,
        payload: dict[str, object],
        *,
        csrf: str,
    ) -> urllib.request.Request:
        return urllib.request.Request(
            base_url + path.lstrip("/"),
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "X-Jev-CSRF": csrf},
            method="POST",
        )

    # -----------------------------------------------------------------------
    # 1. Real Receipt Data Binding (Zero Hardcoded Placeholder Telemetry)
    # -----------------------------------------------------------------------
    def test_scene_library_binds_real_tracked_receipts(self) -> None:
        lib = SceneLibrary.load()
        self.assertEqual(set(lib.scenes.keys()), {"title", "auto", "rank", "absent", "pure", "exam"})

        auto_raw = json.loads(AUTO_JSON.read_text(encoding="utf-8"))
        auto = lib.scenes["auto"]
        self.assertEqual(auto.status, "found")
        self.assertEqual(list(auto.selected_box or ()), auto_raw["box_xywh"])
        self.assertEqual(auto.input_tokens, auto_raw["metrics"]["input_tokens"])
        self.assertAlmostEqual(auto.search_ms, auto_raw["search_ms"], places=2)
        self.assertEqual(auto.exit_code, 0)

        rank_raw = json.loads(RANK_JSON.read_text(encoding="utf-8"))
        rank = lib.scenes["rank"]
        self.assertEqual(rank.status, "found")
        self.assertEqual(rank.input_tokens, rank_raw["metrics"]["input_tokens"])
        self.assertAlmostEqual(rank.stroke_px, rank_raw["screen"][0]["stroke_distance"], delta=0.02)

        absent = lib.scenes["absent"]
        self.assertEqual(absent.status, "uncertain")
        self.assertIsNone(absent.selected_box)
        self.assertEqual(absent.exit_code, 2)
        self.assertEqual(len(absent.candidates), 4)

        pure = lib.scenes["pure"]
        self.assertEqual(pure.status, "found")
        self.assertEqual(pure.requests, 13)

    # -----------------------------------------------------------------------
    # 2. Real-Time Living Procedural Animation (Zero Static Backgrounds!)
    # -----------------------------------------------------------------------
    def test_live_glitch_backdrop_animates_across_time(self) -> None:
        src = Image.new("RGB", (320, 180), (6, 6, 10))
        arr = np.asarray(src, dtype=np.uint8).copy()
        arr[20:160:12, 20:300:12] = (255, 30, 138)
        src = Image.fromarray(arr, mode="RGB")

        shader = LiveGlitchBackdrop(src, 320, 180, seed=2007)
        f0 = np.asarray(shader.render(0.0).convert("RGB"), dtype=np.int16)
        f1 = np.asarray(shader.render(0.85).convert("RGB"), dtype=np.int16)
        f2 = np.asarray(shader.render(1.70).convert("RGB"), dtype=np.int16)

        self.assertGreater(int(np.abs(f1 - f0).sum()), 50_000)
        self.assertGreater(int(np.abs(f2 - f1).sum()), 50_000)

    def test_compositor_renders_all_scenes_and_transitions(self) -> None:
        lib = SceneLibrary.load()
        comp = HDCompositor(1280, 720)

        title_t0 = comp.render(replace(lib.scenes["title"], phase=0.2, progress=0.4))
        title_t1 = comp.render(replace(lib.scenes["title"], phase=1.4, progress=1.0))
        self.assertEqual(title_t0.size, (1280, 720))
        self.assertEqual(title_t1.size, (1280, 720))
        self.assertTrue(bool(np.any(np.asarray(title_t0) != np.asarray(title_t1))))

        hit_early = comp.render(replace(lib.scenes["rank"], phase=0.6, progress=0.35))
        hit_lock = comp.render(replace(lib.scenes["rank"], phase=2.0, progress=1.0))
        veto = comp.render(replace(lib.scenes["absent"], phase=3.0, progress=1.0))
        self.assertEqual(hit_early.size, (1280, 720))
        self.assertEqual(hit_lock.size, (1280, 720))
        self.assertEqual(veto.size, (1280, 720))
        self.assertTrue(bool(np.any(np.asarray(hit_early) != np.asarray(hit_lock))))

        wipe = render_glitch_wipe_transition(title_t1, hit_lock, 0.5)
        self.assertEqual(wipe.size, (1280, 720))
        self.assertTrue(bool(np.any(np.asarray(wipe) != np.asarray(title_t1))))
        self.assertTrue(bool(np.any(np.asarray(wipe) != np.asarray(hit_lock))))

    def test_compositor_renders_full_progress_sweep_without_crash(self) -> None:
        """Regression guard for Pillow x1 < x0 crash during offscreen loupe slide-in (#95)."""
        lib = SceneLibrary.load()
        comp = HDCompositor(1280, 720)
        for name in ("title", "auto", "rank", "absent", "pure", "exam"):
            base = lib.scenes[name]
            for step in range(21):
                p = step / 20.0
                frame = comp.render(replace(base, phase=step * 0.25, progress=p))
                self.assertEqual(frame.size, (1280, 720))

    def test_easing_and_spring_kinematics(self) -> None:
        self.assertEqual(ease_expo_out(0.0), 0.0)
        self.assertEqual(ease_expo_out(1.0), 1.0)
        self.assertGreater(ease_expo_out(0.5), 0.80)
        self.assertLess(ease_expo_out(0.5), 1.0)
        self.assertGreater(cubic_bezier_y(0.25), 0.25)

        val, vel = 0.0, 0.0
        for _ in range(40):
            val, vel = spring_step(val, vel, 1.0, 1.0 / 60.0)
        self.assertGreater(val, 0.90)
        self.assertLess(val, 1.05)

    # -----------------------------------------------------------------------
    # 3. Renderer Auto-Detection (NEVER Braille Mush!), Kitty/Sixel, Real-Text Console, Web App
    # -----------------------------------------------------------------------
    def test_renderer_auto_detection_never_returns_braille(self) -> None:
        # Universal default in auto mode is interactive HD browser UI + clean text console (#95)
        self.assertEqual(detect_renderer("auto", env={"WT_SESSION": "wt-guid"}, probe_tty=True), "web")
        self.assertEqual(detect_renderer("auto", env={"TERM": "dumb"}, probe_tty=False), "web")
        self.assertEqual(detect_renderer("auto", env={"KITTY_WINDOW_ID": "42"}), "web")
        with mock.patch("jev_finder.tui.renderer.probe_sixel_da1", return_value=True):
            # Even when Windows Terminal answers DA1 ;4, auto stays on web (never tiny Sixel!)
            self.assertEqual(detect_renderer("auto", env={"WT_SESSION": "wt-guid"}, probe_tty=True), "web")
            self.assertEqual(
                detect_renderer("auto", env={"WT_SESSION": "wt-guid", "JEV_TERMINAL_GRAPHICS": "1"}, probe_tty=True),
                "web",
            )
            self.assertEqual(
                detect_renderer("auto", env={"JEV_TERMINAL_GRAPHICS": "1"}, probe_tty=True),
                "sixel",
            )
        # Opt-in JEV_TERMINAL_GRAPHICS=1 preserves Kitty/Sixel auto-detection on non-WT terminals
        self.assertEqual(detect_renderer("auto", env={"KITTY_WINDOW_ID": "42", "JEV_TERMINAL_GRAPHICS": "1"}), "kitty")
        self.assertEqual(detect_renderer("auto", env={"TERM_PROGRAM": "WezTerm", "JEV_TERMINAL_GRAPHICS": "1"}), "kitty")
        self.assertEqual(detect_renderer("auto", env={"TERM": "xterm-ghostty", "JEV_TERMINAL_GRAPHICS": "1"}), "kitty")
        self.assertEqual(detect_renderer("auto", env={"TERM": "foot", "JEV_TERMINAL_GRAPHICS": "1"}), "sixel")
        # Explicit opt-in still respected
        self.assertEqual(detect_renderer("braille", env={}), "braille")
        self.assertEqual(detect_renderer("console", env={}), "console")
        self.assertEqual(detect_renderer("sixel", env={}), "sixel")
        self.assertEqual(detect_renderer("kitty", env={}), "kitty")

    def test_kitty_sixel_console_and_explicit_braille_encoders(self) -> None:
        img = Image.new("RGB", (320, 180), (6, 6, 10))
        arr = np.asarray(img, dtype=np.uint8).copy()
        arr[40:140, 80:240] = (255, 30, 138)
        arr[70:110, 120:200] = (0, 240, 255)
        img = Image.fromarray(arr, mode="RGB")

        kitty = encode_kitty(img, max_width=320, max_height=180)
        self.assertTrue(kitty.startswith(SYNC_START))
        self.assertTrue(kitty.endswith(SYNC_END))
        self.assertIn("\x1b_Ga=T,f=100", kitty)
        self.assertIn("m=0;", kitty)

        sixel = encode_sixel(img, max_width=240, max_height=138, colors=64)
        self.assertTrue(sixel.startswith(SYNC_START))
        self.assertTrue(sixel.endswith(SYNC_END))
        self.assertIn('\x1bP0;1;0q"1;1;', sixel)
        self.assertIn("#0;2;", sixel)
        self.assertIn("\x1b\\", sixel)

        console_txt = render_text_console(
            scene_title="ONE-WAVE RANK",
            step_label="STEP 3/4 · JEV LOCKS THE REAL MATCH (77% vs 6%)",
            step_caption="Jev picks the real TypeSafe mark and confirms exact box.",
            status_badge="LOCKED · EXIT 0",
            box_text="[1176, 599, 21, 30]",
            metrics_line="1 req · 3,385 tok · $0.000142 · 366.4 ms",
            candidates_lines=["  01  TARGET       77% (0.77) << LOCK"],
            audio_line="RiveR - Solo [LOCAL WAV · ON]",
            web_url="http://127.0.0.1:8765/",
            cols=108,
        )
        self.assertIn("*typesafe logo finder", console_txt)
        self.assertIn("http://127.0.0.1:8765/", console_txt)
        self.assertIn("STEP 3/4", console_txt)
        self.assertFalse(any(0x2800 <= ord(ch) <= 0x28FF for ch in console_txt))

        braille = encode_braille(img, cols=64, rows=20, header_line="JEV-1.14.0", footer_line="[Q] QUIT")
        self.assertIn("\x1b[38;2;", braille)
        self.assertNotIn("▀", braille)
        self.assertNotIn("▄", braille)
        self.assertTrue(any(0x2800 <= ord(ch) <= 0x28FF for ch in braille))

        disp = TerminalDisplay(renderer="web", probe_tty=False)
        self.assertFalse(disp.uses_pixel_protocol)
        self.assertIn("BROWSER", disp.badge)

    def test_web_preview_server_streams_frames_audio_and_youtube_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wav_path = Path(td) / "river_solo.wav"
            wav_bytes = _make_sample_wav_bytes()
            wav_path.write_bytes(wav_bytes)

            keys: list[str] = []
            srv = WebPreviewServer(
                on_key=keys.append,
                audio_path_getter=lambda: wav_path,
                port=0,
            )
            url = srv.start(open_browser=False)
            self.assertTrue(srv.browser_url.startswith("http://localhost:"), srv.browser_url)
            try:
                img = Image.new("RGB", (320, 180), (255, 30, 138))
                srv.update_frame(img, state={"scene": "title", "muted": False, "paused": False})

                with urllib.request.urlopen(url, timeout=3) as resp:
                    html = resp.read().decode("utf-8")
                    self.assertEqual(resp.status, 200)
                    self.assertIn(DEFAULT_YOUTUBE_ID, html)
                    self.assertIn("RiveR - Solo", html)
                    self.assertIn("Logo Match", html)
                    self.assertIn("Run with Jev", html)
                    self.assertIn("Run Offline Logo Match", html)
                    self.assertIn("TypeSafe Board", html)
                    self.assertIn("Toys Spread", html)
                    self.assertNotIn("Quick Fun Presets", html)
                    self.assertNotIn("WATCH LIVE HUNT (0-KEY)", html)
                    self.assertNotIn("Load Recorded Toys", html)
                    self.assertIn("Saved Runs (Replay)", html)
                    self.assertIn("jev-1.16.0", html)

                with urllib.request.urlopen(url + "api/board", timeout=3) as resp:
                    board_raw = resp.read()
                    self.assertEqual(resp.status, 200)
                    self.assertEqual(board_raw[:2], b"\xff\xd8")

                with urllib.request.urlopen(url + "api/logo", timeout=3) as resp:
                    logo_raw = resp.read()
                    self.assertEqual(resp.status, 200)
                    self.assertEqual(logo_raw[:4], b"\x89PNG")

                with urllib.request.urlopen(url + "api/receipts", timeout=3) as resp:
                    rcpts = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(resp.status, 200)
                    self.assertIn("rank", rcpts)
                    self.assertIn("absent", rcpts)

                with urllib.request.urlopen(url + "api/audio", timeout=3) as resp:
                    audio_raw = resp.read()
                    self.assertEqual(resp.status, 200)
                    self.assertEqual(resp.headers.get("Content-Type"), "audio/wav")
                    self.assertEqual(audio_raw[:4], b"RIFF")

                with urllib.request.urlopen(url + "favicon.ico", timeout=3) as resp:
                    self.assertEqual(resp.status, 204)

                with urllib.request.urlopen(url + "frame.jpg", timeout=3) as resp:
                    jpg = resp.read()
                    self.assertEqual(resp.status, 200)
                    self.assertEqual(jpg[:2], b"\xff\xd8")

                with urllib.request.urlopen(url + "api/state", timeout=3) as resp:
                    st = json.loads(resp.read().decode("utf-8"))
                    self.assertTrue(st["has_local_audio"])

                csrf = self._fetch_csrf(url)
                req = self._json_post_req(url, "/api/key", {"key": "m"}, csrf=csrf)
                with urllib.request.urlopen(req, timeout=3) as resp:
                    self.assertEqual(resp.status, 200)
                self.assertEqual(keys, ["m"])
            finally:
                srv.stop()

    def test_sse_live_hunt_stream_demo_duck_typed_events_and_key_hygiene(self) -> None:
        """Verify SSE /api/search/start + /api/search/events + /api/search/stream & zero key leaks."""
        srv = WebPreviewServer(port=0)
        url = srv.start(open_browser=False)
        try:
            csrf = self._fetch_csrf(url)
            # 1. Direct POST /api/search/stream in 0-key find_all demo mode
            demo_req = self._json_post_req(
                url,
                "/api/search/stream",
                {"demo": True, "mode": "find_all", "query": "all umbrellas", "fast": True},
                csrf=csrf,
            )
            with urllib.request.urlopen(demo_req, timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                self.assertIn("text/event-stream", resp.headers.get("Content-Type", ""))
                body = resp.read().decode("utf-8")
            events = [
                json.loads(line[6:])
                for line in body.splitlines()
                if line.startswith("data: ")
            ]
            kinds = [e["type"] for e in events]
            self.assertEqual(kinds[0], "init")
            self.assertIn("category_start", kinds)
            self.assertIn("locate_tile", kinds)
            self.assertIn("ior_mask", kinds)
            self.assertIn("refine_candidate", kinds)
            self.assertIn("causal_check", kinds)
            self.assertIn("category_done", kinds)
            self.assertEqual(kinds[-1], "complete")
            done_ev = events[-1]
            self.assertTrue(done_ev["demo"])
            self.assertEqual(done_ev["status"], "found")
            self.assertEqual(done_ev["match_count"], 5)
            self.assertEqual(len(done_ev["matches"]), 5)
            self.assertEqual(len(done_ev["categories"]), 3)
            # Multi-category 0-key demo includes an explicit absent category with count == 0
            self.assertEqual(done_ev["categories"][2]["count"], 0)
            self.assertEqual(done_ev["category_counts"][done_ev["categories"][2]["query"]], 0)

            # 2. Split POST /api/search/start -> GET /api/search/events/<id> with mocked PR #46 find_all + on_event
            from jev_finder import finder

            fake_secret = "SECRET-KEY-SHOULD-NEVER-APPEAR-999"

            def _fake_find_anything_stream(board_bgr, query, api_key, *, find_all=False, max_matches=12, on_event=None):
                self.assertTrue(find_all)
                self.assertEqual(api_key, fake_secret)
                self.assertGreater(board_bgr.shape[0], 10)
                if on_event is not None:
                    on_event({"type": "init", "mode": "find_all", "query": query, "size_wh": [1671, 941], "api_key": fake_secret})
                    on_event({"type": "ior_mask", "wave": 1, "masked_boxes": [[100, 100, 30, 30]], "round": 1, "score": 0.84})
                    on_event({"type": "causal_check", "wave": 3, "index": 0, "box_xywh": [100, 100, 30, 30], "score": 0.91, "hidden": 0.05, "causal_drop": 0.86, "accepted": True})
                return {
                    "status": "found",
                    "decision": "causal_verified_all",
                    "box_xywh": [100, 100, 30, 30],
                    "matches": [
                        {"box_xywh": [100, 100, 30, 30], "score": 0.91, "hidden": 0.05, "causal_drop": 0.86},
                        {"box_xywh": [420, 260, 28, 32], "score": 0.88, "hidden": 0.07, "causal_drop": 0.81},
                    ],
                    "metrics": {"requests": 3, "input_tokens": 4200},
                    "search_ms": 512.0,
                }

            with mock.patch.object(finder, "find_anything", new=_fake_find_anything_stream):
                start_req = self._json_post_req(
                    url,
                    "/api/search/start",
                    {
                        "demo": False,
                        "mode": "find_all",
                        "query": "all striped umbrellas",
                        "use_sample": True,
                        "api_key": fake_secret,
                    },
                    csrf=csrf,
                )
                with urllib.request.urlopen(start_req, timeout=5) as resp:
                    started = json.loads(resp.read().decode("utf-8"))
                    self.assertTrue(started["ok"])
                    self.assertIn("/api/search/events/", started["stream_url"])

                with urllib.request.urlopen(url.rstrip("/") + started["stream_url"], timeout=5) as resp:
                    self.assertIn("text/event-stream", resp.headers.get("Content-Type", ""))
                    sse_raw = resp.read().decode("utf-8")

            # Strict secret hygiene: API key MUST NEVER appear in SSE stream or /api/state!
            self.assertNotIn(fake_secret, sse_raw)
            live_events = [json.loads(ln[6:]) for ln in sse_raw.splitlines() if ln.startswith("data: ")]
            self.assertEqual(live_events[0]["type"], "init")
            self.assertNotIn("api_key", live_events[0])
            self.assertEqual(live_events[-1]["type"], "complete")
            self.assertEqual(live_events[-1]["match_count"], 2)

            with urllib.request.urlopen(url + "api/state", timeout=3) as resp:
                state_raw = resp.read().decode("utf-8")
                self.assertNotIn(fake_secret, state_raw)
                st = json.loads(state_raw)
                self.assertIn("has_env_key", st)

            # 3. CLI guard: --all without --find exits cleanly with code 1
            self.assertEqual(launch.main(["--all"]), 1)
        finally:
            srv.stop()

    def test_finding3_live_board_sync_before_start_and_stale_clear(self) -> None:
        """Ticket #55 Finding 3: /api/live-board returns HTTP 200 immediately on Hunt #1 with zero 404 race."""
        import base64
        import threading
        import urllib.error

        from jev_finder import finder

        srv = WebPreviewServer(port=0)
        url = srv.start(open_browser=False)
        release_worker = threading.Event()
        try:
            csrf = self._fetch_csrf(url)
            # Build a tiny valid PNG data URL
            buf = io.BytesIO()
            Image.new("RGB", (64, 48), (24, 160, 220)).save(buf, format="PNG")
            png_bytes = buf.getvalue()
            data_url = "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")

            def _blocking_find_anything(board_bgr, query, api_key, *, find_all=False, max_matches=12, on_event=None):
                release_worker.wait(timeout=3.0)
                return {
                    "status": "found",
                    "decision": "causal_verified",
                    "box_xywh": [10, 10, 20, 20],
                    "matches": [{"box_xywh": [10, 10, 20, 20], "score": 0.9, "hidden": 0.05, "causal_drop": 0.85}],
                    "metrics": {"requests": 2, "input_tokens": 1800},
                    "search_ms": 120.0,
                }

            with mock.patch.object(finder, "find_anything", new=_blocking_find_anything):
                start_req = self._json_post_req(
                    url,
                    "/api/search/start",
                    {
                        "demo": False,
                        "mode": "find",
                        "query": "blue tile",
                        "board_data_url": data_url,
                        "use_sample": False,
                        "api_key": "placeholder-key-finding3",
                    },
                    csrf=csrf,
                )
                with urllib.request.urlopen(start_req, timeout=5) as resp:
                    self.assertEqual(resp.status, 200)
                    started = json.loads(resp.read().decode("utf-8"))
                    self.assertTrue(started["ok"])
                    self.assertIn("board_url", started)
                    job1_id = started["job_id"]

                # BEFORE worker finishes (still blocked!), /api/live-board MUST ALREADY return HTTP 200!
                with urllib.request.urlopen(url.rstrip("/") + started["board_url"], timeout=3) as b_resp:
                    self.assertEqual(b_resp.status, 200)
                    self.assertEqual(b_resp.headers.get("Content-Type"), "image/png")
                    self.assertEqual(b_resp.read(), png_bytes)

                with urllib.request.urlopen(url + "api/live-board", timeout=3) as latest_resp:
                    self.assertEqual(latest_resp.status, 200)
                    self.assertEqual(latest_resp.read(), png_bytes)

                release_worker.set()
                with urllib.request.urlopen(url.rstrip("/") + started["stream_url"], timeout=5) as sse_resp:
                    sse_resp.read()

            # Starting a use_sample=True hunt clears stale latest _live_board_bytes (zero bleed!)
            sample_req = self._json_post_req(
                url,
                "/api/search/start",
                {"demo": True, "mode": "find_all", "use_sample": True, "fast": True},
                csrf=csrf,
            )
            with urllib.request.urlopen(sample_req, timeout=5) as resp:
                started2 = json.loads(resp.read().decode("utf-8"))
                self.assertNotIn("board_url", started2)

            with self.assertRaises(urllib.error.HTTPError) as ctx_err:
                urllib.request.urlopen(url + "api/live-board", timeout=3)
            self.assertEqual(ctx_err.exception.code, 404)

            # Job-scoped ?job=<job1_id> remains cleanly retrievable!
            with urllib.request.urlopen(url + f"api/live-board?job={job1_id}", timeout=3) as j1_resp:
                self.assertEqual(j1_resp.status, 200)
                self.assertEqual(j1_resp.read(), png_bytes)
        finally:
            release_worker.set()
            srv.stop()

    def test_finding4_suppresses_early_complete_enriches_metrics_hidden_and_multicat(self) -> None:
        """Ticket #55 Finding 4 + #57: ignore early internal complete, emit real metrics, hidden & categories."""
        from jev_finder import finder

        srv = WebPreviewServer(port=0)
        url = srv.start(open_browser=False)
        try:
            csrf = self._fetch_csrf(url)
            # 1. Single-target mock emits early pre-metrics 'complete' AND omits hidden on matches[0]
            def _fake_early_complete(board_bgr, query, api_key, *, find_all=False, max_matches=12, on_event=None):
                if on_event is not None:
                    on_event({"type": "init", "mode": "find", "query": query, "size_wh": [1671, 941]})
                    on_event({"type": "causal_check", "wave": 3, "index": 0, "box_xywh": [120, 80, 40, 50], "score": 0.91, "hidden": 0.08, "causal_drop": 0.83, "accepted": True})
                    # Early internal pyramid.py complete WITHOUT metrics or hidden
                    on_event({"type": "complete", "status": "found", "matches": [{"box_xywh": [120, 80, 40, 50], "score": 0.91}]})
                return {
                    "status": "found",
                    "decision": "causal_verified",
                    "box_xywh": [120, 80, 40, 50],
                    "matches": [{"box_xywh": [120, 80, 40, 50], "score": 0.91, "causal_drop": 0.83}],
                    "checks": [{"estimate": [120, 80, 40, 50], "score": 0.91, "hidden": 0.08, "causal_drop": 0.83, "accepted": True}],
                    "metrics": {"requests": 7, "input_tokens": 12450},
                    "search_ms": 1420.5,
                }

            with mock.patch.object(finder, "find_anything", new=_fake_early_complete):
                req = self._json_post_req(
                    url,
                    "/api/search/stream",
                    {"demo": False, "mode": "find", "query": "single target", "use_sample": True, "api_key": "placeholder-key-f4"},
                    csrf=csrf,
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    raw = resp.read().decode("utf-8")

            events = [json.loads(ln[6:]) for ln in raw.splitlines() if ln.startswith("data: ")]
            completes = [e for e in events if e["type"] == "complete"]
            self.assertEqual(len(completes), 1, "Internal early complete must be suppressed!")
            done = completes[0]
            self.assertEqual(done["metrics"]["requests"], 7)
            self.assertEqual(done["metrics"]["input_tokens"], 12450)
            self.assertGreater(done["metrics"]["cost_usd"], 0.0)
            self.assertAlmostEqual(done["search_ms"], 1420.5, places=1)
            self.assertAlmostEqual(done["matches"][0]["hidden"], 0.08, places=2)
            self.assertEqual(done["category_counts"], {"single target": 1})

            # 2. Comma-separated multi-category query routes cleanly with present + absent category counts!
            def _fake_multicat(board_bgr, query, api_key, *, find_all=False, max_matches=12, on_event=None):
                self.assertTrue(find_all)
                if "," in query:
                    return {
                        "status": "found",
                        "decision": "causal_verified_batch",
                        "total_count": 2,
                        "match_count": 2,
                        "category_counts": {"cat alpha": 1, "cat beta": 1, "absent thing": 0},
                        "categories": [
                            {
                                "index": 0,
                                "query": "cat alpha",
                                "status": "found",
                                "count": 1,
                                "matches": [{"box_xywh": [100, 120, 32, 32], "score": 0.92, "hidden": 0.05, "causal_drop": 0.87}],
                            },
                            {
                                "index": 1,
                                "query": "cat beta",
                                "status": "found",
                                "count": 1,
                                "matches": [{"box_xywh": [600, 120, 32, 32], "score": 0.92, "hidden": 0.05, "causal_drop": 0.87}],
                            },
                            {"index": 2, "query": "absent thing", "status": "uncertain", "count": 0, "matches": []},
                        ],
                        "matches": [
                            {"box_xywh": [100, 120, 32, 32], "score": 0.92, "hidden": 0.05, "causal_drop": 0.87, "category": "cat alpha", "category_index": 0},
                            {"box_xywh": [600, 120, 32, 32], "score": 0.92, "hidden": 0.05, "causal_drop": 0.87, "category": "cat beta", "category_index": 1},
                        ],
                        "metrics": {"requests": 8, "input_tokens": 10300},
                        "search_ms": 890.0,
                    }
                if "absent" in query.lower():
                    return {
                        "status": "uncertain",
                        "decision": "no_verified_match",
                        "box_xywh": None,
                        "matches": [],
                        "metrics": {"requests": 2, "input_tokens": 2100},
                        "search_ms": 210.0,
                    }
                bx = 100 if "alpha" in query.lower() else 600
                return {
                    "status": "found",
                    "decision": "causal_verified_all",
                    "box_xywh": [bx, 120, 32, 32],
                    "matches": [{"box_xywh": [bx, 120, 32, 32], "score": 0.92, "hidden": 0.05, "causal_drop": 0.87}],
                    "metrics": {"requests": 3, "input_tokens": 4100},
                    "search_ms": 340.0,
                }

            with mock.patch.object(finder, "find_anything", new=_fake_multicat):
                m_req = self._json_post_req(
                    url,
                    "/api/search/stream",
                    {
                        "demo": False,
                        "mode": "find",
                        "query": "cat alpha, cat beta, absent thing",
                        "use_sample": True,
                        "api_key": "placeholder-key-mc",
                    },
                    csrf=csrf,
                )
                with urllib.request.urlopen(m_req, timeout=5) as resp:
                    m_raw = resp.read().decode("utf-8")

            m_events = [json.loads(ln[6:]) for ln in m_raw.splitlines() if ln.startswith("data: ")]
            m_done = [e for e in m_events if e["type"] == "complete"][-1]
            self.assertEqual(m_done["total_count"], 2)
            self.assertEqual(m_done["category_counts"], {"cat alpha": 1, "cat beta": 1, "absent thing": 0})
            self.assertEqual(len(m_done["categories"]), 3)
            self.assertEqual(m_done["metrics"]["requests"], 8)
            self.assertEqual(m_done["metrics"]["input_tokens"], 10300)

            # 3. Match Grid, Tight Crops ([I]) & Non-Linear Camera Seek HTML/JS presence check
            with urllib.request.urlopen(url, timeout=3) as h_resp:
                html = h_resp.read().decode("utf-8")
            self.assertIn("[G] MATCH GRID", html)
            self.assertIn("ORDER: L->R [O]", html)
            self.assertNotIn("WHIP-SNAP", html)
            self.assertIn("renderHuntArrange", html)
            self.assertIn("ISOLATE: ON [I]", html)
            self.assertIn("toggleArrangeIsolate", html)
            self.assertIn("specimenDotPat", html)
            self.assertIn("triggerCameraWhip", html)
            self.assertIn("cubicBezier", html)
            self.assertIn("Separate multiple targets with commas", html)

            # 4. Duck-typed 4-primitive Jev audit receipt fields (#63) preserved cleanly in _normalize_matches
            from jev_finder.tui.web_preview import _normalize_matches

            audited = _normalize_matches(
                {
                    "matches": [
                        {
                            "box_xywh": [241, 904, 78, 114],
                            "score": 0.91,
                            "hidden": 0.02,
                            "causal_drop": 0.89,
                            "identity_choice": "exact_match",
                            "identity_exact_prob": 0.94,
                            "identity_score": 3.0,
                            "identity_passed": True,
                            "tight_box": [244, 908, 72, 106],
                        }
                    ]
                },
                default_category="octopus",
            )
            self.assertEqual(len(audited), 1)
            self.assertEqual(audited[0]["identity_choice"], "exact_match")
            self.assertAlmostEqual(audited[0]["identity_exact_prob"], 0.94, places=2)
            self.assertAlmostEqual(audited[0]["identity_score"], 3.0, places=2)
            self.assertTrue(audited[0]["identity_passed"])
            self.assertEqual(audited[0]["tight_box"], [244, 908, 72, 106])
        finally:
            srv.stop()

    def test_finding5_headless_sleeps_when_max_frames_is_none(self) -> None:
        """Ticket #55 Finding 5: headless loop without --frames must sleep instead of busy-spinning CPU."""
        from jev_finder.tui import app as app_mod

        app = LauncherApp(
            AppConfig(
                initial_scene="title",
                renderer="console",
                muted=True,
                allow_youtube=False,
                headless=True,
                max_frames=None,
                fps=30.0,
            )
        )
        slept: list[float] = []

        def _fake_sleep(dt: float) -> None:
            slept.append(dt)
            app.running = False

        with mock.patch.object(app_mod.time, "sleep", side_effect=_fake_sleep):
            rc = app.run()
        self.assertEqual(rc, 0)
        self.assertEqual(len(slept), 1)
        self.assertGreater(slept[0], 0.0)

    # -----------------------------------------------------------------------
    # 4. Real-Track Audio Engine (WAV FFT, Clean Silence When Missing, Zero Chiptune!)
    # -----------------------------------------------------------------------
    def test_audio_engine_real_wav_fft_and_clean_silent_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            local_wav = tmp / "river_solo.wav"
            local_wav.write_bytes(_make_sample_wav_bytes())

            self.assertEqual(discover_local_audio(local_wav), local_wav)
            self.assertEqual(discover_local_audio(cache_dir=tmp), local_wav)
            decoded = load_wav_pcm(local_wav)
            self.assertIsNotNone(decoded)
            assert decoded is not None
            pcm, sr, dur = decoded
            self.assertEqual(sr, 16000)
            self.assertGreater(pcm.size, 1024)
            self.assertGreater(dur, 0.0)

            eng = AudioEngine(
                audio_path=local_wav,
                headless=True,
                allow_youtube=False,
                muted=False,
            )
            eng.start()
            try:
                spec_live = eng.get_spectrum(0.05, bins=24)
                self.assertEqual(len(spec_live), 24)
                self.assertGreater(max(spec_live), 0.1)
                self.assertTrue(eng.toggle_mute())
                spec_muted = eng.get_spectrum(0.05, bins=24)
                self.assertTrue(all(v <= 0.08 for v in spec_muted))
            finally:
                eng.stop()

            # Missing audio in terminal-only mode MUST stay cleanly silent (zero chiptune!)
            empty_dir = tmp / "empty"
            empty_dir.mkdir()
            silent_eng = AudioEngine(
                headless=True,
                allow_youtube=False,
                cache_dir=empty_dir,
            )
            silent_eng.start()
            try:
                st = silent_eng.get_status()
                self.assertEqual(st.tier, "SILENT")
                self.assertIn("RiveR - Solo", st.track_title)
            finally:
                silent_eng.stop()

    def test_web_preview_hidpi_buffers_and_canvas_controls(self) -> None:
        """Issue #105 keeps hitboxes logical while scaling every board and crop buffer."""
        from jev_finder.tui.web_preview import _HTML_PAGE

        for token in (
            "function syncCanvasResolution()",
            "new ResizeObserver(syncCanvasResolution).observe(stageEl)",
            'window.addEventListener("resize", syncCanvasResolution)',
            "window.devicePixelRatio",
            "canvasBackingW: canvas.width",
            "canvasBackingH: canvas.height",
            "renderScale: Number(renderScale.toFixed(3))",
            "ctx.setTransform(renderScale, 0, 0, renderScale, 0, 0)",
            "boardViewCtx.drawImage(imgFull, srcX, srcY, srcW, srcH, dx0, dy0, dw, dh)",
            "ctx.drawImage(boardViewCanvas, vx, vy, vw, vh)",
            "ctx.drawImage(loupeCropCanvas, cx0, cy0, cw, ch)",
            "ctx.drawImage(entry.canvas, thumbX, thumbY, thumbW, thumbH)",
            "ctx.drawImage(prevSnapCanvas, 0, 0, W, H)",
            "function drawKeyButtonBar(",
            "keyButtonRects: keyButtonTargets.map(",
            "loupeState: hunt.loupeState",
            "loupeBtnRects:",
        ):
            with self.subTest(token=token):
                self.assertIn(token, _HTML_PAGE)
        self.assertNotIn("liveDisplayCanvas", _HTML_PAGE)
        for action in ("loupe_min", "loupe_max", "loupe_close", "loupe_restore"):
            with self.subTest(action=action):
                self.assertIn(f'action: "{action}"', _HTML_PAGE)
                self.assertIn(f'case "{action}"', _HTML_PAGE)

    def _run_hunt_canvas(self, checks: str) -> None:
        """Run the inline app with a controlled clock, real event handlers and a recording canvas."""
        if not shutil.which("node"):
            self.skipTest("Node.js required for canvas behavior tests")
        from jev_finder.tui.web_preview import _HTML_PAGE

        script = re.search(r"<script>\s*(.*?)\s*</script>", _HTML_PAGE, re.DOTALL)
        assert script is not None
        setup = """
        const assert = require("node:assert/strict");
        let ms = 10000;
        const performance = {now: () => ms};
        const handlers = {}, labels = [];
        const noop = () => {};
        const drawing = new Proxy({
          fillText: text => labels.push(text),
          measureText: text => ({width: text.length * 6}),
          createLinearGradient: () => ({addColorStop: noop}),
          createRadialGradient: () => ({addColorStop: noop}),
        }, {get: (ctx, k) => ctx[k] ?? noop});
        const element = () => ({
          style: {}, classList: {contains: () => false, toggle: noop},
          getContext: () => drawing,
          getBoundingClientRect: () => ({left: 0, top: 0, width: 1280, height: 720}),
          addEventListener: (type, cb) => handlers[type] = cb,
        });
        const document = {getElementById: element, createElement: element};
        const window = globalThis;
        window.addEventListener = (type, cb) => { if (type === "keydown") handlers.keydown = cb; };
        class Image { complete = true; naturalWidth = 1000; naturalHeight = 560; }
        """
        fixture = """
        currentScene = "hunt";
        isMuted = true;
        renderScale = 2;
        drawBayerCurtain = () => assert.fail("Live loupe must never restart the black curtain");
        const state = window.__jevState;
        const emit = handleHuntEvent;
        const start = () => {
          resetHuntState();
          emit({type: "init", size_wh: [1000, 560], categories: ["food", "animal"]});
        };
        const frame = (advance = 0) => {
          ms += advance;
          labels.length = keyButtonTargets.length = 0;
          renderHunt(ms / 1000, advance / 1000);
        };
        const pointer = (type, r, extra = {}) => handlers[type]({
          clientX: (r.x0 + r.x1) / 2, clientY: (r.y0 + r.y1) / 2, preventDefault: noop, ...extra
        });
        const click = r => pointer("click", r);
        const action = name => click([...hunt.actionTargets, ...keyButtonTargets].find(b => b.action === name));
        const match = {box_xywh: [590, 240, 30, 30], score: 0.92, hidden: 0.03};
        start();
        """
        source = script.group(1)
        self.assertIn("  boot();", source)
        proc = subprocess.run(
            ["node"], input=setup + source.replace("  boot();", fixture + checks),
            encoding="utf-8", capture_output=True, check=False, timeout=15,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_hunt_whip_is_monotonic_and_stays_locked(self) -> None:
        self._run_hunt_canvas("""
        emit({type: "complete", matches: [match, {...match, box_xywh: [235, 420, 30, 20]}]});
        for (const [idx, initialZoom, mode] of [[0, 1, "whip"], [1, 4, "whip"], [0, 1, "dive"]]) {
          hunt.camZoom = initialZoom;
          triggerCameraWhip(idx, 0, mode);
          const end = [whip.endFx, whip.endFy, whip.endZoom];
          let last = [whip.startFx, whip.startFy, whip.startZoom];
          for (let i = 1; i <= 50; i++) {
            frame(10);
            const next = [hunt.camFx, hunt.camFy, hunt.camZoom];
            next.forEach((v, j) => assert.ok(v >= Math.min(last[j], end[j]) && v <= Math.max(last[j], end[j])));
            if (i >= 30) assert.deepEqual(next, end);
            last = next;
          }
        }
        """)

    def test_live_logo_timing_and_selection_survive_replay_export(self) -> None:
        self._run_hunt_canvas("""
        resetHuntState({mode: "logo", startedAt: ms - 140});
        let closed = false;
        activeEventSource = {close: () => {closed = true;}};
        const outcome = {status: "found", decision: "verified_rank", matches: [match], search_ms: 650};
        ms += 710;
        emit({...outcome, type: "result"});
        assert.equal(state().clickToResultMs, 850);
        assert.equal(state().searchMs, 650);
        assert.equal(state().matches, 1);
        assert.equal(closed, false);
        enterArrangeMode();
        ms += 1300;
        emit({...outcome, type: "complete", saved_dir: "saved"});
        assert.equal(state().clickToResultMs, 850);
        assert.equal(state().viewMode, "arrange");
        assert.equal(hunt.savedDir, "saved");
        assert.equal(closed, true);
        start();
        assert.equal(state().clickToResultMs, null);
        """)

    def test_hunt_veto_labels_targets_and_inspection(self) -> None:
        self._run_hunt_canvas("""
        const reject = {type: "causal_check", accepted: false, box_xywh: [450, 220, 28, 30],
          score: 0.58, hidden: 0.04, identity_choice: "similar_decoy", identity_exact_prob: 0.13, identity_score: 1.4};
        emit({...reject, box_xywh: [452, 221, 28, 30], score: 0.52});
        emit(reject);
        emit({type: "complete", matches: [match]});
        frame();
        action("loupe_close");
        frame();
        const veto = state().vetoRects[0];
        assert.deepEqual(state().vetoRects.map(r => r.idx), [1]);
        assert.ok(!labels.some(s => s.startsWith("VETO ·")));
        pointer("pointermove", veto);
        frame();
        assert.equal(canvas.style.cursor, "pointer");
        assert.ok(labels.includes("VETO · 58%->4%"));
        click(veto);
        frame(300);
        assert.equal(state().loupeState, "normal");
        assert.equal(state().selectedVetoIdx, 1);
        assert.equal(state().ribbonVisible, false);
        assert.ok(labels.includes("VETO #2 · [450, 220] · REJECTED"));
        assert.ok(labels.includes("SIMILAR DECOY · EXACT 13% · 1.4/3"));
        assert.ok(labels.includes("SHOW 58% -> HIDE 4%"));
        action("back_to_hits");
        frame(300);
        assert.equal(state().selectedVetoIdx, -1);
        click(state().vetoRects[0]);
        stepWhipInspect(1);
        assert.equal(state().selectedVetoIdx, -1);
        action("toggle_vetoes");
        frame();
        assert.equal(state().showVetoes, false);
        assert.deepEqual(state().vetoRects, []);
        handlers.keydown({key: "V", preventDefault: noop});
        frame();
        assert.equal(state().vetoRects.length, 1);
        click(state().vetoRects[0]);
        frame(300);
        click(hunt.hitTargets[0]);
        assert.equal(state().selectedVetoIdx, -1);
        frame(300);
        click(state().vetoRects[0]);
        enterArrangeMode();
        frame(300);
        click(state().cardRects[0]);
        assert.equal(state().selectedVetoIdx, -1);
        assert.equal(state().viewMode, "inspect");

        start();
        mouseX = mouseY = -1;
        for (let i = 0; i < 191; i++) {
          emit({...reject, identity_choice: "wrong_object", identity_exact_prob: 0, identity_score: 0,
            box_xywh: [50 + (i % 16) * 48, 60 + Math.floor(i / 16) * 35, 24, 24]});
        }
        emit({type: "complete", matches: []});
        frame();
        assert.equal(state().vetoRects.length, 48);
        assert.equal(labels.filter(s => s.startsWith("VETO ·")).length, 3);
        click(state().vetoRects[0]);
        frame(300);
        assert.ok(labels.includes("WRONG OBJECT · EXACT 0% · 0.0/3"));
        assert.ok(!labels.includes("[BACK TO HITS]"));

        start();
        mouseX = mouseY = -1;
        emit({type: "causal_check", index: 0, box_xywh: [200, 180, 60, 60], score: 0.94, hidden: 0,
          accepted: true, verification_method: "logo_rank"});
        emit({type: "causal_check", index: 1, box_xywh: [450, 220, 60, 60], score: 0.18, hidden: 0.18,
          accepted: false, verification_method: "logo_rank"});
        emit({type: "complete", matches: [{box_xywh: [200, 180, 60, 60], score: 0.94, hidden: 0, match_kind: "logo_rank"}]});
        frame();
        action("loupe_close");
        frame();
        const ru = state().vetoRects[0];
        pointer("pointermove", ru);
        frame();
        assert.ok(labels.includes("RANK · 18% RUNNER-UP"));
        click(ru);
        frame(300);
        assert.ok(labels.includes("RUNNER-UP #2 · [450, 220] · OUTRANKED"));
        assert.ok(labels.includes("LOGO RANK SCORE 18% · NOT SELECTED"));
        assert.ok(!labels.some(s => s.startsWith("SHOW 18% -> HIDE")));
        """)

    def test_hunt_ambiguous_candidates_stay_inspectable_without_becoming_matches(self) -> None:
        self._run_hunt_canvas(r"""
        for (const isReplay of [false, true]) {
          resetHuntState({mode: "find", isReplay});
          emit({type: "init", size_wh: [1000, 560], query: "animal"});
          frame();
          assert.ok(!labels.some(s => /NO (VERIFIED )?MATCH/.test(s)));
          // Old replays have only the streamed checks to reconstruct both candidates.
          emit({...match, type: "causal_check", accepted: true, score: 0.96, hidden: 0.04});
          // Half-width overlap has IoU 1/3. The live and replay filters should
          // deduplicate it even though the veto overlay threshold is higher.
          emit({...match, type: "causal_check", accepted: true, box_xywh: [605, 240, 30, 30]});
          emit({...match, type: "causal_check", accepted: true, box_xywh: [608, 240, 30, 30]});
          emit({...match, type: "causal_check", accepted: true, score: 0.90, hidden: 0.05,
            box_xywh: [235, 420, 30, 20]});
          emit({type: "complete", status: "uncertain", decision: "ambiguous_match", match_count: 0, matches: []});
          frame();
          assert.equal(state().matches, 0);
          assert.equal(state().alternatives, 2);
          assert.ok(labels.some(s => s.includes("AMBIGUOUS")));
          assert.ok(labels.some(s => s.includes("POSSIBLE MATCHES")));
          assert.ok(!labels.some(s => /Every candidate failed|NO (VERIFIED )?MATCH|\bLOCK(ED)?\b|VERIFIED MATCHES/.test(s)));
          const first = state().selectedMatchIdx;
          handlers.keydown({key: "ArrowRight", preventDefault: noop});
          frame(300);
          assert.notEqual(state().selectedMatchIdx, first);
          handlers.keydown({key: "g", preventDefault: noop});
          frame(300);
          assert.equal(state().cardRects.length, 2);
          assert.ok(labels.some(s => s.includes("2 CANDIDATES")));
          assert.ok(!labels.some(s => /\bHITS?\b/.test(s)));
          assert.notEqual(state().cardRects[0].origIdx, first); // Leftmost candidate is weaker.
          for (let i = 0; i < 2; i++) handlers.keydown({key: "o", preventDefault: noop});
          frame();
          assert.equal(state().sortMode, "score");
          assert.equal(state().cardRects[0].origIdx, first);
          click(state().cardRects.find(card => card.origIdx === first));
          frame(300);
          assert.equal(state().viewMode, "inspect");
          assert.equal(state().selectedMatchIdx, first);
          assert.equal(state().matches, 0);
        }
        start();
        assert.equal(state().alternatives, 0);
        """)

    def test_hunt_relocation_evidence_survives_normalization(self) -> None:
        from jev_finder.tui.web_preview import _normalize_matches

        box = [57, 84, 24, 33]
        evidence = {"verification_method": "relocated", "relocations": [{"detail": 0.85}, {"detail": 0.79}]}
        accepted = {"accepted": True, "score": 0.8, "hidden": 0.04, "estimate": box, **evidence}
        other = {"accepted": True, "estimate": [80, 20, 30, 23], "verification_method": "context_retry"}
        for result in (
            {"matches": [accepted]},
            {"box_xywh": box, "checks": [other, accepted]},
            {"box_xywh": box, **evidence},
        ):
            with self.subTest(result=result):
                item, = _normalize_matches(result)
                for key, value in evidence.items():
                    self.assertEqual(item[key], value)

    def test_hunt_relocated_match_displays_shifted_details_in_loupe_and_grid(self) -> None:
        self._run_hunt_canvas(r"""
        const recovered = {...match, identity_exact_prob: 0.12, identity_score: 1.4,
          verification_method: "relocated", relocations: [{detail: 0.85}, {detail: 0.79}]};
        const verifyLabels = () => {
          frame(300);
          assert.ok(labels.some(s => s.includes("RELOCATED · DETAIL 85% / 79%")));
          assert.ok(!labels.some(s => /EXACT|1[.]4\/3/.test(s)));
        };
        emit({...recovered, type: "causal_check", accepted: true});
        verifyLabels();
        emit({type: "complete", status: "found", matches: [recovered]});
        verifyLabels();
        handlers.keydown({key: "g", preventDefault: noop});
        verifyLabels();
        assert.equal(state().cardRects.length, 1);
        start();
        emit({type: "complete", status: "found", ...recovered, presence: recovered.score});
        verifyLabels();
        """)

    def test_hunt_veto_explains_failed_identity_checks(self) -> None:
        self._run_hunt_canvas("""
        emit({...match, type: "causal_check", accepted: false, verification_method: "context_retry",
          rejection_reasons: ["subject", "attributes"], identity_subject: 0.33, identity_literal: 0.4,
          identity_passed: false, causal_passed: true, identity_choice: "exact_match",
          identity_exact_prob: 0.79, identity_score: 1.86});
        emit({type: "complete", status: "uncertain", decision: "decoy_veto", match_count: 0, matches: []});
        frame();
        assert.ok(!labels.some(s => /Every candidate failed|ZERO HALLUCINATIONS/.test(s)));
        click(state().vetoRects[0]);
        frame(300);
        for (const detail of ["SUBJECT 33%", "ATTRIBUTES 40%", "CONTEXT RETRY"]) {
          assert.ok(labels.some(s => s.includes(detail)), detail);
        }
        """)

    def test_hunt_recovered_match_suppresses_only_its_own_veto(self) -> None:
        self._run_hunt_canvas("""
        const reject = {...match, type: "causal_check", accepted: false, box_xywh: [592, 240, 30, 30]};
        emit({...reject, category_index: 0});
        frame();
        click(state().vetoRects[0]);
        assert.equal(state().selectedVetoIdx, 0);
        emit({...reject, category_index: 1});
        emit({...match, type: "causal_check", accepted: true, category_index: 0, verification_method: "context_retry"});
        emit({type: "complete", status: "found", matches: [{...match, category_index: 0}]});
        frame(300);
        assert.equal(state().selectedVetoIdx, -1);
        assert.deepEqual(state().vetoRects.map(r => r.idx), [1]);
        assert.equal(state().matches, 1);
        """)

    def test_hunt_nested_vetoes_follow_the_final_subject_not_the_search_window(self) -> None:
        self._run_hunt_canvas("""
        const hit = {...match, box_xywh: [300, 180, 90, 70]};
        const reject = {type: "causal_check", accepted: false, score: 0.46, hidden: 0.03};
        const part = [320, 191, 30, 37];
        emit({...reject, box_xywh: part});
        emit({...reject, box_xywh: [324, 130, 50, 270], geometry_passed: false,
          first_check: {proposal: [319, 180, 26, 41]}});
        // Large failed search windows can straddle multiple subjects.
        emit({...reject, box_xywh: [240, 120, 240, 200], geometry_passed: false,
          first_check: {proposal: [428, 183, 35, 39]}});
        emit({...reject, box_xywh: [384, 191, 30, 37]});
        emit({...reject, box_xywh: part, category_index: 1});
        // A first-pass failure has no nested first_check. Its own proposal
        // identifies the subject, even if the original mask covered a row.
        emit({...reject, box_xywh: [165, 176, 330, 84], geometry_passed: false,
          proposal: [298, 183, 87, 64]});
        emit({type: "complete", status: "found", matches: [hit]});
        frame(300);
        assert.equal(hunt.checks.length, 6);
        assert.deepEqual(hunt.rankedVetoes, [2, 3, 4]);
        assert.deepEqual(state().vetoRects.map(r => r.idx), [2, 3, 4]);
        assert.equal(state().matches, 1);
        """)

    def test_hunt_live_scan_and_loupe_hold(self) -> None:
        self._run_hunt_canvas("""
        const tile = (x, score) => emit({type: "locate_tile", box_xywh: [x, 80, 40, 40], score, done: 2, total: 4});
        tile(100, 0.44);
        frame();
        assert.equal(hunt.loupeFocus, null);
        tile(200, 0.53);
        tile(300, 0.76);
        tile(400, 0.61);
        emit({type: "ior_mask", masked_boxes: [[150, 80, 40, 40]]});
        frame(10);
        assert.equal(hunt.loupeFocus.box[0], 300);
        assert.ok(labels.includes("WAVE 1/3 · RADAR SWEEP"));
        assert.ok(hunt.progress > 0 && hunt.progress < 1 / 3);
        assert.ok(!labels.some(s => s.startsWith("IOR MASK #")));
        emit({type: "refine_candidate", proposal: [420, 180, 24, 24], score: 0.97});
        frame(100);
        assert.ok(labels.includes("WAVE 2/3 · ZOOM REFINE"));
        for (let i = 0; i < 10; i++) {
          emit({...match, type: "causal_check", accepted: true, box_xywh: [450 + i * 30, 240, 24, 24]});
        }
        frame(599);
        assert.ok(labels.includes("WAVE 3/3 · CAUSAL PROOF"));
        assert.ok(labels.includes("FOOD 10"));
        assert.equal(hunt.loupeFocus.box[0], 300);
        assert.equal(state().loupeHoldMs, 700);
        frame(1);
        assert.equal(state().selectedMatchIdx, 9);
        assert.equal(state().loupeCrossfadeActive, true);
        assert.equal(prevLoupeCropCanvas.width, loupeCropCanvas.width);
        assert.equal(prevLoupeCropCanvas.height, 184 * 2);
        frame(199);
        assert.equal(state().loupeCrossfadeActive, true);
        frame(2);
        assert.equal(state().loupeCrossfadeActive, false);
        stepWhipInspect(-1);
        frame();
        assert.equal(state().selectedMatchIdx, 8);
        assert.equal(state().loupeCrossfadeActive, true);
        frame(161);
        assert.equal(state().loupeCrossfadeActive, false);
        frame(800);
        assert.equal(hunt.iorMasks.size, 0);
        """)

    def test_hunt_speed_and_story_ribbon_lifecycle(self) -> None:
        self._run_hunt_canvas("""
        assert.deepEqual([149, 1000, 1520, 10000, 11600].map(formatDuration),
          ["149 ms", "1.00 s", "1.52 s", "10.0 s", "11.6 s"]);
        frame(149);
        assert.equal(state().speedText, "149 ms");
        assert.equal(state().ribbonVisible, true);
        emit({type: "complete", matches: [match], search_ms: 11600});
        frame(2600);
        assert.equal(state().speedText, "11.6 s");
        assert.ok(labels.includes("11.6 s"));
        assert.ok(labels.some(s => s.startsWith("11.6 s · ")));
        frame(300);
        assert.ok(Math.abs(ribbonAlpha(ms / 1000) - 0.5) < 1e-6);
        frame(300);
        assert.equal(state().ribbonVisible, false);
        assert.ok(!hunt.actionTargets.some(b => b.action === "ribbon_dismiss"));
        enterArrangeMode();
        frame(300);
        assert.ok(labels.includes("11.6 s"));
        for (const interaction of ["click", "wheel", "drag"]) {
          start();
          ms += 1520;
          emit({type: "complete", matches: [match]});
          frame();
          assert.equal(state().ribbonVisible, true);
          const point = {x0: 250, x1: 250, y0: 210, y1: 210};
          if (interaction === "click") action("ribbon_dismiss");
          if (interaction === "wheel") pointer("wheel", point, {deltaY: -100});
          if (interaction === "drag") {
            pointer("pointerdown", point, {button: 0});
            pointer("pointermove", point, {clientX: 273});
            pointer("pointerup", point);
          }
          frame(10);
          assert.equal(state().speedText, "1.52 s");
          assert.equal(hunt.ribbonDismissed, true, interaction);
          assert.equal(state().ribbonVisible, false);
        }
        """)

    @unittest.skipUnless(shutil.which("node"), "Node.js required for canvas script syntax check")
    def test_web_preview_canvas_script_syntax(self) -> None:
        from jev_finder.tui.web_preview import _HTML_PAGE

        script = re.search(r"<script>\s*(.*?)\s*</script>", _HTML_PAGE, re.DOTALL)
        self.assertIsNotNone(script)
        assert script is not None
        proc = subprocess.run(
            ["node", "--check"], input=script.group(1), capture_output=True, encoding="utf-8", check=False
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_tactile_webaudio_sfx_engine_contract_and_js_syntax(self) -> None:
        """Issue #72: verify WebAudio SfxEngine methods, event wiring, mute compliance, and valid JS."""
        srv = WebPreviewServer(port=0)
        url = srv.start(open_browser=False)
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                html = resp.read().decode("utf-8")
        finally:
            srv.stop()

        match = re.search(r"<script>\s*(.*?)\s*</script>", html, re.DOTALL)
        self.assertIsNotNone(match, "Expected inline <script> block in web_preview HTML")
        assert match is not None
        js_code = match.group(1)
        self.assertNotIn("{{", js_code)
        self.assertNotIn("}}", js_code)

        for token in (
            "function createSfxEngine",
            "window.__jevSfx",
            "createDynamicsCompressor",
            "createStereoPanner",
            "sfx.setMuted(sfxMuted)",
            "sfx.hoverTick(",
            "sfx.shutterClick(",
            "sfx.whipWhoosh(",
            "sfx.radarPing(",
            "sfx.maskThud(",
            "sfx.eraseZap(",
            "sfx.lockChime(",
            "sfx.vetoGlitch(",
            "STREAM_GLOBAL_COOLDOWN_MS = 140",
            "SCANNING · WAVE",
            "LIVE RADAR · SCANNING",
        ):
            self.assertIn(token, js_code, f"Missing SfxEngine/UI polish token: {token}")

        # Check the SFX oscillators, gain and primary category focus.
        # The canvas tests cover completion and ambiguity.
        sfx_match = re.search(r"function createSfxEngine\b.*?\n  const sfx = createSfxEngine\(\);", js_code, re.DOTALL)
        self.assertIsNotNone(sfx_match)
        assert sfx_match is not None
        sfx_src = sfx_match.group(0)
        self.assertNotIn("sawtooth", sfx_src.lower(), "SfxEngine must use zero sawtooth oscillators")
        self.assertNotIn("highpass", sfx_src.lower(), "SfxEngine must not use harsh highpass clicks")
        gain_match = re.search(r"masterGainVal\s*=\s*typeof opts\.masterGain === \"number\" \? opts\.masterGain : ([0-9.]+)", sfx_src)
        self.assertIsNotNone(gain_match)
        assert gain_match is not None
        self.assertLessEqual(float(gain_match.group(1)), 0.45)
        self.assertGreaterEqual(float(gain_match.group(1)), 0.25)
        self.assertIn("audioMuteRect", js_code)
        self.assertIn("toggleSfx", js_code)
        self.assertIn("panDrag", js_code)
        self.assertIn("cIdx < bestCat || (cIdx === bestCat && sc > bestScore)", js_code)

        node_exe = shutil.which("node")
        if node_exe:
            with tempfile.TemporaryDirectory() as td:
                js_path = Path(td) / "web_preview_app.js"
                js_path.write_text(js_code, encoding="utf-8")
                proc = subprocess.run(
                    [node_exe, "--check", str(js_path)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, f"node --check failed:\n{proc.stderr}")

    # -----------------------------------------------------------------------
    # 5. BYO-Key Hygiene, Live Schema, Zero Banned/Cosplay Copy, & No Shebang EXE001
    # -----------------------------------------------------------------------
    def test_resolve_byo_api_key_strictly_env_only(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("TYPESAFE_API_KEY", None)
            self.assertEqual(resolve_byo_api_key(interactive_prompt=False), "")
        with mock.patch.dict(os.environ, {"TYPESAFE_API_KEY": "placeholder-test-value"}):
            self.assertEqual(resolve_byo_api_key(interactive_prompt=False), "placeholder-test-value")

    def test_payload_from_live_result_hit_and_veto(self) -> None:
        board = Image.new("RGBA", (640, 360), (6, 6, 10, 255))
        hit_res = {
            "status": "found",
            "decision": "verified_rank",
            "box_xywh": [100, 80, 30, 40],
            "proposals": 42,
            "search_ms": 295.4,
            "model": "jev-1.14.0",
            "metrics": {"requests": 1, "input_tokens": 1800},
            "screen": [
                {"box_xywh": [100, 80, 30, 40], "score": 0.91, "visual_context_score": 0.88, "stroke_distance": 1.2},
                {"box_xywh": [400, 200, 30, 40], "score": 0.89, "visual_context_score": 0.09, "stroke_distance": 1.2},
            ],
        }
        p_hit = payload_from_live_result(hit_res, board, where="top left badge", mode="rank")
        self.assertEqual(p_hit.scene_kind, "rank_hit")
        self.assertEqual(p_hit.exit_code, 0)
        self.assertEqual(p_hit.selected_box, (100, 80, 30, 40))
        self.assertEqual(p_hit.where_prompt, "top left badge")

        veto_res = {
            "status": "uncertain",
            "decision": "no_verified_match",
            "box_xywh": None,
            "proposals": 42,
            "search_ms": 310.0,
            "metrics": {"requests": 1, "input_tokens": 1800},
            "screen": [
                {"box_xywh": [100, 80, 30, 40], "score": 0.90, "visual_context_score": 0.04, "stroke_distance": 1.2},
            ],
        }
        p_veto = payload_from_live_result(veto_res, board, where="nonexistent object", mode="rank")
        self.assertEqual(p_veto.scene_kind, "absent_veto")
        self.assertEqual(p_veto.exit_code, 2)
        self.assertIsNone(p_veto.selected_box)

    def test_zero_banned_or_cosplay_terms_and_no_shebang_in_launcher_sources(self) -> None:
        for launch_path in (REPO_ROOT / "launch.py", REPO_ROOT / "jev_finder" / "launch.py"):
            launch_text = launch_path.read_text(encoding="utf-8")
            self.assertFalse(
                launch_text.startswith("#!"),
                f"{launch_path.name} must not start with a shebang (ruff EXE001)",
            )

        banned = (
            "night" + "mix",
            "myspace",
            "winamp",
            "scene_queen",
            "access denied",
            "keygen",
            "cybersigil",
            "purple elephant",
            "oldengl",
            ".exe",
            ".nfo",
        )
        files = [
            REPO_ROOT / "launch.py",
            REPO_ROOT / "jev_finder" / "launch.py",
            *sorted((REPO_ROOT / "jev_finder" / "tui").glob("*.py")),
            *sorted((REPO_ROOT / "jev_finder" / "tui" / "static").glob("*")),
        ]
        for path in files:
            text = path.read_text(encoding="utf-8").lower()
            for word in banned:
                self.assertNotIn(word, text, f"Banned/cosplay term {word!r} found in {path.name}")

    # -----------------------------------------------------------------------
    # 6. End-to-End Headless Launcher, Arbitrary Non-Pink Live, & Reference-Free --find
    # -----------------------------------------------------------------------
    def test_launcher_app_headless_loop_and_cli_export(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            app = LauncherApp(
                AppConfig(
                    initial_scene="title",
                    renderer="console",
                    muted=True,
                    allow_youtube=False,
                    headless=True,
                    max_frames=4,
                    fps=30.0,
                )
            )
            self.assertEqual(app.run(), 0)

            out_png = tmp / "export_rank.png"
            rc = launch.main(["--export", str(out_png), "--scene", "rank", "--at", "0.8", "--mute"])
            self.assertEqual(rc, 0)
            self.assertTrue(out_png.is_file())
            with Image.open(out_png) as im:
                self.assertEqual(im.size, (1280, 720))

            rc_loop = launch.main(
                ["--headless", "--mute", "--no-yt", "--frames", "3", "--scene", "absent"]
            )
            self.assertEqual(rc_loop, 0)

    def test_drag_drop_quote_stripping_and_arbitrary_non_pink_live_runner(self) -> None:
        """Verify arbitrary blue/white non-pink board + logo AND --find run end-to-end."""
        self.assertEqual(clean_user_path('  "C:/demo/my board.png"  '), Path("C:/demo/my board.png"))
        self.assertEqual(clean_user_path("& 'C:/demo/logo.png'"), Path("C:/demo/logo.png"))

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            logo = Image.new("RGB", (96, 96), (242, 245, 250))
            ld = ImageDraw.Draw(logo)
            ld.rectangle((14, 14, 82, 82), outline=(22, 92, 224), width=10)
            ld.line((14, 14, 82, 82), fill=(22, 92, 224), width=8)
            logo_path = tmp / "blue_logo.png"
            logo.save(logo_path)

            board = Image.new("RGB", (640, 400), (236, 239, 244))
            board.paste(logo.resize((48, 48)), (420, 170))
            board_path = tmp / "light_board.png"
            board.save(board_path)

            from jev_finder import finder

            def _fake_find(board_cv, ref_cv, key, *, mode="auto", where=None, **_kwargs):
                self.assertEqual(board_cv.shape[:2], (400, 640))
                self.assertEqual(ref_cv.shape[:2], (96, 96))
                self.assertEqual(key, "placeholder-test-value")
                return {
                    "status": "found",
                    "decision": "verified_rank",
                    "mode": mode,
                    "box_xywh": [420, 170, 48, 48],
                    "proposals": 19,
                    "search_ms": 212.4,
                    "model": "jev-1.14.0",
                    "metrics": {"requests": 1, "input_tokens": 1420},
                    "screen": [
                        {"box_xywh": [420, 170, 48, 48], "score": 0.94, "visual_context_score": 0.91, "stroke_distance": 1.1},
                        {"box_xywh": [80, 90, 48, 48], "score": 0.04, "visual_context_score": 0.03, "stroke_distance": 7.5},
                    ],
                }

            def _fake_find_anything(board_cv, query, key):
                self.assertEqual(board_cv.shape[:2], (400, 640))
                self.assertIn("striped shirt", query)
                self.assertEqual(key, "placeholder-test-value")
                return {
                    "mode": "find",
                    "requested_mode": "find",
                    "find_query": query,
                    "status": "found",
                    "decision": "causal_verified",
                    "box_xywh": [420, 170, 48, 48],
                    "presence": 0.91,
                    "causal_drop": 0.85,
                    "search_ms": 620.0,
                    "model": "jev-1.14.0",
                    "metrics": {"requests": 3, "input_tokens": 5100},
                    "checks": [
                        {
                            "box_xywh": [400, 150, 88, 88],
                            "estimate": [420, 170, 48, 48],
                            "score": 0.91,
                            "hidden": 0.06,
                            "causal_drop": 0.85,
                            "accepted": True,
                        }
                    ],
                }

            with (
                mock.patch.object(finder, "find", side_effect=_fake_find),
                mock.patch.object(finder, "find_anything", side_effect=_fake_find_anything),
                mock.patch.dict(os.environ, {"TYPESAFE_API_KEY": "placeholder-test-value"}),
            ):
                out_dir = tmp / "live_out"
                payload, res = run_live_search(
                    board_path,
                    logo_path,
                    "placeholder-test-value",
                    where="cobalt square mark",
                    out_dir=out_dir,
                )
                self.assertEqual(res["box_xywh"], [420, 170, 48, 48])
                self.assertEqual(payload.selected_box, (420, 170, 48, 48))
                self.assertTrue((out_dir / "marked.jpg").is_file())
                self.assertTrue((out_dir / "crop.png").is_file())
                self.assertTrue((out_dir / "result.json").is_file())
                self.assertTrue((out_dir / "replay.html").is_file())

                export_png = tmp / "custom_render.png"
                rc = launch.main(
                    [
                        f'"{board_path}"',
                        f'"{logo_path}"',
                        "--where",
                        "cobalt square mark",
                        "--out-dir",
                        str(tmp / "cli_out"),
                        "--export",
                        str(export_png),
                        "--headless",
                        "--no-audio",
                    ]
                )
                self.assertEqual(rc, 0)
                self.assertTrue(export_png.is_file())
                with Image.open(export_png) as rendered:
                    self.assertEqual(rendered.size, (1280, 720))

                find_png = tmp / "find_anything.png"
                rc_find = launch.main(
                    [
                        str(board_path),
                        "--find",
                        "Waldo in a red-and-white striped shirt",
                        "--out-dir",
                        str(tmp / "find_out"),
                        "--export",
                        str(find_png),
                        "--headless",
                        "--no-audio",
                    ]
                )
                self.assertEqual(rc_find, 0)
                self.assertTrue(find_png.is_file())
                self.assertTrue((tmp / "find_out" / "result.json").is_file())

    def test_default_infinite_loop_audio_and_high_recall_max_matches(self) -> None:
        """Verify default-on infinite loop audio safeguards (WAV + YouTube) and 64-hit max_matches cap."""
        from jev_finder import finder
        from jev_finder.tui.web_preview import _HTML_PAGE

        # 1. Auto-unlock on first pointerdown OR keydown anywhere in window
        self.assertIn('window.addEventListener("pointerdown", unlockOnFirstGesture', _HTML_PAGE)
        self.assertIn('window.addEventListener("keydown", unlockOnFirstGesture', _HTML_PAGE)

        # 2. Local WAV loop attribute + explicit ended listener safeguard
        self.assertIn('id="local-audio" preload="metadata" loop', _HTML_PAGE)
        self.assertIn('localAudio.addEventListener("ended"', _HTML_PAGE)
        self.assertIn("localAudio.currentTime = 0;", _HTML_PAGE)

        # 3. YouTube IFrame infinite loop + localhost Error-150 prevention (#99)
        self.assertIn("loop=1&playlist=", _HTML_PAGE)
        self.assertIn('event: "listening"', _HTML_PAGE)
        self.assertIn('postYT("setLoop", [true])', _HTML_PAGE)
        self.assertIn('msg.event === "onStateChange" && msg.info === 0', _HTML_PAGE)
        self.assertIn('postYT("seekTo", [0, true])', _HTML_PAGE)
        self.assertIn('postYT("playVideo")', _HTML_PAGE)
        self.assertIn('f.referrerPolicy = "strict-origin-when-cross-origin"', _HTML_PAGE)
        self.assertIn('window.location.hostname === "127.0.0.1"', _HTML_PAGE)
        self.assertIn("window.__jevAudio", _HTML_PAGE)

        # 4. High-recall max_matches server clamp + UI input: default 48, accepts 120, clamps >200 to 200
        self.assertIn('id="in-max-matches"', _HTML_PAGE)
        seen_caps: list[int] = []

        def _fake_high_recall(board_bgr, query, api_key, *, find_all=False, max_matches=12, on_event=None):
            finder.validate_options(
                "find",
                None,
                False,
                offline=False,
                find_query=query,
                find_all=find_all,
                max_matches=max_matches,
                has_reference=False,
            )
            seen_caps.append(max_matches)
            return {
                "status": "found",
                "decision": "causal_verified_all",
                "box_xywh": [100, 100, 24, 24],
                "matches": [{"box_xywh": [100, 100, 24, 24], "score": 0.91, "hidden": 0.04, "causal_drop": 0.87}],
                "metrics": {"requests": 2, "input_tokens": 2000},
                "search_ms": 150.0,
            }

        srv = WebPreviewServer(port=0)
        url = srv.start(open_browser=False)
        try:
            csrf = self._fetch_csrf(url)
            with mock.patch.object(finder, "find_anything", new=_fake_high_recall):
                for req_cap in (None, 120, 500):
                    payload: dict[str, object] = {
                        "demo": False,
                        "mode": "find_all",
                        "query": "high recall target",
                        "use_sample": True,
                        "api_key": "placeholder-key-cap",
                    }
                    if req_cap is not None:
                        payload["max_matches"] = req_cap
                    req = self._json_post_req(url, "/api/search/stream", payload, csrf=csrf)
                    with urllib.request.urlopen(req, timeout=5) as resp:
                        self.assertEqual(resp.status, 200)
                        resp.read()
            self.assertEqual(seen_caps, [48, 120, 200])
        finally:
            srv.stop()

    def test_offline_local_logo_match_stream_runs_real_solver(self) -> None:
        """Issue #97 + #135: offline local logo match runs real Rust/OpenCV solver and returns honest proposal."""
        srv = WebPreviewServer(port=0)
        url = srv.start(open_browser=False)
        try:
            csrf = self._fetch_csrf(url)
            req = self._json_post_req(
                url,
                "/api/search/stream",
                {"offline": True, "mode": "logo", "use_sample": True},
                csrf=csrf,
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                self.assertEqual(resp.status, 200)
                raw = resp.read().decode("utf-8")
            events = [json.loads(ln[6:]) for ln in raw.splitlines() if ln.startswith("data: ")]
            self.assertEqual(events[0]["type"], "init")
            self.assertTrue(events[0]["offline"])
            self.assertEqual([e for e in events if e["type"] == "causal_check"], [])
            prop_events = [e for e in events if e["type"] == "offline_proposal"]
            self.assertEqual(len(prop_events), 1)
            self.assertEqual(prop_events[0]["epistemic_status"], "proposal")
            self.assertEqual(events[-1]["type"], "complete")
            self.assertEqual(events[-1]["status"], "proposal")
            self.assertEqual(events[-1]["epistemic_status"], "proposal")
            self.assertEqual(events[-1]["box_xywh"], [1176, 599, 21, 30])
            self.assertEqual(events[-1]["match_count"], 1)
            self.assertLess(events[-1]["matches"][0]["score"], 0.99)
            self.assertGreater(events[-1]["matches"][0]["score"], 0.90)
            self.assertGreater(events[-1]["proposals"], 1000)
        finally:
            srv.stop()

    def test_live_logo_match_handles_tuple_box_xywh_from_real_finder(self) -> None:
        """Regression guard: real finder.find() returns tuple box_xywh; isolated from REPO_ROOT/.local/runs."""
        from jev_finder import finder
        from jev_finder.tui import engine

        def _fake_real_shape_find(board_cv, ref_cv, key, *, mode="auto", where=None, **_kwargs):
            self.assertEqual(mode, "auto")
            self.assertIsNone(where)
            return {
                "mode": "hybrid",
                "decision": "clear_pair",
                "proposals": 1479,
                "local_ms": 14.2,
                "status": "found",
                "presence": 0.82,
                "box_xywh": (1176, 599, 21, 30),
                "screen": [
                    {"box_xywh": (1176, 599, 21, 30), "correlation": 0.98, "score": 0.82},
                    {"box_xywh": (336, 851, 22, 26), "correlation": 0.85, "score": 0.02},
                ],
                "model": "jev-1.14.0",
                "metrics": {"requests": 1, "input_tokens": 955},
                "search_ms": 145.7,
            }

        with tempfile.TemporaryDirectory(prefix="jev_isolated_runs_") as iso_td:
            srv = WebPreviewServer(data_dir=Path(iso_td) / "data", port=0)
            url = srv.start(open_browser=False)
            try:
                csrf = self._fetch_csrf(url)
                with (
                    mock.patch.object(engine, "REPO_ROOT", Path(iso_td)),
                    mock.patch.object(finder, "find", side_effect=_fake_real_shape_find),
                ):
                    req = self._json_post_req(
                        url,
                        "/api/search/stream",
                        {
                            "demo": False,
                            "offline": False,
                            "mode": "logo",
                            "use_sample": True,
                            "logo_name": "typesafeLogo.png",
                            "query": "",
                            "where": "",
                            "api_key": "placeholder-live-logo-tuple",
                        },
                        csrf=csrf,
                    )
                    with urllib.request.urlopen(req, timeout=10) as resp:
                        self.assertEqual(resp.status, 200)
                        raw = resp.read().decode("utf-8")
                events = [json.loads(ln[6:]) for ln in raw.splitlines() if ln.startswith("data: ")]
                done = [e for e in events if e["type"] == "complete"][-1]
                self.assertEqual(done["status"], "found")
                self.assertEqual(done["epistemic_status"], "verified")
                self.assertEqual(done["match_count"], 1)
                self.assertEqual(done["box_xywh"], [1176, 599, 21, 30])
                self.assertEqual(done["matches"][0]["box_xywh"], [1176, 599, 21, 30])
                self.assertEqual(done["matches"][0]["match_kind"], "logo_rank")
                self.assertAlmostEqual(done["matches"][0]["score"], 0.82, places=2)
                self.assertAlmostEqual(done["matches"][0]["runner_up"], 0.02, places=2)
                self.assertTrue(Path(done["saved_dir"]).resolve().is_relative_to(Path(iso_td).resolve()))
                checks = [e for e in events if e["type"] == "causal_check"]
                self.assertEqual(len(checks), 2)
                self.assertTrue(checks[0]["accepted"])
                self.assertFalse(checks[1]["accepted"])
            finally:
                srv.stop()

    def test_same_second_logo_exports_do_not_overwrite_each_other(self) -> None:
        from jev_finder.tui import engine

        board = Image.new("RGB", (100, 100))
        source = Path(self._data_tmp.name) / "board.png"
        board.save(source)
        with mock.patch.object(engine, "REPO_ROOT", source.parent), mock.patch.object(engine, "datetime") as clock:
            clock.now.return_value.strftime.return_value = "20260101_000000"
            dirs = [
                engine.save_live_run_artifacts(
                    source, board, {"size_wh": [100, 100], "status": "found", "box_xywh": [x, 25, 20, 20]}
                )
                for x in (10, 70)
            ]
        self.assertNotEqual(*dirs)
        self.assertEqual([json.loads((d / "result.json").read_text())["box_xywh"][0] for d in dirs], [10, 70])

    def test_live_logo_reuses_only_exact_board_bytes_and_streams_before_export(self) -> None:
        import threading

        from jev_finder import finder, replay
        from jev_finder.tui import engine, web_preview

        root = Path(self._data_tmp.name)
        server = WebPreviewServer(data_dir=root)

        def png(color):
            stream = io.BytesIO()
            Image.new("RGB", (320, 180), color).save(stream, format="PNG")
            return stream.getvalue()

        first, second = png("red"), png("blue")
        server._store.add_board("same.png", second)
        chosen = server._store.add_board("same.png", first)
        entered, release = threading.Event(), threading.Event()

        def export(*args, **kwargs):
            entered.set()
            self.assertTrue(release.wait(timeout=5))
            return engine.save_live_run_artifacts(*args, **kwargs)

        outcome = {
            "mode": "rank", "requested_mode": "auto", "status": "found",
            "decision": "verified_rank", "box_xywh": [20, 40, 25, 30],
            "size_wh": [320, 180], "search_ms": 635,
            "metrics": {"requests": 1, "input_tokens": 250},
        }
        with (
            mock.patch.object(web_preview, "_decode_image_bgr", wraps=_decode_image_bgr) as decode,
            mock.patch.object(finder, "find", return_value=outcome) as find,
            mock.patch.object(web_preview, "save_live_run_artifacts", side_effect=export),
            mock.patch.object(replay, "read_image", wraps=replay.read_image) as replay_read,
            mock.patch.object(engine, "REPO_ROOT", root),
        ):
            logo_id = server._store.get_snapshot()["selected_logo_id"]
            with (
                mock.patch.object(finder.Jev, "ask") as ask,
                mock.patch.object(server._store, "get_saved_api_key") as read_key,
            ):
                with server._preview_lock:
                    self.assertFalse(server._prepare_logo_preview(chosen["id"], logo_id))
                    decode.assert_not_called()
                self.assertTrue(server._prepare_logo_preview(chosen["id"], logo_id))
                read_key.assert_not_called()
                ask.assert_not_called()
                find.assert_not_called()
            self.assertEqual(decode.call_count, 2)  # board and reference
            job = server._create_hunt_job({"mode": "logo", "api_key": "placeholder", "board_id": chosen["id"]})
            try:
                self.assertTrue(entered.wait(timeout=5))
                self.assertFalse(job.done)
                self.assertEqual(job.events[-1]["type"], "result")
                self.assertEqual(job.events[-1]["box_xywh"], outcome["box_xywh"])
                self.assertNotIn("saved_dir", job.events[-1])
            finally:
                release.set()
                with job.cond:
                    self.assertTrue(job.cond.wait_for(lambda: job.done, timeout=5))
            done = job.events[-1]
            self.assertEqual(done["type"], "complete")
            # Screenless rank fixture MUST NOT fabricate 0.90 / 0 / 0.90 causal metrics!
            rank_m = done["matches"][0]
            self.assertEqual(rank_m["match_kind"], "rank")
            self.assertIsNone(rank_m["score"])
            self.assertIsNone(rank_m["hidden"])
            self.assertIsNone(rank_m["causal_drop"])
            saved = server._store.get_run(done["saved_run_id"])["events"]
            self.assertNotIn("result", [e["type"] for e in saved])
            self.assertTrue((Path(done["saved_dir"]) / "replay.html").is_file())
            replay_read.assert_called_once_with(server._logo_path)
            self.assertEqual(decode.call_count, 2)
            self.assertIs(find.call_args.kwargs["proposal_cache"], server._proposal_cache)
            used = find.call_args.args[0]
            self.assertFalse(used.flags.writeable)
            self.assertEqual(used[0, 0].tolist(), [0, 0, 255])
            self.assertEqual(server._decode_board(second)[0, 0].tolist(), [255, 0, 0])
            self.assertIsNot(server._decode_board(first), used)
            self.assertEqual(decode.call_count, 4)

    def test_auto_rank_reports_selected_crop_beyond_first_four_in_saved_replays(self) -> None:
        from jev_finder import finder
        from jev_finder.tui import engine
        from jev_finder.tui.web_preview import _HuntJob

        root = Path(self._data_tmp.name)
        board = root / "board.png"
        Image.new("RGB", (320, 180)).save(board)
        server = WebPreviewServer(board_path=board, data_dir=root)
        # Proposal order differs from Jev's ranking. Rank 1 failed the stroke check.
        screen = [
            {"box_xywh": (40 * i, 20, 28, 36), "rank": rank, "score": (10 - rank) / 10,
             "stroke_distance": 2.5 if rank == 2 else 7.0}
            for i, rank in enumerate((6, 5, 4, 3, 1, 2))
        ]
        result = {
            "mode": "rank", "requested_mode": "auto", "decision": "verified_rank",
            "status": "found", "box_xywh": screen[-1]["box_xywh"], "selected_rank": 2,
            "size_wh": [320, 180], "screen": screen, "max_distance": 4.0, "shortlist_size": 3,
            "metrics": {"requests": 1, "input_tokens": 420},
        }
        job = _HuntJob("rank")
        with mock.patch.object(engine, "REPO_ROOT", root), mock.patch.object(finder, "find", return_value=result):
            server._run_hunt_job(job, {}, "logo", False, "placeholder")
        done = job.events[-1]
        self.assertEqual(done["type"], "complete")
        match, = done["matches"]
        self.assertEqual(match["box_xywh"], list(result["box_xywh"]))
        self.assertEqual((match["score"], match["rank"], match["stroke_distance"]), (0.8, 2, 2.5))
        self.assertEqual(match["runner_up"], 0.9)
        saved = server._store.get_run(done["saved_run_id"])["events"]
        self.assertEqual(saved[-1]["matches"], done["matches"])
        checks = [ev for ev in saved if ev["type"] == "causal_check"]
        self.assertEqual([ev["rank"] for ev in checks], [2, 1, 3, 4])
        accepted, = [ev for ev in checks if ev["accepted"]]
        self.assertEqual(accepted["box_xywh"], match["box_xywh"])
        self.assertEqual(accepted["score"], match["score"])
        html = (Path(done["saved_dir"]) / "replay.html").read_text(encoding="utf-8")
        data, _ = json.JSONDecoder().raw_decode(html.split("const data=", 1)[1])
        self.assertEqual(data["selected_rank"], 2)
        self.assertEqual(data["screen"][1]["box_xywh"], match["box_xywh"])

    def test_persistent_library_saved_key_and_auto_recorded_run_replays(self) -> None:
        """Issue #101: persistent boards/logos with X remove, saved API key with X remove, and auto-recorded replays."""
        with tempfile.TemporaryDirectory(prefix="jev_lib_persist_") as td:
            data_dir = Path(td)

            def _post_json(base_url: str, path: str, body: dict[str, object], csrf: str) -> dict[str, object]:
                req = self._json_post_req(base_url, path, body, csrf=csrf)
                with urllib.request.urlopen(req, timeout=10) as resp:
                    self.assertEqual(resp.status, 200)
                    return json.loads(resp.read().decode("utf-8"))

            # Build a tiny animated GIF board + PNG custom logo to test GIF fallback & persistence!
            gif_buf = io.BytesIO()
            Image.new("RGB", (180, 120), (40, 80, 140)).save(gif_buf, format="GIF")
            gif_du = "data:image/gif;base64," + base64.b64encode(gif_buf.getvalue()).decode("ascii")

            logo_buf = io.BytesIO()
            Image.new("RGB", (64, 64), (255, 30, 138)).save(logo_buf, format="PNG")
            logo_du = "data:image/png;base64," + base64.b64encode(logo_buf.getvalue()).decode("ascii")

            # Launch #1: remove default, upload board+logo, save API key, run auto-recorded offline search
            srv1 = WebPreviewServer(data_dir=data_dir, port=0)
            url1 = srv1.start(open_browser=False)
            try:
                csrf1 = self._fetch_csrf(url1)
                with urllib.request.urlopen(url1 + "api/library", timeout=3) as r:
                    snap0 = json.loads(r.read().decode("utf-8"))
                self.assertEqual([b["id"] for b in snap0["boards"]], ["default:typesafe", "default:toys"])
                self.assertEqual([lg["id"] for lg in snap0["logos"]], ["default:typesafe_logo"])
                self.assertFalse(snap0["has_saved_key"])
                self.assertEqual(snap0["runs"], [])

                # Remove default Toys Spread via X button API
                rm_def = _post_json(url1, "/api/library/boards/delete", {"id": "default:toys"}, csrf1)
                self.assertEqual([b["id"] for b in rm_def["library"]["boards"]], ["default:typesafe"])
                self.assertTrue(rm_def["library"]["has_hidden_defaults"])

                # Upload custom GIF board & custom PNG logo
                added_b = _post_json(url1, "/api/library/boards", {"name": "cat_test.gif", "data_url": gif_du}, csrf1)
                custom_board_id = added_b["item"]["id"]
                self.assertEqual(added_b["library"]["selected_board_id"], custom_board_id)

                added_l = _post_json(url1, "/api/library/logos", {"name": "my_logo.png", "data_url": logo_du}, csrf1)
                custom_logo_id = added_l["item"]["id"]
                self.assertEqual(added_l["library"]["selected_logo_id"], custom_logo_id)

                # Save API key and verify raw secret NEVER appears in /api/library or /api/state
                fake_secret = "placeholder-saved-key-9999"
                saved_k = _post_json(url1, "/api/saved-key", {"api_key": fake_secret}, csrf1)
                self.assertTrue(saved_k["library"]["has_saved_key"])
                self.assertNotIn(fake_secret, json.dumps(saved_k))
                with urllib.request.urlopen(url1 + "api/state", timeout=3) as r:
                    st_raw = r.read().decode("utf-8")
                    self.assertNotIn(fake_secret, st_raw)
                    self.assertTrue(json.loads(st_raw)["has_saved_key"])

                # Run offline logo match on default TypeSafe board -> must auto-record a replay!
                run_req = self._json_post_req(
                    url1,
                    "/api/search/stream",
                    {
                        "offline": True,
                        "mode": "logo",
                        "board_id": "default:typesafe",
                        "logo_id": "default:typesafe_logo",
                    },
                    csrf=csrf1,
                )
                with urllib.request.urlopen(run_req, timeout=15) as r:
                    sse_raw = r.read().decode("utf-8")
                evs = [json.loads(ln[6:]) for ln in sse_raw.splitlines() if ln.startswith("data: ")]
                done_ev = [e for e in evs if e["type"] == "complete"][-1]
                self.assertEqual(done_ev["status"], "proposal")
                self.assertEqual(done_ev["epistemic_status"], "proposal")
                saved_run_id = done_ev.get("saved_run_id")
                self.assertTrue(saved_run_id)
            finally:
                srv1.stop()

            # Launch #2 (simulated app restart!): everything must still be persisted!
            srv2 = WebPreviewServer(data_dir=data_dir, port=0)
            url2 = srv2.start(open_browser=False)
            try:
                csrf2 = self._fetch_csrf(url2)
                with urllib.request.urlopen(url2 + "api/library", timeout=3) as r:
                    snap2 = json.loads(r.read().decode("utf-8"))
                board_ids = [b["id"] for b in snap2["boards"]]
                logo_ids = [lg["id"] for lg in snap2["logos"]]
                self.assertIn(custom_board_id, board_ids)
                self.assertNotIn("default:toys", board_ids)
                self.assertIn(custom_logo_id, logo_ids)
                self.assertEqual(snap2["selected_board_id"], custom_board_id)
                self.assertEqual(snap2["selected_logo_id"], custom_logo_id)
                self.assertTrue(snap2["has_saved_key"])
                self.assertEqual(len(snap2["runs"]), 1)
                self.assertEqual(snap2["runs"][0]["id"], saved_run_id)

                # Fetch saved board image, saved run events, and saved run board image
                with urllib.request.urlopen(url2 + f"api/library/image/board/{custom_board_id}", timeout=3) as r:
                    self.assertEqual(r.status, 200)
                    self.assertGreater(len(r.read()), 50)
                with urllib.request.urlopen(url2 + f"api/runs/{saved_run_id}", timeout=3) as r:
                    rec = json.loads(r.read().decode("utf-8"))
                    self.assertTrue(rec["ok"])
                    self.assertEqual(rec["meta"]["match_count"], 1)
                    self.assertEqual(rec["events"][-1]["type"], "complete")
                with urllib.request.urlopen(url2 + f"api/runs/{saved_run_id}/board", timeout=3) as r:
                    self.assertEqual(r.status, 200)
                    self.assertEqual(r.read()[:2], b"\xff\xd8")

                # Remove saved key, custom board, custom logo, saved run, and restore defaults
                after_k = _post_json(url2, "/api/saved-key/delete", {}, csrf2)
                self.assertFalse(after_k["library"]["has_saved_key"])

                after_b = _post_json(url2, "/api/library/boards/delete", {"id": custom_board_id}, csrf2)
                self.assertNotIn(custom_board_id, [b["id"] for b in after_b["library"]["boards"]])

                after_l = _post_json(url2, "/api/library/logos/delete", {"id": custom_logo_id}, csrf2)
                self.assertNotIn(custom_logo_id, [lg["id"] for lg in after_l["library"]["logos"]])

                after_r = _post_json(url2, "/api/runs/delete", {"id": saved_run_id}, csrf2)
                self.assertEqual(after_r["library"]["runs"], [])

                restored = _post_json(url2, "/api/library/restore-defaults", {"kind": "all"}, csrf2)
                self.assertIn("default:toys", [b["id"] for b in restored["library"]["boards"]])
                self.assertFalse(restored["library"]["has_hidden_defaults"])
            finally:
                srv2.stop()

    def test_uploaded_png_preserves_silhouettes_encoded_in_alpha(self) -> None:
        for mode, edge, fill in (
            ("RGBA", (0, 0, 0, 128), (0, 0, 0, 255)),
            ("LA", (0, 128), (0, 255)),
            ("P", 1, 2),
        ):
            with self.subTest(mode=mode):
                image = Image.new(mode, (16, 12), 0)
                if mode == "P":
                    image.putpalette([0, 0, 0] * 3)
                    image.info["transparency"] = bytes([0, 128, 255])
                image.paste(fill, (4, 3, 12, 9))
                image.putpixel((4, 2), edge)
                buf = io.BytesIO()
                image.save(buf, format="PNG")
                decoded = _decode_image_bgr(buf.getvalue())
                self.assertEqual(decoded.shape, (12, 16, 3))
                self.assertEqual(decoded[0, 0].tolist(), [255] * 3)
                self.assertEqual(decoded[2, 4].tolist(), [127] * 3)
                self.assertEqual(decoded[5, 6].tolist(), [0] * 3)

    def test_multimodal_target_image_ui_persistence_and_stream_wiring(self) -> None:
        """Issue #103: Target Image (optional) / Target Image/s (optional) UI, persistence, and reference_images wiring."""
        import urllib.error

        from jev_finder import finder

        with tempfile.TemporaryDirectory(prefix="jev_mm_ui_") as td:
            data_dir = Path(td)

            def _post_json(base_url: str, path: str, body: dict[str, object], csrf: str) -> dict[str, object]:
                req = self._json_post_req(base_url, path, body, csrf=csrf)
                with urllib.request.urlopen(req, timeout=10) as resp:
                    self.assertEqual(resp.status, 200)
                    return json.loads(resp.read().decode("utf-8"))

            def _png_data_url(w: int, h: int, color: tuple[int, int, int]) -> str:
                buf = io.BytesIO()
                Image.new("RGB", (w, h), color).save(buf, format="PNG")
                return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

            ref1_du = _png_data_url(48, 36, (40, 210, 90))
            ref2_du = _png_data_url(60, 44, (220, 60, 140))

            srv1 = WebPreviewServer(data_dir=data_dir, port=0)
            url1 = srv1.start(open_browser=False)
            try:
                csrf1 = self._fetch_csrf(url1)
                # 1. Verify HTML/JS mode-aware copy, state hooks, and valid JS syntax via node --check
                with urllib.request.urlopen(url1, timeout=3) as resp:
                    self.assertEqual(resp.status, 200)
                    html = resp.read().decode("utf-8")

                for token in (
                    "Target Logo",
                    "Target Image (optional)",
                    "Target Image/s (optional)",
                    "Describe a target in plain English, select a Target Image, or combine both.",
                    "Enter comma-separated targets in plain English, select Target Image/s, or combine both.",
                    "+ Add Target Logo",
                    "+ Add Target Image",
                    "Optional reference image to guide Jev alongside your text (or search by image alone).",
                    "Optional reference image(s) to guide Jev alongside your text (or search by images alone).",
                    "clearTargetRefs",
                    "selectedFindRefId",
                    "selectedFindAllRefIds",
                    "/api/library/find-ref/select",
                    "/api/library/find-all-refs/set",
                ):
                    self.assertIn(token, html, f"Missing Issue #103 UI token: {token}")

                script_match = re.search(r"<script>\s*(.*?)\s*</script>", html, re.DOTALL)
                self.assertIsNotNone(script_match)
                assert script_match is not None
                js_code = script_match.group(1)
                self.assertNotIn("{{", js_code)
                self.assertNotIn("}}", js_code)
                node_exe = shutil.which("node")
                if node_exe:
                    js_path = data_dir / "check_issue103.js"
                    js_path.write_text(js_code, encoding="utf-8")
                    proc = subprocess.run(
                        [node_exe, "--check", str(js_path)],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    self.assertEqual(proc.returncode, 0, f"node --check failed:\n{proc.stderr}")

                # 2. Add target images in find & find_all modes without clobbering Logo Match selection
                added1 = _post_json(url1, "/api/library/logos", {"name": "octopus_ref.png", "data_url": ref1_du, "mode": "find"}, csrf1)
                ref1_id = str(added1["item"]["id"])
                self.assertEqual(added1["library"]["selected_logo_id"], "default:typesafe_logo")
                self.assertEqual(added1["library"]["selected_find_ref_id"], ref1_id)

                # Toggle off by selecting the same ID again, then toggle back on
                toggled_off = _post_json(url1, "/api/library/find-ref/select", {"id": ref1_id}, csrf1)
                self.assertEqual(toggled_off["library"]["selected_find_ref_id"], "")
                toggled_on = _post_json(url1, "/api/library/find-ref/select", {"id": ref1_id}, csrf1)
                self.assertEqual(toggled_on["library"]["selected_find_ref_id"], ref1_id)

                # Add second target image in find_all mode and multi-select both custom images + default
                added2 = _post_json(url1, "/api/library/logos", {"name": "star_ref.png", "data_url": ref2_du, "mode": "find_all"}, csrf1)
                ref2_id = str(added2["item"]["id"])
                self.assertEqual(added2["library"]["selected_find_all_ref_ids"], [ref2_id])
                self.assertEqual(added2["library"]["selected_find_ref_id"], ref1_id)

                multi_set = _post_json(
                    url1,
                    "/api/library/find-all-refs/set",
                    {"ids": [ref1_id, ref2_id, "default:typesafe_logo", ref1_id]},
                    csrf1,
                )
                self.assertEqual(
                    multi_set["library"]["selected_find_all_ref_ids"],
                    [ref1_id, ref2_id, "default:typesafe_logo"],
                )
            finally:
                srv1.stop()

            # 3. Simulated restart: selections must persist intact, and deletion must prune all modes!
            srv2 = WebPreviewServer(data_dir=data_dir, port=0)
            url2 = srv2.start(open_browser=False)
            try:
                csrf2 = self._fetch_csrf(url2)
                with urllib.request.urlopen(url2 + "api/library", timeout=3) as r:
                    snap2 = json.loads(r.read().decode("utf-8"))
                self.assertEqual(snap2["selected_logo_id"], "default:typesafe_logo")
                self.assertEqual(snap2["selected_find_ref_id"], ref1_id)
                self.assertEqual(
                    snap2["selected_find_all_ref_ids"],
                    [ref1_id, ref2_id, "default:typesafe_logo"],
                )

                # 4. POST /api/search/stream in find (image-only query="") and find_all (image+text) passes decoded reference_images
                calls: list[dict[str, object]] = []

                def _fake_find_anything_mm(
                    board_bgr,
                    query,
                    api_key,
                    *,
                    find_all=False,
                    max_matches=48,
                    on_event=None,
                    reference_images=None,
                ):
                    calls.append(
                        {
                            "query": query,
                            "find_all": find_all,
                            "ref_shapes": [img.shape for img in (reference_images or [])],
                        }
                    )
                    if on_event is not None:
                        on_event({"type": "init", "mode": "find_all" if find_all else "find", "query": query, "size_wh": [1671, 941]})
                    return {
                        "status": "found",
                        "decision": "causal_verified",
                        "box_xywh": [120, 90, 42, 38],
                        "matches": [
                            {"box_xywh": [120, 90, 42, 38], "score": 0.93, "hidden": 0.04, "causal_drop": 0.89},
                        ],
                        "metrics": {"requests": 2, "input_tokens": 3100},
                        "search_ms": 240.0,
                    }

                with mock.patch.object(finder, "find_anything", new=_fake_find_anything_mm):
                    # 4a. Find One with EMPTY query="" and 1 target image (image-only search!)
                    req_find_img_only = self._json_post_req(
                        url2,
                        "/api/search/stream",
                        {
                            "demo": False,
                            "mode": "find",
                            "query": "",
                            "ref_ids": [ref1_id],
                            "board_id": "default:typesafe",
                            "api_key": "placeholder-mm-key-1",
                        },
                        csrf=csrf2,
                    )
                    with urllib.request.urlopen(req_find_img_only, timeout=5) as resp:
                        raw_one = resp.read().decode("utf-8")
                    evs_one = [json.loads(ln[6:]) for ln in raw_one.splitlines() if ln.startswith("data: ")]
                    done_one = [e for e in evs_one if e["type"] == "complete"][-1]
                    self.assertEqual(done_one["status"], "found")
                    self.assertEqual(done_one["ref_count"], 1)
                    self.assertEqual(done_one["match_count"], 1)
                    self.assertTrue(done_one.get("saved_run_id"))

                    # Check ref_count persisted on saved run meta
                    with urllib.request.urlopen(url2 + f"api/runs/{done_one['saved_run_id']}", timeout=3) as r_run:
                        run_rec = json.loads(r_run.read().decode("utf-8"))
                    self.assertEqual(run_rec["meta"]["ref_count"], 1)

                    # 4b. Find All with query + 2 target images
                    req_all_mm = self._json_post_req(
                        url2,
                        "/api/search/stream",
                        {
                            "demo": False,
                            "mode": "find_all",
                            "query": "green toys",
                            "ref_ids": [ref1_id, ref2_id],
                            "board_id": "default:typesafe",
                            "api_key": "placeholder-mm-key-2",
                        },
                        csrf=csrf2,
                    )
                    with urllib.request.urlopen(req_all_mm, timeout=5) as resp:
                        raw_all = resp.read().decode("utf-8")
                    evs_all = [json.loads(ln[6:]) for ln in raw_all.splitlines() if ln.startswith("data: ")]
                    done_all = [e for e in evs_all if e["type"] == "complete"][-1]
                    self.assertEqual(done_all["status"], "found")
                    self.assertEqual(done_all["ref_count"], 2)

                    # 4c. Empty query AND empty ref_ids emits an SSE error cleanly
                    req_empty = self._json_post_req(
                        url2,
                        "/api/search/stream",
                        {
                            "demo": False,
                            "mode": "find",
                            "query": "",
                            "ref_ids": [],
                            "board_id": "default:typesafe",
                            "api_key": "placeholder-mm-key-3",
                        },
                        csrf=csrf2,
                    )
                    with urllib.request.urlopen(req_empty, timeout=5) as resp:
                        raw_empty = resp.read().decode("utf-8")
                    evs_empty = [json.loads(ln[6:]) for ln in raw_empty.splitlines() if ln.startswith("data: ")]
                    self.assertEqual(evs_empty[-1]["type"], "error")

                    # 4d. Nonexistent ref_id fails fast with HTTP 400
                    req_missing_ref = self._json_post_req(
                        url2,
                        "/api/search/start",
                        {
                            "demo": False,
                            "mode": "find",
                            "query": "",
                            "ref_ids": ["l_doesnotexist"],
                            "board_id": "default:typesafe",
                            "api_key": "placeholder-mm-key-4",
                        },
                        csrf=csrf2,
                    )
                    with self.assertRaises(urllib.error.HTTPError) as http_err:
                        urllib.request.urlopen(req_missing_ref, timeout=5)
                    self.assertEqual(http_err.exception.code, 400)

                self.assertEqual(len(calls), 2)
                self.assertEqual(calls[0]["query"], "")
                self.assertFalse(calls[0]["find_all"])
                self.assertEqual(calls[0]["ref_shapes"], [(36, 48, 3)])
                self.assertEqual(calls[1]["query"], "green toys")
                self.assertTrue(calls[1]["find_all"])
                self.assertEqual(calls[1]["ref_shapes"], [(36, 48, 3), (44, 60, 3)])

                # 5. Backwards compatibility when finder.find_anything does NOT declare reference_images
                legacy_calls: list[str] = []

                def _fake_find_anything_legacy(board_bgr, query, api_key, *, find_all=False, max_matches=48, on_event=None):
                    legacy_calls.append(query)
                    return {
                        "status": "found",
                        "decision": "causal_verified",
                        "box_xywh": [10, 10, 20, 20],
                        "matches": [{"box_xywh": [10, 10, 20, 20], "score": 0.9, "hidden": 0.05, "causal_drop": 0.85}],
                        "metrics": {"requests": 1, "input_tokens": 900},
                        "search_ms": 110.0,
                    }

                with mock.patch.object(finder, "find_anything", new=_fake_find_anything_legacy):
                    req_legacy = self._json_post_req(
                        url2,
                        "/api/search/stream",
                        {
                            "demo": False,
                            "mode": "find",
                            "query": "",
                            "ref_ids": [ref1_id],
                            "board_id": "default:typesafe",
                            "api_key": "placeholder-mm-key-legacy",
                        },
                        csrf=csrf2,
                    )
                    with urllib.request.urlopen(req_legacy, timeout=5) as resp:
                        raw_leg = resp.read().decode("utf-8")
                    evs_leg = [json.loads(ln[6:]) for ln in raw_leg.splitlines() if ln.startswith("data: ")]
                    self.assertEqual(evs_leg[-1]["type"], "complete")
                    self.assertEqual(legacy_calls, [""])

                # 6. Deleting ref1_id prunes it from BOTH selected_find_ref_id and selected_find_all_ref_ids
                after_del = _post_json(url2, "/api/library/logos/delete", {"id": ref1_id}, csrf2)
                self.assertEqual(after_del["library"]["selected_find_ref_id"], "")
                self.assertEqual(
                    after_del["library"]["selected_find_all_ref_ids"],
                    [ref2_id, "default:typesafe_logo"],
                )
            finally:
                srv2.stop()

    # -----------------------------------------------------------------------
    # 7. Ticket #135 (PR-3B): Localhost Security, Concurrency, Epistemic Honesty & Chrome
    # -----------------------------------------------------------------------
    def test_localhost_security_host_origin_csrf_csp_content_length_and_scrubbed_errors(self) -> None:
        """Verify Host/Origin/Referer/CSRF 403s, CSP/nosniff headers, 400/413 body caps, and scrubbed /api/search."""
        import http.client
        import urllib.error
        from urllib.parse import urlsplit

        from jev_finder.tui import web_preview

        srv = WebPreviewServer(port=0)
        url = srv.start(open_browser=False)
        parsed = urlsplit(url)
        assert parsed.hostname and parsed.port
        try:
            csrf = self._fetch_csrf(url)

            # 1. GET / delivers strict CSP + X-Content-Type-Options: nosniff
            with urllib.request.urlopen(url, timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                csp = resp.headers.get("Content-Security-Policy", "")
                self.assertEqual(csp, web_preview.STUDIO_CSP)
                self.assertIn("frame-ancestors 'none'", csp)
                self.assertIn("base-uri 'none'", csp)
                self.assertEqual(resp.headers.get("X-Content-Type-Options"), "nosniff")

            def _raw_http(
                method: str,
                path: str,
                headers: dict[str, str],
                body: bytes = b"",
            ) -> tuple[int, bytes]:
                conn = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=3)
                try:
                    conn.putrequest(method, path, skip_host=True, skip_accept_encoding=True)
                    for hk, hv in headers.items():
                        conn.putheader(hk, hv)
                    conn.endheaders()
                    if body:
                        conn.send(body)
                    r = conn.getresponse()
                    return r.status, r.read()
                finally:
                    conn.close()

            valid_host = f"127.0.0.1:{parsed.port}"
            ok_body = b'{"key":"m"}'

            # 2. Bad / missing Host rejected with 403 (DNS rebinding guard)
            for bad_host in ("evil.example.com", "127.0.0.1.evil.com:8000", ""):
                hdrs = {"Host": bad_host} if bad_host else {}
                st, _ = _raw_http("GET", "/api/state", hdrs)
                self.assertEqual(st, 403, f"Expected 403 for Host={bad_host!r}")

            # 3. Bad Origin / null Origin / bad Referer rejected with 403
            for bad_hdr in (
                {"Host": valid_host, "Origin": "https://evil.example.com", "X-Jev-CSRF": csrf, "Content-Length": str(len(ok_body))},
                {"Host": valid_host, "Origin": "null", "X-Jev-CSRF": csrf, "Content-Length": str(len(ok_body))},
                {"Host": valid_host, "Referer": "https://attacker.invalid/pwn", "X-Jev-CSRF": csrf, "Content-Length": str(len(ok_body))},
            ):
                st, _ = _raw_http("POST", "/api/key", bad_hdr, ok_body)
                self.assertEqual(st, 403, f"Expected 403 for headers={bad_hdr}")

            # 4. Missing or wrong X-Jev-CSRF rejected with 403 on ALL mutating endpoints + DELETE
            for route in (
                "/api/key",
                "/api/saved-key",
                "/api/library/boards/delete",
                "/api/search/start",
                "/api/search/cancel",
                "/api/search",
            ):
                for bad_token in (None, "", "wrong-csrf-token"):
                    hdrs = {"Host": valid_host, "Content-Type": "application/json", "Content-Length": str(len(ok_body))}
                    if bad_token is not None:
                        hdrs["X-Jev-CSRF"] = bad_token
                    st, _ = _raw_http("POST", route, hdrs, ok_body)
                    self.assertEqual(st, 403, f"Expected 403 on {route} with token={bad_token!r}")
            st_del, _ = _raw_http("DELETE", "/api/runs/run_1", {"Host": valid_host})
            self.assertEqual(st_del, 403)

            # 5. Missing / invalid / negative Content-Length -> 400; > MAX_UPLOAD_BYTES -> 413 (before read!)
            for cl_val in (None, "abc", "-5", "+10"):
                hdrs = {"Host": valid_host, "X-Jev-CSRF": csrf, "Content-Type": "application/json"}
                if cl_val is not None:
                    hdrs["Content-Length"] = cl_val
                st, _ = _raw_http("POST", "/api/key", hdrs)
                self.assertEqual(st, 400, f"Expected 400 for Content-Length={cl_val!r}")

            st_huge, _ = _raw_http(
                "POST",
                "/api/search/start",
                {
                    "Host": valid_host,
                    "X-Jev-CSRF": csrf,
                    "Content-Type": "application/json",
                    "Content-Length": str(web_preview.MAX_UPLOAD_BYTES + 1024),
                },
            )
            self.assertEqual(st_huge, 413)

            # 6. Legacy /api/search scrubs raw tracebacks, filesystem paths, and secrets
            buf = io.BytesIO()
            Image.new("RGB", (32, 32), (10, 20, 30)).save(buf, format="PNG")
            du = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
            leaked_secret = "SECRET-LEGACY-KEY-987654"
            with mock.patch.object(
                web_preview,
                "run_live_search",
                side_effect=RuntimeError(rf"crash at C:\Users\victim\private.txt key={leaked_secret}"),
            ):
                req = self._json_post_req(
                    url,
                    "/api/search",
                    {"board_data_url": du, "api_key": leaked_secret, "prompt": "logo"},
                    csrf=csrf,
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx_err:
                    urllib.request.urlopen(req, timeout=5)
                self.assertEqual(ctx_err.exception.code, 400)
                err_body = ctx_err.exception.read().decode("utf-8")
                self.assertNotIn(leaked_secret, err_body)
                self.assertNotIn("victim", err_body)
                self.assertNotIn("private.txt", err_body)
        finally:
            srv.stop()

    def test_search_cancel_evicted_live_board_404_cv_error_and_coalescing_prep(self) -> None:
        """Verify /api/search/cancel, evicted ?job= 404, cv2.error SSE scrubbing, thumbnails & coalescing prep."""
        import threading
        import urllib.error

        import cv2

        from jev_finder import finder

        srv = WebPreviewServer(port=0)
        url = srv.start(open_browser=False)
        started_evt = threading.Event()
        release_evt = threading.Event()
        try:
            csrf = self._fetch_csrf(url)

            # 1. Start blocking hunt with live board, then cancel via POST /api/search/cancel
            buf = io.BytesIO()
            Image.new("RGB", (64, 48), (12, 180, 90)).save(buf, format="PNG")
            du = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

            def _slow_find(board_bgr, query, api_key, *, find_all=False, max_matches=48, on_event=None):
                started_evt.set()
                release_evt.wait(timeout=5.0)
                return {"status": "found", "matches": [], "metrics": {"requests": 1, "input_tokens": 100}}

            with mock.patch.object(finder, "find_anything", new=_slow_find):
                req = self._json_post_req(
                    url,
                    "/api/search/start",
                    {"mode": "find", "query": "star", "board_data_url": du, "api_key": "placeholder-cancel"},
                    csrf=csrf,
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    started = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(started_evt.wait(timeout=3.0))

                # Evicted / unknown ?job=<id> MUST return HTTP 404 (never fall back to latest live board!)
                with self.assertRaises(urllib.error.HTTPError) as evict_err:
                    urllib.request.urlopen(url + "api/live-board?job=evicted_missing_job", timeout=3)
                self.assertEqual(evict_err.exception.code, 404)

                # Cancel the in-flight job cleanly
                cancel_req = self._json_post_req(
                    url,
                    "/api/search/cancel",
                    {"job_id": started["job_id"]},
                    csrf=csrf,
                )
                with urllib.request.urlopen(cancel_req, timeout=5) as c_resp:
                    c_data = json.loads(c_resp.read().decode("utf-8"))
                self.assertTrue(c_data["ok"])
                self.assertTrue(c_data["cancelled"])

                job = srv._jobs[started["job_id"]]
                self.assertTrue(job.is_cancelled)
                self.assertTrue(job.done)
                with urllib.request.urlopen(url.rstrip("/") + started["stream_url"], timeout=5) as sse_resp:
                    sse_raw = sse_resp.read().decode("utf-8")
                evs = [json.loads(ln[6:]) for ln in sse_raw.splitlines() if ln.startswith("data: ")]
                self.assertEqual(evs[-1]["type"], "cancelled")
            release_evt.set()

            # 2. cv2.error inside solver emits scrubbed SSE error event (never hangs!)
            with mock.patch.object(finder, "find_anything", side_effect=cv2.error("bad matrix")):
                err_req = self._json_post_req(
                    url,
                    "/api/search/stream",
                    {"mode": "find", "query": "target", "use_sample": True, "api_key": "placeholder-cv-err"},
                    csrf=csrf,
                )
                with urllib.request.urlopen(err_req, timeout=5) as resp:
                    err_raw = resp.read().decode("utf-8")
                err_evs = [json.loads(ln[6:]) for ln in err_raw.splitlines() if ln.startswith("data: ")]
                self.assertEqual(err_evs[-1]["type"], "error")
                self.assertEqual(err_evs[-1]["epistemic_status"], "failed")

            # 3. Coalescing preview prep skips/invalidates on --where or non-logo mode
            for skip_body in (
                {"board_id": "default:typesafe", "logo_id": "default:typesafe_logo", "where": "left side", "mode": "logo"},
                {"board_id": "default:typesafe", "logo_id": "default:typesafe_logo", "where": "", "mode": "find"},
                {"cancel": True},
            ):
                p_req = self._json_post_req(url, "/api/search/prepare", skip_body, csrf=csrf)
                with urllib.request.urlopen(p_req, timeout=5) as p_resp:
                    p_data = json.loads(p_resp.read().decode("utf-8"))
                self.assertFalse(p_data["ready"])
                self.assertTrue(p_data["skipped"])

            # 4. Thumbnail endpoint returns compact images for sidebar boards & logos
            with urllib.request.urlopen(url + "api/library/thumb/board/default:typesafe", timeout=5) as t_resp:
                self.assertEqual(t_resp.status, 200)
                with Image.open(io.BytesIO(t_resp.read())) as tim:
                    self.assertLessEqual(max(tim.size), 320)
            with urllib.request.urlopen(url + "api/library/thumb/logo/default:typesafe_logo", timeout=5) as l_resp:
                self.assertEqual(l_resp.status, 200)
                with Image.open(io.BytesIO(l_resp.read())) as lim:
                    self.assertLessEqual(max(lim.size), 128)
        finally:
            release_evt.set()
            srv.stop()

    def test_chunked_audio_range_and_immediate_run_persistence_on_export_oserror(self) -> None:
        """Verify chunked HTTP Range audio (206/416), immediate LibraryStore persistence, and /replay route."""
        import urllib.error

        from jev_finder import finder
        from jev_finder.tui import web_preview

        with tempfile.TemporaryDirectory(prefix="jev_audio_replay_") as td:
            root = Path(td)
            wav_path = root / "river_solo.wav"
            wav_bytes = _make_sample_wav_bytes()
            wav_path.write_bytes(wav_bytes)

            srv = WebPreviewServer(data_dir=root / "data", audio_path_getter=lambda: wav_path, port=0)
            url = srv.start(open_browser=False)
            try:
                csrf = self._fetch_csrf(url)

                # 1. Chunked Range request returns exact 206 slice; out-of-range returns 416
                r_req = urllib.request.Request(url + "api/audio", headers={"Range": "bytes=0-63"})
                with urllib.request.urlopen(r_req, timeout=3) as resp:
                    self.assertEqual(resp.status, 206)
                    self.assertEqual(resp.headers.get("Content-Range"), f"bytes 0-63/{len(wav_bytes)}")
                    self.assertEqual(resp.read(), wav_bytes[:64])

                bad_r_req = urllib.request.Request(url + "api/audio", headers={"Range": f"bytes={len(wav_bytes) + 100}-"})
                with self.assertRaises(urllib.error.HTTPError) as range_err:
                    urllib.request.urlopen(bad_r_req, timeout=3)
                self.assertEqual(range_err.exception.code, 416)

                # 2. Immediate LibraryStore persistence survives save_live_run_artifacts OSError!
                outcome = {
                    "mode": "rank",
                    "requested_mode": "auto",
                    "status": "found",
                    "decision": "verified_comparative",
                    "box_xywh": [1176, 599, 21, 30],
                    "selected_rank": 1,
                    "max_distance": 4.0,
                    "size_wh": [1671, 941],
                    "search_ms": 210.0,
                    "model": "jev-1.16.0",
                    "metrics": {"requests": 3, "input_tokens": 2400},
                    "where_routing": {"needs_visual": 0.9, "needs_position": 0.2, "active_gates": ["visual_context"]},
                    "comparative": {"accepted": True, "margin_vs_none": 0.42, "none_ratio": 3.1, "p_any_exact": 0.88},
                    "truncated": True,
                    "stop_reason": "budget_exhausted",
                    "screen": [
                        {"box_xywh": [1176, 599, 21, 30], "rank": 1, "score": 0.89, "stroke_distance": 1.8, "eligible_score": 0.92},
                        {"box_xywh": [336, 851, 22, 26], "rank": 2, "score": 0.91, "stroke_distance": 6.4, "eligible_score": 0.85},
                    ],
                }
                with (
                    mock.patch.object(finder, "find", return_value=outcome),
                    mock.patch.object(web_preview, "save_live_run_artifacts", side_effect=OSError("disk full")),
                ):
                    s_req = self._json_post_req(
                        url,
                        "/api/search/stream",
                        {"mode": "logo", "use_sample": True, "api_key": "placeholder-persist"},
                        csrf=csrf,
                    )
                    with urllib.request.urlopen(s_req, timeout=10) as resp:
                        sse_raw = resp.read().decode("utf-8")
                evs = [json.loads(ln[6:]) for ln in sse_raw.splitlines() if ln.startswith("data: ")]
                res_ev = [e for e in evs if e["type"] == "result"][-1]
                done_ev = [e for e in evs if e["type"] == "complete"][-1]
                self.assertTrue(res_ev.get("saved_run_id"))
                self.assertEqual(done_ev["saved_run_id"], res_ev["saved_run_id"])
                self.assertIsNotNone(srv._store.get_run(done_ev["saved_run_id"]))
                self.assertEqual(done_ev["comparative"]["margin_vs_none"], 0.42)
                self.assertEqual(done_ev["comparative"]["none_ratio"], 3.1)
                self.assertEqual(done_ev["comparative"]["p_any_exact"], 0.88)
                self.assertTrue(done_ev["truncated"])
                self.assertEqual(done_ev["stop_reason"], "budget_exhausted")
                self.assertEqual(done_ev["where_routing"]["active_gates"], ["visual_context"])
                self.assertEqual(done_ev["matches"][0]["stroke_distance"], 1.8)
                self.assertEqual(done_ev["matches"][0]["eligible_score"], 0.92)
                self.assertEqual(done_ev["metrics"]["requests"], 3)

                # 3. attach_replay_html + GET /api/runs/<id>/replay serves compact replay HTML cleanly
                run_id = done_ev["saved_run_id"]
                self.assertTrue(srv._store.attach_replay_html(run_id, "<!doctype html><html><body>compact replay</body></html>"))
                with urllib.request.urlopen(url + f"api/runs/{run_id}/replay", timeout=3) as rep_resp:
                    self.assertEqual(rep_resp.status, 200)
                    self.assertIn("text/html", rep_resp.headers.get("Content-Type", ""))
                    self.assertIn("compact replay", rep_resp.read().decode("utf-8"))
            finally:
                srv.stop()

    def test_library_store_path_traversal_rejection_and_atomic_key_acl(self) -> None:
        """Verify LibraryStore enforces strict path containment and hardened atomic save_api_key."""
        from jev_finder.tui import library_store
        from jev_finder.tui.library_store import LibraryStore

        with tempfile.TemporaryDirectory(prefix="jev_store_sec_") as td:
            root = Path(td)
            store = LibraryStore(
                data_dir=root / "data",
                default_board_path=REPO_ROOT / "assets" / "HZicDELakAAsa1W.jpg",
                default_logo_path=REPO_ROOT / "assets" / "typesafeLogo.png",
                toys_board_path=REPO_ROOT / "assets" / "toys_spread.jpg",
            )
            with mock.patch.object(library_store, "_restrict_windows_acl") as acl_mock:
                self.assertTrue(store.save_api_key("placeholder-atomic-key-1234"))
                if os.name == "nt":
                    self.assertGreaterEqual(acl_mock.call_count, 1)
                else:
                    self.assertEqual(store.key_file.stat().st_mode & 0o777, 0o600)
            self.assertEqual(store.get_saved_api_key(), "placeholder-atomic-key-1234")

            # Tamper library.json with a traversal filename pointing at saved_api_key.txt
            store.state_file.write_text(
                json.dumps(
                    {
                        "boards": [{"id": "b_evil", "name": "evil", "filename": "../saved_api_key.txt"}],
                        "logos": [{"id": "l_evil", "name": "evil", "filename": "..\\saved_api_key.txt"}],
                    }
                ),
                encoding="utf-8",
            )
            self.assertIsNone(store.resolve_board_bytes("b_evil"))
            self.assertIsNone(store.resolve_logo_bytes("l_evil"))

            # Tamper a saved run's meta.json board_file with path traversal
            buf = io.BytesIO()
            Image.new("RGB", (32, 32), (80, 90, 100)).save(buf, format="PNG")
            meta = store.save_run(
                mode="find",
                query="test",
                board_name="b.png",
                board_bytes=buf.getvalue(),
                board_ext=".png",
                events=[],
                complete_event={"type": "complete", "status": "uncertain", "match_count": 0},
            )
            run_meta_p = store.runs_dir / meta["id"] / "meta.json"
            tampered = json.loads(run_meta_p.read_text(encoding="utf-8"))
            tampered["board_file"] = "../../saved_api_key.txt"
            run_meta_p.write_text(json.dumps(tampered), encoding="utf-8")
            self.assertIsNone(store.get_run_board(meta["id"]))

            # Traversal run_ids rejected across all run methods
            for bad_id in ("../data", "a/b", "run:bad", "..\\saved_api_key.txt"):
                self.assertIsNone(store.get_run(bad_id))
                self.assertIsNone(store.get_run_board(bad_id))
                self.assertFalse(store.attach_replay_html(bad_id, "<html></html>"))
                self.assertIsNone(store.get_run_replay_html(bad_id))
                self.assertFalse(store.delete_run(bad_id))

    def test_studio_epistemic_canvas_honesty_pricing_and_single_chrome(self) -> None:
        """Verify archived $0.119531 pricing, single [G]/[I]/[O]/[M] chrome, Toys Batch Demo, Open Replay, & honest canvas."""
        from jev_finder.tui.web_preview import _HTML_PAGE, _enrich_metrics

        # 1. Pricing parity: archived jev-1.14.0 toys_batch keeps $0.119531; pinned as_of keeps 2027+ deterministic
        archived = _enrich_metrics({"requests": 887, "input_tokens": 2845969}, model="jev-1.14.0")
        self.assertAlmostEqual(archived["cost_usd"], 0.119531, places=6)
        promo_2026 = _enrich_metrics(
            {"requests": 1, "input_tokens": 1_000_000},
            model="jev-1.16.0",
            as_of=datetime(2026, 6, 15, tzinfo=timezone.utc),
        )
        self.assertAlmostEqual(promo_2026["cost_usd"], 0.021, places=6)
        std_2027 = _enrich_metrics(
            {"requests": 1, "input_tokens": 1_000_000},
            model="jev-1.16.0",
            as_of=datetime(2027, 1, 2, tzinfo=timezone.utc),
        )
        self.assertAlmostEqual(std_2027["cost_usd"], 0.042, places=6)
        unknown_usage = _enrich_metrics({"requests": 2}, model="jev-1.16.0")
        self.assertIsNone(unknown_usage["input_tokens"])
        self.assertIsNone(unknown_usage["cost_usd"])
        zero_usage = _enrich_metrics({"requests": 0, "input_tokens": 0}, model="offline")
        self.assertEqual(zero_usage["input_tokens"], 0)
        self.assertEqual(zero_usage["cost_usd"], 0.0)

        # 2. Chrome hygiene, Toys Batch Demo, Open Replay, zero dead slideshow & zero finder.py --logo
        self.assertNotIn("finder.py --logo", _HTML_PAGE)
        self.assertNotIn("* 0.042", _HTML_PAGE)
        self.assertNotIn("0.042 / 1e6", _HTML_PAGE)
        self.assertNotIn("function renderTitle", _HTML_PAGE)
        self.assertNotIn("function renderVeto", _HTML_PAGE)
        self.assertIn("[D] Toys Batch Demo", _HTML_PAGE)
        self.assertIn("Open Replay", _HTML_PAGE)
        self.assertEqual(_HTML_PAGE.count("[G] MATCH GRID"), 1)
        self.assertEqual(_HTML_PAGE.count("ORDER: L->R [O]"), 1)
        self.assertEqual(_HTML_PAGE.count("ISOLATE: ON [I]"), 1)
        self.assertNotIn('id="btn-arrange"', _HTML_PAGE)
        self.assertNotIn('id="btn-isolate"', _HTML_PAGE)
        self.assertNotIn('id="btn-mute"', _HTML_PAGE)

        # 3. Canvas epistemic honesty: offline proposal, rank stroke veto (never false OUTRANKED / eraseZap),
        #    truncation banner, real metrics.requests count, and unified comma-query modifier preservation!
        self._run_hunt_canvas(r"""
        // 3a. Unified modifier-clause comma parsing matches pyramid.parse_find_queries
        assert.deepEqual(
          parseClientQueries("a man in a red hat, holding a cane"),
          ["a man in a red hat, holding a cane"]
        );
        assert.deepEqual(
          parseClientQueries("cat alpha, cat beta, absent thing"),
          ["cat alpha", "cat beta", "absent thing"]
        );

        // 3b. Offline proposal renders LOCAL PROPOSAL (UNVERIFIED) and NEVER LOCKED or eraseZap
        resetHuntState({mode: "logo", isOffline: true});
        emit({type: "init", mode: "logo", offline: true, size_wh: [1000, 560], query: "logo match (ts.png)"});
        emit({type: "offline_proposal", box_xywh: [300, 200, 30, 30], score: 0.95, proposals: 1400, epistemic_status: "proposal"});
        emit({type: "complete", offline: true, status: "proposal", epistemic_status: "proposal", match_count: 1,
          matches: [{box_xywh: [300, 200, 30, 30], score: 0.95, match_kind: "offline_proposal"}],
          proposals: 1400, metrics: {requests: 0, input_tokens: 0, cost_usd: 0}, search_ms: 42});
        frame();
        assert.ok(labels.some(s => s.includes("LOCAL PROPOSAL (UNVERIFIED)")));
        assert.ok(!labels.some(s => s.startsWith("LOCKED ·")));
        assert.equal(window.__jevSfx.getStats().triggered.eraseZap || 0, 0);

        // 3c. Rank stroke-veto candidate with HIGHER score than winner is NEVER labeled OUTRANKED,
        //     in-flight rank check at +185 ms BEFORE result NEVER fabricates causal proof or LOCK,
        //     completed rank result shows honest RANK VERIFIED (never causal LOCKED),
        //     comparative/where_routing/truncation surface in Loupe, and real requests count is displayed!
        start();
        mouseX = mouseY = -1;
        emit({type: "causal_check", index: 0, box_xywh: [200, 180, 60, 60], score: 0.80, rank: 2,
          stroke_distance: 2.1, max_distance: 4.0, eligible_score: 0.91, accepted: true,
          match_kind: "rank", verification_method: "logo_rank"});
        frame(185);
        assert.ok(!labels.some(s => /SHOW\s+\d+%.*HIDE/i.test(s)), "In-flight rank must never render SHOW->HIDE: " + JSON.stringify(labels));
        assert.ok(!labels.some(s => /CAUSAL PROOF/i.test(s)), "In-flight rank must never render CAUSAL PROOF: " + JSON.stringify(labels));
        assert.ok(!labels.some(s => /\bDROP\b/i.test(s)), "In-flight rank must never render DROP: " + JSON.stringify(labels));
        assert.ok(!labels.some(s => /\bLOCK(ED)?\b/i.test(s)), "In-flight rank must never render LOCK/LOCKED: " + JSON.stringify(labels));
        assert.ok(labels.some(s => s.includes("RANK CHECK")), "In-flight rank should display RANK CHECK");
        emit({type: "causal_check", index: 1, box_xywh: [450, 220, 60, 60], score: 0.92, rank: 1,
          stroke_distance: 7.2, max_distance: 4.0, rejection_reasons: ["stroke_distance"],
          accepted: false, match_kind: "rank", verification_method: "logo_rank"});
        emit({type: "complete", status: "found", epistemic_status: "verified", decision: "verified_rank",
          matches: [{box_xywh: [200, 180, 60, 60], score: 0.80, rank: 2, stroke_distance: 2.1,
            eligible_score: 0.91, runner_up: 0.92, match_kind: "logo_rank"}],
          metrics: {requests: 3, input_tokens: 2400, cost_usd: 0.00005},
          comparative: {margin_vs_none: 0.42, none_ratio: 3.1, p_any_exact: 0.88},
          where_routing: {active_gates: ["visual_context"]},
          truncated: false, max_distance: 4.0});
        frame();
        assert.ok(labels.some(s => s.includes("RANK VERIFIED")), "Completed rank must show RANK VERIFIED");
        assert.ok(!labels.some(s => /\bLOCK(ED)?\b/i.test(s)), "Completed rank must never render causal LOCK/LOCKED: " + JSON.stringify(labels));
        assert.ok(!labels.some(s => /SHOW\s+\d+%.*HIDE/i.test(s)), "Completed rank must never render SHOW->HIDE");
        emit({type: "complete", status: "found", epistemic_status: "partial", decision: "verified_comparative",
          matches: [{box_xywh: [200, 180, 60, 60], score: 0.80, rank: 2, stroke_distance: 2.1,
            eligible_score: 0.91, runner_up: 0.92, match_kind: "logo_rank"}],
          metrics: {requests: 3, input_tokens: 2400, cost_usd: 0.00005},
          comparative: {margin_vs_none: 0.42, none_ratio: 3.1, p_any_exact: 0.88},
          where_routing: {active_gates: ["visual_context"]},
          truncated: true, stop_reason: "budget_exhausted", max_distance: 4.0});
        frame();
        assert.equal(window.__jevSfx.getStats().triggered.eraseZap || 0, 0);
        assert.ok(labels.some(s => s.includes("PARTIAL RESULTS · BUDGET EXHAUSTED")));
        assert.ok(labels.some(s => s.includes("3 CALLS · RUNNER-UP 92%")));
        assert.ok(labels.some(s => s.includes("COMP · MARGIN +42% · RATIO 3.10x · ANY 88%")));
        assert.ok(labels.some(s => s.includes("WHERE GATES · VISUAL_CONTEXT")));
        assert.ok(!labels.some(s => s.includes("1 CALL ·")));
        action("loupe_close");
        frame();
        click(state().vetoRects[0]);
        frame(300);
        assert.ok(labels.some(s => s.includes("STROKE VETO")));
        assert.ok(!labels.some(s => s.includes("OUTRANKED")));

        // 3d. Archived jev-1.14.0 playback renders real ev.model and never mislabels jev-1.16.0;
        //     unknown cost/tokens render "$—" / "— TOK" without hardcoded promo fallback.
        resetHuntState({mode: "find_all", isDemo: true});
        emit({type: "init", mode: "find_all", demo: true, model: "jev-1.14.0", size_wh: [1000, 560], query: "octopus"});
        emit({type: "complete", demo: true, status: "found", epistemic_status: "verified", model: "jev-1.14.0",
          matches: [match], metrics: {requests: 887, input_tokens: 2845969, cost_usd: 0.119531}, search_ms: 4200});
        frame();
        assert.equal(state().model, "jev-1.14.0");
        assert.ok(labels.some(s => s.includes("recorded run // jev-1.14.0")));
        assert.ok(!labels.some(s => s.includes("recorded run // jev-1.16.0")));
        assert.ok(labels.some(s => s.includes("$0.119531")));

        resetHuntState({mode: "find"});
        emit({type: "init", mode: "find", model: "jev-1.16.0", size_wh: [1000, 560], query: "star"});
        emit({type: "complete", status: "found", epistemic_status: "verified", model: "jev-1.16.0",
          matches: [match], metrics: {requests: 2, input_tokens: null, cost_usd: null}, search_ms: 300});
        frame();
        assert.equal(state().costUsd, null);
        assert.ok(labels.some(s => s.includes("$—")));
        assert.ok(labels.some(s => s.includes("— TOK")));
        """)

    def test_render_html_page_csrf_token_and_midstream_proposal_honesty(self) -> None:
        """Guard _render_html_page CSRF injection, mid-stream offline proposals, and pending board fallback."""
        from jev_finder.tui.web_preview import _render_html_page

        token = "tok_live_csrf_12345"
        rendered = _render_html_page(token)
        self.assertIn(f'<meta name="jev-csrf" content="{token}" />', rendered)
        self.assertIn(f'window.__JEV_CSRF__ = "{token}";', rendered)
        self.assertNotIn("%%JEV_CSRF_TOKEN%%", rendered)
        # Split sentinel in studio.js must NOT be clobbered into the live token string.
        self.assertIn('const CSRF_PLACEHOLDER = "%%" + "JEV_CSRF_TOKEN" + "%%";', rendered)

        node = shutil.which("node")
        if node is not None:
            m = re.search(r"<script>\s*(.*?)\s*</script>", rendered, re.DOTALL)
            self.assertIsNotNone(m)
            script_body = m.group(1) if m is not None else ""
            idx_end = script_body.index("const stageEl")
            preamble = script_body[:idx_end]
            probe = (
                "const assert = require('node:assert/strict');\n"
                "const window = {};\n"
                f"const document = {{querySelector: () => ({{getAttribute: () => {json.dumps(token)}}})}};\n"
                + preamble
                + "\n"
                + f"assert.equal(readCsrfToken(), {json.dumps(token)});\n"
                + f"assert.equal(csrfHeaders()['X-Jev-CSRF'], {json.dumps(token)});\n"
                + "window.__JEV_CSRF__ = '';\n"
                + f"assert.equal(readCsrfToken(), {json.dumps(token)});\n"
                + "})();\n"
            )
            # Preamble begins with window.__JEV_CSRF__ assignment followed by `(() => {`
            proc = subprocess.run([node, "-e", probe], capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, f"CSRF readCsrfToken probe failed:\n{proc.stderr}")

        # Mid-stream offline proposal (before `complete`) and pending custom board loading guard
        self._run_hunt_canvas(r"""
        resetHuntState({mode: "logo", isOffline: true});
        emit({type: "init", mode: "logo", offline: true, size_wh: [1000, 560], query: "logo match (ts.png)"});
        emit({type: "offline_proposal", box_xywh: [300, 200, 30, 30], score: 0.95, proposals: 1400, epistemic_status: "proposal"});
        assert.equal(hunt.running, true);
        assert.equal(isProposalState(), true);
        assert.equal(hunt.checks.length, 0);
        assert.equal(hunt.matches[0].hidden, null);
        assert.equal(hunt.matches[0].causal_drop, null);
        frame();
        assert.ok(labels.some(s => s.includes("LOCAL PROPOSAL")));
        assert.ok(!labels.some(s => s.includes("VERIFIED MATCHES")));
        assert.ok(!labels.some(s => s.startsWith("LOCKED ·")));
        assert.ok(!labels.some(s => /HIDE\s+\d+%/.test(s)));

        // Pending custom board image must not draw boxes over the previous sample board.
        resetHuntState({mode: "logo", isOffline: true});
        hunt.useLiveImg = true;
        liveBoardReady = false;
        emit({type: "init", mode: "logo", offline: true, size_wh: [1000, 560], query: "logo match (ts.png)"});
        emit({type: "offline_proposal", box_xywh: [300, 200, 30, 30], score: 0.95, proposals: 1400, epistemic_status: "proposal"});
        frame();
        assert.ok(labels.some(s => s.includes("LOADING BOARD IMAGE")));
        """)

    def test_epistemic_status_shared_contract_parity_and_legacy_aliases(self) -> None:
        """Astra P1 #1: hunt_codec delegates strictly to evidence.classify_epistemic_status & normalizes legacy aliases."""
        from jev_finder import evidence
        from jev_finder.tui import hunt_codec
        from jev_finder.tui.library_store import LibraryStore

        cases: list[tuple[dict[str, object], bool, str]] = [
            ({"status": "error", "box_xywh": [1, 2, 3, 4]}, False, "failed"),
            ({"status": "cancelled", "mode": "offline", "box_xywh": [1, 2, 3, 4]}, True, "failed"),
            ({"status": "found", "mode": "offline", "box_xywh": [1, 2, 3, 4]}, False, "proposal"),
            ({"status": "found", "box_xywh": [1, 2, 3, 4]}, True, "proposal"),
            ({"status": "no_candidates", "mode": "offline"}, True, "no_match"),
            (
                {
                    "status": "found",
                    "matches": [{"box_xywh": [1, 2, 3, 4]}],
                    "categories": [{"query": "a", "truncated": True}],
                },
                False,
                "partial",
            ),
            ({"status": "uncertain", "decision": "ambiguous_rank"}, False, "ambiguous"),
            ({"status": "uncertain", "decision": "ambiguous_match"}, False, "ambiguous"),
            ({"status": "found", "box_xywh": [1, 2, 3, 4]}, False, "verified"),
            ({"status": "uncertain"}, False, "no_match"),
        ]
        for payload, offline_flag, expected in cases:
            with self.subTest(payload=payload, offline=offline_flag):
                ev_res = evidence.classify_epistemic_status(payload, offline=True if offline_flag else None)
                hc_res = hunt_codec.epistemic_status(payload, offline=offline_flag)
                self.assertEqual(hc_res, ev_res)
                self.assertEqual(hc_res, expected)

        for legacy, canonical in (
            ("verified_match", "verified"),
            ("abstained", "no_match"),
            ("incomplete", "partial"),
        ):
            self.assertEqual(hunt_codec.normalize_epistemic_status(legacy), canonical)

        # Saved legacy run JSON normalizes aliases on ingestion in LibraryStore
        with tempfile.TemporaryDirectory(prefix="jev_legacy_epi_") as td:
            store = LibraryStore(
                data_dir=Path(td),
                default_board_path=REPO_ROOT / "assets" / "HZicDELakAAsa1W.jpg",
                default_logo_path=REPO_ROOT / "assets" / "typesafeLogo.png",
                toys_board_path=REPO_ROOT / "assets" / "toys_spread.jpg",
            )
            buf = io.BytesIO()
            Image.new("RGB", (32, 32), (10, 20, 30)).save(buf, format="PNG")
            meta = store.save_run(
                mode="find",
                query="legacy",
                board_name="b.png",
                board_bytes=buf.getvalue(),
                board_ext=".png",
                events=[{"type": "complete", "epistemic_status": "verified_match"}],
                complete_event={"type": "complete", "status": "found", "epistemic_status": "verified_match"},
            )
            run_dir = store.runs_dir / meta["id"]
            # Rewrite meta/events with legacy aliases directly on disk to simulate pre-v1.3 archive
            raw_meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
            raw_meta["epistemic_status"] = "incomplete"
            (run_dir / "meta.json").write_text(json.dumps(raw_meta), encoding="utf-8")
            (run_dir / "events.json").write_text(
                json.dumps([{"type": "complete", "epistemic_status": "abstained"}]),
                encoding="utf-8",
            )
            listed = store.list_runs()
            self.assertEqual(listed[0]["epistemic_status"], "partial")
            loaded = store.get_run(meta["id"])
            assert loaded is not None
            self.assertEqual(loaded["meta"]["epistemic_status"], "partial")
            self.assertEqual(loaded["events"][0]["epistemic_status"], "no_match")

        # Studio JS normalizes legacy aliases into canonical 6-state vocabulary
        self._run_hunt_canvas(r"""
        assert.equal(normalizeEpistemicStatus("verified_match"), "verified");
        assert.equal(normalizeEpistemicStatus("abstained"), "no_match");
        assert.equal(normalizeEpistemicStatus("incomplete"), "partial");
        assert.equal(normalizeEpistemicStatus("verified"), "verified");
        assert.equal(normalizeEpistemicStatus("proposal"), "proposal");
        assert.equal(normalizeEpistemicStatus("ambiguous"), "ambiguous");
        assert.equal(normalizeEpistemicStatus("no_match"), "no_match");
        assert.equal(normalizeEpistemicStatus("partial"), "partial");
        assert.equal(normalizeEpistemicStatus("failed"), "failed");
        emit({type: "complete", status: "found", epistemic_status: "verified_match", matches: [match]});
        assert.equal(state().epistemicStatus, "verified");
        """)

    def test_auto_cancellation_stops_all_billable_jev_dispatches_and_huntjob_positional_compat(self) -> None:
        """Astra P1 #3/#6 + P2 compat: 5-arg _HuntJob, lock-wait cancel, valid two-tone control & cancelled control."""
        import threading
        import time

        from jev_finder import finder, jev
        from jev_finder.tui.web_preview import _HuntJob

        # 1. Exact 5-arg positional compatibility of _HuntJob: (job_id, events, done, has_live_board, cond)
        custom_cond = threading.Condition()
        pos_job = _HuntJob("pos_1", [], False, True, custom_cond)
        self.assertTrue(pos_job.has_live_board)
        self.assertIs(pos_job.cond, custom_cond)
        self.assertFalse(pos_job.cancelled)

        # 2. Direct Jev.ask respects pre-set cancel_event with ZERO HTTP sends
        cancel_ev = threading.Event()
        cancel_ev.set()
        client = jev.Jev("placeholder-cancel-client", cancel_event=cancel_ev)
        try:
            with (
                mock.patch.object(client, "_session", side_effect=AssertionError("must not open session")),
                self.assertRaises(jev.SearchCancelledError),
            ):
                client.ask(
                    {"target": "x"},
                    {"q": {"type": "noul", "instructions": "test"}},
                    {},
                )
        finally:
            client.close()

        # 2b. Lock-wait cancellation in jev.py: cancel arriving while waiting on client._lock dispatches 0 sends!
        lock_cancel_ev = threading.Event()
        lock_client = jev.Jev("placeholder-lock-cancel", cancel_event=lock_cancel_ev)
        try:
            entered_pre_lock = threading.Event()
            lock_acquired = threading.Event()
            ask_errors: list[BaseException] = []
            fake_session = mock.MagicMock()
            fake_session.send.side_effect = AssertionError("session.send must not execute after lock-wait cancel")
            real_check = lock_client._check_cancelled
            check_calls = 0

            def _hooked_check() -> None:
                nonlocal check_calls
                check_calls += 1
                real_check()
                # Call #1 is at top of ask(); call #2 is the pre-lock check inside the retry loop.
                if check_calls == 2:
                    entered_pre_lock.set()
                    self.assertTrue(lock_acquired.wait(timeout=5.0))

            def _run_ask() -> None:
                try:
                    lock_client.ask(
                        {"target": "x"},
                        {"q": {"type": "noul", "instructions": "test"}},
                        {},
                    )
                except (jev.SearchCancelledError, RuntimeError, ValueError, AssertionError) as exc:
                    ask_errors.append(exc)

            with (
                mock.patch.object(lock_client, "_session", return_value=fake_session),
                mock.patch.object(lock_client, "_check_cancelled", side_effect=_hooked_check),
            ):
                t_ask = threading.Thread(target=_run_ask)
                t_ask.start()
                self.assertTrue(entered_pre_lock.wait(timeout=5.0))
                with lock_client._lock:
                    lock_acquired.set()
                    # Give ask() a moment to block waiting on lock_client._lock, then set cancellation
                    time.sleep(0.05)
                    lock_cancel_ev.set()
                t_ask.join(timeout=5.0)
            self.assertEqual(len(ask_errors), 1)
            self.assertIsInstance(ask_errors[0], jev.SearchCancelledError)
            self.assertEqual(fake_session.send.call_count, 0)
            self.assertEqual(lock_client.requests, 0)
            self.assertEqual(lock_client.upload_bytes, 0)
        finally:
            lock_client.close()

        # 3. Deterministic Auto cancellation with a VALID two-tone reference (passes fast_cv.foreground!):
        #    verify BOTH (a) positive uncancelled control reaches fallback (>= 1 Jev.ask) AND
        #    (b) cancelled control reaches 0 Jev.ask dispatches!
        with tempfile.TemporaryDirectory(prefix="jev_cancel_auto_") as td:
            root = Path(td)
            srv = WebPreviewServer(data_dir=root / "data", port=0)
            try:
                buf_b = io.BytesIO()
                # Blank board yields no_candidates -> triggers Auto->Pyramid fallback when uncancelled!
                Image.new("RGB", (320, 180), (240, 240, 240)).save(buf_b, format="PNG")
                board_item = srv._store.add_board("blank.png", buf_b.getvalue(), ".png")

                # Valid two-tone reference (high-contrast dark emblem on light background)
                ref_img = Image.new("RGB", (32, 32), (245, 245, 245))
                for py in range(8, 24):
                    for px in range(8, 24):
                        ref_img.putpixel((px, py), (15, 15, 15))
                buf_l = io.BytesIO()
                ref_img.save(buf_l, format="PNG")
                logo_item = srv._store.add_logo("mark.png", buf_l.getvalue(), ".png")

                # 3a. Positive uncancelled control reaches fallback (call_count >= 1)
                class _ReachedFallbackError(RuntimeError):
                    pass

                ctrl_worker_exited = threading.Event()
                real_run_hunt = srv._runner.run_hunt_job

                def _tracked_ctrl_run(*args, **kwargs):
                    try:
                        return real_run_hunt(*args, **kwargs)
                    finally:
                        ctrl_worker_exited.set()

                with (
                    mock.patch.object(
                        jev.Jev,
                        "ask",
                        side_effect=_ReachedFallbackError("reached fallback"),
                    ) as ctrl_ask_mock,
                    mock.patch.object(srv._runner, "run_hunt_job", side_effect=_tracked_ctrl_run),
                ):
                    ctrl_job = srv._create_hunt_job(
                        {
                            "mode": "logo",
                            "board_id": board_item["id"],
                            "logo_id": logo_item["id"],
                            "api_key": "placeholder-auto-control",
                        }
                    )
                    self.assertTrue(ctrl_worker_exited.wait(timeout=5.0))
                    self.assertGreaterEqual(ctrl_ask_mock.call_count, 1)
                    self.assertTrue(ctrl_job.done)

                # 3b. Cancelled control on exact same valid two-tone fixture (fresh proposal cache!): 0 Jev.ask dispatches!
                srv._runner.proposal_cache = finder.AutoProposalCache()
                in_local = threading.Event()
                release_local = threading.Event()
                worker_exited = threading.Event()
                real_shortlist = finder.shortlist

                def _gated_shortlist(*args, **kwargs):
                    in_local.set()
                    self.assertTrue(release_local.wait(timeout=5.0))
                    return real_shortlist(*args, **kwargs)

                def _tracked_run_hunt(*args, **kwargs):
                    try:
                        return real_run_hunt(*args, **kwargs)
                    finally:
                        worker_exited.set()

                with (
                    mock.patch.object(finder, "shortlist", side_effect=_gated_shortlist),
                    mock.patch.object(jev.Jev, "ask", side_effect=AssertionError("billable Jev.ask must not run")) as ask_mock,
                    mock.patch.object(srv._runner, "run_hunt_job", side_effect=_tracked_run_hunt),
                ):
                    job = srv._create_hunt_job(
                        {
                            "mode": "logo",
                            "board_id": board_item["id"],
                            "logo_id": logo_item["id"],
                            "api_key": "placeholder-auto-cancel",
                        }
                    )
                    self.assertTrue(in_local.wait(timeout=5.0))
                    cancelled, target_id = srv._runner.cancel_job(job.job_id)
                    self.assertTrue(cancelled)
                    self.assertEqual(target_id, job.job_id)
                    self.assertTrue(job.is_cancelled)
                    self.assertTrue(job.done)
                    release_local.set()
                    self.assertTrue(worker_exited.wait(timeout=5.0))
                    self.assertEqual(ask_mock.call_count, 0)
            finally:
                srv.stop()

    def test_overlapping_searches_enforce_newest_request_wins_and_client_gen(self) -> None:
        """Astra P1 #7: slow request A finishing prep after newer request B MUST NOT cancel or replace B."""
        import threading

        from jev_finder import finder

        with tempfile.TemporaryDirectory(prefix="jev_overlap_race_") as td:
            root = Path(td)
            srv = WebPreviewServer(data_dir=root / "data", port=0)
            try:
                def _png(color: tuple[int, int, int]) -> bytes:
                    b = io.BytesIO()
                    Image.new("RGB", (64, 48), color).save(b, format="PNG")
                    return b.getvalue()

                raw_a, raw_b = _png((220, 20, 20)), _png((20, 20, 220))
                board_a = srv._store.add_board("board_a.png", raw_a, ".png")
                board_b = srv._store.add_board("board_b.png", raw_b, ".png")

                a_in_prep = threading.Event()
                release_a = threading.Event()
                b_in_solver = threading.Event()
                release_b = threading.Event()
                real_decode_board = srv._runner.decode_board
                ran_queries: list[str] = []

                def _gated_decode(raw: bytes):
                    if raw == raw_a:
                        a_in_prep.set()
                        self.assertTrue(release_a.wait(timeout=5.0))
                    return real_decode_board(raw)

                def _fake_find_anything(board_bgr, query, api_key, **kwargs):
                    ran_queries.append(query)
                    if query == "newer_b":
                        b_in_solver.set()
                        self.assertTrue(release_b.wait(timeout=5.0))
                    return {
                        "status": "found",
                        "decision": "causal_verified",
                        "box_xywh": [10, 10, 20, 20],
                        "matches": [{"box_xywh": [10, 10, 20, 20], "score": 0.91, "hidden": 0.04, "causal_drop": 0.87}],
                        "metrics": {"requests": 1, "input_tokens": 500},
                        "search_ms": 50.0,
                    }

                job_a_holder: list[object] = []
                with (
                    mock.patch.object(srv._runner, "decode_board", side_effect=_gated_decode),
                    mock.patch.object(finder, "find_anything", side_effect=_fake_find_anything),
                ):
                    t_a = threading.Thread(
                        target=lambda: job_a_holder.append(
                            srv._create_hunt_job(
                                {
                                    "mode": "find",
                                    "query": "slow_a",
                                    "board_id": board_a["id"],
                                    "api_key": "placeholder-race-key",
                                }
                            )
                        )
                    )
                    t_a.start()
                    self.assertTrue(a_in_prep.wait(timeout=5.0))

                    # Newer request B arrives, preps quickly, registers, and enters solver
                    job_b = srv._create_hunt_job(
                        {
                            "mode": "find",
                            "query": "newer_b",
                            "board_id": board_b["id"],
                            "api_key": "placeholder-race-key",
                        }
                    )
                    self.assertTrue(b_in_solver.wait(timeout=5.0))

                    # Release slow request A — A MUST exit superseded and leave B active & uncancelled!
                    release_a.set()
                    t_a.join(timeout=5.0)
                    self.assertEqual(len(job_a_holder), 1)
                    job_a = job_a_holder[0]
                    self.assertTrue(job_a.is_cancelled)
                    self.assertTrue(job_a.done)
                    self.assertFalse(job_b.is_cancelled)
                    self.assertEqual(srv._runner._active_job_id, job_b.job_id)

                    release_b.set()
                    with job_b.cond:
                        self.assertTrue(job_b.cond.wait_for(lambda: job_b.done, timeout=5.0))
                    self.assertEqual(job_b.events[-1]["type"], "complete")

                    # Phase 2: Out-of-order stale client_gen is rejected without cancelling newer client_gen
                    gen2_job = srv._create_hunt_job(
                        {
                            "mode": "find",
                            "query": "gen2",
                            "board_id": board_b["id"],
                            "api_key": "placeholder-race-key",
                            "client_id": "tab_1",
                            "client_gen": 5,
                        }
                    )
                    stale_client_job = srv._create_hunt_job(
                        {
                            "mode": "find",
                            "query": "gen1_late",
                            "board_id": board_a["id"],
                            "api_key": "placeholder-race-key",
                            "client_id": "tab_1",
                            "client_gen": 4,
                        }
                    )
                    self.assertTrue(stale_client_job.is_cancelled)
                    self.assertFalse(gen2_job.is_cancelled)
                    with gen2_job.cond:
                        self.assertTrue(gen2_job.cond.wait_for(lambda: gen2_job.done, timeout=5.0))
                    self.assertEqual(gen2_job.events[-1]["type"], "complete")
                self.assertEqual(ran_queries, ["newer_b", "gen2"])
            finally:
                srv.stop()

    def test_board_switch_upload_clears_match_grid_pending_image_gates_overlays_and_missing_logo_rejected(self) -> None:
        """Astra P1 #8: board changes clear all state/grid, pending board suppresses overlays, missing logo_id returns 400."""
        import urllib.error

        from jev_finder import finder

        # 1 & 2. Studio JS board-switch reset & pending-image overlay gating + onerror handling
        self._run_hunt_canvas(r"""
        globalThis.fetch = async () => ({ok: true, json: async () => ({ok: true})});
        libraryState.boards = [
          {id: "board_a", name: "Board A", width: 1000, height: 560, url: "/api/library/image/board/board_a"},
          {id: "board_b", name: "Board B", width: 1200, height: 700, url: "/api/library/image/board/board_b"},
        ];
        libraryState.selected_board_id = "board_a";

        // Populate Board A hits and open Match Grid [G]
        emit({...match, type: "causal_check", accepted: true});
        emit({type: "complete", status: "found", epistemic_status: "verified", matches: [match]});
        frame();
        handlers.keydown({key: "g", preventDefault: noop});
        frame();
        assert.equal(state().viewMode, "arrange");
        assert.equal(state().cardRects.length, 1);

        // Select Board B: MUST reset Match Grid, matches, checks, vetoes, Loupe, and switch to workspace
        (async () => {
          await window.selectBoardById("board_b");
          assert.equal(state().scene, "workspace");
          assert.equal(state().matches, 0);
          assert.equal(state().viewMode, "inspect");
          assert.equal(hunt.checks.length, 0);
          assert.equal(hunt.rankedVetoes.length, 0);
          assert.equal(hunt.loupeFocus, null);

          // Pressing G on Board B MUST NOT reopen Board A's match grid!
          handlers.keydown({key: "g", preventDefault: noop});
          assert.equal(state().scene, "workspace");
          assert.equal(state().matches, 0);
          assert.equal(state().cardRects.length, 0);

          // Custom upload ALSO clears all prior Match Grid / hit / veto state
          currentScene = "hunt";
          resetHuntState({mode: "find_all"});
          emit({...match, type: "causal_check", accepted: true});
          emit({type: "complete", status: "found", epistemic_status: "verified", matches: [match]});
          enterArrangeMode();
          frame();
          assert.equal(state().viewMode, "arrange");
          assert.equal(state().cardRects.length, 1);
          globalThis.FileReader = class {
            readAsDataURL() { this.result = "data:image/png;base64,AA=="; this.onload(); }
          };
          globalThis.fetch = async () => ({
            ok: true,
            json: async () => ({
              ok: true,
              item: {id: "b_uploaded", name: "custom.png", width: 800, height: 600, url: "/api/library/image/board/b_uploaded"},
            }),
          });
          await uploadAndSaveBoard({name: "custom.png"});
          assert.equal(state().scene, "workspace");
          assert.equal(state().matches, 0);
          assert.equal(state().viewMode, "inspect");
          handlers.keydown({key: "g", preventDefault: noop});
          assert.equal(state().scene, "workspace");
          assert.equal(state().matches, 0);

          // Pending/unready board image suppresses scan, stroke-veto, and hit overlays while LOADING BOARD IMAGE is shown
          currentScene = "hunt";
          resetHuntState({mode: "logo", useLiveImg: true});
          liveBoardReady = false;
          emit({type: "init", mode: "logo", size_wh: [1000, 560], query: "logo"});
          emit({type: "locate_tile", box_xywh: [100, 100, 200, 200], score: 0.9});
          emit({type: "causal_check", index: 0, box_xywh: [200, 180, 60, 60], score: 0.80,
            stroke_distance: 7.5, max_distance: 4.0, rejection_reasons: ["stroke_distance"],
            accepted: false, match_kind: "rank", verification_method: "logo_rank"});
          emit({type: "causal_check", index: 1, box_xywh: [320, 180, 60, 60], score: 0.88,
            stroke_distance: 1.5, max_distance: 4.0, accepted: true,
            match_kind: "rank", verification_method: "logo_rank"});
          frame();
          assert.ok(labels.some(s => s.includes("LOADING BOARD IMAGE")));
          assert.equal(state().vetoRects.length, 0, "Pending board must suppress veto overlays");
          assert.equal(hunt.hitTargets.length, 0, "Pending board must suppress hit overlays");
          assert.equal(activeView, null, "Pending board must not expose stale activeView");

          // Image load error renders clean BOARD IMAGE FAILED TO LOAD without overlays
          liveBoardError = "Failed to load board image.";
          frame();
          assert.ok(labels.some(s => s.includes("BOARD IMAGE FAILED TO LOAD")));
          assert.equal(state().vetoRects.length, 0);
          assert.equal(hunt.hitTargets.length, 0);
        })().catch(err => { console.error(err); process.exit(1); });
        """)

        # 3. Explicitly selecting a missing/deleted logo_id returns HTTP 400 (never silently falls back to bundled logo!)
        with tempfile.TemporaryDirectory(prefix="jev_missing_logo_") as td:
            srv = WebPreviewServer(data_dir=Path(td), port=0)
            url = srv.start(open_browser=False)
            try:
                csrf = self._fetch_csrf(url)
                with mock.patch.object(finder, "find", side_effect=AssertionError("must not fall back to bundled logo")):
                    for payload in (
                        {
                            "mode": "logo",
                            "offline": False,
                            "board_id": "default:typesafe",
                            "logo_id": "l_deleted_missing_999",
                            "api_key": "placeholder-logo-check",
                        },
                        {
                            "mode": "logo",
                            "offline": True,
                            "board_id": "default:typesafe",
                            "logo_id": "l_deleted_missing_999",
                        },
                    ):
                        req = self._json_post_req(url, "/api/search/start", payload, csrf=csrf)
                        with self.assertRaises(urllib.error.HTTPError) as http_err:
                            urllib.request.urlopen(req, timeout=5)
                        self.assertEqual(http_err.exception.code, 400)
                        body = json.loads(http_err.exception.read().decode("utf-8"))
                        self.assertFalse(body["ok"])
                        self.assertIn("logo", body["error"].lower())
            finally:
                srv.stop()

    def test_windows_acl_before_write_failure_preserves_key_and_offline_demo_credential_isolation(self) -> None:
        """Astra P1 #9: real Windows ACL, ACL-before-write fail-closed preservation, and offline/demo key isolation."""
        from jev_finder.tui import library_store
        from jev_finder.tui.library_store import LibraryStore

        with tempfile.TemporaryDirectory(prefix="jev_acl_sec_") as td:
            root = Path(td)
            store = LibraryStore(
                data_dir=root / "data",
                default_board_path=REPO_ROOT / "assets" / "HZicDELakAAsa1W.jpg",
                default_logo_path=REPO_ROOT / "assets" / "typesafeLogo.png",
                toys_board_path=REPO_ROOT / "assets" / "toys_spread.jpg",
            )

            # 1. Real Windows ACL verification using real icacls (on Windows)
            self.assertTrue(store.save_api_key("placeholder-initial-key-1111"))
            self.assertEqual(store.get_saved_api_key(), "placeholder-initial-key-1111")
            if os.name == "nt":
                icacls_proc = subprocess.run(
                    ["icacls", str(store.key_file)],
                    capture_output=True,
                    text=True,
                    check=True,
                    timeout=5,
                )
                acl_out = icacls_proc.stdout
                user = os.environ.get("USERNAME", "").strip()
                if user:
                    self.assertIn(user.lower(), acl_out.lower())
                self.assertIn("(F)", acl_out)
                for broad in ("BUILTIN\\Users", "Everyone", "NT AUTHORITY\\Authenticated Users", "(I)"):
                    self.assertNotIn(broad, acl_out, f"Unexpected broad/inherited ACL grant {broad!r} in:\n{acl_out}")

            # 2. Simulated ACL failure: verify 0 bytes written before ACL, temp removed, existing key preserved!
            observed_tmp_sizes: list[int] = []
            observed_tmp_bytes: list[bytes] = []
            real_run = library_store.subprocess.run

            def _failing_acl_run(cmd, *args, **kwargs):
                if isinstance(cmd, list) and cmd and str(cmd[0]).lower() == "icacls":
                    tmp_path = Path(cmd[1])
                    observed_tmp_sizes.append(tmp_path.stat().st_size)
                    observed_tmp_bytes.append(tmp_path.read_bytes())
                    return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="access denied")
                return real_run(cmd, *args, **kwargs)

            if os.name == "nt":
                with (
                    mock.patch.object(library_store.subprocess, "run", side_effect=_failing_acl_run),
                    self.assertRaises(OSError),
                ):
                        store.save_api_key("placeholder-new-secret-2222")
                self.assertEqual(observed_tmp_sizes, [0])
                self.assertEqual(observed_tmp_bytes, [b""])
            else:
                def _fail_chmod(path, mode):
                    p = Path(path)
                    observed_tmp_sizes.append(p.stat().st_size)
                    observed_tmp_bytes.append(p.read_bytes())
                    raise OSError("chmod failed")

                with (
                    mock.patch.object(library_store.os, "chmod", side_effect=_fail_chmod),
                    self.assertRaises(OSError),
                ):
                        store.save_api_key("placeholder-new-secret-2222")
                self.assertEqual(observed_tmp_sizes, [0])
                self.assertEqual(observed_tmp_bytes, [b""])

            # Zero leftover .tmp files and pre-existing key is completely untouched!
            self.assertEqual(list(store.root.glob("saved_api_key.*.tmp")), [])
            self.assertEqual(store.get_saved_api_key(), "placeholder-initial-key-1111")

            # 3. Offline & pre-recorded demo jobs NEVER call get_saved_api_key() or read ambient env keys!
            srv = WebPreviewServer(data_dir=root / "srv_data", port=0)
            url = srv.start(open_browser=False)
            try:
                csrf = self._fetch_csrf(url)
                seen_api_keys: list[str] = []
                real_run_hunt = srv._runner.run_hunt_job

                def _spy_run_hunt(job, req, mode, is_demo, api_key, *args, **kwargs):
                    seen_api_keys.append(api_key)
                    return real_run_hunt(job, req, mode, is_demo, api_key, *args, **kwargs)

                with (
                    mock.patch.dict(os.environ, {"TYPESAFE_API_KEY": "placeholder-ambient-env-999"}),
                    mock.patch.object(
                        srv._store,
                        "get_saved_api_key",
                        side_effect=AssertionError("offline/demo must not read saved key"),
                    ),
                    mock.patch.object(srv._runner, "run_hunt_job", side_effect=_spy_run_hunt),
                ):
                    for body in (
                        {"offline": True, "mode": "logo", "use_sample": True},
                        {"demo": True, "mode": "demo", "fast": True},
                    ):
                        req = self._json_post_req(url, "/api/search/stream", body, csrf=csrf)
                        with urllib.request.urlopen(req, timeout=15) as resp:
                            self.assertEqual(resp.status, 200)
                            resp.read()
                self.assertEqual(seen_api_keys, ["", ""])
            finally:
                srv.stop()

    def test_decoupled_find_and_offline_result_streaming_storage_containment_lock_and_csp(self) -> None:
        """Astra P2s: decoupled Find/offline result events, storage containment & thumb lock, CSP + honest toasts."""
        import threading

        from jev_finder import finder, replay
        from jev_finder.tui import library_store, web_preview
        from jev_finder.tui.library_store import LibraryStore

        # 1. Studio CSP permits YouTube embed frame without weakening script-src, and boot() skips eager mountYT
        self.assertIn("frame-src https://www.youtube.com https://www.youtube-nocookie.com;", web_preview.STUDIO_CSP)
        self.assertIn("script-src 'self' 'unsafe-inline';", web_preview.STUDIO_CSP)
        self.assertNotIn("mountYT(false)", web_preview._HTML_PAGE)

        # 2. Honest "Auto-saved to Replays." gating: never on demo or empty saved_run_id
        self._run_hunt_canvas(r"""
        let lastEs = null;
        globalThis.EventSource = class {
          constructor(url) { this.url = url; lastEs = this; }
          close() {}
        };
        globalThis.fetch = async (url) => {
          if (url === "/api/search/start") {
            return {ok: true, json: async () => ({ok: true, job_id: "j1", stream_url: "/api/search/events/j1"})};
          }
          return {ok: true, json: async () => ({ok: true})};
        };
        (async () => {
          // 2a. Pre-recorded demo playback must NEVER claim "Auto-saved to Replays."
          await launchStreamHunt({demo: true, mode: "find_all", query: "octopus"});
          lastEs.onmessage({data: JSON.stringify({type: "complete", demo: true, status: "found", match_count: 3, search_ms: 400, matches: [match]})});
          assert.ok(!liveStatus.textContent.includes("Auto-saved to Replays"), liveStatus.textContent);

          // 2b. Live run with empty saved_run_id must NEVER claim "Auto-saved to Replays."
          await launchStreamHunt({demo: false, mode: "find", query: "star"});
          lastEs.onmessage({data: JSON.stringify({type: "complete", demo: false, saved_run_id: "", status: "found", match_count: 1, search_ms: 200, matches: [match]})});
          assert.ok(!liveStatus.textContent.includes("Auto-saved to Replays"), liveStatus.textContent);

          // 2c. Live run with non-empty saved_run_id DOES announce "Auto-saved to Replays."
          await launchStreamHunt({demo: false, mode: "find", query: "star"});
          lastEs.onmessage({data: JSON.stringify({type: "complete", demo: false, saved_run_id: "run_abc123", status: "found", match_count: 1, search_ms: 200, matches: [match]})});
          assert.ok(liveStatus.textContent.includes("Auto-saved to Replays"), liveStatus.textContent);
        })().catch(err => { console.error(err); process.exit(1); });
        """)

        # 3. Decoupled completion: Find AND offline jobs emit `result` BEFORE slow replay.render finishes!
        with tempfile.TemporaryDirectory(prefix="jev_decoupled_") as td:
            root = Path(td)
            srv = WebPreviewServer(data_dir=root / "data", port=0)
            try:
                replay_entered = threading.Event()
                release_replay = threading.Event()

                def _slow_replay(*args, **kwargs):
                    replay_entered.set()
                    self.assertTrue(release_replay.wait(timeout=5.0))
                    return "<!doctype html><html><body>slow replay</body></html>"

                def _fast_find_anything(board_bgr, query, api_key, **kwargs):
                    return {
                        "status": "found",
                        "decision": "causal_verified",
                        "box_xywh": [40, 40, 24, 24],
                        "matches": [{"box_xywh": [40, 40, 24, 24], "score": 0.92, "hidden": 0.04, "causal_drop": 0.88}],
                        "metrics": {"requests": 1, "input_tokens": 900},
                        "search_ms": 80.0,
                    }

                with (
                    mock.patch.object(finder, "find_anything", side_effect=_fast_find_anything),
                    mock.patch.object(replay, "render", side_effect=_slow_replay),
                ):
                    job = srv._create_hunt_job(
                        {"mode": "find", "query": "star", "use_sample": True, "api_key": "placeholder-decouple"}
                    )
                    try:
                        self.assertTrue(replay_entered.wait(timeout=5.0))
                        self.assertFalse(job.done)
                        self.assertEqual(job.events[-1]["type"], "result")
                        self.assertTrue(job.events[-1].get("saved_run_id"))
                    finally:
                        release_replay.set()
                        with job.cond:
                            self.assertTrue(job.cond.wait_for(lambda: job.done, timeout=5.0))
                    self.assertEqual(job.events[-1]["type"], "complete")
                    self.assertTrue(job.events[-1]["has_replay_html"])
                    self.assertTrue(job.events[-1]["replay_url"].endswith("/replay"))

                # Offline logo match also emits `result` before slow replay.render finishes
                replay_entered.clear()
                release_replay.clear()
                with mock.patch.object(replay, "render", side_effect=_slow_replay):
                    off_job = srv._create_hunt_job({"mode": "logo", "offline": True, "use_sample": True})
                    try:
                        self.assertTrue(replay_entered.wait(timeout=5.0))
                        self.assertFalse(off_job.done)
                        self.assertEqual(off_job.events[-1]["type"], "result")
                        self.assertEqual(off_job.events[-1]["epistemic_status"], "proposal")
                    finally:
                        release_replay.set()
                        with off_job.cond:
                            self.assertTrue(off_job.cond.wait_for(lambda: off_job.done, timeout=5.0))
                    self.assertEqual(off_job.events[-1]["type"], "complete")
                    self.assertTrue(off_job.events[-1]["has_replay_html"])
            finally:
                srv.stop()

            # 4. Storage containment in list_runs() & thumbnail cache deletion race safety
            store = LibraryStore(
                data_dir=root / "store_lock",
                default_board_path=REPO_ROOT / "assets" / "HZicDELakAAsa1W.jpg",
                default_logo_path=REPO_ROOT / "assets" / "typesafeLogo.png",
                toys_board_path=REPO_ROOT / "assets" / "toys_spread.jpg",
            )
            bad_dir = store.runs_dir / "run_tampered"
            bad_dir.mkdir(parents=True, exist_ok=True)
            (bad_dir / "meta.json").write_text(
                json.dumps({"id": "../escaped_id", "query": "evil"}),
                encoding="utf-8",
            )
            self.assertEqual(store.list_runs(), [])

            buf = io.BytesIO()
            Image.new("RGB", (64, 48), (12, 34, 56)).save(buf, format="PNG")
            added = store.add_board("race.png", buf.getvalue(), ".png")
            thumb_entered = threading.Event()
            release_thumb = threading.Event()
            real_encode_thumb = library_store._encode_thumbnail

            def _slow_thumb(*args, **kwargs):
                thumb_entered.set()
                self.assertTrue(release_thumb.wait(timeout=5.0))
                return real_encode_thumb(*args, **kwargs)

            with mock.patch.object(library_store, "_encode_thumbnail", side_effect=_slow_thumb):
                t = threading.Thread(target=lambda: store.resolve_thumbnail_bytes("board", added["id"]))
                t.start()
                self.assertTrue(thumb_entered.wait(timeout=5.0))
                store.remove_board(added["id"])
                release_thumb.set()
                t.join(timeout=5.0)
            self.assertNotIn(("board", added["id"]), store._thumb_cache)

    def test_studio_canonical_epistemic_states_interrupted_frames_legacy_rank_and_box_specific_lookup(self) -> None:
        """Astra P1 #1: canonical failed/partial states, interrupted rank/causal frames, legacy rank & box-specific lookup."""
        from jev_finder.tui import hunt_codec

        # 1. Box-specific lookup_hidden_from_checks never borrows hidden from unrelated accepted checks
        unrelated_checks = [
            {"estimate": [10, 10, 20, 20], "score": 0.91, "hidden": 0.08, "causal_drop": 0.83, "accepted": True},
        ]
        self.assertIsNone(
            hunt_codec.lookup_hidden_from_checks(
                [100, 100, 20, 20],
                unrelated_checks,
                score=0.69,
                causal_drop=None,
            )
        )
        self.assertEqual(
            hunt_codec.lookup_hidden_from_checks(
                [10, 10, 20, 20],
                unrelated_checks,
                score=0.91,
                causal_drop=None,
            ),
            0.08,
        )
        sparse_norm = hunt_codec.normalize_matches(
            {
                "status": "found",
                "matches": [{"box_xywh": [100, 100, 20, 20], "score": 0.69}],
                "checks": unrelated_checks,
            }
        )
        self.assertEqual(len(sparse_norm), 1)
        self.assertIsNone(sparse_norm[0]["hidden"])
        self.assertIsNone(sparse_norm[0]["causal_drop"])

        # Legacy verified_rank with historical fabricated hidden=0, causal_drop=0.9 stays strictly rank
        legacy_rank_norm = hunt_codec.normalize_matches(
            {
                "status": "found",
                "decision": "verified_rank",
                "matches": [{"box_xywh": [200, 180, 60, 60], "score": 0.90, "hidden": 0.0, "causal_drop": 0.90}],
            }
        )
        self.assertEqual(legacy_rank_norm[0]["match_kind"], "rank")
        self.assertIsNone(legacy_rank_norm[0]["hidden"])
        self.assertIsNone(legacy_rank_norm[0]["causal_drop"])

        # 2. Studio canvas canonical presentation checks
        self._run_hunt_canvas(r"""
        // 2a. Failed result with empty matches -> FAILED · EXIT 1 (NEVER NO VERIFIED MATCH · EXIT 2)
        start();
        emit({type: "complete", status: "failed", epistemic_status: "failed", matches: []});
        frame();
        assert.equal(state().epistemicStatus, "failed");
        assert.ok(labels.some(s => s.includes("FAILED · EXIT 1")), JSON.stringify(labels));
        assert.ok(!labels.some(s => s.includes("NO VERIFIED MATCH")), JSON.stringify(labels));

        // 2b. Category-only truncation / canonical partial -> PARTIAL · 1 HIT (NEVER LOCKED · 1 HIT)
        start();
        emit({
          type: "complete",
          status: "found",
          epistemic_status: "partial",
          matches: [match],
          categories: [{index: 0, query: "food", count: 1, truncated: true, stop_reason: "max_matches", matches: [match]}],
        });
        frame();
        assert.equal(state().epistemicStatus, "partial");
        assert.equal(state().truncated, true);
        assert.ok(labels.some(s => s.includes("PARTIAL · 1 HIT")), JSON.stringify(labels));
        assert.ok(!labels.some(s => s.startsWith("LOCKED ·")), JSON.stringify(labels));

        // Also when top-level epistemic_status is omitted and only category.truncated is true
        start();
        emit({
          type: "complete",
          status: "found",
          matches: [match],
          categories: [{index: 0, query: "food", count: 1, truncated: true, stop_reason: "budget_exhausted", matches: [match]}],
        });
        frame();
        assert.equal(state().epistemicStatus, "partial");
        assert.ok(labels.some(s => s.includes("PARTIAL · 1 HIT")), JSON.stringify(labels));
        assert.ok(!labels.some(s => s.startsWith("LOCKED ·")), JSON.stringify(labels));

        // 2c. Accepted rank check followed by cancelled -> CANCELLED with ZERO RANK VERIFIED visible
        start();
        emit({
          type: "causal_check", index: 0, box_xywh: [200, 180, 60, 60], score: 0.85,
          accepted: true, match_kind: "rank", verification_method: "logo_rank",
        });
        emit({type: "cancelled"});
        frame();
        assert.equal(state().epistemicStatus, "failed");
        assert.ok(labels.some(s => s === "CANCELLED"), JSON.stringify(labels));
        assert.ok(!labels.some(s => /RANK VERIFIED/i.test(s)), "Cancelled run must not show RANK VERIFIED: " + JSON.stringify(labels));

        // 2d. Accepted causal check followed by stream error -> STREAM ERROR with ZERO LOCK visible
        start();
        emit({
          type: "causal_check", index: 0, box_xywh: [200, 180, 60, 60], score: 0.85,
          hidden: 0.10, causal_drop: 0.75, accepted: true, match_kind: "causal",
        });
        emit({type: "error", error: "Upstream failure"});
        frame();
        assert.equal(state().epistemicStatus, "failed");
        assert.ok(labels.some(s => s === "STREAM ERROR"), JSON.stringify(labels));
        assert.ok(!labels.some(s => /\bLOCK(ED)?\b/i.test(s)), "Errored run must not show LOCK: " + JSON.stringify(labels));

        // 2e. Legacy verified_rank with historical fabricated hidden:0, causal_drop:0.9 -> strictly rank (NEVER SHOW->HIDE or LOCKED)
        start();
        emit({
          type: "complete",
          status: "found",
          epistemic_status: "verified",
          decision: "verified_rank",
          matches: [{box_xywh: [200, 180, 60, 60], score: 0.90, hidden: 0, causal_drop: 0.90}],
          metrics: {requests: 1, input_tokens: 900, cost_usd: 0.00002},
        });
        frame();
        assert.equal(hunt.matches[0].hidden, null);
        assert.equal(hunt.matches[0].causal_drop, null);
        assert.ok(labels.some(s => s.includes("RANK VERIFIED")), JSON.stringify(labels));
        assert.ok(!labels.some(s => /SHOW\s+\d+%.*HIDE/i.test(s)), JSON.stringify(labels));
        assert.ok(!labels.some(s => /\bLOCK(ED)?\b/i.test(s)), JSON.stringify(labels));
        """)

    def test_early_client_gen_eviction_protection_delayed_upload_and_rejected_start_reset(self) -> None:
        """Astra P1 #4: early client_gen guard (no save_api_key/equal reject), active eviction guard, delayed upload & rejected start."""
        import threading

        from jev_finder import finder

        with tempfile.TemporaryDirectory(prefix="jev_gen_guards_") as td:
            root = Path(td)
            srv = WebPreviewServer(data_dir=root / "data", port=0)
            try:
                started_evt = threading.Event()
                release_evt = threading.Event()
                run_calls: list[str] = []

                def _slow_find(board_bgr, query, api_key, **kwargs):
                    run_calls.append(query)
                    started_evt.set()
                    release_evt.wait(timeout=5.0)
                    return {
                        "status": "found",
                        "decision": "causal_verified",
                        "box_xywh": [10, 10, 20, 20],
                        "matches": [{"box_xywh": [10, 10, 20, 20], "score": 0.9, "hidden": 0.05, "causal_drop": 0.85}],
                        "metrics": {"requests": 1, "input_tokens": 500},
                        "search_ms": 50.0,
                    }

                with (
                    mock.patch.object(finder, "find_anything", side_effect=_slow_find),
                    mock.patch.object(srv._store, "save_api_key", wraps=srv._store.save_api_key) as save_key_mock,
                ):
                    # 1. Gen 2 starts and persists key once
                    active_job = srv._create_hunt_job(
                        {
                            "mode": "find",
                            "query": "active_gen2",
                            "use_sample": True,
                            "api_key": "placeholder-gen2-key",
                            "save_key": True,
                            "client_id": "tab_gen",
                            "client_gen": 2,
                        }
                    )
                    self.assertTrue(started_evt.wait(timeout=5.0))
                    self.assertEqual(save_key_mock.call_count, 1)

                    # 2. Stale Gen 1 with save_key=True MUST NOT persist credentials or replace active_job
                    stale_job = srv._create_hunt_job(
                        {
                            "mode": "find",
                            "query": "stale_gen1",
                            "use_sample": True,
                            "api_key": "placeholder-stale-gen1",
                            "save_key": True,
                            "client_id": "tab_gen",
                            "client_gen": 1,
                        }
                    )
                    self.assertTrue(stale_job.is_cancelled)
                    self.assertEqual(save_key_mock.call_count, 1)
                    self.assertEqual(srv._store.get_saved_api_key(), "placeholder-gen2-key")

                    # 3. Equal Gen 2 MUST NOT restart work or save key again
                    equal_job = srv._create_hunt_job(
                        {
                            "mode": "find",
                            "query": "dup_gen2",
                            "use_sample": True,
                            "api_key": "placeholder-dup-gen2",
                            "save_key": True,
                            "client_id": "tab_gen",
                            "client_gen": 2,
                        }
                    )
                    self.assertTrue(equal_job.is_cancelled)
                    self.assertEqual(save_key_mock.call_count, 1)

                    # 4. 25 stale registrations MUST NOT evict the active running job!
                    for _ in range(25):
                        sj = srv._create_hunt_job(
                            {
                                "mode": "find",
                                "query": "stale_flood",
                                "use_sample": True,
                                "api_key": "placeholder-flood",
                                "client_id": "tab_gen",
                                "client_gen": 1,
                            }
                        )
                        self.assertTrue(sj.is_cancelled)
                    self.assertIs(srv._runner.get_job(active_job.job_id), active_job)
                    cancelled, cancelled_id = srv._runner.cancel_job(active_job.job_id)
                    self.assertTrue(cancelled)
                    self.assertEqual(cancelled_id, active_job.job_id)
                    release_evt.set()
                self.assertEqual(run_calls, ["active_gen2"])
            finally:
                srv.stop()

        # 5 & 6. Studio JS: delayed upload A isolation + rejected replacement start resets running=false
        self._run_hunt_canvas(r"""
        let resolveUploadA = null;
        let cancelPosts = [];
        globalThis.FileReader = class {
          readAsDataURL() { this.result = "data:image/png;base64,AA=="; this.onload(); }
        };
        globalThis.EventSource = class {
          constructor(url) { this.url = url; }
          close() {}
        };
        libraryState.boards = [
          {id: "board_b", name: "Board B", width: 800, height: 600, url: "/api/library/image/board/board_b"},
        ];
        libraryState.selected_board_id = "board_b";

        globalThis.fetch = (url, opts) => {
          if (url === "/api/library/boards") {
            return new Promise(res => { resolveUploadA = res; });
          }
          if (url === "/api/search/cancel") {
            cancelPosts.push(JSON.parse(opts.body || "{}"));
            return Promise.resolve({ok: true, json: async () => ({ok: true})});
          }
          if (url === "/api/search/start") {
            return Promise.resolve({ok: true, json: async () => ({ok: true, job_id: "job_b", stream_url: "/api/search/events/job_b"})});
          }
          return Promise.resolve({ok: true, json: async () => ({ok: true})});
        };

        (async () => {
          // Kick off slow Upload A and let it enter in-flight POST /api/library/boards
          const uploadPromise = uploadAndSaveBoard({name: "board_a.png"});
          await Promise.resolve();
          assert.equal(typeof resolveUploadA, "function", "Upload A must be in-flight before Board B switch");
          // While Upload A is in-flight, select Board B and launch search on Board B
          await window.selectBoardById("board_b");
          await launchStreamHunt({mode: "find", query: "target_b", board_id: "board_b"});
          assert.equal(state().scene, "hunt");
          assert.equal(state().running, true);
          assert.equal(activeJobId, "job_b");
          const cancelsBefore = cancelPosts.length;

          // Now delayed Upload A resolves! It MUST NOT cancel Board B or overwrite Board B state!
          resolveUploadA({
            ok: true,
            json: async () => ({
              ok: true,
              item: {id: "board_a", name: "board_a.png", width: 640, height: 480, url: "/api/library/image/board/board_a"},
              library: {
                boards: [
                  {id: "board_a", name: "board_a.png", width: 640, height: 480, url: "/api/library/image/board/board_a"},
                  {id: "board_b", name: "Board B", width: 800, height: 600, url: "/api/library/image/board/board_b"},
                ],
                selected_board_id: "board_a",
              },
            }),
          });
          await uploadPromise;
          assert.equal(state().scene, "hunt");
          assert.equal(state().running, true);
          assert.equal(activeJobId, "job_b");
          assert.equal(state().selectedBoardId, "board_b");
          assert.equal(cancelPosts.length, cancelsBefore, "Delayed upload A must never cancel Board B");

          // Rejected replacement start (HTTP 400) MUST reset running=false!
          globalThis.fetch = async (url) => {
            if (url === "/api/search/start") {
              return {ok: false, status: 400, json: async () => ({ok: false, error: "Rejected start"})};
            }
            return {ok: true, json: async () => ({ok: true})};
          };
          await launchStreamHunt({mode: "find", query: "rejected_replacement"});
          assert.equal(state().running, false, "Rejected start must reset running=false");
          assert.equal(state().epistemicStatus, "failed");

          // Network throw on replacement start also resets running=false!
          hunt.running = true;
          hunt.done = false;
          globalThis.fetch = async (url) => {
            if (url === "/api/search/start") throw new Error("network down");
            return {ok: true, json: async () => ({ok: true})};
          };
          await launchStreamHunt({mode: "find", query: "thrown_replacement"});
          assert.equal(state().running, false, "Thrown start must reset running=false");
        })().catch(err => { console.error(err); process.exit(1); });
        """)

    def test_offline_requests_never_execute_live_and_legacy_search_offline_guard(self) -> None:
        """Astra P1 #5: unsupported offline modes rejected with 0 key lookups; omitted offline routes to logo; legacy /api/search respects offline/demo."""
        import urllib.error

        from jev_finder import finder
        from jev_finder.tui import web_preview

        with tempfile.TemporaryDirectory(prefix="jev_offline_guard_") as td:
            srv = WebPreviewServer(data_dir=Path(td), port=0)
            url = srv.start(open_browser=False)
            try:
                csrf = self._fetch_csrf(url)
                with (
                    mock.patch.dict(os.environ, {"TYPESAFE_API_KEY": "placeholder-ambient-forbidden"}),
                    mock.patch.object(
                        srv._store,
                        "get_saved_api_key",
                        side_effect=AssertionError("offline/invalid mode must perform 0 saved-key lookups"),
                    ),
                    mock.patch.object(
                        finder,
                        "find_anything",
                        side_effect=AssertionError("offline/invalid mode must never invoke live find_anything"),
                    ),
                ):
                    # 1. Unsupported offline modes & omitted/invalid non-offline modes -> HTTP 400 + 0 key lookups
                    for bad_payload in (
                        {"offline": True, "mode": "find", "query": "star"},
                        {"offline": True, "mode": "find_all", "query": "star"},
                        {"offline": True, "mode": "demo"},
                        {"offline": False, "mode": "bogus"},
                        {"offline": False, "query": "star"},
                    ):
                        req = self._json_post_req(url, "/api/search/start", bad_payload, csrf=csrf)
                        with self.assertRaises(urllib.error.HTTPError) as http_err:
                            urllib.request.urlopen(req, timeout=5)
                        self.assertEqual(http_err.exception.code, 400, f"Expected 400 for {bad_payload}")

                    # 2. Omitted mode with offline=True & mode="offline" route strictly to offline logo match (0 key lookups!)
                    for ok_offline in (
                        {"offline": True, "use_sample": True},
                        {"mode": "offline", "use_sample": True},
                    ):
                        req = self._json_post_req(url, "/api/search/stream", ok_offline, csrf=csrf)
                        with urllib.request.urlopen(req, timeout=15) as resp:
                            self.assertEqual(resp.status, 200)
                            evs = [json.loads(ln[6:]) for ln in resp.read().decode("utf-8").splitlines() if ln.startswith("data: ")]
                        self.assertEqual(evs[-1]["type"], "complete")
                        self.assertEqual(evs[-1]["epistemic_status"], "proposal")
                        self.assertTrue(evs[-1]["offline"])

                    # 3. Legacy /api/search respects offline and demo flags without executing live
                    buf_b = io.BytesIO()
                    Image.new("RGB", (64, 48), (240, 240, 240)).save(buf_b, format="PNG")
                    board_du = "data:image/png;base64," + base64.b64encode(buf_b.getvalue()).decode("ascii")

                    ref_im = Image.new("RGB", (24, 24), (245, 245, 245))
                    for py in range(6, 18):
                        for px in range(6, 18):
                            ref_im.putpixel((px, py), (15, 15, 15))
                    buf_l = io.BytesIO()
                    ref_im.save(buf_l, format="PNG")
                    logo_du = "data:image/png;base64," + base64.b64encode(buf_l.getvalue()).decode("ascii")

                    with mock.patch.object(
                        web_preview,
                        "run_live_search",
                        side_effect=AssertionError("legacy /api/search must not execute live for offline/demo"),
                    ):
                        for bad_legacy in (
                            {"offline": True, "mode": "find", "board_data_url": board_du, "prompt": "star"},
                            {"offline": True, "board_data_url": board_du, "prompt": "star"},
                            {"demo": True, "board_data_url": board_du},
                        ):
                            req = self._json_post_req(url, "/api/search", bad_legacy, csrf=csrf)
                            with self.assertRaises(urllib.error.HTTPError) as http_err:
                                urllib.request.urlopen(req, timeout=5)
                            self.assertEqual(http_err.exception.code, 400, f"Expected 400 for {bad_legacy}")

                        # Valid offline logo match on legacy /api/search runs offline without live search
                        req_off_ok = self._json_post_req(
                            url,
                            "/api/search",
                            {"offline": True, "board_data_url": board_du, "logo_data_url": logo_du},
                            csrf=csrf,
                        )
                        with urllib.request.urlopen(req_off_ok, timeout=10) as resp:
                            self.assertEqual(resp.status, 200)
                            body = json.loads(resp.read().decode("utf-8"))
                        self.assertTrue(body["ok"])
                        self.assertEqual(body["result"]["mode"], "offline")
            finally:
                srv.stop()

    def test_board_load_error_missing_toys_demo_run_identity_persistence_toast_and_board_sha256(self) -> None:
        """Astra P1 #6 & P2s: failed custom board, missing Toys demo, get_run identity, persistence toast, finder board_sha256."""
        from jev_finder import evidence, finder
        from jev_finder.tui import web_preview
        from jev_finder.tui.library_store import LibraryStore

        # 1. Studio JS: failed custom board never falls back to TypeSafe READY; failed save+export toast never lies
        self._run_hunt_canvas(r"""
        // 1a. Custom board load error renders BOARD IMAGE FAILED TO LOAD, NOT TypeSafe READY
        currentScene = "workspace";
        boardReady = true;
        libraryState.boards = [
          {id: "default:typesafe", name: "TypeSafe Board", width: 1000, height: 560, url: "/api/board"},
          {id: "b_custom", name: "broken.png", width: 800, height: 600, url: "/api/library/image/board/b_custom"},
        ];
        libraryState.selected_board_id = "b_custom";
        workspaceImgLabel = "broken.png (800x600)";
        workspaceImg.onerror();
        labels.length = keyButtonTargets.length = 0;
        activeView = null;
        renderWorkspace(1.0);
        assert.equal(state().boardLoadError, true);
        assert.equal(activeView, null, "Errored board must disable interactive overlays");
        assert.ok(labels.some(s => s.includes("BOARD IMAGE FAILED TO LOAD")), JSON.stringify(labels));
        assert.ok(labels.some(s => s.includes("BOARD ERROR")), JSON.stringify(labels));
        assert.ok(!labels.some(s => s.includes("READY")), "Errored custom board must never show READY: " + JSON.stringify(labels));
        assert.ok(!labels.some(s => s.includes("TypeSafe Board")), "Errored custom board must never fall back to TypeSafe Board");
        const prevZoom = wsCam.zoom;
        window.toggleZoom();
        assert.equal(wsCam.zoom, prevZoom, "Zoom must stay disabled when boardLoadError is true");

        // 1b. Logo completion with empty saved_run_id + stale export_warning never claims 'run history saved'
        let lastEs = null;
        globalThis.EventSource = class {
          constructor(url) { this.url = url; lastEs = this; }
          close() {}
        };
        globalThis.fetch = async (url) => {
          if (url === "/api/search/start") {
            return {ok: true, json: async () => ({ok: true, job_id: "j_warn", stream_url: "/api/search/events/j_warn"})};
          }
          return {ok: true, json: async () => ({ok: true})};
        };
        (async () => {
          await launchStreamHunt({mode: "logo", query: "logo match"});
          lastEs.onmessage({data: JSON.stringify({type: "result", status: "found", match_count: 1, search_ms: 100, saved_run_id: "", matches: [match]})});
          lastEs.onmessage({data: JSON.stringify({
            type: "complete",
            status: "found",
            match_count: 1,
            search_ms: 100,
            saved_run_id: "",
            has_replay_html: false,
            export_warning: "Replay export unavailable; run history saved.",
            matches: [match],
          })});
          assert.ok(!/run history saved/i.test(liveStatus.textContent), liveStatus.textContent);
        })().catch(err => { console.error(err); process.exit(1); });
        """)

        with tempfile.TemporaryDirectory(prefix="jev_p1_6_p2_") as td:
            root = Path(td)
            # 2. Missing Toys demo assets emit honest failed/error event (NEVER 5 synthetic hits / 8,420 tokens!)
            srv = WebPreviewServer(data_dir=root / "data", port=0)
            try:
                srv._runner.toys_board_path = root / "missing_toys_spread.jpg"
                srv._runner.toys_batch_json = root / "missing_toys_batch.json"
                job = srv._create_hunt_job({"demo": True, "preset": "toys_batch", "mode": "find_all", "fast": True})
                with job.cond:
                    self.assertTrue(job.cond.wait_for(lambda: job.done, timeout=5.0))
                self.assertTrue(job.events)
                self.assertEqual(job.events[-1]["type"], "error")
                self.assertEqual(job.events[-1]["epistemic_status"], "failed")
                self.assertEqual(job.events[-1]["decision"], "missing_demo_assets")
                self.assertFalse(any(e.get("type") == "complete" for e in job.events))
            finally:
                srv.stop()

            # 3. Simultaneous history-save AND replay-export failure never claims 'run history saved'
            srv2 = WebPreviewServer(data_dir=root / "data2", port=0)
            try:
                outcome = {
                    "mode": "rank",
                    "requested_mode": "auto",
                    "status": "found",
                    "decision": "verified_rank",
                    "box_xywh": [20, 40, 25, 30],
                    "size_wh": [320, 180],
                    "search_ms": 120.0,
                    "metrics": {"requests": 1, "input_tokens": 250},
                }
                with (
                    mock.patch.object(finder, "find", return_value=outcome),
                    mock.patch.object(srv2._store, "save_run", side_effect=OSError("history disk full")),
                    mock.patch.object(web_preview, "save_live_run_artifacts", side_effect=OSError("export disk full")),
                ):
                    job2 = srv2._create_hunt_job({"mode": "logo", "use_sample": True, "api_key": "placeholder-both-fail"})
                    with job2.cond:
                        self.assertTrue(job2.cond.wait_for(lambda: job2.done, timeout=5.0))
                done2 = [e for e in job2.events if e["type"] == "complete"][-1]
                self.assertFalse(done2.get("saved_run_id"))
                self.assertNotIn("run history saved", str(done2.get("export_warning") or "").lower())
                self.assertIn("unavailable", str(done2.get("export_warning") or "").lower())
            finally:
                srv2.stop()

            # 4. LibraryStore.get_run rejects mismatched metadata id (run_A directory containing run_B meta)
            store = LibraryStore(
                data_dir=root / "store_id",
                default_board_path=REPO_ROOT / "assets" / "HZicDELakAAsa1W.jpg",
                default_logo_path=REPO_ROOT / "assets" / "typesafeLogo.png",
                toys_board_path=REPO_ROOT / "assets" / "toys_spread.jpg",
            )
            buf = io.BytesIO()
            Image.new("RGB", (32, 32), (10, 20, 30)).save(buf, format="PNG")
            meta_a = store.save_run(
                mode="find",
                query="run a",
                board_name="a.png",
                board_bytes=buf.getvalue(),
                board_ext=".png",
                events=[{"type": "complete", "status": "found"}],
                complete_event={"type": "complete", "status": "found", "match_count": 1},
            )
            run_a_dir = store.runs_dir / meta_a["id"]
            tampered_meta = json.loads((run_a_dir / "meta.json").read_text(encoding="utf-8"))
            tampered_meta["id"] = "run_B_forged"
            tampered_meta["board_url"] = "/api/runs/run_B_forged/board"
            (run_a_dir / "meta.json").write_text(json.dumps(tampered_meta), encoding="utf-8")
            self.assertIsNone(store.get_run(meta_a["id"]))
            self.assertIsNone(store.get_run_board(meta_a["id"]))

            # 5. finder.py stamps deterministic board_sha256 on offline, live find, and find_anything outputs
            board_arr = np.full((64, 64, 3), 240, dtype=np.uint8)
            board_arr[16:32, 16:32] = 15
            ref_arr = np.full((24, 24, 3), 240, dtype=np.uint8)
            ref_arr[4:20, 4:20] = 15
            expected_sha = evidence.compute_board_sha256(board_arr)

            off_res = finder.find(board_arr, ref_arr, key=None)
            self.assertEqual(off_res.get("board_sha256"), expected_sha)

            with mock.patch.object(
                finder.pyramid,
                "search_query",
                return_value={"status": "uncertain", "box_xywh": None, "matches": [], "waves": 1},
            ):
                fa_res = finder.find_anything(board_arr, "dark square", "placeholder-sha-key")
            self.assertEqual(fa_res.get("board_sha256"), expected_sha)

            with mock.patch.object(
                finder,
                "hybrid",
                return_value={"mode": "rank", "status": "uncertain", "box_xywh": None, "waves": 1},
            ):
                rk_res = finder.find(board_arr, ref_arr, "placeholder-sha-key", mode="rank")
            self.assertEqual(rk_res.get("board_sha256"), expected_sha)

    def test_slice_b_p1_1_sparse_causal_partial_ambiguous_screen_score_and_logo_toast(self) -> None:
        """Astra Slice B P1-1: sparse causal labels, partial+ambiguous canonical parity, absent screen box & logo toast."""
        from jev_finder import finder
        from jev_finder.tui import hunt_codec

        # 1. Winner absent from screen MUST NOT inherit another box's score (e.g. 0.89)
        absent_no_score = hunt_codec.normalize_matches(
            {
                "status": "found",
                "mode": "rank",
                "decision": "verified_rank",
                "box_xywh": [99, 99, 20, 20],
                "screen": [
                    {"box_xywh": [10, 10, 20, 20], "score": 0.89, "rank": 1, "stroke_distance": 1.2},
                    {"box_xywh": [40, 40, 20, 20], "score": 0.42, "rank": 2, "stroke_distance": 3.5},
                ],
            }
        )
        self.assertEqual(len(absent_no_score), 1)
        self.assertIsNone(absent_no_score[0]["score"])
        self.assertEqual(absent_no_score[0]["runner_up"], 0.89)
        self.assertNotIn("rank", absent_no_score[0])
        self.assertNotIn("stroke_distance", absent_no_score[0])

        # Winner absent from screen preserves its own explicit score without borrowing 0.89
        absent_with_own_score = hunt_codec.normalize_matches(
            {
                "status": "found",
                "mode": "rank",
                "decision": "verified_rank",
                "box_xywh": [99, 99, 20, 20],
                "score": 0.72,
                "screen": [
                    {"box_xywh": [10, 10, 20, 20], "score": 0.89, "rank": 1},
                ],
            }
        )
        self.assertEqual(absent_with_own_score[0]["score"], 0.72)
        self.assertEqual(absent_with_own_score[0]["runner_up"], 0.89)

        # 2. hunt_runner find outcome does not fabricate match_kind="causal" on sparse matches without hidden/drop
        with tempfile.TemporaryDirectory(prefix="jev_sparse_find_") as td:
            srv = WebPreviewServer(data_dir=Path(td), port=0)
            try:
                sparse_res = {
                    "status": "found",
                    "decision": "verified_find",
                    "box_xywh": [120, 140, 40, 40],
                    "matches": [{"box_xywh": [120, 140, 40, 40], "score": 0.69}],
                    "metrics": {"requests": 2, "input_tokens": 800},
                    "search_ms": 95.0,
                }
                with mock.patch.object(finder, "find_anything", return_value=sparse_res):
                    job = srv._create_hunt_job(
                        {"mode": "find", "query": "emblem", "use_sample": True, "api_key": "placeholder-sparse"}
                    )
                    with job.cond:
                        self.assertTrue(job.cond.wait_for(lambda: job.done, timeout=5.0))
                done = [e for e in job.events if e["type"] == "complete"][-1]
                self.assertEqual(done["epistemic_status"], "verified")
                self.assertEqual(done["match_kind"], "")
                self.assertIsNone(done["matches"][0]["hidden"])
                self.assertIsNone(done["matches"][0]["causal_drop"])
            finally:
                srv.stop()

        # 3. Studio JS canvas + toast checks for all P1-1 regressions
        self._run_hunt_canvas(r"""
        // 3a. Sparse causal match (score 0.69, hidden: null, causal_drop: null):
        //     renders neutral VERIFIED · SCORE 69%, NEVER RANK VERIFIED, NEVER SHOW->HIDE, NEVER LOCKED!
        resetHuntState({mode: "find"});
        emit({type: "init", mode: "find", size_wh: [1000, 560], query: "emblem"});
        emit({
          type: "complete",
          status: "found",
          epistemic_status: "verified",
          decision: "causal_verified",
          match_kind: "causal",
          matches: [{box_xywh: [200, 180, 60, 60], score: 0.69, hidden: null, causal_drop: null}],
          metrics: {requests: 2, input_tokens: 900, cost_usd: 0.00002},
          search_ms: 110,
        });
        frame();
        assert.ok(labels.some(s => s.includes("VERIFIED · SCORE 69%")), JSON.stringify(labels));
        assert.ok(labels.some(s => s.includes("VERIFIED · 1 HIT")), JSON.stringify(labels));
        assert.ok(!labels.some(s => /RANK VERIFIED|\bRANK\b/i.test(s)), "Sparse causal must never render RANK: " + JSON.stringify(labels));
        assert.ok(!labels.some(s => /SHOW\s+\d+%.*HIDE/i.test(s)), "Sparse causal must never fabricate SHOW->HIDE: " + JSON.stringify(labels));
        assert.ok(!labels.some(s => /\bLOCK(ED)?\b/i.test(s)), "Sparse causal must never render LOCK/LOCKED: " + JSON.stringify(labels));
        // Also check Match Grid [G] card for sparse causal match
        enterArrangeMode();
        frame();
        assert.ok(labels.some(s => s.includes("VERIFIED · SCORE 69%")), JSON.stringify(labels));
        assert.ok(!labels.some(s => /RANK VERIFIED|\bRANK\b/i.test(s)), "Sparse causal Match Grid must never render RANK: " + JSON.stringify(labels));
        assert.ok(!labels.some(s => /SHOW\s+\d+%.*HIDE/i.test(s)), JSON.stringify(labels));

        // 3b. Category truncation + ambiguous_match -> canonical partial in BOTH Inspect AND Match Grid (NEVER AMBIGUOUS · EXIT 2!)
        resetHuntState({mode: "find_all"});
        emit({type: "init", mode: "find_all", size_wh: [1000, 560], categories: ["target"]});
        emit({
          type: "complete",
          status: "found",
          epistemic_status: "partial",
          decision: "ambiguous_match",
          matches: [match],
          categories: [{index: 0, query: "target", count: 1, truncated: true, stop_reason: "max_matches", matches: [match]}],
        });
        frame();
        assert.equal(state().epistemicStatus, "partial");
        assert.ok(labels.some(s => s.includes("PARTIAL · 1 HIT")), JSON.stringify(labels));
        assert.ok(!labels.some(s => s.includes("AMBIGUOUS · EXIT 2")), "Partial must never display AMBIGUOUS · EXIT 2: " + JSON.stringify(labels));
        assert.ok(!labels.some(s => /\bAMBIGUOUS\b/i.test(s)), "Partial must never display AMBIGUOUS: " + JSON.stringify(labels));
        enterArrangeMode();
        frame();
        assert.ok(labels.some(s => s.includes("PARTIAL · 1 HIT")), JSON.stringify(labels));
        assert.ok(!labels.some(s => /\bAMBIGUOUS\b/i.test(s)), "Partial Match Grid must never display AMBIGUOUS: " + JSON.stringify(labels));

        // 3c. Logo completion toast derives strictly from epistemic_status + match_kind
        let lastEs = null;
        globalThis.EventSource = class {
          constructor(url) { this.url = url; lastEs = this; }
          close() {}
        };
        globalThis.fetch = async (url) => {
          if (url === "/api/search/start") {
            return {ok: true, json: async () => ({ok: true, job_id: "j_toast", stream_url: "/api/search/events/j_toast"})};
          }
          return {ok: true, json: async () => ({ok: true})};
        };
        (async () => {
          // Partial causal logo -> NEVER "Rank match verified."
          await launchStreamHunt({mode: "logo", query: "logo"});
          lastEs.onmessage({data: JSON.stringify({
            type: "result", status: "found", epistemic_status: "partial", match_kind: "causal",
            truncated: true, stop_reason: "max_matches", match_count: 1, search_ms: 120,
            matches: [match],
          })});
          assert.ok(liveStatus.textContent.includes("Partial match — search truncated before completing."), liveStatus.textContent);
          assert.ok(!/Rank match verified/i.test(liveStatus.textContent), liveStatus.textContent);

          // Verified causal logo (Auto->Pyramid fallback) -> "Causal match verified."
          await launchStreamHunt({mode: "logo", query: "logo"});
          lastEs.onmessage({data: JSON.stringify({
            type: "result", status: "found", epistemic_status: "verified", match_kind: "causal",
            match_count: 1, search_ms: 140, matches: [match],
          })});
          assert.ok(liveStatus.textContent.includes("Causal match verified."), liveStatus.textContent);
          assert.ok(!/Rank match verified/i.test(liveStatus.textContent), liveStatus.textContent);

          // Verified rank logo -> "Rank match verified."
          await launchStreamHunt({mode: "logo", query: "logo"});
          lastEs.onmessage({data: JSON.stringify({
            type: "result", status: "found", epistemic_status: "verified", match_kind: "logo_rank",
            decision: "verified_rank", match_count: 1, search_ms: 90,
            matches: [{box_xywh: [200, 180, 60, 60], score: 0.91, match_kind: "logo_rank"}],
          })});
          assert.ok(liveStatus.textContent.includes("Rank match verified."), liveStatus.textContent);

          // Verified sparse/generic logo -> "Match verified."
          await launchStreamHunt({mode: "logo", query: "logo"});
          lastEs.onmessage({data: JSON.stringify({
            type: "result", status: "found", epistemic_status: "verified", match_count: 1, search_ms: 95,
            matches: [{box_xywh: [200, 180, 60, 60], score: 0.69}],
          })});
          assert.ok(liveStatus.textContent.includes("Match verified."), liveStatus.textContent);
          assert.ok(!/Rank match verified/i.test(liveStatus.textContent), liveStatus.textContent);

          // Failed logo -> "Search failed."
          await launchStreamHunt({mode: "logo", query: "logo"});
          lastEs.onmessage({data: JSON.stringify({
            type: "result", status: "failed", epistemic_status: "failed", match_count: 0, search_ms: 50, matches: [],
          })});
          assert.ok(liveStatus.textContent.includes("Search failed."), liveStatus.textContent);

          // No match logo -> "No verified match."
          await launchStreamHunt({mode: "logo", query: "logo"});
          lastEs.onmessage({data: JSON.stringify({
            type: "result", status: "uncertain", epistemic_status: "no_match", match_count: 0, search_ms: 80, matches: [],
          })});
          assert.ok(liveStatus.textContent.includes("No verified match."), liveStatus.textContent);
        })().catch(err => { console.error(err); process.exit(1); });
        """)

    def test_slice_b_p1_4_atomic_key_save_zero_client_gen_upload_select_and_rejected_replay(self) -> None:
        """Astra Slice B P1-4: atomic save_api_key serialization, client_gen=0 guard, delayed upload select:false & replay running reset."""
        import threading

        from jev_finder import finder

        def _png(color: tuple[int, int, int]) -> bytes:
            b = io.BytesIO()
            Image.new("RGB", (64, 48), color).save(b, format="PNG")
            return b.getvalue()

        # 1. Paused gen 1 right before credential commit CANNOT overwrite gen 2's saved key (save order NEVER [2, 1])!
        with tempfile.TemporaryDirectory(prefix="jev_atomic_key_") as td:
            srv = WebPreviewServer(data_dir=Path(td), port=0)
            try:
                raw_1, raw_2 = _png((210, 40, 40)), _png((40, 40, 210))
                b1 = srv._store.add_board("b1.png", raw_1, ".png")
                b2 = srv._store.add_board("b2.png", raw_2, ".png")

                gen1_paused = threading.Event()
                gen1_release = threading.Event()
                real_decode = srv._runner.decode_board
                real_save_key = srv._store.save_api_key
                save_order: list[str] = []

                def _gated_decode(raw: bytes):
                    arr = real_decode(raw)
                    if raw == raw_1:
                        gen1_paused.set()
                        self.assertTrue(gen1_release.wait(timeout=5.0))
                    return arr

                def _tracked_save(key: str) -> bool:
                    save_order.append(key)
                    return real_save_key(key)

                def _quick_find(*_args, **_kwargs):
                    return {
                        "status": "found",
                        "decision": "causal_verified",
                        "box_xywh": [10, 10, 20, 20],
                        "matches": [{"box_xywh": [10, 10, 20, 20], "score": 0.9, "hidden": 0.05, "causal_drop": 0.85}],
                        "metrics": {"requests": 1, "input_tokens": 500},
                        "search_ms": 20.0,
                    }

                gen1_jobs: list[object] = []
                with (
                    mock.patch.object(srv._runner, "decode_board", side_effect=_gated_decode),
                    mock.patch.object(srv._store, "save_api_key", side_effect=_tracked_save),
                    mock.patch.object(finder, "find_anything", side_effect=_quick_find),
                ):
                    t1 = threading.Thread(
                        target=lambda: gen1_jobs.append(
                            srv._create_hunt_job(
                                {
                                    "mode": "find",
                                    "query": "q1",
                                    "board_id": b1["id"],
                                    "api_key": "placeholder-atomic-gen1",
                                    "save_key": True,
                                    "client_id": "tab_atomic",
                                    "client_gen": 1,
                                }
                            )
                        )
                    )
                    t1.start()
                    self.assertTrue(gen1_paused.wait(timeout=5.0))

                    # Gen 2 runs and saves key 2 while Gen 1 is paused right before credential persistence
                    job2 = srv._create_hunt_job(
                        {
                            "mode": "find",
                            "query": "q2",
                            "board_id": b2["id"],
                            "api_key": "placeholder-atomic-gen2",
                            "save_key": True,
                            "client_id": "tab_atomic",
                            "client_gen": 2,
                        }
                    )
                    with job2.cond:
                        self.assertTrue(job2.cond.wait_for(lambda: job2.done, timeout=5.0))

                    # Resume Gen 1 — MUST be superseded atomically without saving key 1!
                    gen1_release.set()
                    t1.join(timeout=5.0)
                    self.assertEqual(len(gen1_jobs), 1)
                    self.assertTrue(gen1_jobs[0].is_cancelled)
                    self.assertFalse(job2.is_cancelled)
                    self.assertEqual(save_order, ["placeholder-atomic-gen2"])
                    self.assertEqual(srv._store.get_saved_api_key(), "placeholder-atomic-gen2")
            finally:
                srv.stop()

        # 2. client_gen=0, negative, and omitted client_gen after gen 2 rejected BEFORE decode, save, or cancel!
        with tempfile.TemporaryDirectory(prefix="jev_zero_cgen_") as td:
            srv = WebPreviewServer(data_dir=Path(td), port=0)
            try:
                raw_a = _png((15, 180, 90))
                board_a = srv._store.add_board("a.png", raw_a, ".png")
                b_in_solver = threading.Event()
                release_b = threading.Event()

                def _blocking_find(*_args, **_kwargs):
                    b_in_solver.set()
                    self.assertTrue(release_b.wait(timeout=5.0))
                    return {
                        "status": "found",
                        "decision": "causal_verified",
                        "box_xywh": [10, 10, 20, 20],
                        "matches": [{"box_xywh": [10, 10, 20, 20], "score": 0.9, "hidden": 0.05, "causal_drop": 0.85}],
                        "metrics": {"requests": 1, "input_tokens": 500},
                        "search_ms": 20.0,
                    }

                with (
                    mock.patch.object(finder, "find_anything", side_effect=_blocking_find),
                    mock.patch.object(srv._runner, "decode_board", wraps=srv._runner.decode_board) as decode_spy,
                    mock.patch.object(srv._store, "save_api_key", wraps=srv._store.save_api_key) as save_spy,
                ):
                    gen2_job = srv._create_hunt_job(
                        {
                            "mode": "find",
                            "query": "gen2",
                            "board_id": board_a["id"],
                            "api_key": "placeholder-gen2-live",
                            "save_key": True,
                            "client_id": "tab_zero",
                            "client_gen": 2,
                        }
                    )
                    self.assertTrue(b_in_solver.wait(timeout=5.0))
                    decodes_before = decode_spy.call_count
                    saves_before = save_spy.call_count

                    for stale_extra in (
                        {"client_gen": 0},
                        {"client_gen": -3},
                        {},
                    ):
                        sj = srv._create_hunt_job(
                            {
                                "mode": "find",
                                "query": "stale_zero",
                                "board_id": board_a["id"],
                                "api_key": "placeholder-stale-zero",
                                "save_key": True,
                                "client_id": "tab_zero",
                                **stale_extra,
                            }
                        )
                        self.assertTrue(sj.is_cancelled, f"Expected stale cancel for {stale_extra}")
                        self.assertEqual(decode_spy.call_count, decodes_before)
                        self.assertEqual(save_spy.call_count, saves_before)
                        self.assertFalse(gen2_job.is_cancelled)
                        self.assertEqual(srv._store.get_saved_api_key(), "placeholder-gen2-live")

                    for bad_cgen in ("0", True, 1.5):
                        with self.assertRaises(ValueError):
                            srv._create_hunt_job(
                                {
                                    "mode": "find",
                                    "query": "bad_cgen",
                                    "board_id": board_a["id"],
                                    "api_key": "placeholder-bad-cgen",
                                    "save_key": True,
                                    "client_id": "tab_zero",
                                    "client_gen": bad_cgen,
                                }
                            )
                        self.assertEqual(decode_spy.call_count, decodes_before)
                        self.assertEqual(save_spy.call_count, saves_before)
                        self.assertFalse(gen2_job.is_cancelled)

                    release_b.set()
                    with gen2_job.cond:
                        self.assertTrue(gen2_job.cond.wait_for(lambda: gen2_job.done, timeout=5.0))
            finally:
                srv.stop()

        # 3. Server-side delayed upload A (select: false) + stale select_board never clobber Board B!
        with tempfile.TemporaryDirectory(prefix="jev_delayed_board_") as td:
            srv = WebPreviewServer(data_dir=Path(td), port=0)
            url = srv.start(open_browser=False)
            try:
                csrf = self._fetch_csrf(url)
                du_a = "data:image/png;base64," + base64.b64encode(_png((220, 30, 30))).decode("ascii")
                du_b = "data:image/png;base64," + base64.b64encode(_png((30, 30, 220))).decode("ascii")

                # Upload B and select B (gen 2)
                req_b = self._json_post_req(
                    url,
                    "/api/library/boards",
                    {"name": "board_b.png", "data_url": du_b, "select": False},
                    csrf=csrf,
                )
                with urllib.request.urlopen(req_b, timeout=5) as resp_b:
                    item_b = json.loads(resp_b.read().decode("utf-8"))["item"]
                req_sel_b = self._json_post_req(
                    url,
                    "/api/library/boards/select",
                    {"id": item_b["id"], "client_id": "tab_sel", "selection_gen": 2},
                    csrf=csrf,
                )
                with urllib.request.urlopen(req_sel_b, timeout=5) as resp_sb:
                    snap_sb = json.loads(resp_sb.read().decode("utf-8"))["library"]
                self.assertEqual(snap_sb["selected_board_id"], item_b["id"])

                # Delayed Upload A arrives with select: false -> MUST NOT clobber server selected_board_id!
                req_a = self._json_post_req(
                    url,
                    "/api/library/boards",
                    {"name": "board_a.png", "data_url": du_a, "select": False},
                    csrf=csrf,
                )
                with urllib.request.urlopen(req_a, timeout=5) as resp_a:
                    body_a = json.loads(resp_a.read().decode("utf-8"))
                self.assertEqual(body_a["library"]["selected_board_id"], item_b["id"])

                # Stale select A (selection_gen=1 < 2) also ignored!
                req_sel_a_stale = self._json_post_req(
                    url,
                    "/api/library/boards/select",
                    {"id": body_a["item"]["id"], "client_id": "tab_sel", "selection_gen": 1},
                    csrf=csrf,
                )
                with urllib.request.urlopen(req_sel_a_stale, timeout=5) as resp_sa:
                    snap_sa = json.loads(resp_sa.read().decode("utf-8"))["library"]
                self.assertEqual(snap_sa["selected_board_id"], item_b["id"])
            finally:
                srv.stop()

        # 4. Studio JS: Upload A sends select:false, post-search refresh preserves Board B, and rejected saved replay resets running=false!
        self._run_hunt_canvas(r"""
        let resolveUploadA = null;
        let lastEs = null;
        const postedBodies = [];
        globalThis.FileReader = class {
          readAsDataURL() { this.result = "data:image/png;base64,AA=="; this.onload(); }
        };
        globalThis.EventSource = class {
          constructor(url) { this.url = url; lastEs = this; }
          close() {}
        };
        libraryState.boards = [
          {id: "board_b", name: "Board B", width: 800, height: 600, url: "/api/library/image/board/board_b"},
        ];
        libraryState.selected_board_id = "board_b";

        globalThis.fetch = (url, opts) => {
          if (opts && opts.body) postedBodies.push({url, body: JSON.parse(opts.body)});
          if (url === "/api/library/boards") {
            return new Promise(res => { resolveUploadA = res; });
          }
          if (url === "/api/library") {
            // Even if a stale server snapshot tries to report board_a, active local board_b MUST win!
            return Promise.resolve({
              ok: true,
              json: async () => ({
                boards: [
                  {id: "board_a", name: "board_a.png", width: 640, height: 480, url: "/api/library/image/board/board_a"},
                  {id: "board_b", name: "Board B", width: 800, height: 600, url: "/api/library/image/board/board_b"},
                ],
                logos: [],
                runs: [],
                selected_board_id: "board_a",
              }),
            });
          }
          if (url === "/api/search/start") {
            return Promise.resolve({ok: true, json: async () => ({ok: true, job_id: "job_b", stream_url: "/api/search/events/job_b"})});
          }
          return Promise.resolve({ok: true, json: async () => ({ok: true})});
        };

        (async () => {
          const uploadPromise = uploadAndSaveBoard({name: "board_a.png"});
          await Promise.resolve();
          const uploadPost = postedBodies.find(p => p.url === "/api/library/boards");
          assert.ok(uploadPost, "Upload A must POST /api/library/boards");
          assert.equal(uploadPost.body.select, false, "Upload must send select:false");

          await window.selectBoardById("board_b");
          await launchStreamHunt({mode: "find", query: "target_b", board_id: "board_b"});
          resolveUploadA({
            ok: true,
            json: async () => ({
              ok: true,
              item: {id: "board_a", name: "board_a.png", width: 640, height: 480, url: "/api/library/image/board/board_a"},
              library: {
                boards: [
                  {id: "board_a", name: "board_a.png", width: 640, height: 480, url: "/api/library/image/board/board_a"},
                  {id: "board_b", name: "Board B", width: 800, height: 600, url: "/api/library/image/board/board_b"},
                ],
                selected_board_id: "board_b",
              },
            }),
          });
          await uploadPromise;
          // Complete Search B with saved_run_id -> triggers loadLibrary()
          lastEs.onmessage({data: JSON.stringify({
            type: "complete", status: "found", epistemic_status: "verified",
            saved_run_id: "run_b_1", match_count: 1, search_ms: 80, matches: [match],
          })});
          await Promise.resolve();
          await Promise.resolve();
          assert.equal(state().selectedBoardId, "board_b", "Post-search refresh must NEVER restore delayed board_a");

          // Rejected saved-replay replacement (HTTP 404) MUST reset running=false!
          hunt.running = true;
          hunt.done = false;
          globalThis.fetch = async (url) => {
            if (url.startsWith("/api/runs/")) {
              return {ok: false, status: 404, json: async () => ({ok: false, error: "Saved run not found."})};
            }
            return {ok: true, json: async () => ({ok: true})};
          };
          await window.replaySavedRun("run_missing_404");
          assert.equal(state().running, false, "Rejected saved replay must reset running=false");
          assert.equal(state().epistemicStatus, "failed");

          // Thrown saved-replay replacement MUST also reset running=false!
          hunt.running = true;
          hunt.done = false;
          globalThis.fetch = async (url) => {
            if (url.startsWith("/api/runs/")) throw new Error("replay fetch failed");
            return {ok: true, json: async () => ({ok: true})};
          };
          await window.replaySavedRun("run_net_err");
          assert.equal(state().running, false, "Thrown saved replay must reset running=false");
          assert.equal(state().epistemicStatus, "failed");
        })().catch(err => { console.error(err); process.exit(1); });
        """)

    def test_slice_b_p1_5_strict_offline_flags_jev_presend_cancel_and_replay_html_identity(self) -> None:
        """Astra Slice B P1-5, P2-3 footnote & P2-6 footnote: strict offline flag 400, jev.py 0-byte pre-send cancel, get_run_replay_html identity."""
        import threading
        import urllib.error

        from jev_finder import finder, jev
        from jev_finder.tui import web_preview
        from jev_finder.tui.library_store import LibraryStore

        # 1. P1-5: Unrecognized offline/demo flag strings rejected with HTTP 400 + 0 key lookups + 0 solver calls on BOTH endpoints!
        with tempfile.TemporaryDirectory(prefix="jev_strict_offline_") as td:
            srv = WebPreviewServer(data_dir=Path(td), port=0)
            url = srv.start(open_browser=False)
            try:
                csrf = self._fetch_csrf(url)
                buf_b = io.BytesIO()
                Image.new("RGB", (64, 48), (240, 240, 240)).save(buf_b, format="PNG")
                board_du = "data:image/png;base64," + base64.b64encode(buf_b.getvalue()).decode("ascii")

                with (
                    mock.patch.dict(os.environ, {"TYPESAFE_API_KEY": "placeholder-ambient-forbidden"}),
                    mock.patch.object(
                        srv._store,
                        "get_saved_api_key",
                        side_effect=AssertionError("malformed offline/demo flag must perform 0 key lookups"),
                    ),
                    mock.patch.object(
                        finder,
                        "find_anything",
                        side_effect=AssertionError("malformed offline/demo flag must never invoke find_anything"),
                    ),
                    mock.patch.object(
                        web_preview,
                        "run_live_search",
                        side_effect=AssertionError("malformed offline/demo flag must never invoke run_live_search"),
                    ),
                ):
                    for bad_val in ("offline", "enabled", "maybe", "on", 2, -1):
                        for payload in (
                            {"mode": "find", "query": "star", "offline": bad_val},
                            {"mode": "find", "query": "star", "demo": bad_val},
                        ):
                            req_start = self._json_post_req(url, "/api/search/start", payload, csrf=csrf)
                            with self.assertRaises(urllib.error.HTTPError) as http_err:
                                urllib.request.urlopen(req_start, timeout=5)
                            self.assertEqual(http_err.exception.code, 400, f"/api/search/start expected 400 for {payload}")

                            req_legacy = self._json_post_req(
                                url,
                                "/api/search",
                                {**payload, "board_data_url": board_du, "prompt": "star"},
                                csrf=csrf,
                            )
                            with self.assertRaises(urllib.error.HTTPError) as http_err2:
                                urllib.request.urlopen(req_legacy, timeout=5)
                            self.assertEqual(http_err2.exception.code, 400, f"/api/search expected 400 for {payload}")

                    # Explicit truthy offline strings ("true", "1", "yes") still work as offline logo match!
                    for truthy in ("true", "1", "yes"):
                        req_ok = self._json_post_req(
                            url,
                            "/api/search/stream",
                            {"offline": truthy, "mode": "logo", "use_sample": True},
                            csrf=csrf,
                        )
                        with urllib.request.urlopen(req_ok, timeout=15) as resp:
                            self.assertEqual(resp.status, 200)
                            evs = [
                                json.loads(ln[6:])
                                for ln in resp.read().decode("utf-8").splitlines()
                                if ln.startswith("data: ")
                            ]
                        self.assertEqual(evs[-1]["epistemic_status"], "proposal")
            finally:
                srv.stop()

        # 2. P2-3 footnote: jev.py cancellation immediately after lock check / before send reports 0 sends, 0 requests, 0 upload_bytes!
        cancel_ev = threading.Event()
        client = jev.Jev("placeholder-presend-cancel", cancel_event=cancel_ev)
        try:
            fake_session = mock.MagicMock()
            fake_session.send.side_effect = AssertionError("session.send must not execute on pre-send cancel")
            real_check = client._check_cancelled
            check_calls = 0

            def _hooked_check() -> None:
                nonlocal check_calls
                check_calls += 1
                real_check()
                # Call #1: top of ask(); #2: pre-lock; #3: inside _lock -> set cancel right after lock check!
                if check_calls == 3:
                    cancel_ev.set()

            with (
                mock.patch.object(client, "_session", return_value=fake_session),
                mock.patch.object(client, "_check_cancelled", side_effect=_hooked_check),
                self.assertRaises(jev.SearchCancelledError),
            ):
                client.ask(
                    {"target": "x"},
                    {"q": {"type": "noul", "instructions": "test"}},
                    {},
                )
            self.assertEqual(fake_session.send.call_count, 0)
            self.assertEqual(client.requests, 0)
            self.assertEqual(client.upload_bytes, 0)
        finally:
            client.close()

        # 3. P2-6 footnote: get_run_replay_html AND GET /api/runs/<id>/replay reject mismatched metadata ID with None / HTTP 404!
        with tempfile.TemporaryDirectory(prefix="jev_replay_id_") as td:
            root = Path(td)
            store = LibraryStore(
                data_dir=root / "store",
                default_board_path=REPO_ROOT / "assets" / "HZicDELakAAsa1W.jpg",
                default_logo_path=REPO_ROOT / "assets" / "typesafeLogo.png",
                toys_board_path=REPO_ROOT / "assets" / "toys_spread.jpg",
            )
            buf = io.BytesIO()
            Image.new("RGB", (32, 32), (10, 20, 30)).save(buf, format="PNG")
            meta = store.save_run(
                mode="find",
                query="replay id check",
                board_name="b.png",
                board_bytes=buf.getvalue(),
                board_ext=".png",
                events=[{"type": "complete", "status": "found"}],
                complete_event={"type": "complete", "status": "found", "match_count": 1},
            )
            run_id = meta["id"]
            self.assertTrue(store.attach_replay_html(run_id, "<!doctype html><html><body>ok</body></html>"))
            self.assertIsNotNone(store.get_run_replay_html(run_id))

            # Tamper meta.json id -> direct get_run_replay_html returns None AND HTTP /replay returns 404!
            run_dir = store.runs_dir / run_id
            tampered = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
            tampered["id"] = "run_forged_other_id"
            (run_dir / "meta.json").write_text(json.dumps(tampered), encoding="utf-8")
            self.assertIsNone(store.get_run_replay_html(run_id))

            srv = WebPreviewServer(data_dir=root / "store", port=0)
            url = srv.start(open_browser=False)
            try:
                with self.assertRaises(urllib.error.HTTPError) as http_err:
                    urllib.request.urlopen(url + f"api/runs/{run_id}/replay", timeout=5)
                self.assertEqual(http_err.exception.code, 404)
            finally:
                srv.stop()

    def test_v3_rejected_check_exclusion_active_watermark_retention_and_startup_snapshot_guard(self):
        """Astra v3 P1-1/P1-3/P1-4: accepted check priority, active watermark retention, startup snapshot guard."""
        import threading

        from jev_finder.tui import hunt_codec
        from jev_finder.tui.hunt_runner import HuntRunner
        from jev_finder.tui.library_store import LibraryStore

        # 1. P1-1: Rejected viewport check with identical box MUST NOT contaminate accepted winner proof!
        winner_box = [100, 120, 44, 52]
        result_with_rejected_first = {
            "mode": "find",
            "status": "found",
            "decision": "causal_verified",
            "box_xywh": winner_box,
            "presence": 0.97,
            "checks": [
                {
                    "box_xywh": winner_box,
                    "estimate": winner_box,
                    "score": 0.11,
                    "hidden": 0.10,
                    "causal_drop": 0.01,
                    "accepted": False,
                },
                {
                    "box_xywh": [90, 110, 64, 72],
                    "estimate": winner_box,
                    "score": 0.97,
                    "hidden": 0.20,
                    "causal_drop": 0.77,
                    "accepted": True,
                },
            ],
        }
        hi = hunt_codec.lookup_hidden_from_checks(
            winner_box,
            result_with_rejected_first["checks"],
            score=0.97,
            causal_drop=None,
        )
        self.assertAlmostEqual(hi, 0.20, places=4)
        matches = hunt_codec.normalize_matches(result_with_rejected_first)
        self.assertEqual(len(matches), 1)
        self.assertAlmostEqual(matches[0]["score"], 0.97, places=4)
        self.assertAlmostEqual(matches[0]["hidden"], 0.20, places=4)
        self.assertAlmostEqual(matches[0]["causal_drop"], 0.77, places=4)

        # 2. P1-4: 64 other client IDs failing board validation MUST NOT evict active client's watermark!
        with tempfile.TemporaryDirectory(prefix="jev_v3_watermark_") as td:
            root = Path(td)
            store = LibraryStore(
                data_dir=root / "store",
                default_board_path=REPO_ROOT / "assets" / "HZicDELakAAsa1W.jpg",
                default_logo_path=REPO_ROOT / "assets" / "typesafeLogo.png",
                toys_board_path=REPO_ROOT / "assets" / "toys_spread.jpg",
            )
            runner = HuntRunner(
                store=store,
                board_path=REPO_ROOT / "assets" / "HZicDELakAAsa1W.jpg",
                logo_path=REPO_ROOT / "assets" / "typesafeLogo.png",
                toys_board_path=REPO_ROOT / "assets" / "toys_spread.jpg",
                toys_batch_json=REPO_ROOT / "example" / "toys_batch.json",
            )
            hold_worker = threading.Event()
            worker_entered = threading.Event()

            def _blocking_worker(job, *_a, **_kw):
                worker_entered.set()
                hold_worker.wait(timeout=5.0)
                job.finish()

            save_key_calls: list[str] = []
            with (
                mock.patch.object(runner, "run_hunt_job", side_effect=_blocking_worker),
                mock.patch.object(store, "save_api_key", side_effect=save_key_calls.append),
            ):
                active_job = runner.create_hunt_job(
                    {
                        "mode": "logo",
                        "offline": False,
                        "api_key": "unit-test-active-key-2",
                        "save_key": True,
                        "client_id": "tab_active",
                        "client_gen": 2,
                    }
                )
                self.assertTrue(worker_entered.wait(timeout=3.0))
                self.assertEqual(save_key_calls, ["unit-test-active-key-2"])

                # 70 other client IDs fail board validation — none should evict tab_active's watermark!
                for idx in range(70):
                    with self.assertRaises(ValueError):
                        runner.create_hunt_job(
                            {
                                "mode": "logo",
                                "offline": True,
                                "board_id": f"missing_board_{idx}",
                                "client_id": f"attacker_{idx}",
                                "client_gen": 1,
                            }
                        )

                # Now tab_active sends stale gen 1 and omitted gen -> both rejected with 0 key saves and active_job untouched!
                stale_1 = runner.create_hunt_job(
                    {
                        "mode": "logo",
                        "offline": False,
                        "api_key": "unit-test-stale-key-1",
                        "save_key": True,
                        "client_id": "tab_active",
                        "client_gen": 1,
                    }
                )
                stale_none = runner.create_hunt_job(
                    {
                        "mode": "logo",
                        "offline": False,
                        "api_key": "unit-test-stale-key-none",
                        "save_key": True,
                        "client_id": "tab_active",
                    }
                )
                self.assertTrue(stale_1.cancelled)
                self.assertTrue(stale_none.cancelled)
                self.assertFalse(active_job.cancelled)
                self.assertEqual(runner._active_job_id, active_job.job_id)
                self.assertEqual(save_key_calls, ["unit-test-active-key-2"])
                hold_worker.set()

            # Same protection in LibraryStore.select_board: 70 other clients cannot evict selected board owner's watermark!
            store.select_board("default:toys", client_id="tab_owner", selection_gen=2)
            for idx in range(70):
                store.select_board("missing_board", client_id=f"invalid_{idx}", selection_gen=1)
            store.select_board("default:typesafe", client_id="tab_owner", selection_gen=1)
            self.assertEqual(store.get_snapshot()["selected_board_id"], "default:toys")

        # 3. P1-4: Delayed startup /api/state + /api/library snapshot MUST NOT restore A after user selected B!
        if shutil.which("node"):
            studio_js_path = REPO_ROOT / "jev_finder" / "tui" / "static" / "studio.js"
            script = r"""
const fs = require('fs');
const src = fs.readFileSync(process.argv[1], 'utf8');
// Verify boot() guards applyLibrarySnapshot with bootLibGen === libraryGen && bootBoardGen === boardSelectionGen
if (!src.includes('const bootLibGen = ++libraryGen;') || !src.includes('bootLibGen === libraryGen && bootBoardGen === boardSelectionGen')) {
  throw new Error('boot() missing generation guard around applyLibrarySnapshot');
}
// Simulate exact B -> delayed startup A -> refresh [A,B] sequence!
let libraryGen = 0;
let boardSelectionGen = 0;
let libraryState = { boards: [{ id: 'A' }], selected_board_id: 'A' };
function applyLibrarySnapshot(snap, opts = {}) {
  const prev = libraryState.selected_board_id;
  const nextBoards = Array.isArray(snap.boards) ? snap.boards : [];
  const preserve = opts.preserveSelectedBoard !== undefined ? Boolean(opts.preserveSelectedBoard) : boardSelectionGen > 0;
  const keepLocal = Boolean(preserve && prev && nextBoards.some(b => b && b.id === prev));
  libraryState = { ...libraryState, ...snap, boards: nextBoards, selected_board_id: keepLocal ? prev : snap.selected_board_id };
}
// Step 1: boot() starts with gen 1 / boardGen 0
const bootLibGen = ++libraryGen;
const bootBoardGen = boardSelectionGen;
// Step 2: before boot resolves, user uploads and selects B
++libraryGen;
++boardSelectionGen;
applyLibrarySnapshot({ boards: [{ id: 'A' }, { id: 'B' }], selected_board_id: 'B' }, { preserveSelectedBoard: false });
if (libraryState.selected_board_id !== 'B') throw new Error('expected B after select');
// Step 3: delayed boot() resolves with stale snapshot containing only [A]
const staleBootSnap = { boards: [{ id: 'A' }], selected_board_id: 'A' };
if (bootLibGen === libraryGen && bootBoardGen === boardSelectionGen) {
  applyLibrarySnapshot(staleBootSnap);
}
if (libraryState.selected_board_id !== 'B') throw new Error('stale boot restored ' + libraryState.selected_board_id);
// Step 4: subsequent refresh with [A,B] and B selected stays B
applyLibrarySnapshot({ boards: [{ id: 'A' }, { id: 'B' }], selected_board_id: 'B' }, { preserveSelectedBoard: true });
if (libraryState.selected_board_id !== 'B') throw new Error('refresh flipped to ' + libraryState.selected_board_id);
console.log('BOOT_SNAPSHOT_GUARD_OK');
"""
            proc = subprocess.run(
                ["node", "-e", script, str(studio_js_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
            self.assertIn("BOOT_SNAPSHOT_GUARD_OK", proc.stdout)

        # 4. Astra v4 counterexamples:
        # 4a. Two accepted checks refining to same box: highest drop (97% / 20% / 77%) wins over first (86% / 31% / 55%).
        two_acc = {
            "mode": "pure",
            "status": "found",
            "decision": "causal_verified",
            "box_xywh": winner_box,
            "presence": 0.97,
            "checks": [
                {"estimate": winner_box, "score": 0.86, "hidden": 0.31, "causal_drop": 0.55, "accepted": True},
                {"estimate": winner_box, "score": 0.97, "hidden": 0.20, "causal_drop": 0.77, "accepted": True},
            ],
        }
        m_two = hunt_codec.normalize_matches(two_acc)
        self.assertEqual(len(m_two), 1)
        self.assertAlmostEqual(m_two[0]["hidden"], 0.20, places=4)
        self.assertAlmostEqual(m_two[0]["causal_drop"], 0.77, places=4)

        # 4b. Overlapping same-client A3/A4 failures after A2 active MUST NOT leave phantom watermark 3 blocking corrected A3!
        with tempfile.TemporaryDirectory(prefix="jev_v4_transact_") as td:
            root = Path(td)
            store = LibraryStore(
                data_dir=root / "store",
                default_board_path=REPO_ROOT / "assets" / "HZicDELakAAsa1W.jpg",
                default_logo_path=REPO_ROOT / "assets" / "typesafeLogo.png",
                toys_board_path=REPO_ROOT / "assets" / "toys_spread.jpg",
            )
            runner = HuntRunner(
                store=store,
                board_path=REPO_ROOT / "assets" / "HZicDELakAAsa1W.jpg",
                logo_path=REPO_ROOT / "assets" / "typesafeLogo.png",
                toys_board_path=REPO_ROOT / "assets" / "toys_spread.jpg",
                toys_batch_json=REPO_ROOT / "example" / "toys_batch.json",
            )
            with mock.patch.object(runner, "run_hunt_job", side_effect=lambda j, *_a, **_k: j.finish()):
                j2 = runner.create_hunt_job({"mode": "logo", "offline": True, "client_id": "tab_A", "client_gen": 2})
                self.assertFalse(j2.cancelled)

                a3_entered = threading.Event()
                a4_entered = threading.Event()
                release_a3 = threading.Event()
                release_a4 = threading.Event()
                orig_resolve = store.resolve_board_bytes

                def _controlled_resolve(bid):
                    if bid == "fail_a3":
                        a3_entered.set()
                        release_a3.wait(timeout=3.0)
                        return None
                    if bid == "fail_a4":
                        a4_entered.set()
                        release_a4.wait(timeout=3.0)
                        return None
                    return orig_resolve(bid)

                errs: list[str] = []

                def _run_fail(bid, cgen):
                    try:
                        runner.create_hunt_job(
                            {"mode": "logo", "offline": True, "board_id": bid, "client_id": "tab_A", "client_gen": cgen}
                        )
                    except ValueError as exc:
                        errs.append(f"{bid}:{exc}")

                with mock.patch.object(store, "resolve_board_bytes", side_effect=_controlled_resolve):
                    t3 = threading.Thread(target=_run_fail, args=("fail_a3", 3))
                    t4 = threading.Thread(target=_run_fail, args=("fail_a4", 4))
                    t3.start()
                    self.assertTrue(a3_entered.wait(timeout=2.0))
                    t4.start()
                    self.assertTrue(a4_entered.wait(timeout=2.0))
                    # Fail A3 first, then fail A4!
                    release_a3.set()
                    t3.join(timeout=3.0)
                    release_a4.set()
                    t4.join(timeout=3.0)

                self.assertEqual(len(errs), 2)
                # Corrected A3 MUST succeed (watermark rolled back cleanly to 2, never phantom 3)!
                j3_ok = runner.create_hunt_job({"mode": "logo", "offline": True, "client_id": "tab_A", "client_gen": 3})
                self.assertFalse(j3_ok.cancelled)

            # 4c. 70 injected board-save failures MUST NOT evict active owner watermark in LibraryStore!
            store.select_board("default:toys", client_id="owner_B", selection_gen=2)
            with mock.patch.object(store, "_save_state_unlocked", side_effect=OSError("disk full")):
                for idx in range(70):
                    with self.assertRaises(OSError):
                        store.select_board("default:typesafe", client_id=f"fail_client_{idx}", selection_gen=1)
            # Stale gen 1 from owner_B MUST still be rejected!
            store.select_board("default:typesafe", client_id="owner_B", selection_gen=1)
            self.assertEqual(store.get_snapshot()["selected_board_id"], "default:toys")

        # 4d. postLibraryJson forwards opts unchanged (so omitted preserveSelectedBoard preserves newer board B on logo POST)!
        if shutil.which("node"):
            studio_js_path = REPO_ROOT / "jev_finder" / "tui" / "static" / "studio.js"
            src = studio_js_path.read_text(encoding="utf-8")
            self.assertIn("applyLibrarySnapshot(data.library, opts);", src)
            self.assertNotIn(
                "applyLibrarySnapshot(data.library, { preserveSelectedBoard: Boolean(opts.preserveSelectedBoard) });",
                src,
            )

    def test_v5_p1_2_independent_selection_domains_in_studio_js(self) -> None:
        """Astra v5 P1 #2: concurrent board/logo/find-ref selections preserve independent domains and submit matching IDs."""
        self._run_hunt_canvas(r"""
        inPrompt.value = "";
        inPrompt.focus = noop;
        inKey.value = "";
        const startPayloads = [];
        let jobSeq = 0;
        globalThis.EventSource = class {
          constructor(url) { this.url = url; }
          close() {}
        };
        const baseBoards = [
          {id: "board_a", name: "Board A", width: 800, height: 600, url: "/api/library/image/board/board_a"},
          {id: "board_b", name: "Board B", width: 800, height: 600, url: "/api/library/image/board/board_b"},
        ];
        const baseLogos = [
          {id: "logo_1", name: "Logo 1", url: "/api/library/image/logo/logo_1"},
          {id: "logo_2", name: "Logo 2", url: "/api/library/image/logo/logo_2"},
          {id: "logo_3", name: "Logo 3", url: "/api/library/image/logo/logo_3"},
        ];
        const makeSnap = (selBoard, selLogo, selFindRef = "", selFindAll = []) => ({
          boards: baseBoards,
          logos: baseLogos,
          runs: [],
          selected_board_id: selBoard,
          selected_logo_id: selLogo,
          selected_find_ref_id: selFindRef,
          selected_find_all_ref_ids: selFindAll,
        });
        const okJson = (obj) => Promise.resolve({ok: true, json: async () => obj});

        (async () => {
          // Case 1a: Astra v5 logo-first repro (delayed logo_2 resolves with board_b / logo_2)
          window.setHuntMode("logo");
          libraryState = makeSnap("board_a", "logo_1");
          let resolveLogo2 = null;
          globalThis.fetch = (url, opts) => {
            const body = opts && opts.body ? JSON.parse(opts.body) : {};
            if (url === "/api/library/logos/select" && body.id === "logo_2") {
              return new Promise(res => { resolveLogo2 = res; });
            }
            if (url === "/api/library/boards/select" && body.id === "board_b") {
              return okJson({ok: true, library: makeSnap("board_b", "logo_1")});
            }
            if (url === "/api/search/start") {
              startPayloads.push(body);
              const jid = "job_" + (++jobSeq);
              return okJson({ok: true, job_id: jid, stream_url: "/api/search/events/" + jid});
            }
            return okJson({ok: true});
          };

          const pLogo2a = window.selectLogoById("logo_2");
          await window.selectBoardById("board_b");
          assert.equal(state().selectedBoardId, "board_b");
          assert.equal(state().selectedLogoId, "logo_2");
          resolveLogo2({ok: true, json: async () => ({ok: true, library: makeSnap("board_b", "logo_2")})});
          await pLogo2a;
          assert.equal(state().selectedBoardId, "board_b");
          assert.equal(state().selectedLogoId, "logo_2");
          await window.runLiveSearch();
          await window.runOfflineLogoMatch();
          assert.equal(startPayloads[startPayloads.length - 2].board_id, "board_b");
          assert.equal(startPayloads[startPayloads.length - 2].logo_id, "logo_2");
          assert.equal(startPayloads[startPayloads.length - 1].board_id, "board_b");
          assert.equal(startPayloads[startPayloads.length - 1].logo_id, "logo_2");

          // Case 1b: Logo-first repro where delayed logo_2 returns STALE board_a / logo_2
          libraryState = makeSnap("board_a", "logo_1");
          resolveLogo2 = null;
          const pLogo2b = window.selectLogoById("logo_2");
          await window.selectBoardById("board_b");
          resolveLogo2({ok: true, json: async () => ({ok: true, library: makeSnap("board_a", "logo_2")})});
          await pLogo2b;
          assert.equal(state().selectedBoardId, "board_b");
          assert.equal(state().selectedLogoId, "logo_2");
          await window.runLiveSearch();
          assert.equal(startPayloads[startPayloads.length - 1].board_id, "board_b");
          assert.equal(startPayloads[startPayloads.length - 1].logo_id, "logo_2");

          // Case 2: Board-first reverse ordering (delayed board_b returns board_b / logo_1 after logo_2 resolved)
          libraryState = makeSnap("board_a", "logo_1");
          let resolveBoardB = null;
          globalThis.fetch = (url, opts) => {
            const body = opts && opts.body ? JSON.parse(opts.body) : {};
            if (url === "/api/library/boards/select" && body.id === "board_b") {
              return new Promise(res => { resolveBoardB = res; });
            }
            if (url === "/api/library/logos/select" && body.id === "logo_2") {
              return okJson({ok: true, library: makeSnap("board_a", "logo_2")});
            }
            if (url === "/api/search/start") {
              startPayloads.push(body);
              const jid = "job_" + (++jobSeq);
              return okJson({ok: true, job_id: jid, stream_url: "/api/search/events/" + jid});
            }
            return okJson({ok: true});
          };

          const pBoardB = window.selectBoardById("board_b");
          await window.selectLogoById("logo_2");
          assert.equal(state().selectedBoardId, "board_b");
          assert.equal(state().selectedLogoId, "logo_2");
          resolveBoardB({ok: true, json: async () => ({ok: true, library: makeSnap("board_b", "logo_1")})});
          await pBoardB;
          assert.equal(state().selectedBoardId, "board_b");
          assert.equal(state().selectedLogoId, "logo_2");
          await window.runLiveSearch();
          await window.runOfflineLogoMatch();
          assert.equal(startPayloads[startPayloads.length - 2].board_id, "board_b");
          assert.equal(startPayloads[startPayloads.length - 2].logo_id, "logo_2");
          assert.equal(startPayloads[startPayloads.length - 1].board_id, "board_b");
          assert.equal(startPayloads[startPayloads.length - 1].logo_id, "logo_2");

          // Case 3a: Find-ref clear ("") preserved across concurrent board switch
          window.setHuntMode("find");
          libraryState = makeSnap("board_a", "logo_1", "logo_2");
          let resolveClearRef = null;
          globalThis.fetch = (url, opts) => {
            const body = opts && opts.body ? JSON.parse(opts.body) : {};
            if (url === "/api/library/find-ref/select" && body.id === "") {
              return new Promise(res => { resolveClearRef = res; });
            }
            if (url === "/api/library/boards/select" && body.id === "board_b") {
              return okJson({ok: true, library: makeSnap("board_b", "logo_1", "logo_2")});
            }
            return okJson({ok: true});
          };

          const pClear = window.clearTargetRefs();
          await window.selectBoardById("board_b");
          assert.equal(state().selectedBoardId, "board_b");
          assert.equal(state().selectedFindRefId, "");
          resolveClearRef({ok: true, json: async () => ({ok: true, library: makeSnap("board_a", "logo_1", "")})});
          await pClear;
          assert.equal(state().selectedBoardId, "board_b");
          assert.equal(state().selectedFindRefId, "");

          // Case 3b: Same-domain rapid logo click (logo_2 delayed / logo_3 fast stays logo_3)
          window.setHuntMode("logo");
          libraryState = makeSnap("board_b", "logo_1");
          let resolveL2 = null;
          globalThis.fetch = (url, opts) => {
            const body = opts && opts.body ? JSON.parse(opts.body) : {};
            if (url === "/api/library/logos/select" && body.id === "logo_2") {
              return new Promise(res => { resolveL2 = res; });
            }
            if (url === "/api/library/logos/select" && body.id === "logo_3") {
              return okJson({ok: true, library: makeSnap("board_b", "logo_3")});
            }
            if (url === "/api/search/start") {
              startPayloads.push(body);
              const jid = "job_" + (++jobSeq);
              return okJson({ok: true, job_id: jid, stream_url: "/api/search/events/" + jid});
            }
            return okJson({ok: true});
          };

          const pL2 = window.selectLogoById("logo_2");
          await window.selectLogoById("logo_3");
          assert.equal(state().selectedLogoId, "logo_3");
          resolveL2({ok: true, json: async () => ({ok: true, library: makeSnap("board_b", "logo_2")})});
          await pL2;
          assert.equal(state().selectedLogoId, "logo_3");
          await window.runLiveSearch();
          assert.equal(startPayloads[startPayloads.length - 1].board_id, "board_b");
          assert.equal(startPayloads[startPayloads.length - 1].logo_id, "logo_3");
        })().catch(err => { console.error(err); process.exit(1); });
        """)

    def test_v5_p2_1_worker_start_failure_rolls_back_runner_state(self) -> None:
        """Astra v5 P2 #1: Thread.start failure cancels failed job, keeps previous active job & watermark intact, and allows retry."""
        import threading

        from jev_finder.tui.hunt_runner import HuntRunner
        from jev_finder.tui.library_store import LibraryStore

        with tempfile.TemporaryDirectory(prefix="jev_v5_worker_start_") as td:
            root = Path(td)
            store = LibraryStore(
                data_dir=root / "store",
                default_board_path=REPO_ROOT / "assets" / "HZicDELakAAsa1W.jpg",
                default_logo_path=REPO_ROOT / "assets" / "typesafeLogo.png",
                toys_board_path=REPO_ROOT / "assets" / "toys_spread.jpg",
            )
            buf = io.BytesIO()
            Image.new("RGB", (64, 48), (30, 140, 220)).save(buf, format="PNG")
            board_du = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

            hold_active = threading.Event()
            active_entered = threading.Event()
            first_job_seen = False

            def _deterministic_worker(job, *_args, **_kwargs):
                nonlocal first_job_seen
                if not first_job_seen:
                    first_job_seen = True
                    active_entered.set()
                    hold_active.wait(timeout=5.0)
                job.finish()

            runner = HuntRunner(
                store=store,
                board_path=REPO_ROOT / "assets" / "HZicDELakAAsa1W.jpg",
                logo_path=REPO_ROOT / "assets" / "typesafeLogo.png",
                toys_board_path=REPO_ROOT / "assets" / "toys_spread.jpg",
                toys_batch_json=REPO_ROOT / "example" / "toys_batch.json",
            )
            try:
                with mock.patch.object(runner, "run_hunt_job", side_effect=_deterministic_worker):
                    active_job = runner.create_hunt_job(
                        {
                            "mode": "logo",
                            "offline": True,
                            "use_sample": True,
                            "client_id": "tab_A",
                            "client_gen": 2,
                        }
                    )
                    self.assertTrue(active_entered.wait(timeout=3.0))
                    self.assertEqual(runner._active_job_id, active_job.job_id)
                    self.assertEqual(runner._client_gens["tab_A"], 2)
                    self.assertFalse(active_job.cancelled)

                    before_ids = set(runner.jobs.keys())
                    with (
                        mock.patch.object(threading.Thread, "start", side_effect=RuntimeError("cannot start thread")),
                        self.assertRaisesRegex(RuntimeError, "cannot start thread"),
                    ):
                        runner.create_hunt_job(
                            {
                                "mode": "logo",
                                "offline": True,
                                "board_data_url": board_du,
                                "client_id": "tab_A",
                                "client_gen": 3,
                            }
                        )

                    new_ids = set(runner.jobs.keys()) - before_ids
                    self.assertEqual(len(new_ids), 1)
                    failed_job = runner.jobs[next(iter(new_ids))]
                    self.assertTrue(failed_job.cancelled)
                    self.assertTrue(failed_job.done)
                    self.assertNotIn(failed_job.job_id, runner.live_boards)
                    self.assertEqual(runner.live_board_bytes, b"")
                    self.assertEqual(runner._active_job_id, active_job.job_id)
                    self.assertFalse(active_job.cancelled)
                    self.assertFalse(active_job.done)
                    self.assertEqual(runner._client_gens["tab_A"], 2)

                    # Subsequent client_gen=3 succeeds cleanly once Thread.start recovers!
                    retry_job = runner.create_hunt_job(
                        {
                            "mode": "logo",
                            "offline": True,
                            "board_data_url": board_du,
                            "client_id": "tab_A",
                            "client_gen": 3,
                        }
                    )
                    self.assertFalse(retry_job.cancelled)
                    self.assertEqual(runner._active_job_id, retry_job.job_id)
                    self.assertEqual(runner._client_gens["tab_A"], 3)
                    self.assertTrue(active_job.cancelled)
                    with retry_job.cond:
                        self.assertTrue(retry_job.cond.wait_for(lambda: retry_job.done, timeout=3.0))
            finally:
                hold_active.set()

    def test_v6_concurrent_uploads_and_overlapping_worker_start_failures(self) -> None:
        """Astra v6 P1 #2 & P2 #1: concurrent board+logo uploads submit B/L2 in both orders; overlapping Thread.start failures preserve A2."""
        import threading

        from jev_finder.tui.hunt_runner import HuntRunner
        from jev_finder.tui.library_store import LibraryStore

        # 1. Astra v6 P1 #2: Concurrent uploadAndSaveLogo(L2) + uploadAndSaveBoard(B) in BOTH response orders
        #    (and with both fresh and stale cross-domain snapshots) MUST submit board_b / logo_2!
        self._run_hunt_canvas(r"""
        inPrompt.value = "";
        inPrompt.focus = noop;
        inKey.value = "";
        globalThis.FileReader = class {
          readAsDataURL() { this.result = "data:image/png;base64,AA=="; this.onload(); }
        };
        globalThis.EventSource = class {
          constructor(url) { this.url = url; }
          close() {}
        };
        const boardA = {id: "board_a", name: "Board A", width: 800, height: 600, url: "/api/library/image/board/board_a"};
        const boardB = {id: "board_b", name: "Board B", width: 800, height: 600, url: "/api/library/image/board/board_b"};
        const logo1 = {id: "logo_1", name: "Logo 1", url: "/api/library/image/logo/logo_1"};
        const logo2 = {id: "logo_2", name: "Logo 2", url: "/api/library/image/logo/logo_2"};
        const okJson = (obj) => Promise.resolve({ok: true, json: async () => obj});
        let jobSeq = 0;

        (async () => {
          for (const scenario of ["logo_first_fresh", "logo_first_stale_b", "board_first_stale_l2"]) {
            window.setHuntMode("logo");
            hasLocalBoardSelection = false;
            hasLocalLogoSelection = false;
            libraryState = {
              boards: [boardA],
              logos: [logo1],
              runs: [],
              selected_board_id: "board_a",
              selected_logo_id: "logo_1",
              selected_find_ref_id: "",
              selected_find_all_ref_ids: [],
            };
            const startPayloads = [];
            let resolveLogoUpload = null;
            let resolveBoardUpload = null;
            globalThis.fetch = (url, opts) => {
              const body = opts && opts.body ? JSON.parse(opts.body) : {};
              if (url === "/api/library/logos") {
                return new Promise(res => { resolveLogoUpload = res; });
              }
              if (url === "/api/library/boards") {
                return new Promise(res => { resolveBoardUpload = res; });
              }
              if (url === "/api/library/boards/select" && body.id === "board_b") {
                return okJson({
                  ok: true,
                  library: {
                    boards: [boardB, boardA],
                    logos: scenario === "logo_first_stale_b" ? [logo1] : [logo2, logo1],
                    runs: [],
                    selected_board_id: "board_b",
                    selected_logo_id: scenario === "logo_first_stale_b" ? "logo_1" : "logo_2",
                  },
                });
              }
              if (url === "/api/search/start") {
                startPayloads.push(body);
                const jid = "job_" + (++jobSeq);
                return okJson({ok: true, job_id: jid, stream_url: "/api/search/events/" + jid});
              }
              return okJson({ok: true});
            };

            const pLogo = uploadAndSaveLogo({name: "logo2.png"});
            const pBoard = uploadAndSaveBoard({name: "boardB.png"});
            await Promise.resolve();

            if (scenario === "board_first_stale_l2") {
              resolveBoardUpload({
                ok: true,
                json: async () => ({
                  ok: true,
                  item: boardB,
                  library: {
                    boards: [boardB, boardA],
                    logos: [logo1],
                    runs: [],
                    selected_board_id: "board_a",
                    selected_logo_id: "logo_1",
                  },
                }),
              });
              await pBoard;
              resolveLogoUpload({
                ok: true,
                json: async () => ({
                  ok: true,
                  item: logo2,
                  library: {
                    boards: [boardA],
                    logos: [logo2, logo1],
                    runs: [],
                    selected_board_id: "board_a",
                    selected_logo_id: "logo_2",
                  },
                }),
              });
              await pLogo;
            } else {
              resolveLogoUpload({
                ok: true,
                json: async () => ({
                  ok: true,
                  item: logo2,
                  library: {
                    boards: [boardA],
                    logos: [logo2, logo1],
                    runs: [],
                    selected_board_id: "board_a",
                    selected_logo_id: "logo_2",
                  },
                }),
              });
              await pLogo;
              resolveBoardUpload({
                ok: true,
                json: async () => ({
                  ok: true,
                  item: boardB,
                  library: {
                    boards: [boardB, boardA],
                    logos: scenario === "logo_first_stale_b" ? [logo1] : [logo2, logo1],
                    runs: [],
                    selected_board_id: "board_a",
                    selected_logo_id: scenario === "logo_first_stale_b" ? "logo_1" : "logo_2",
                  },
                }),
              });
              await pBoard;
            }

            assert.equal(state().selectedBoardId, "board_b", scenario + ": board_id");
            assert.equal(state().selectedLogoId, "logo_2", scenario + ": logo_id");
            await window.runLiveSearch();
            await window.runOfflineLogoMatch();
            assert.equal(startPayloads[0].board_id, "board_b", scenario + " live board_id");
            assert.equal(startPayloads[0].logo_id, "logo_2", scenario + " live logo_id");
            assert.equal(startPayloads[1].board_id, "board_b", scenario + " offline board_id");
            assert.equal(startPayloads[1].logo_id, "logo_2", scenario + " offline logo_id");
          }
        })().catch(err => { console.error(err); process.exit(1); });
        """)

        # 2. Astra v6 P2 #1: Overlapping A3 & A4 worker startup failures while A2 runs MUST preserve A2 ownership,
        #    keep watermark at 2, accept corrected A3, and allow runner.stop() to cancel A2 cleanly!
        with tempfile.TemporaryDirectory(prefix="jev_v6_overlap_start_") as td:
            root = Path(td)
            store = LibraryStore(
                data_dir=root / "store",
                default_board_path=REPO_ROOT / "assets" / "HZicDELakAAsa1W.jpg",
                default_logo_path=REPO_ROOT / "assets" / "typesafeLogo.png",
                toys_board_path=REPO_ROOT / "assets" / "toys_spread.jpg",
            )
            runner = HuntRunner(
                store=store,
                board_path=REPO_ROOT / "assets" / "HZicDELakAAsa1W.jpg",
                logo_path=REPO_ROOT / "assets" / "typesafeLogo.png",
                toys_board_path=REPO_ROOT / "assets" / "toys_spread.jpg",
                toys_batch_json=REPO_ROOT / "example" / "toys_batch.json",
            )
            hold_a2 = threading.Event()
            a2_entered = threading.Event()

            def _worker(job, *_a, **_kw):
                if not a2_entered.is_set():
                    a2_entered.set()
                    hold_a2.wait(timeout=5.0)
                job.finish()

            try:
                with mock.patch.object(runner, "run_hunt_job", side_effect=_worker):
                    a2 = runner.create_hunt_job(
                        {
                            "mode": "logo",
                            "offline": True,
                            "use_sample": True,
                            "client_id": "tab_A",
                            "client_gen": 2,
                        }
                    )
                    self.assertTrue(a2_entered.wait(timeout=3.0))

                    # Launch overlapping A3 and A4 that both hit failing Thread.start concurrently
                    prep_ready = threading.Barrier(2)
                    real_decode = runner.decode_board
                    buf = io.BytesIO()
                    Image.new("RGB", (64, 48), (40, 80, 120)).save(buf, format="PNG")
                    board_du = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

                    def _sync_decode(raw: bytes):
                        prep_ready.wait(timeout=3.0)
                        return real_decode(raw)

                    outcomes: dict[int, str] = {}

                    def _attempt(cgen: int) -> None:
                        try:
                            j = runner.create_hunt_job(
                                {
                                    "mode": "logo",
                                    "offline": True,
                                    "board_data_url": board_du,
                                    "client_id": "tab_A",
                                    "client_gen": cgen,
                                }
                            )
                            outcomes[cgen] = "superseded" if j.cancelled else "started"
                        except RuntimeError:
                            outcomes[cgen] = "runtime_error"

                    orig_thread_start = threading.Thread.start

                    def _fail_hunt_worker_start(thread_self: threading.Thread) -> None:
                        if str(thread_self.name or "").startswith("jev-hunt-"):
                            raise RuntimeError("thread exhausted")
                        orig_thread_start(thread_self)

                    with (
                        mock.patch.object(runner, "decode_board", side_effect=_sync_decode),
                        mock.patch.object(threading.Thread, "start", autospec=True, side_effect=_fail_hunt_worker_start),
                    ):
                        t3 = threading.Thread(target=_attempt, args=(3,))
                        t4 = threading.Thread(target=_attempt, args=(4,))
                        t3.start()
                        t4.start()
                        t3.join(timeout=5.0)
                        t4.join(timeout=5.0)

                    self.assertEqual(set(outcomes.keys()), {3, 4})
                    self.assertIn("runtime_error", outcomes.values())
                    self.assertNotIn("started", outcomes.values())
                    # Ownership & watermark MUST still belong to A2 (gen 2), NEVER cancelled A3!
                    self.assertEqual(runner._active_job_id, a2.job_id)
                    self.assertEqual(runner._client_gens["tab_A"], 2)
                    self.assertFalse(a2.cancelled)
                    for jid, j in runner.jobs.items():
                        if jid != a2.job_id:
                            self.assertTrue(j.cancelled)
                            self.assertTrue(j.done)

                    # Corrected A3 succeeds cleanly once Thread.start recovers, and runner.stop() cancels everything!
                    a3_ok = runner.create_hunt_job(
                        {
                            "mode": "logo",
                            "offline": True,
                            "use_sample": True,
                            "client_id": "tab_A",
                            "client_gen": 3,
                        }
                    )
                    self.assertFalse(a3_ok.cancelled)
                    self.assertEqual(runner._active_job_id, a3_ok.job_id)
                    self.assertEqual(runner._client_gens["tab_A"], 3)
                    self.assertTrue(a2.cancelled)
                    with a3_ok.cond:
                        self.assertTrue(a3_ok.cond.wait_for(lambda: a3_ok.done, timeout=3.0))
                    runner.stop()
                    self.assertTrue(a2.cancelled)
            finally:
                hold_a2.set()


if __name__ == "__main__":
    unittest.main()
