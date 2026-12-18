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
                self.assertEqual(done["epistemic_status"], "verified_match")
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
                self.assertGreaterEqual(acl_mock.call_count, 1)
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

        # 1. Pricing parity: archived jev-1.14.0 toys_batch keeps $0.119531; live jev-1.16.0 uses promo rate
        archived = _enrich_metrics({"requests": 887, "input_tokens": 2845969}, model="jev-1.14.0")
        self.assertAlmostEqual(archived["cost_usd"], 0.119531, places=6)
        live = _enrich_metrics({"requests": 1, "input_tokens": 1_000_000}, model="jev-1.16.0")
        self.assertAlmostEqual(live["cost_usd"], 0.021, places=6)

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
        //     comparative/where_routing/truncation surface in Loupe, and real requests count is displayed!
        start();
        mouseX = mouseY = -1;
        emit({type: "causal_check", index: 0, box_xywh: [200, 180, 60, 60], score: 0.80, rank: 2,
          stroke_distance: 2.1, max_distance: 4.0, eligible_score: 0.91, accepted: true, verification_method: "logo_rank"});
        emit({type: "causal_check", index: 1, box_xywh: [450, 220, 60, 60], score: 0.92, rank: 1,
          stroke_distance: 7.2, max_distance: 4.0, rejection_reasons: ["stroke_distance"],
          accepted: false, verification_method: "logo_rank"});
        emit({type: "complete", status: "found", decision: "verified_comparative",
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
            m = re.search(r"<script>\s*(.*?)\s*</script>", rendered, re.S)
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


if __name__ == "__main__":
    unittest.main()
