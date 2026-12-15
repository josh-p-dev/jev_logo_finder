"""Comprehensive offline test suite for launch.py and tui/**."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
import urllib.request
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

import finder
import launch
from tui.app import AppConfig, LauncherApp
from tui.audio import (
    AudioEngine,
    discover_local_audio,
    encode_wav_bytes,
    synthesize_hyperpop_pcm,
)
from tui.compositor import HDCompositor
from tui.engine import (
    AUTO_JSON,
    RANK_JSON,
    SceneLibrary,
    clean_user_path,
    payload_from_live_result,
    resolve_byo_api_key,
    run_live_search,
)
from tui.renderer import (
    SYNC_END,
    SYNC_START,
    TerminalDisplay,
    detect_renderer,
    encode_braille,
    encode_kitty,
    encode_sixel,
)
from tui.shaders import (
    LiveGlitchBackdrop,
    cubic_bezier_y,
    ease_expo_out,
    render_glitch_wipe_transition,
    spring_step,
)
from tui.web_preview import WebPreviewServer

REPO_ROOT = Path(__file__).resolve().parents[1]


class TuiTests(unittest.TestCase):
    """Offline tests for the launcher, compositor, renderers, audio, and live runner."""

    # -----------------------------------------------------------------------
    # 1. Real Receipt Data Binding (Zero Hardcoded Placeholder Telemetry)
    # -----------------------------------------------------------------------
    def test_scene_library_binds_real_tracked_receipts(self) -> None:
        lib = SceneLibrary.load()
        self.assertEqual(
            set(lib.scenes.keys()),
            {"title", "auto", "rank", "absent", "pure", "exam"},
        )

        auto_raw = json.loads(AUTO_JSON.read_text(encoding="utf-8"))
        auto = lib.scenes["auto"]
        self.assertEqual(auto.status, "found")
        self.assertEqual(list(auto.selected_box or ()), auto_raw["box_xywh"])
        self.assertEqual(auto.input_tokens, auto_raw["metrics"]["input_tokens"])
        self.assertAlmostEqual(auto.search_ms, auto_raw["search_ms"], places=4)
        self.assertEqual(auto.exit_code, 0)

        rank_raw = json.loads(RANK_JSON.read_text(encoding="utf-8"))
        rank = lib.scenes["rank"]
        self.assertEqual(rank.status, "found")
        self.assertEqual(rank.input_tokens, rank_raw["metrics"]["input_tokens"])
        self.assertAlmostEqual(
            rank.stroke_px,
            rank_raw["screen"][0]["stroke_distance"],
            delta=0.02,
        )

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
    # 3. Native Terminal Renderers (Kitty, Sixel, Braille, Web) + Detection
    # -----------------------------------------------------------------------
    def test_renderer_auto_detection(self) -> None:
        self.assertEqual(detect_renderer("auto", env={"KITTY_WINDOW_ID": "42"}), "kitty")
        self.assertEqual(detect_renderer("auto", env={"TERM_PROGRAM": "WezTerm"}), "kitty")
        self.assertEqual(detect_renderer("auto", env={"TERM": "xterm-ghostty"}), "kitty")
        self.assertEqual(detect_renderer("auto", env={"WT_SESSION": "win-term-guid"}), "sixel")
        self.assertEqual(detect_renderer("auto", env={"TERM": "foot"}), "sixel")
        self.assertEqual(detect_renderer("auto", env={"TERM": "dumb"}), "braille")
        self.assertEqual(detect_renderer("web", env={}), "web")

    def test_kitty_sixel_and_braille_encoders(self) -> None:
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

        braille = encode_braille(
            img,
            cols=64,
            rows=20,
            header_line="JEV-1.14.0",
            footer_line="[Q] QUIT",
        )
        self.assertIn("\x1b[38;2;", braille)
        self.assertNotIn("▀", braille)  # Never chunky half-blocks!
        self.assertNotIn("▄", braille)
        self.assertTrue(any(0x2800 <= ord(ch) <= 0x28FF for ch in braille))

        disp = TerminalDisplay(renderer="sixel")
        self.assertIn("SIXEL", disp.badge)

    def test_web_preview_server_lifecycle(self) -> None:
        keys: list[str] = []
        srv = WebPreviewServer(on_key=keys.append, port=0)
        url = srv.start(open_browser=False)
        try:
            img = Image.new("RGB", (320, 180), (255, 30, 138))
            srv.update_frame(img, state={"scene": "title"})

            with urllib.request.urlopen(url, timeout=3) as resp:
                html = resp.read().decode("utf-8")
                self.assertEqual(resp.status, 200)
                self.assertIn("JEV HD CANVAS", html)

            with urllib.request.urlopen(url + "frame.jpg", timeout=3) as resp:
                jpg = resp.read()
                self.assertEqual(resp.status, 200)
                self.assertEqual(jpg[:2], b"\xff\xd8")

            req = urllib.request.Request(
                url + "api/key",
                data=json.dumps({"key": "m"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=3) as resp:
                self.assertEqual(resp.status, 200)
            self.assertEqual(keys, ["m"])
        finally:
            srv.stop()

    # -----------------------------------------------------------------------
    # 4. 3-Tier Non-Blocking Audio Engine & Procedural Pure-NumPy Synth
    # -----------------------------------------------------------------------
    def test_audio_synth_and_mute_toggle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            pcm, sr = synthesize_hyperpop_pcm(bpm=142.0, bars=2, sample_rate=16000)
            self.assertEqual(pcm.ndim, 2)
            self.assertEqual(pcm.shape[1], 2)
            self.assertEqual(sr, 16000)
            self.assertLessEqual(float(np.max(np.abs(pcm))), 1.0)
            self.assertGreater(float(np.max(np.abs(pcm))), 0.1)

            wav_bytes = encode_wav_bytes(pcm, sr)
            self.assertEqual(wav_bytes[:4], b"RIFF")
            self.assertEqual(wav_bytes[8:12], b"WAVE")

            local_wav = tmp_path / "track.wav"
            local_wav.write_bytes(wav_bytes)
            self.assertEqual(discover_local_audio(local_wav), local_wav)
            self.assertEqual(discover_local_audio(cache_dir=tmp_path), local_wav)

            eng = AudioEngine(
                headless=True,
                allow_youtube=False,
                muted=False,
                cache_dir=tmp_path / "empty",
            )
            eng.start()
            try:
                spec_live = eng.get_spectrum(0.5, bins=24)
                self.assertEqual(len(spec_live), 24)
                self.assertGreater(max(spec_live), 0.1)

                self.assertTrue(eng.toggle_mute())
                spec_muted = eng.get_spectrum(0.5, bins=24)
                self.assertTrue(all(v <= 0.08 for v in spec_muted))
            finally:
                eng.stop()

    # -----------------------------------------------------------------------
    # 5. BYO-Key Live Conversion, Secret Hygiene, & Zero Banned/Cosplay Copy
    # -----------------------------------------------------------------------
    def test_resolve_byo_api_key_strictly_env_only(self) -> None:
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("TYPESAFE_API_KEY", None)
            self.assertEqual(resolve_byo_api_key(interactive_prompt=False), "")
        with patch.dict(os.environ, {"TYPESAFE_API_KEY": "placeholder-test-value"}, clear=False):
            self.assertEqual(
                resolve_byo_api_key(interactive_prompt=False),
                "placeholder-test-value",
            )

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
                {
                    "box_xywh": [100, 80, 30, 40],
                    "score": 0.91,
                    "visual_context_score": 0.88,
                    "stroke_distance": 1.2,
                },
                {
                    "box_xywh": [400, 200, 30, 40],
                    "score": 0.89,
                    "visual_context_score": 0.09,
                    "stroke_distance": 1.2,
                },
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
                {
                    "box_xywh": [100, 80, 30, 40],
                    "score": 0.90,
                    "visual_context_score": 0.04,
                    "stroke_distance": 1.2,
                },
            ],
        }
        p_veto = payload_from_live_result(veto_res, board, where="nonexistent object", mode="rank")
        self.assertEqual(p_veto.scene_kind, "absent_veto")
        self.assertEqual(p_veto.exit_code, 2)
        self.assertIsNone(p_veto.selected_box)

    def test_zero_banned_or_cosplay_terms_in_launcher_sources(self) -> None:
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
        files = [REPO_ROOT / "launch.py", *sorted((REPO_ROOT / "tui").glob("*.py"))]
        for path in files:
            text = path.read_text(encoding="utf-8").lower()
            for word in banned:
                self.assertNotIn(
                    word,
                    text,
                    f"Banned/cosplay term {word!r} found in {path.name}",
                )

    # -----------------------------------------------------------------------
    # 6. End-to-End Headless Launcher & CLI Export Smoke Tests
    # -----------------------------------------------------------------------
    def test_launcher_app_headless_loop_and_cli_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            app = LauncherApp(
                AppConfig(
                    initial_scene="title",
                    renderer="braille",
                    muted=True,
                    allow_youtube=False,
                    headless=True,
                    max_frames=4,
                    fps=30.0,
                )
            )
            self.assertEqual(app.run(), 0)

            out_png = tmp_path / "export_rank.png"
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
        """Verify arbitrary blue/white non-pink board + logo runs end-to-end with artifact export."""
        self.assertEqual(clean_user_path('  "C:/demo/my board.png"  '), Path("C:/demo/my board.png"))
        self.assertEqual(clean_user_path("& 'C:/demo/logo.png'"), Path("C:/demo/logo.png"))

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # Create a completely non-pink synthetic light-gray board + cobalt-blue geometric emblem
            logo = Image.new("RGB", (96, 96), (242, 245, 250))
            ld = ImageDraw.Draw(logo)
            ld.rectangle((14, 14, 82, 82), outline=(22, 92, 224), width=10)
            ld.line((14, 14, 82, 82), fill=(22, 92, 224), width=8)
            logo_path = tmp_path / "blue_logo.png"
            logo.save(logo_path)

            board = Image.new("RGB", (640, 400), (236, 239, 244))
            board.paste(logo.resize((48, 48)), (420, 170))
            board_path = tmp_path / "light_board.png"
            board.save(board_path)

            # Mock finder.find so test stays offline while exercising imaging + artifacts + compositor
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
                        {
                            "box_xywh": [420, 170, 48, 48],
                            "score": 0.94,
                            "visual_context_score": 0.91,
                            "stroke_distance": 1.1,
                        },
                        {
                            "box_xywh": [80, 90, 48, 48],
                            "score": 0.04,
                            "visual_context_score": 0.03,
                            "stroke_distance": 7.5,
                        },
                    ],
                }

            # Reference-free --find mode (matches feat/find-anything schema: checks + causal_drop)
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
                patch.object(finder, "find", _fake_find),
                patch.object(finder, "find_anything", _fake_find_anything, create=True),
                patch.dict(os.environ, {"TYPESAFE_API_KEY": "placeholder-test-value"}, clear=False),
            ):
                out_dir = tmp_path / "live_out"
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

                # Positional CLI instant-launch + --export on arbitrary non-pink images
                export_png = tmp_path / "custom_render.png"
                rc = launch.main(
                    [
                        f'"{board_path}"',
                        f'"{logo_path}"',
                        "--where",
                        "cobalt square mark",
                        "--out-dir",
                        str(tmp_path / "cli_out"),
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

                find_png = tmp_path / "find_anything.png"
                rc_find = launch.main(
                    [
                        str(board_path),
                        "--find",
                        "Waldo in a red-and-white striped shirt",
                        "--out-dir",
                        str(tmp_path / "find_out"),
                        "--export",
                        str(find_png),
                        "--headless",
                        "--no-audio",
                    ]
                )
                self.assertEqual(rc_find, 0)
                self.assertTrue(find_png.is_file())
                self.assertTrue((tmp_path / "find_out" / "result.json").is_file())


if __name__ == "__main__":
    unittest.main()
