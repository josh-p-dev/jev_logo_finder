"""Recompute every published score, check epistemic records, and verify replay contracts."""

import base64
import json
import os
import re
import shutil
import subprocess
import threading
import unittest
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import cv2 as cv
import numpy as np
from PIL import Image

from jev_finder import benchmark, evidence, finder, jev, launch, replay
from jev_finder.tui import engine as tui_engine
from jev_finder.tui.app import AppConfig, LauncherApp
from jev_finder.tui.compositor import HDCompositor

ROOT = Path(__file__).resolve().parents[1]
SUITES = ROOT / "scripts" / "benchmarks"
UTC = timezone(timedelta(0))


def _make_8k_board() -> np.ndarray:
    """Create a realistic high-detail 8192x4608 board for compact replay verification."""
    h, w = 4608, 8192
    yy = np.linspace(20, 230, h, dtype=np.uint8)[:, None]
    xx = np.linspace(30, 210, w, dtype=np.uint8)[None, :]
    board = np.empty((h, w, 3), dtype=np.uint8)
    board[:, :, 0] = yy
    board[:, :, 1] = xx
    board[:, :, 2] = ((yy.astype(np.uint16) + xx.astype(np.uint16)) // 2).astype(np.uint8)
    rng = np.random.default_rng(42)
    for _ in range(220):
        cx = int(rng.integers(80, w - 80))
        cy = int(rng.integers(80, h - 80))
        rad = int(rng.integers(18, 56))
        col = tuple(int(c) for c in rng.integers(0, 256, 3))
        cv.circle(board, (cx, cy), rad, col, -1)
        cv.rectangle(board, (cx - rad, cy - rad), (cx + rad, cy + rad), (12, 12, 12), 2)
    # Paint a crisp deterministic target marker at [6120, 3420, 64, 80] for 1:1 crop verification.
    board[3420:3500, 6120:6184] = (250, 250, 250)
    board[3436:3484, 6136:6168] = (210, 40, 255)
    return board


class EvidenceTests(unittest.TestCase):
    def test_replay_rejects_aggregate_and_tolerates_null_fields(self):
        with self.assertRaises(ValueError):
            replay.evidence([])
        data = replay.evidence({"box_xywh": None, "metrics": None, "calls": None})
        self.assertEqual(data["calls"], [])
        self.assertIsNone(data["metrics"]["requests"])

    def test_stale_replay_removed_only_if_unchanged(self):
        report = {"box_xywh": None}
        with TemporaryDirectory() as temp:
            root = Path(temp)
            page = root / "replay.html"
            finder.save_result(root, None, report, html="generated")
            finder.save_result(root, None, report)
            self.assertFalse(page.exists())
            finder.save_result(root, None, report, html="generated")
            page.write_text("user edits", encoding="utf-8")
            finder.save_result(root, None, report)
            self.assertEqual(page.read_text(encoding="utf-8"), "user edits")

    def test_first_stage_is_retained_when_jevs_tiles_take_over(self):
        first = json.loads((ROOT / "example/run.json").read_bytes())
        last = json.loads((ROOT / "example/pure.json").read_bytes())
        data = replay.evidence({**last, "fallback_from": first})
        self.assertTrue(data["fallback"])
        self.assertEqual(data["votes"], first["votes"])
        self.assertEqual(len(data["calls"]), 4)
        self.assertEqual(len(data["candidates"]), 4)
        self.assertEqual(data["box_xywh"], last["box_xywh"])

    def test_published_totals_match_boxes_and_manifests(self):
        runs = sorted((SUITES / "runs").glob("*/*.json"))
        self.assertTrue(runs)
        for path in runs:
            with self.subTest(report=str(path)):
                suite = "loops" if path.parent.name == "loops" else "letters"
                raw = (SUITES / f"{suite}.json").read_bytes()
                saved = json.loads(path.read_bytes())
                self.assertEqual(sha256(raw).hexdigest(), saved["manifest_sha256"])
                rows = saved["rows"]
                reports = [
                    {
                        "box_xywh": r["box_xywh"],
                        "search_ms": r["search_ms"],
                        "metrics": r,
                    }
                    for r in rows
                ]
                actual = benchmark.summarize(json.loads(raw), reports)
                for row in actual.pop("rows"):
                    self.assertEqual(row, {k: rows[row["index"]][k] for k in row})
                self.assertEqual(actual, {k: saved[k] for k in actual})

    def test_replay_uses_only_the_recorded_evidence(self):
        report = json.loads((ROOT / "example/auto.json").read_bytes())
        report["unrelated"] = "private-field"
        report["model"] = "</script><script>unexpected()</script>"
        args = ROOT / "assets/HZicDELakAAsa1W.jpg", ROOT / "assets/typesafeLogo.png"
        html = replay.render(*args, report)
        self.assertNotIn("private-field", html)
        self.assertEqual(html.count("</script>"), 1)
        self.assertIn("default-src 'none'", html)
        self.assertIn("data:image/png;base64,", html)
        with self.assertRaisesRegex(ValueError, "dimensions"):
            replay.render(*args, {**report, "size_wh": [1, 2]})

    # -----------------------------------------------------------------------
    # Unified Epistemic VerificationRecord & Pricing Tests
    # -----------------------------------------------------------------------
    def test_epistemic_status_maps_all_six_canonical_states(self):
        cases = [
            # 1. proposal (never verified even if offline caller mislabels status=found)
            ({"mode": "offline", "status": "proposal", "box_xywh": [1, 2, 3, 4]}, "proposal"),
            ({"mode": "offline", "status": "found", "box_xywh": [1, 2, 3, 4]}, "proposal"),
            ({"offline": True, "status": "found", "box_xywh": [1, 2, 3, 4]}, "proposal"),
            # 2. verified_match
            ({"mode": "rank", "status": "found", "decision": "verified_rank", "box_xywh": [1, 2, 3, 4]}, "verified_match"),
            ({"mode": "find", "status": "found", "decision": "causal_verified_all", "matches": [{"box_xywh": [1, 2, 3, 4]}], "truncated": False}, "verified_match"),
            # 3. incomplete (flagged even when partial hits exist!)
            ({"mode": "find", "status": "found", "decision": "causal_verified_all", "box_xywh": [1, 2, 3, 4], "truncated": True, "stop_reason": "budget_exhausted"}, "incomplete"),
            ({"mode": "find", "status": "uncertain", "box_xywh": None, "truncated": True, "stop_reason": "frontier_cap"}, "incomplete"),
            ({"mode": "find", "status": "found", "box_xywh": [1, 2, 3, 4], "categories": [{"truncated": True, "stop_reason": "beam_cap"}]}, "incomplete"),
            # 4. ambiguous
            ({"mode": "rank", "status": "uncertain", "decision": "ambiguous_rank", "box_xywh": None}, "ambiguous"),
            ({"mode": "find", "status": "uncertain", "decision": "ambiguous_match", "box_xywh": None}, "ambiguous"),
            # 5. abstained
            ({"mode": "rank", "status": "uncertain", "decision": "no_verified_match", "box_xywh": None}, "abstained"),
            ({"mode": "rank", "status": "no_candidates", "box_xywh": None}, "abstained"),
            ({"mode": "offline", "status": "no_candidates", "box_xywh": None}, "abstained"),
            ({"mode": "rank", "status": "found", "box_xywh": None, "matches": []}, "abstained"),
            # 6. failed (error / cancelled wins even if truncated)
            ({"status": "error", "error": "timeout", "box_xywh": None}, "failed"),
            ({"status": "cancelled", "box_xywh": None}, "failed"),
            ({"status": "failed", "box_xywh": None}, "failed"),
            ({"status": "uncertain", "cancelled": True, "truncated": True}, "failed"),
        ]
        for payload, expected in cases:
            with self.subTest(payload=payload, expected=expected):
                self.assertEqual(evidence.epistemic_status(payload), expected)
                rec = evidence.VerificationRecord.from_result(payload)
                self.assertEqual(rec.epistemic_status, expected)
                self.assertEqual(rec.verified, expected == "verified_match")
                if expected != "verified_match":
                    self.assertIsNone(rec.verified_box_xywh)

    def test_normalize_evidence_preserves_comparative_truncation_audit_and_pricing(self):
        report = {
            "mode": "find",
            "requested_mode": "find",
            "status": "found",
            "decision": "causal_verified_all",
            "model": "jev-1.16.0",
            "box_xywh": [100, 120, 40, 50],
            "truncated": True,
            "stop_reason": "budget_exhausted",
            "where_routing": {
                "needs_visual": 0.91,
                "needs_position": 0.12,
                "active_gates": ["visual_context"],
            },
            "comparative": {
                "accepted": True,
                "margin_vs_none": 0.29,
                "none_ratio": 2.5263,
                "p_any_exact": 0.88,
                "grade_mean": 2.6,
                "min_mad_confidence": 0.82,
                "reasons": [],
            },
            "matches": [
                {
                    "box_xywh": [100, 120, 40, 50],
                    "score": 0.91,
                    "hidden": 0.04,
                    "causal_drop": 0.87,
                    "overlap": 0.62,
                    "identity_choice": "relocated_match",
                    "centered_identity_choice": "similar_decoy",
                    "identity_exact_prob": 0.18,
                    "identity_score": 1.4,
                    "identity_score_mad_conf": 0.74,
                    "identity_passed": True,
                    "verification_method": "relocated",
                    "relocations": [{"detail": 0.85}, {"detail": 0.79}],
                    "rejection_reasons": [],
                    "source_scores": [0.91, 0.84],
                    "tight_box": [102, 122, 36, 46],
                    "global_pass": 1,
                }
            ],
            "metrics": {"requests": 6, "input_tokens": 100_000, "waves": 3},
        }
        pre_2027 = datetime(2026, 12, 18, tzinfo=UTC)
        post_2027 = datetime(2027, 1, 1, tzinfo=UTC)

        norm_2026 = evidence.normalize_evidence(report, as_of=pre_2027)
        self.assertEqual(norm_2026["epistemic_status"], "incomplete")
        self.assertFalse(norm_2026["verified"])
        self.assertTrue(norm_2026["truncated"])
        self.assertEqual(norm_2026["stop_reason"], "budget_exhausted")
        self.assertEqual(norm_2026["comparative"]["none_ratio"], 2.5263)
        self.assertEqual(norm_2026["where_routing"]["active_gates"], ["visual_context"])
        self.assertEqual(norm_2026["centered_identity_choice"], "similar_decoy")
        self.assertEqual(norm_2026["relocations"], [{"detail": 0.85}, {"detail": 0.79}])
        self.assertAlmostEqual(norm_2026["cost_usd"], 0.0021, places=6)

        norm_2027 = evidence.normalize_evidence(report, as_of=post_2027)
        self.assertAlmostEqual(norm_2027["cost_usd"], 0.0042, places=6)

        # Older models always bill at standard $0.042/1M even before 2027.
        old_model = evidence.normalize_evidence({**report, "model": "jev-1.14.0"}, as_of=pre_2027)
        self.assertAlmostEqual(old_model["cost_usd"], 0.0042, places=6)

        # Explicitly archived metrics.cost_usd MUST be preserved untouched!
        archived = {**report, "metrics": {**report["metrics"], "cost_usd": 0.119531}}
        norm_arch = evidence.normalize_evidence(archived, as_of=post_2027)
        self.assertAlmostEqual(norm_arch["cost_usd"], 0.119531, places=6)
        self.assertAlmostEqual(norm_arch["metrics"]["cost_usd"], 0.119531, places=6)

    # -----------------------------------------------------------------------
    # Compact 8K Replays & Full PR #112 / #126 Parity
    # -----------------------------------------------------------------------
    def test_compact_8k_replay_under_3mb_with_native_1to1_crops_and_valid_js(self):
        board_8k = _make_8k_board()
        legacy_png_b64_len = len(replay.b64(cv.imencode(".png", board_8k)[1]))

        encoded_pic, dims = replay.picture(board_8k)
        self.assertEqual(dims, [8192, 4608])
        # JPEG base64 header starts with /9j/
        self.assertTrue(encoded_pic.startswith("/9j/"))

        report = {
            "mode": "find",
            "requested_mode": "find",
            "find_query": "magenta target square",
            "find_all": True,
            "status": "found",
            "decision": "causal_verified_all",
            "model": "jev-1.16.0",
            "size_wh": [8192, 4608],
            "box_xywh": [6120, 3420, 64, 80],
            "center_xy": [6152, 3460],
            "truncated": True,
            "stop_reason": "frontier_cap",
            "comparative": {
                "accepted": True,
                "margin_vs_none": 0.31,
                "none_ratio": 2.75,
                "p_any_exact": 0.89,
                "grade_mean": 2.7,
                "reasons": [],
            },
            "matches": [
                {
                    "box_xywh": [6120, 3420, 64, 80],
                    "center_xy": [6152, 3460],
                    "score": 0.93,
                    "hidden": 0.04,
                    "causal_drop": 0.89,
                    "overlap": 0.58,
                    "support": 3,
                    "identity_choice": "relocated_match",
                    "centered_identity_choice": "similar_decoy",
                    "identity_exact_prob": 0.14,
                    "identity_score": 1.6,
                    "identity_score_mad_conf": 0.77,
                    "identity_subject": 0.91,
                    "identity_literal": 0.88,
                    "identity_pattern": 0.85,
                    "identity_passed": True,
                    "verification_method": "relocated",
                    "relocations": [{"detail": 0.86}, {"detail": 0.81}],
                    "rejection_reasons": [],
                    "source_scores": [0.92, 0.84],
                    "tight_box": [6124, 3424, 56, 72],
                    "global_pass": 1,
                }
            ],
            "checks": [
                {
                    "box_xywh": [6020, 3320, 264, 280],
                    "coarse": [6116, 3416, 72, 88],
                    "proposal": [6120, 3420, 64, 80],
                    "estimate": [6120, 3420, 64, 80],
                    "score": 0.93,
                    "hidden": 0.04,
                    "causal_drop": 0.89,
                    "overlap": 0.58,
                    "accepted": True,
                    "verification_method": "relocated",
                    "identity_choice": "relocated_match",
                    "centered_identity_choice": "similar_decoy",
                    "identity_score_mad_conf": 0.77,
                    "relocations": [{"detail": 0.86}, {"detail": 0.81}],
                    "rejection_reasons": [],
                    "source_scores": [0.92, 0.84],
                    "tight_box": [6124, 3424, 56, 72],
                    "global_pass": 1,
                }
            ],
            "candidates": [
                {"box_xywh": [1200 + i * 350, 900 + i * 180, 50, 50], "correlation": 0.7 - i * 0.02}
                for i in range(15)
            ],
            "metrics": {"requests": 4, "input_tokens": 8000, "waves": 2},
            "search_ms": 820.5,
        }
        html = replay.render(board_8k, None, report)
        html_bytes = len(html.encode("utf-8"))
        self.assertLess(html_bytes, 3_000_000, f"8K replay too large: {html_bytes} bytes")
        self.assertLess(html_bytes, legacy_png_b64_len)
        self.assertIn("default-src 'none'", html)
        self.assertIn("data:image/jpeg;base64,", html)
        self.assertIn("Relocated overlap", html)
        self.assertIn("id=\"banner\"", html)
        self.assertIn("Comparative margin vs. none", html)
        self.assertIn("Comparative none ratio", html)
        self.assertEqual(html.count("</script>"), 1)

        data, _ = json.JSONDecoder().raw_decode(html.split("const data=", 1)[1])
        self.assertEqual(data["size_wh"], [8192, 4608])
        self.assertEqual(data["overview_wh"], [3840, 2160])
        self.assertEqual(data["board_mime"], "image/jpeg")
        self.assertEqual(data["board_sha256"], evidence.compute_board_sha256(board_8k))
        self.assertEqual(data["epistemic_status"], "incomplete")
        self.assertTrue(data["truncated"])
        self.assertEqual(data["stop_reason"], "frontier_cap")
        self.assertEqual(data["comparative"]["none_ratio"], 2.75)
        self.assertEqual(data["metrics"]["cost_usd"], jev.estimate_cost_usd(8000, model="jev-1.16.0"))

        # Native 1:1 lossless PNG crops embedded (<=12) and pixel-exact for the selected target!
        crops = data["crops"]
        crop_boxes = data["crop_boxes"]
        self.assertGreaterEqual(len(crops), 1)
        self.assertLessEqual(len(crops), 12)
        self.assertTrue(crops["0"].startswith("data:image/png;base64,"))
        raw_crop = base64.b64decode(crops["0"].split(",", 1)[1])
        decoded_crop = cv.imdecode(np.frombuffer(raw_crop, np.uint8), cv.IMREAD_COLOR)
        cx, cy, cw, ch = crop_boxes["0"]
        np.testing.assert_array_equal(decoded_crop, board_8k[cy : cy + ch, cx : cx + cw])

        # Verify all PR #112 / #126 fields carried on matches and checks
        for row in (data["matches"][0], data["checks"][0]):
            self.assertEqual(row["verification_method"], "relocated")
            self.assertEqual(row["centered_identity_choice"], "similar_decoy")
            self.assertEqual(row["identity_choice"], "relocated_match")
            self.assertEqual(row["identity_score_mad_conf"], 0.77)
            self.assertEqual(row["relocations"], [{"detail": 0.86}, {"detail": 0.81}])
            self.assertEqual(row["source_scores"], [0.92, 0.84])
            self.assertEqual(row["tight_box"], [6124, 3424, 56, 72])
            self.assertEqual(row["global_pass"], 1)

        if shutil.which("node"):
            script = re.search(r"<script>(.*)</script>", html, re.DOTALL)
            self.assertIsNotNone(script)
            assert script is not None
            proc = subprocess.run(
                ["node", "--check"],
                input=script.group(1),
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)

    # -----------------------------------------------------------------------
    # Security & Epistemic Honesty across engine.py, compositor.py, app.py, launch.py
    # -----------------------------------------------------------------------
    def test_engine_fallback_html_escapes_xss_and_sets_strict_csp(self):
        board = Image.new("RGB", (64, 64), (20, 20, 30))
        xss_status = 'found"><script>alert("xss1")</script>'
        xss_payload = {
            "status": xss_status,
            "box_xywh": [1, 2, 10, 10],
            "find_query": "</pre><img src=x onerror=alert(2)>",
            "model": "<script>alert(3)</script>",
        }
        with (
            TemporaryDirectory() as td,
            mock.patch.object(replay, "render", side_effect=RuntimeError("boom")),
        ):
            out = tui_engine.save_live_run_artifacts(
                np.zeros((64, 64, 3), dtype=np.uint8),
                board,
                xss_payload,
                out_dir=Path(td),
            )
            fallback = (out / "replay.html").read_text(encoding="utf-8")
        self.assertIn(
            'content="default-src \'none\'; img-src \'self\' data:; style-src \'unsafe-inline\';"',
            fallback,
        )
        self.assertNotIn("<script>", fallback)
        self.assertNotIn("<img src=x", fallback)
        self.assertIn("&lt;script&gt;", fallback)

    def test_engine_live_miss_is_honest_and_compositor_has_no_fabricated_iou(self):
        board = Image.new("RGBA", (320, 180), (6, 6, 10, 255))
        miss_result = {
            "mode": "rank",
            "status": "uncertain",
            "decision": "comparative_veto",
            "box_xywh": None,
            "model": "jev-1.16.0",
            "search_ms": 412.5,
            "metrics": {"requests": 3, "input_tokens": 4500},
            "comparative": {"accepted": False, "margin_vs_none": 0.04, "none_ratio": 1.12},
            "screen": [
                {"box_xywh": [20, 30, 24, 24], "score": 0.61, "stroke_distance": 1.9},
            ],
        }
        payload = tui_engine.payload_from_live_result(miss_result, board, mode="auto")
        self.assertTrue(payload.is_live)
        self.assertEqual(payload.decision, "comparative_veto")
        self.assertEqual(payload.epistemic_status, "abstained")
        self.assertNotIn("Logo erased", payload.narrative_caption)
        self.assertNotIn("6 of 8", payload.narrative_caption)
        self.assertIn("comparative_veto", payload.narrative_caption)
        self.assertEqual(
            payload.cost_usd,
            jev.estimate_cost_usd(4500, model="jev-1.16.0"),
        )

        # Ensure compositor source has zero fabricated "IoU 1.000" or hardcoded 0.021 rate
        comp_src = (ROOT / "jev_finder/tui/compositor.py").read_text(encoding="utf-8")
        self.assertNotIn("IoU 1.000", comp_src)
        self.assertNotIn("COST_PER_INPUT_TOKEN_USD", comp_src)

        comp = HDCompositor(1280, 720)
        veto_frame = comp.render(payload)
        self.assertEqual(veto_frame.size, (1280, 720))

    def test_app_in_flight_live_search_never_shows_fake_locked_metrics_and_forwards_find_all(self):
        started = threading.Event()
        release = threading.Event()
        seen_kwargs: list[dict[str, object]] = []

        with TemporaryDirectory() as td:
            board_path = Path(td) / "board.png"
            Image.new("RGB", (120, 80), (40, 60, 80)).save(board_path)

            def _blocking_live(*args, **kwargs):
                seen_kwargs.append(kwargs)
                started.set()
                release.wait(timeout=5.0)
                return (
                    tui_engine.payload_from_live_result(
                        {
                            "mode": "find",
                            "status": "found",
                            "decision": "causal_verified_all",
                            "box_xywh": [10, 10, 20, 20],
                            "model": "jev-1.16.0",
                            "search_ms": 180.0,
                            "metrics": {"requests": 2, "input_tokens": 2200},
                        },
                        Image.new("RGBA", (120, 80), (40, 60, 80, 255)),
                        mode="find",
                    ),
                    {"status": "found", "box_xywh": [10, 10, 20, 20]},
                )

            app = LauncherApp(
                AppConfig(
                    initial_scene="title",
                    renderer="console",
                    muted=True,
                    allow_youtube=False,
                    headless=True,
                    live_board=board_path,
                    live_find="red star",
                    live_find_all=True,
                )
            )
            with mock.patch("jev_finder.tui.app.run_live_search", side_effect=_blocking_live):
                app.trigger_live_search(api_key="placeholder-key", interactive_prompt=False)
                self.assertTrue(started.wait(timeout=3.0))
                in_flight = app._current_payload()
                console_text = app._build_console_screen(in_flight)
                self.assertIn("SEARCHING LIVE...", console_text)
                self.assertNotIn("LOCKED · EXIT 0", console_text)
                self.assertNotIn("955 tok", console_text)
                self.assertNotIn("361.1 ms", console_text)
                release.set()
                assert app._live_thread is not None
                app._live_thread.join(timeout=3.0)
        self.assertEqual(len(seen_kwargs), 1)
        self.assertTrue(seen_kwargs[0]["find_all"])

    def test_launch_forwards_find_all_on_export_wires_no_tour_and_preserves_oxford_comma(self):
        with TemporaryDirectory() as td:
            tmp = Path(td)
            board_path = tmp / "board.png"
            Image.new("RGB", (120, 80), (30, 50, 90)).save(board_path)
            out_png = tmp / "export.png"

            seen_find_all: list[bool] = []

            def _fake_find_anything(board_cv, query, key, *, find_all=False, **_kw):
                seen_find_all.append(bool(find_all))
                return {
                    "mode": "find",
                    "status": "found",
                    "decision": "causal_verified_all" if find_all else "causal_verified",
                    "box_xywh": [10, 10, 20, 20],
                    "model": "jev-1.16.0",
                    "search_ms": 110.0,
                    "metrics": {"requests": 2, "input_tokens": 1200},
                }

            with (
                mock.patch.object(finder, "find_anything", new=_fake_find_anything),
                mock.patch.dict(os.environ, {"TYPESAFE_API_KEY": "placeholder-key"}),
            ):
                rc1 = launch.main(
                    [
                        str(board_path),
                        "--find",
                        "red star",
                        "--all",
                        "--export",
                        str(out_png),
                        "--out-dir",
                        str(tmp / "run_all"),
                        "--headless",
                        "--no-audio",
                    ]
                )
                self.assertEqual(rc1, 0)
                # Oxford/modifier comma phrase without --all must NOT be hijacked into find_all=True!
                rc2 = launch.main(
                    [
                        str(board_path),
                        "--find",
                        "a man in a red hat, holding a cane",
                        "--export",
                        str(tmp / "export2.png"),
                        "--out-dir",
                        str(tmp / "run_one"),
                        "--headless",
                        "--no-audio",
                    ]
                )
                self.assertEqual(rc2, 0)
            self.assertEqual(seen_find_all, [True, False])

        # Verify --no-tour cleanly sets autoplay_tour=False while default sets autoplay_tour=True
        captured_configs: list[AppConfig] = []

        class _StubApp:
            def __init__(self, cfg: AppConfig) -> None:
                captured_configs.append(cfg)

            def run(self) -> int:
                return 0

        with mock.patch.object(launch, "LauncherApp", _StubApp):
            self.assertEqual(launch.main(["--headless", "--mute", "--no-yt", "--no-tour"]), 0)
            self.assertEqual(launch.main(["--headless", "--mute", "--no-yt"]), 0)
        self.assertFalse(captured_configs[0].autoplay_tour)
        self.assertTrue(captured_configs[1].autoplay_tour)
