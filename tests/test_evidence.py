"""Recompute every published score, check epistemic records, and verify replay contracts."""

import base64
import io
import json
import os
import re
import shutil
import subprocess
import threading
import time
import unittest
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import cv2 as cv
import numpy as np
from PIL import Image

from jev_finder import benchmark, evidence, finder, jev, launch, pyramid, replay
from jev_finder.tui import compositor as tui_compositor
from jev_finder.tui import engine as tui_engine
from jev_finder.tui import hunt_codec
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
        self.assertEqual(
            evidence.EPISTEMIC_STATUSES,
            ("verified", "proposal", "ambiguous", "no_match", "partial", "failed"),
        )
        self.assertIs(evidence.EPISTEMIC_STATES, evidence.EPISTEMIC_STATUSES)
        self.assertIs(evidence.epistemic_status, evidence.classify_epistemic_status)
        self.assertEqual(
            evidence.LEGACY_EPISTEMIC_ALIASES,
            {
                "verified_match": "verified",
                "abstained": "no_match",
                "incomplete": "partial",
            },
        )
        for raw, expected in (
            ("verified", "verified"),
            ("  VERIFIED_MATCH ", "verified"),
            ("abstained", "no_match"),
            ("incomplete", "partial"),
            ("proposal", "proposal"),
            ("ambiguous", "ambiguous"),
            ("failed", "failed"),
            ("unknown_state", "no_match"),
            (None, "no_match"),
        ):
            self.assertEqual(evidence.normalize_epistemic_status(raw), expected)
        self.assertEqual(
            evidence.normalize_epistemic_status("bogus", default="failed"),
            "failed",
        )

        cases = [
            # 1. proposal (never verified even if offline caller mislabels status=found)
            ({"mode": "offline", "status": "proposal", "box_xywh": [1, 2, 3, 4]}, None, "proposal"),
            ({"mode": "offline", "status": "found", "box_xywh": [1, 2, 3, 4]}, None, "proposal"),
            ({"offline": True, "status": "found", "box_xywh": [1, 2, 3, 4]}, None, "proposal"),
            ({"mode": "rank", "status": "found", "box_xywh": [1, 2, 3, 4]}, True, "proposal"),
            # 2. verified
            ({"mode": "rank", "status": "found", "decision": "verified_rank", "box_xywh": [1, 2, 3, 4]}, None, "verified"),
            ({"mode": "find", "status": "found", "decision": "causal_verified_all", "matches": [{"box_xywh": [1, 2, 3, 4]}], "truncated": False}, None, "verified"),
            ({"mode": "find", "status": "found", "categories": [{"matches": [{"box_xywh": [1, 2, 3, 4]}]}]}, None, "verified"),
            # 3. partial (flagged for top-level OR category-only truncation, even when truncated=False at top level!)
            ({"mode": "find", "status": "found", "decision": "causal_verified_all", "box_xywh": [1, 2, 3, 4], "truncated": True, "stop_reason": "budget_exhausted"}, None, "partial"),
            ({"mode": "find", "status": "uncertain", "box_xywh": None, "truncated": True, "stop_reason": "frontier_cap"}, None, "partial"),
            ({"mode": "find", "status": "found", "box_xywh": [1, 2, 3, 4], "categories": [{"truncated": True, "stop_reason": "beam_cap"}]}, None, "partial"),
            ({"mode": "find", "status": "found", "box_xywh": [1, 2, 3, 4], "truncated": False, "categories": [{"truncated": True, "stop_reason": "beam_cap"}]}, None, "partial"),
            # 4. ambiguous
            ({"mode": "rank", "status": "uncertain", "decision": "ambiguous_rank", "box_xywh": None}, None, "ambiguous"),
            ({"mode": "find", "status": "uncertain", "decision": "ambiguous_match", "box_xywh": None}, None, "ambiguous"),
            ({"mode": "rank", "status": "ambiguous", "box_xywh": None}, None, "ambiguous"),
            # 5. no_match (including status=found with NO box/matches/category matches!)
            ({"mode": "rank", "status": "uncertain", "decision": "no_verified_match", "box_xywh": None}, None, "no_match"),
            ({"mode": "rank", "status": "no_candidates", "box_xywh": None}, None, "no_match"),
            ({"mode": "offline", "status": "no_candidates", "box_xywh": None}, None, "no_match"),
            ({"mode": "offline", "status": "proposal", "box_xywh": None, "matches": []}, None, "no_match"),
            ({"mode": "rank", "status": "found", "box_xywh": None, "matches": []}, None, "no_match"),
            ({"status": "found"}, None, "no_match"),
            # 6. failed (error / cancelled ALWAYS wins even if offline=True or truncated=True)
            ({"status": "error", "error": "timeout", "box_xywh": None}, None, "failed"),
            ({"status": "cancelled", "box_xywh": None}, None, "failed"),
            ({"status": "canceled", "box_xywh": None}, True, "failed"),
            ({"status": "failed", "box_xywh": [1, 2, 3, 4]}, True, "failed"),
            ({"status": "uncertain", "cancelled": True, "truncated": True}, None, "failed"),
            # 7. legacy pre-classified record fallback when status is absent
            ({"epistemic_status": "verified_match"}, None, "verified"),
            ({"epistemic_status": "abstained"}, None, "no_match"),
            ({"epistemic_status": "incomplete"}, None, "partial"),
        ]
        for payload, offline_arg, expected in cases:
            with self.subTest(payload=payload, offline=offline_arg, expected=expected):
                self.assertEqual(
                    evidence.classify_epistemic_status(payload, offline=offline_arg),
                    expected,
                )
                rec = evidence.VerificationRecord.from_result(payload, offline=offline_arg)
                self.assertEqual(rec.epistemic_status, expected)
                self.assertEqual(rec.verified, expected == "verified")
                if expected != "verified":
                    self.assertIsNone(rec.verified_box_xywh)

    def test_normalize_evidence_preserves_comparative_truncation_audit_and_pricing(self):
        reloc_records = [
            {
                "region": [80, 100, 120, 120],
                "proposal": [100, 120, 40, 50],
                "overlap": 0.74,
                "show": 0.91,
                "hide": 0.04,
                "detail": 0.85,
            },
            {
                "region": [92, 108, 120, 120],
                "proposal": [101, 119, 40, 50],
                "overlap": 0.69,
                "show": 0.88,
                "hide": 0.05,
                "detail": 0.79,
            },
        ]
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
                    "relocations": reloc_records,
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
        self.assertEqual(norm_2026["epistemic_status"], "partial")
        self.assertFalse(norm_2026["verified"])
        self.assertEqual(len(norm_2026["verified_matches"]), 1)
        self.assertTrue(norm_2026["truncated"])
        self.assertEqual(norm_2026["stop_reason"], "budget_exhausted")
        self.assertEqual(norm_2026["comparative"]["none_ratio"], 2.5263)
        self.assertEqual(norm_2026["where_routing"]["active_gates"], ["visual_context"])
        self.assertEqual(norm_2026["centered_identity_choice"], "similar_decoy")
        self.assertEqual(norm_2026["relocations"], reloc_records)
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

        reloc_records = [
            {
                "region": [6000, 3300, 320, 320],
                "proposal": [6120, 3420, 64, 80],
                "overlap": 0.72,
                "show": 0.91,
                "hide": 0.04,
                "detail": 0.86,
            },
            {
                "region": [6040, 3340, 320, 320],
                "proposal": [6121, 3419, 64, 80],
                "overlap": 0.68,
                "show": 0.88,
                "hide": 0.05,
                "detail": 0.81,
            },
        ]
        report = {
            "mode": "find",
            "requested_mode": "find",
            "find_query": "magenta target square",
            "find_all": True,
            "status": "found",
            "decision": "causal_verified_all",
            "model": "jev-1.16.0",
            "size_wh": [8192, 4608],
            "board_sha256": evidence.compute_board_sha256(board_8k),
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
                    "relocations": reloc_records,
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
                    "relocations": reloc_records,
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
        self.assertIn("Shifted view #", html)
        self.assertIn("id=\"banner\"", html)
        self.assertIn("Comparative margin vs. none", html)
        self.assertIn("Comparative none ratio", html)
        self.assertEqual(html.count("</script>"), 1)

        data, _ = json.JSONDecoder().raw_decode(html.split("const data=", 1)[1])
        self.assertEqual(data["size_wh"], [8192, 4608])
        self.assertEqual(data["overview_wh"], [3840, 2160])
        self.assertEqual(data["board_mime"], "image/jpeg")
        self.assertEqual(data["board_sha256"], evidence.compute_board_sha256(board_8k))
        self.assertTrue(data["board_sha256_verified"])
        self.assertEqual(data["epistemic_status"], "partial")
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

        # Verify all PR #112 / #126 fields carried on matches and checks (full relocation schema!)
        for row in (data["matches"][0], data["checks"][0]):
            self.assertEqual(row["verification_method"], "relocated")
            self.assertEqual(row["centered_identity_choice"], "similar_decoy")
            self.assertEqual(row["identity_choice"], "relocated_match")
            self.assertEqual(row["identity_score_mad_conf"], 0.77)
            self.assertEqual(row["relocations"], reloc_records)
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

    def test_high_entropy_8k_replay_enforces_3mb_budget_q90_and_exact_primary_crop(self):
        rng = np.random.default_rng(2026)
        board_8k = rng.integers(0, 256, size=(4608, 8192, 3), dtype=np.uint8)
        # Paint deterministic high-contrast winner pattern at [6120, 3420, 64, 80]
        board_8k[3420:3500, 6120:6184] = (245, 245, 245)
        board_8k[3432:3488, 6132:6172] = (180, 20, 250)

        report = {
            "mode": "find",
            "status": "found",
            "decision": "causal_verified",
            "model": "jev-1.16.0",
            "size_wh": [8192, 4608],
            "board_sha256": evidence.compute_board_sha256(board_8k),
            "box_xywh": [6120, 3420, 64, 80],
            "candidates": [
                {
                    "box_xywh": [400 + i * 600, 300 + (i % 4) * 900, 360, 360],
                    "correlation": round(0.85 - i * 0.02, 2),
                }
                for i in range(12)
            ],
            "metrics": {"requests": 3, "input_tokens": 5200, "waves": 2},
        }
        html = replay.render(board_8k, None, report)
        html_bytes = len(html.encode("utf-8"))
        self.assertLess(
            html_bytes,
            3_000_000,
            f"High-entropy 8K replay exceeded 3 MB: {html_bytes} bytes",
        )

        # Verify embedded overview JPEG was encoded at Q >= 90 via actual JPEG DQT table!
        src_match = re.search(r'id="source"[^>]+src="data:image/jpeg;base64,([^"]+)"', html)
        self.assertIsNotNone(src_match)
        assert src_match is not None
        jpg_bytes = base64.b64decode(src_match.group(1))
        with Image.open(io.BytesIO(jpg_bytes)) as ov_img:
            self.assertIsNotNone(ov_img.quantization)
            assert ov_img.quantization is not None
            # Standard IJG luminance DC quantizer: Q=90 -> 3, Q=89 -> 4, Q=84 -> 5, Q=80 -> 6.
            self.assertLessEqual(
                ov_img.quantization[0][0],
                3,
                f"Overview JPEG quality dropped below Q90 (DQT[0][0]={ov_img.quantization[0][0]})",
            )

        # Verify primary winner crop is exact 1:1 lossless PNG containing [6120, 3420, 64, 80].
        data, _ = json.JSONDecoder().raw_decode(html.split("const data=", 1)[1])
        self.assertEqual(data["epistemic_status"], "verified")
        cx, cy, cw, ch = data["crop_boxes"]["0"]
        self.assertLessEqual(cx, 6120)
        self.assertLessEqual(cy, 3420)
        self.assertGreaterEqual(cx + cw, 6120 + 64)
        self.assertGreaterEqual(cy + ch, 3420 + 80)
        raw_crop = base64.b64decode(data["crops"]["0"].split(",", 1)[1])
        decoded_crop = cv.imdecode(np.frombuffer(raw_crop, np.uint8), cv.IMREAD_COLOR)
        np.testing.assert_array_equal(decoded_crop, board_8k[cy : cy + ch, cx : cx + cw])

        # Independently recompute CSP SHA-256 hashes for both <style> and <script>.
        style_m = re.search(r"<style>(.*?)</style>", html, re.DOTALL)
        script_m = re.search(r"<script>(.*?)</script>", html, re.DOTALL)
        csp_css_m = re.search(r"style-src 'sha256-([^']+)'", html)
        csp_js_m = re.search(r"script-src 'sha256-([^']+)'", html)
        assert style_m and script_m and csp_css_m and csp_js_m
        self.assertEqual(
            base64.b64encode(sha256(style_m.group(1).encode("utf-8")).digest()).decode("ascii"),
            csp_css_m.group(1),
        )
        self.assertEqual(
            base64.b64encode(sha256(script_m.group(1).encode("utf-8")).digest()).decode("ascii"),
            csp_js_m.group(1),
        )

    def test_replay_rejects_stale_board_sha256_for_modified_same_size_board(self):
        board_a = np.full((128, 128, 3), 40, dtype=np.uint8)
        board_b = board_a.copy()
        board_b[10, 10] = (200, 10, 10)
        sha_a = evidence.compute_board_sha256(board_a)
        sha_b = evidence.compute_board_sha256(board_b)
        self.assertNotEqual(sha_a, sha_b)

        report = {
            "mode": "rank",
            "status": "found",
            "decision": "verified_rank",
            "size_wh": [128, 128],
            "box_xywh": [16, 16, 24, 24],
            "board_sha256": sha_a,
        }
        # Matching board succeeds and preserves the real verified SHA-256.
        html_ok = replay.render(board_a, None, report)
        data_ok, _ = json.JSONDecoder().raw_decode(html_ok.split("const data=", 1)[1])
        self.assertEqual(data_ok["board_sha256"], sha_a)
        self.assertTrue(data_ok["board_sha256_verified"])

        # Modified same-size board with stale SHA-256 MUST fail loudly!
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            replay.render(board_b, None, report)

        # Explicit null or empty board_sha256 MUST raise ValueError (never silently substitute!).
        for bad_sha in (None, "", "   "):
            with self.subTest(bad_sha=bad_sha), self.assertRaisesRegex(ValueError, "SHA-256"):
                replay.render(board_b, None, {**report, "board_sha256": bad_sha})

        # Legacy receipt omitting board_sha256 key MUST NOT claim verified provenance.
        legacy_report = {k: v for k, v in report.items() if k != "board_sha256"}
        html_b = replay.render(board_b, None, legacy_report)
        data_b, _ = json.JSONDecoder().raw_decode(html_b.split("const data=", 1)[1])
        self.assertIsNone(data_b["board_sha256"])
        self.assertEqual(data_b["observed_board_sha256"], sha_b)
        self.assertFalse(data_b["board_sha256_verified"])
        self.assertIn("Unverified legacy receipt (no recorded board SHA-256)", html_b)

    def test_replay_remaps_comparative_indices_after_rank_sorting(self):
        report = {
            "mode": "rank",
            "status": "found",
            "decision": "verified_comparative",
            "box_xywh": [200, 100, 30, 30],
            "selected_rank": 2,
            "shortlist_size": 3,
            "max_distance": 4.0,
            "screen": [
                {"box_xywh": [10, 10, 30, 30], "rank": 3, "score": 0.42, "stroke_distance": 3.8},
                {"box_xywh": [90, 50, 30, 30], "rank": 1, "score": 0.91, "stroke_distance": 6.5},
                {"box_xywh": [200, 100, 30, 30], "rank": 2, "score": 0.78, "stroke_distance": 1.4},
            ],
            "comparative": {
                "accepted": True,
                "selected_index": 2,
                "top_index": 2,
                "finalist_indices": [2, 1, 0],
                "candidate_probs": {"2": 0.71, "1": 0.12, "0": 0.05, "none": 0.12},
                "margin_vs_none": 0.59,
                "none_ratio": 5.9167,
            },
        }
        data = replay.evidence(report)
        self.assertEqual([r["rank"] for r in data["screen"]], [1, 2, 3])
        # Original order [rank 3, rank 1, rank 2] -> sorted [orig 1, orig 2, orig 0]
        comp = data["comparative"]
        self.assertEqual(comp["selected_index"], 1)
        self.assertEqual(comp["top_index"], 1)
        self.assertEqual(comp["finalist_indices"], [1, 0, 2])
        self.assertEqual(
            comp["candidate_probs"],
            {"1": 0.71, "0": 0.12, "2": 0.05, "none": 0.12},
        )
        self.assertEqual(data["screen"][comp["selected_index"]]["box_xywh"], [200, 100, 30, 30])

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
        self.assertEqual(payload.epistemic_status, "no_match")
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

    def test_tui_multi_hit_toys_receipt_keeps_verified_candidates_unvetoed(self):
        toys = json.loads((ROOT / "example/toys_batch.json").read_bytes())
        w, h = toys["size_wh"]
        board = Image.new("RGBA", (w, h), (10, 12, 16, 255))
        payload = tui_engine.payload_from_live_result(toys, board, mode="find")
        self.assertEqual(payload.epistemic_status, "verified")
        self.assertEqual(payload.exit_code, 0)
        self.assertEqual(payload.scene_kind, "rank_hit")
        self.assertEqual(len(payload.candidates), 6)
        self.assertEqual(sum(1 for c in payload.candidates if c.selected), 1)
        self.assertTrue(all(c.verified for c in payload.candidates))
        self.assertTrue(all(not c.vetoed for c in payload.candidates))

        app = LauncherApp(
            AppConfig(
                initial_scene="title",
                renderer="console",
                muted=True,
                allow_youtube=False,
                headless=True,
            )
        )
        console = app._build_console_screen(payload)
        self.assertNotIn("[VETO]", console)
        self.assertIn("[MATCH]", console)

    def test_tui_failed_live_search_renders_failed_headline_and_exit_1_footer(self):
        board = Image.new("RGBA", (320, 180), (6, 6, 10, 255))
        failed_res = {
            "mode": "rank",
            "status": "failed",
            "decision": "timeout",
            "error": "request timeout",
            "box_xywh": None,
            "model": "jev-1.16.0",
            "search_ms": 512.0,
            "metrics": {"requests": 1, "input_tokens": 900},
        }
        payload = tui_engine.payload_from_live_result(failed_res, board, mode="rank")
        self.assertEqual(payload.epistemic_status, "failed")
        self.assertEqual(payload.exit_code, 1)

        drawn_displays: list[str] = []
        drawn_texts: list[str] = []
        orig_display = tui_compositor.draw_rgb_split_display
        orig_tracked = tui_compositor.draw_tracked_text

        def _spy_display(img, pos, text, *args, **kwargs):
            drawn_displays.append(text)
            return orig_display(img, pos, text, *args, **kwargs)

        def _spy_tracked(draw, pos, text, *args, **kwargs):
            drawn_texts.append(text)
            return orig_tracked(draw, pos, text, *args, **kwargs)

        comp = HDCompositor(1280, 720)
        with (
            mock.patch.object(tui_compositor, "draw_rgb_split_display", side_effect=_spy_display),
            mock.patch.object(tui_compositor, "draw_tracked_text", side_effect=_spy_tracked),
        ):
            frame = comp.render(payload)
        self.assertEqual(frame.size, (1280, 720))
        self.assertIn("FAILED", drawn_displays)
        self.assertNotIn("NO MATCH", drawn_displays)
        self.assertTrue(any("exit 1" in t for t in drawn_texts), drawn_texts)
        self.assertFalse(any("exit 2" in t for t in drawn_texts), drawn_texts)

        app = LauncherApp(
            AppConfig(
                initial_scene="title",
                renderer="console",
                muted=True,
                allow_youtube=False,
                headless=True,
            )
        )
        console = app._build_console_screen(payload)
        self.assertIn("FAILED · EXIT 1", console)
        self.assertNotIn("NO MATCH · EXIT 2", console)

    def test_tui_live_pure_never_shows_hardcoded_85_to_4_demo_caption(self):
        board = Image.new("RGBA", (320, 180), (6, 6, 10, 255))
        live_pure_res = {
            "mode": "pure",
            "status": "found",
            "decision": "causal_verified",
            "box_xywh": [40, 50, 32, 32],
            "presence": 0.91,
            "hidden": 0.07,
            "causal_drop": 0.84,
            "model": "jev-1.16.0",
            "search_ms": 620.0,
            "metrics": {"requests": 5, "input_tokens": 4100},
            "checks": [
                {
                    "box_xywh": [20, 30, 80, 80],
                    "proposal": [40, 50, 32, 32],
                    "estimate": [40, 50, 32, 32],
                    "score": 0.91,
                    "hidden": 0.07,
                    "causal_drop": 0.84,
                    "accepted": True,
                }
            ],
        }
        payload = tui_engine.payload_from_live_result(live_pure_res, board, mode="pure")
        self.assertNotIn("85%", payload.narrative_headline)
        self.assertNotIn("85%", payload.narrative_caption)
        self.assertIn("91% -> 7%", payload.narrative_headline)

        drawn_texts: list[str] = []
        orig_tracked = tui_compositor.draw_tracked_text

        def _spy_tracked(draw, pos, text, *args, **kwargs):
            drawn_texts.append(text)
            return orig_tracked(draw, pos, text, *args, **kwargs)

        comp = HDCompositor(1280, 720)
        with mock.patch.object(tui_compositor, "draw_tracked_text", side_effect=_spy_tracked):
            frame = comp.render(payload)
        self.assertEqual(frame.size, (1280, 720))
        all_drawn = "\n".join(drawn_texts)
        self.assertNotIn("85% -> 4%", all_drawn)
        self.assertNotIn("20x26", all_drawn)
        self.assertIn("91% -> 7%", all_drawn)

        # Even if a live Pure result omits causal percentages, no hardcoded demo caption appears.
        no_causal_pure = {
            "mode": "pure",
            "status": "found",
            "decision": "causal_verified",
            "box_xywh": [40, 50, 32, 32],
            "model": "jev-1.16.0",
            "search_ms": 420.0,
            "metrics": {"requests": 4, "input_tokens": 3100},
        }
        payload2 = tui_engine.payload_from_live_result(no_causal_pure, board, mode="pure")
        app = LauncherApp(
            AppConfig(
                initial_scene="title",
                renderer="console",
                muted=True,
                allow_youtube=False,
                headless=True,
            )
        )
        console2 = app._build_console_screen(payload2)
        self.assertNotIn("85% -> 4%", console2)
        self.assertNotIn("20x26", console2)

    def test_app_stale_worker_exception_cannot_overwrite_newer_successful_search(self):
        first_started = threading.Event()
        release_first = threading.Event()
        call_num = 0
        call_lock = threading.Lock()

        with TemporaryDirectory() as td:
            board_path = Path(td) / "board.png"
            Image.new("RGB", (120, 80), (40, 60, 80)).save(board_path)

            def _racy_live(*args, **kwargs):
                nonlocal call_num
                with call_lock:
                    call_num += 1
                    my_call = call_num
                if my_call == 1:
                    first_started.set()
                    release_first.wait(timeout=5.0)
                    raise RuntimeError("stale search 1 timed out")
                newer_res = {
                    "mode": "find",
                    "status": "found",
                    "decision": "causal_verified",
                    "box_xywh": [55, 42, 20, 20],
                    "model": "jev-1.16.0",
                    "search_ms": 140.0,
                    "metrics": {"requests": 2, "input_tokens": 1900},
                }
                return (
                    tui_engine.payload_from_live_result(
                        newer_res,
                        Image.new("RGBA", (120, 80), (40, 60, 80, 255)),
                        mode="find",
                    ),
                    newer_res,
                )

            app = LauncherApp(
                AppConfig(
                    initial_scene="title",
                    renderer="console",
                    muted=True,
                    allow_youtube=False,
                    headless=True,
                    live_board=board_path,
                    live_find="blue star",
                )
            )
            with mock.patch("jev_finder.tui.app.run_live_search", side_effect=_racy_live):
                app.trigger_live_search(api_key="placeholder-key", interactive_prompt=False)
                first_thread = app._live_thread
                self.assertIsNotNone(first_thread)
                assert first_thread is not None
                self.assertTrue(first_started.wait(timeout=3.0))

                # Launch newer search #2 and let it finish cleanly while search #1 is still blocked.
                app.trigger_live_search(
                    api_key="placeholder-key",
                    find_query="green circle",
                    interactive_prompt=False,
                )
                second_thread = app._live_thread
                self.assertIsNotNone(second_thread)
                assert second_thread is not None
                second_thread.join(timeout=3.0)
                self.assertEqual(app._current_payload().selected_box, (55, 42, 20, 20))
                self.assertEqual(app._current_payload().epistemic_status, "verified")

                # Now let stale search #1 throw its late exception.
                release_first.set()
                first_thread.join(timeout=3.0)

            final_payload = app._current_payload()
            self.assertEqual(final_payload.selected_box, (55, 42, 20, 20))
            self.assertEqual(final_payload.status, "found")
            self.assertEqual(final_payload.epistemic_status, "verified")
            self.assertEqual(final_payload.exit_code, 0)
            self.assertEqual(app._live_error, "")

    def test_normalize_evidence_and_replay_preserve_match_kind(self):
        report = {
            "mode": "rank",
            "status": "found",
            "decision": "verified_rank",
            "match_kind": "logo_rank",
            "box_xywh": [10, 20, 30, 40],
            "matches": [
                {
                    "box_xywh": [10, 20, 30, 40],
                    "score": 0.84,
                    "hidden": None,
                    "causal_drop": None,
                    "match_kind": "rank",
                }
            ],
            "checks": [
                {
                    "box_xywh": [10, 20, 30, 40],
                    "score": 0.84,
                    "hidden": None,
                    "causal_drop": None,
                    "accepted": True,
                    "match_kind": "rank",
                }
            ],
            "screen": [
                {
                    "box_xywh": [10, 20, 30, 40],
                    "rank": 1,
                    "score": 0.84,
                    "match_kind": "rank",
                }
            ],
        }
        norm = evidence.normalize_evidence(report)
        self.assertEqual(norm["match_kind"], "logo_rank")
        self.assertEqual(norm["matches"][0]["match_kind"], "rank")
        self.assertEqual(norm["checks"][0]["match_kind"], "rank")

        lifted = evidence.normalize_evidence({k: v for k, v in report.items() if k != "match_kind"})
        self.assertEqual(lifted["match_kind"], "rank")

        rep = replay.evidence(report)
        self.assertEqual(rep["match_kind"], "logo_rank")
        self.assertEqual(rep["matches"][0]["match_kind"], "rank")
        self.assertEqual(rep["checks"][0]["match_kind"], "rank")
        self.assertEqual(rep["screen"][0]["match_kind"], "rank")

    def test_real_rank_json_renders_honest_rank_labels_never_causal_lock(self):
        rank_json = json.loads((ROOT / "example/rank.json").read_bytes())
        w, h = rank_json["size_wh"]
        board = Image.new("RGBA", (w, h), (10, 12, 16, 255))

        lib_rank = tui_engine.SceneLibrary.load().scenes["rank"]
        live_rank = tui_engine.payload_from_live_result(rank_json, board, mode="rank")
        match_kind_rank = tui_engine.payload_from_live_result(
            {
                "mode": "hybrid",
                "status": "found",
                "decision": "clear_pair",
                "model": "jev-1.16.0",
                "box_xywh": [100, 120, 30, 30],
                "matches": [{"box_xywh": [100, 120, 30, 30], "score": 0.82, "match_kind": "rank"}],
            },
            board,
            mode="auto",
        )

        app = LauncherApp(
            AppConfig(
                initial_scene="title",
                renderer="console",
                muted=True,
                allow_youtube=False,
                headless=True,
            )
        )
        comp = HDCompositor(1280, 720)

        for label, payload in (
            ("library_rank", lib_rank),
            ("live_rank_json", live_rank),
            ("match_kind_rank", match_kind_rank),
        ):
            with self.subTest(case=label):
                pills: list[str] = []
                brackets: list[str] = []
                texts: list[str] = []
                orig_pill = tui_compositor.draw_pill
                orig_bracket = tui_compositor.draw_cv_bracket_box
                orig_text = tui_compositor.draw_tracked_text

                def _spy_pill(img, pos, text, *args, _orig=orig_pill, _out=pills, **kwargs):
                    _out.append(text)
                    return _orig(img, pos, text, *args, **kwargs)

                def _spy_bracket(img, box, *args, _orig=orig_bracket, _out=brackets, **kwargs):
                    if kwargs.get("label_top"):
                        _out.append(str(kwargs["label_top"]))
                    return _orig(img, box, *args, **kwargs)

                def _spy_text(draw, pos, text, *args, _orig=orig_text, _out=texts, **kwargs):
                    _out.append(text)
                    return _orig(draw, pos, text, *args, **kwargs)

                with (
                    mock.patch.object(tui_compositor, "draw_pill", side_effect=_spy_pill),
                    mock.patch.object(tui_compositor, "draw_cv_bracket_box", side_effect=_spy_bracket),
                    mock.patch.object(tui_compositor, "draw_tracked_text", side_effect=_spy_text),
                ):
                    frame = comp.render(payload)
                self.assertEqual(frame.size, (1280, 720))
                self.assertIn("RANK VERIFIED · EXIT 0", pills)
                self.assertNotIn("LOCKED · EXIT 0", pills)
                self.assertTrue(any("RANK VERIFIED" in b for b in brackets), brackets)
                self.assertFalse(any("LOCKED" in b for b in brackets), brackets)
                self.assertTrue(any(t.endswith(" RANK") for t in texts), texts)
                self.assertFalse(any(t.endswith(" LOCK") for t in texts), texts)

                console = app._build_console_screen(payload)
                self.assertIn("RANK VERIFIED · EXIT 0", console)
                self.assertIn(" << RANK", console)
                self.assertNotIn("LOCKED · EXIT 0", console)
                self.assertNotIn(" << LOCK", console)

        # Archived example/rank.json must display its real model jev-1.14.0 in ANSI console
        rank_console = app._build_console_screen(live_rank)
        self.assertIn("JEV-1.14.0", rank_console)
        self.assertNotIn("JEV-1.16.0", rank_console)

    def test_rank_null_and_omitted_score_preserve_none_without_type_error(self):
        board = Image.new("RGBA", (320, 180), (10, 12, 16, 255))
        cases = (
            (
                "null_score",
                {
                    "mode": "rank",
                    "status": "found",
                    "decision": "verified_rank",
                    "box_xywh": [40, 50, 24, 24],
                    "screen": [
                        {
                            "box_xywh": [40, 50, 24, 24],
                            "rank": 1,
                            "score": None,
                            "visual_context_score": None,
                            "stroke_distance": None,
                        },
                        {"box_xywh": [120, 50, 24, 24], "rank": 2, "score": None},
                    ],
                },
            ),
            (
                "omitted_score",
                {
                    "mode": "rank",
                    "status": "found",
                    "decision": "verified_rank",
                    "box_xywh": [40, 50, 24, 24],
                    "screen": [
                        {"box_xywh": [40, 50, 24, 24], "rank": 1},
                        {"box_xywh": [120, 50, 24, 24], "rank": 2},
                    ],
                },
            ),
        )
        app = LauncherApp(
            AppConfig(
                initial_scene="title",
                renderer="console",
                muted=True,
                allow_youtube=False,
                headless=True,
            )
        )
        comp = HDCompositor(1280, 720)
        for name, report in cases:
            with self.subTest(case=name):
                payload = tui_engine.payload_from_live_result(report, board, mode="rank")
                self.assertEqual(len(payload.candidates), 2)
                self.assertIsNone(payload.candidates[0].visual_score)
                self.assertIsNone(payload.candidates[0].context_score)

                drawn: list[str] = []
                orig_text = tui_compositor.draw_tracked_text

                def _spy_text(draw, pos, text, *args, _orig=orig_text, _out=drawn, **kwargs):
                    _out.append(text)
                    return _orig(draw, pos, text, *args, **kwargs)

                with mock.patch.object(tui_compositor, "draw_tracked_text", side_effect=_spy_text):
                    frame = comp.render(payload)
                self.assertEqual(frame.size, (1280, 720))
                joined = "\n".join(drawn)
                self.assertIn("n/a", joined)
                self.assertNotIn("0% (0.00)", joined)
                self.assertNotIn("NOUL 0.00", joined)

                console = app._build_console_screen(payload)
                self.assertIn("n/a", console)
                self.assertIn(" << RANK", console)
                self.assertNotIn("0% (0.00)", console)

    def test_launcher_app_live_failure_and_cv2_error_return_exit_1_and_exit_running(self):
        with TemporaryDirectory() as td:
            board_path = Path(td) / "board.png"
            Image.new("RGB", (120, 80), (40, 60, 80)).save(board_path)

            # 1. Mocked live failure result -> payload failed/1 AND LauncherApp.run() returns 1
            failed_res = {
                "mode": "rank",
                "status": "failed",
                "decision": "timeout",
                "error": "upstream timeout",
                "box_xywh": None,
                "model": "jev-1.16.0",
                "search_ms": 210.0,
                "metrics": {"requests": 1, "input_tokens": 500},
            }
            failed_payload = tui_engine.payload_from_live_result(
                failed_res,
                Image.new("RGBA", (120, 80), (40, 60, 80, 255)),
                mode="rank",
            )
            app_fail = LauncherApp(
                AppConfig(
                    initial_scene="live",
                    renderer="console",
                    muted=True,
                    allow_youtube=False,
                    headless=True,
                    max_frames=2,
                    live_mode=True,
                    live_board=board_path,
                    live_find="star",
                )
            )
            with (
                mock.patch.dict(os.environ, {"TYPESAFE_API_KEY": "placeholder-key"}),
                mock.patch(
                    "jev_finder.tui.app.run_live_search",
                    return_value=(failed_payload, failed_res),
                ),
            ):
                rc = app_fail.run()
            self.assertEqual(rc, 1)
            self.assertEqual(app_fail._current_payload().epistemic_status, "failed")
            self.assertEqual(app_fail._current_payload().exit_code, 1)

            # 2. Unexpected cv2.error inside worker -> MUST NOT stay "running", publishes failed/1 & returns 1
            app_cv = LauncherApp(
                AppConfig(
                    initial_scene="live",
                    renderer="console",
                    muted=True,
                    allow_youtube=False,
                    headless=True,
                    max_frames=2,
                    live_mode=True,
                    live_board=board_path,
                    live_find="star",
                )
            )
            with (
                mock.patch.dict(os.environ, {"TYPESAFE_API_KEY": "placeholder-key"}),
                mock.patch(
                    "jev_finder.tui.app.run_live_search",
                    side_effect=cv.error("synthetic cv2 decode failure"),
                ),
            ):
                rc_cv = app_cv.run()
            self.assertEqual(rc_cv, 1)
            cur_cv = app_cv._current_payload()
            self.assertEqual(cur_cv.status, "failed")
            self.assertEqual(cur_cv.epistemic_status, "failed")
            self.assertEqual(cur_cv.exit_code, 1)
            self.assertIn("error", cur_cv.subtitle.lower())

    def test_shared_out_dir_superseded_worker_cannot_overwrite_newer_result_or_replay(self):
        old_in_render = threading.Event()
        release_old_render = threading.Event()
        orig_render = replay.render

        with TemporaryDirectory() as td:
            tmp = Path(td)
            board_path = tmp / "board.png"
            shared_out = tmp / "shared_out"
            Image.new("RGB", (160, 120), (30, 50, 70)).save(board_path)

            def _fake_find_anything(board_cv, query, key, **_kw):
                if query == "old_target":
                    return {
                        "mode": "find",
                        "find_query": "old_target",
                        "status": "found",
                        "decision": "causal_verified",
                        "size_wh": [160, 120],
                        "box_xywh": [10, 10, 20, 20],
                        "model": "jev-1.16.0",
                        "search_ms": 150.0,
                        "metrics": {"requests": 1, "input_tokens": 900},
                    }
                return {
                    "mode": "find",
                    "find_query": "new_target",
                    "status": "found",
                    "decision": "causal_verified",
                    "size_wh": [160, 120],
                    "box_xywh": [90, 60, 24, 24],
                    "model": "jev-1.16.0",
                    "search_ms": 110.0,
                    "metrics": {"requests": 1, "input_tokens": 950},
                }

            def _gated_render(board, ref, report, *args, **kwargs):
                if report.get("find_query") == "old_target":
                    old_in_render.set()
                    release_old_render.wait(timeout=5.0)
                return orig_render(board, ref, report, *args, **kwargs)

            app = LauncherApp(
                AppConfig(
                    initial_scene="title",
                    renderer="console",
                    muted=True,
                    allow_youtube=False,
                    headless=True,
                    live_board=board_path,
                    out_dir=shared_out,
                )
            )
            with (
                mock.patch.object(finder, "find_anything", side_effect=_fake_find_anything),
                mock.patch.object(replay, "render", side_effect=_gated_render),
            ):
                app.trigger_live_search(
                    api_key="placeholder-key",
                    find_query="old_target",
                    interactive_prompt=False,
                )
                old_thread = app._live_thread
                assert old_thread is not None
                self.assertTrue(old_in_render.wait(timeout=5.0))

                # Newer search starts and completes while old worker is paused mid-export!
                app.trigger_live_search(
                    api_key="placeholder-key",
                    find_query="new_target",
                    interactive_prompt=False,
                )
                new_thread = app._live_thread
                assert new_thread is not None
                new_thread.join(timeout=5.0)

                saved_new = json.loads((shared_out / "result.json").read_text(encoding="utf-8"))
                self.assertEqual(saved_new["find_query"], "new_target")
                self.assertEqual(saved_new["box_xywh"], [90, 60, 24, 24])

                # Release old worker — it MUST NOT overwrite result.json or replay.html!
                release_old_render.set()
                old_thread.join(timeout=5.0)

            saved_final = json.loads((shared_out / "result.json").read_text(encoding="utf-8"))
            replay_final = (shared_out / "replay.html").read_text(encoding="utf-8")
            self.assertEqual(saved_final["find_query"], "new_target")
            self.assertEqual(saved_final["box_xywh"], [90, 60, 24, 24])
            self.assertIn("new_target", replay_final)
            self.assertNotIn("old_target", replay_final)

    def test_save_live_run_artifacts_does_not_publish_fallback_on_sha256_mismatch(self):
        board_a = np.full((128, 128, 3), 50, dtype=np.uint8)
        board_b = board_a.copy()
        board_b[8, 8] = (240, 20, 20)
        board_pil = Image.fromarray(cv.cvtColor(board_b, cv.COLOR_BGR2RGBA))
        report = {
            "mode": "rank",
            "status": "found",
            "decision": "verified_rank",
            "size_wh": [128, 128],
            "box_xywh": [16, 16, 24, 24],
            "board_sha256": evidence.compute_board_sha256(board_a),
        }
        with TemporaryDirectory() as td:
            out_dir = Path(td)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                tui_engine.save_live_run_artifacts(board_b, board_pil, report, out_dir=out_dir)
            self.assertFalse((out_dir / "replay.html").exists())
            self.assertFalse((out_dir / "result.json").exists())

    def test_high_entropy_8k_replay_with_noisy_768_ref_and_512_winner_under_3mb(self):
        rng = np.random.default_rng(777)
        board_8k = rng.integers(0, 256, size=(4608, 8192, 3), dtype=np.uint8)
        noisy_ref = rng.integers(0, 256, size=(768, 768, 3), dtype=np.uint8)
        report = {
            "mode": "rank",
            "status": "found",
            "decision": "verified_rank",
            "model": "jev-1.16.0",
            "size_wh": [8192, 4608],
            "box_xywh": [3000, 1800, 512, 512],
            "candidates": [
                {
                    "box_xywh": [200 + i * 620, 200 + (i % 4) * 950, 320, 320],
                    "correlation": round(0.88 - i * 0.02, 2),
                }
                for i in range(12)
            ],
            "metrics": {"requests": 1, "input_tokens": 4100, "waves": 1},
        }
        html = replay.render(board_8k, noisy_ref, report)
        html_bytes = len(html.encode("utf-8"))
        self.assertLess(
            html_bytes,
            3_000_000,
            f"8K replay with noisy 768x768 ref + 512x512 winner exceeded 3 MB: {html_bytes} bytes",
        )

        # Verify overview JPEG holds Q >= 90 via actual JPEG DQT table.
        src_match = re.search(r'id="source"[^>]+src="data:image/jpeg;base64,([^"]+)"', html)
        self.assertIsNotNone(src_match)
        assert src_match is not None
        with Image.open(io.BytesIO(base64.b64decode(src_match.group(1)))) as ov_img:
            self.assertIsNotNone(ov_img.quantization)
            assert ov_img.quantization is not None
            self.assertLessEqual(ov_img.quantization[0][0], 3)

        # Verify exact 1:1 native lossless PNG primary 512x512 winner crop.
        data, _ = json.JSONDecoder().raw_decode(html.split("const data=", 1)[1])
        cx, cy, cw, ch = data["crop_boxes"]["0"]
        self.assertEqual([cx, cy, cw, ch], [3000, 1800, 512, 512])
        raw_crop = base64.b64decode(data["crops"]["0"].split(",", 1)[1])
        decoded_crop = cv.imdecode(np.frombuffer(raw_crop, np.uint8), cv.IMREAD_COLOR)
        np.testing.assert_array_equal(decoded_crop, board_8k[cy : cy + ch, cx : cx + cw])

        # Verify CSP SHA-256 hashes still match <style> and <script>.
        style_m = re.search(r"<style>(.*?)</style>", html, re.DOTALL)
        script_m = re.search(r"<script>(.*?)</script>", html, re.DOTALL)
        csp_css_m = re.search(r"style-src 'sha256-([^']+)'", html)
        csp_js_m = re.search(r"script-src 'sha256-([^']+)'", html)
        assert style_m and script_m and csp_css_m and csp_js_m
        self.assertEqual(
            base64.b64encode(sha256(style_m.group(1).encode("utf-8")).digest()).decode("ascii"),
            csp_css_m.group(1),
        )
        self.assertEqual(
            base64.b64encode(sha256(script_m.group(1).encode("utf-8")).digest()).decode("ascii"),
            csp_js_m.group(1),
        )

    def test_ansi_console_uses_archived_model_114_and_preserves_unknown_usage_as_none(self):
        toys = json.loads((ROOT / "example/toys_batch.json").read_bytes())
        w, h = toys["size_wh"]
        board = Image.new("RGBA", (w, h), (10, 12, 16, 255))
        toys_payload = tui_engine.payload_from_live_result(toys, board, mode="find")
        self.assertEqual(toys_payload.model, "jev-1.14.0")

        app = LauncherApp(
            AppConfig(
                initial_scene="title",
                renderer="console",
                muted=True,
                allow_youtube=False,
                headless=True,
            )
        )
        toys_console = app._build_console_screen(toys_payload)
        self.assertIn("JEV-1.14.0", toys_console)
        self.assertNotIn("JEV-1.16.0", toys_console)

        # Unknown usage (missing or null metrics) MUST remain None and NEVER fabricate 0 / $0.000000!
        unknown_res = {
            "mode": "rank",
            "status": "found",
            "decision": "verified_rank",
            "model": "jev-1.14.0",
            "box_xywh": [20, 30, 24, 24],
            "metrics": {},
        }
        unk_payload = tui_engine.payload_from_live_result(unknown_res, board, mode="rank")
        self.assertIsNone(unk_payload.requests)
        self.assertIsNone(unk_payload.input_tokens)
        self.assertIsNone(unk_payload.cost_usd)

        unk_console = app._build_console_screen(unk_payload)
        self.assertIn("JEV-1.14.0", unk_console)
        self.assertIn("— req · — tok · $—", unk_console)
        self.assertNotIn("0 req", unk_console)
        self.assertNotIn("0 tok", unk_console)
        self.assertNotIn("$0.000000", unk_console)

        comp = HDCompositor(1280, 720)
        drawn: list[str] = []
        orig_text = tui_compositor.draw_tracked_text

        def _spy_text(draw, pos, text, *args, **kwargs):
            drawn.append(text)
            return orig_text(draw, pos, text, *args, **kwargs)

        with mock.patch.object(tui_compositor, "draw_tracked_text", side_effect=_spy_text):
            frame = comp.render(unk_payload)
        self.assertEqual(frame.size, (1280, 720))
        joined = "\n".join(drawn)
        self.assertIn("— REQ", joined)
        self.assertIn("— TOK", joined)
        self.assertIn("$—", joined)
        self.assertNotIn("$0.000000", joined)

    def test_normalize_evidence_strips_fabricated_causal_fields_on_legacy_rank_receipts(self):
        legacy_rank_cases = (
            (
                "mode_rank_and_verified_rank",
                {
                    "mode": "rank",
                    "status": "found",
                    "decision": "verified_rank",
                    "box_xywh": [100, 120, 24, 30],
                    "hidden": 0.0,
                    "causal_drop": 0.84,
                    "matches": [
                        {
                            "box_xywh": [100, 120, 24, 30],
                            "score": 0.84,
                            "hidden": 0.0,
                            "causal_drop": 0.84,
                        }
                    ],
                    "checks": [
                        {
                            "box_xywh": [100, 120, 24, 30],
                            "score": 0.84,
                            "hidden": 0.0,
                            "causal_drop": 0.84,
                            "accepted": True,
                        }
                    ],
                },
            ),
            (
                "row_match_kind_rank_under_hybrid",
                {
                    "mode": "hybrid",
                    "status": "found",
                    "decision": "clear_pair",
                    "box_xywh": [100, 120, 24, 30],
                    "hidden": 0.0,
                    "causal_drop": 0.79,
                    "matches": [
                        {
                            "box_xywh": [100, 120, 24, 30],
                            "score": 0.79,
                            "hidden": 0.0,
                            "causal_drop": 0.79,
                            "match_kind": "rank",
                        }
                    ],
                },
            ),
        )
        for label, report in legacy_rank_cases:
            with self.subTest(case=label):
                norm = evidence.normalize_evidence(report)
                self.assertEqual(norm["epistemic_status"], "verified")
                self.assertEqual(norm["match_kind"], "rank")
                self.assertIsNone(norm["hidden"])
                self.assertIsNone(norm["causal_drop"])
                self.assertEqual(len(norm["verified_matches"]), 1)
                for row in (*norm["matches"], *norm["verified_matches"], *norm["checks"]):
                    self.assertIsNone(row["hidden"])
                    self.assertIsNone(row["causal_drop"])
                    self.assertEqual(row["match_kind"], "rank")

    def test_delayed_headless_live_cv2_error_waits_for_completion_and_returns_exit_1(self):
        worker_started = threading.Event()
        release_worker = threading.Event()

        with TemporaryDirectory() as td:
            board_path = Path(td) / "board.png"
            Image.new("RGB", (120, 80), (40, 60, 80)).save(board_path)

            def _delayed_cv2_error(*args, **kwargs):
                worker_started.set()
                release_worker.wait(timeout=10.0)
                raise cv.error("delayed synthetic cv2 decode failure")

            app = LauncherApp(
                AppConfig(
                    initial_scene="live",
                    renderer="console",
                    muted=True,
                    allow_youtube=False,
                    headless=True,
                    max_frames=2,
                    live_mode=True,
                    live_board=board_path,
                    live_find="star",
                )
            )

            # Release the worker AFTER >2.0s (past the former bounded join timeout!)
            def _late_release() -> None:
                if worker_started.wait(timeout=5.0):
                    time.sleep(2.15)
                    release_worker.set()

            releaser = threading.Thread(target=_late_release, daemon=True)
            releaser.start()
            with (
                mock.patch.dict(os.environ, {"TYPESAFE_API_KEY": "placeholder-key"}),
                mock.patch("jev_finder.tui.app.run_live_search", side_effect=_delayed_cv2_error),
            ):
                rc = app.run()
            releaser.join(timeout=5.0)
            self.assertEqual(rc, 1)
            self.assertFalse(app._live_running)
            cur = app._current_payload()
            self.assertEqual(cur.status, "failed")
            self.assertEqual(cur.epistemic_status, "failed")
            self.assertEqual(cur.exit_code, 1)

    def test_launch_live_export_returns_payload_exit_code_on_failure_and_no_match(self):
        with TemporaryDirectory() as td:
            tmp = Path(td)
            board_path = tmp / "board.png"
            Image.new("RGB", (120, 80), (30, 50, 90)).save(board_path)
            board_rgba = Image.new("RGBA", (120, 80), (30, 50, 90, 255))

            failed_res = {
                "mode": "find",
                "status": "failed",
                "decision": "timeout",
                "error": "upstream timeout",
                "box_xywh": None,
                "model": "jev-1.16.0",
                "search_ms": 210.0,
            }
            no_match_res = {
                "mode": "find",
                "status": "uncertain",
                "decision": "no_verified_match",
                "box_xywh": None,
                "model": "jev-1.16.0",
                "search_ms": 180.0,
            }
            failed_payload = tui_engine.payload_from_live_result(failed_res, board_rgba, mode="find")
            no_match_payload = tui_engine.payload_from_live_result(no_match_res, board_rgba, mode="find")

            with (
                mock.patch.dict(os.environ, {"TYPESAFE_API_KEY": "placeholder-key"}),
                mock.patch.object(launch, "run_live_search", return_value=(failed_payload, failed_res)),
            ):
                rc_fail = launch.main(
                    [
                        str(board_path),
                        "--live",
                        "--find",
                        "red star",
                        "--export",
                        str(tmp / "failed.png"),
                        "--headless",
                        "--no-audio",
                    ]
                )
            self.assertEqual(rc_fail, 1)

            with (
                mock.patch.dict(os.environ, {"TYPESAFE_API_KEY": "placeholder-key"}),
                mock.patch.object(launch, "run_live_search", return_value=(no_match_payload, no_match_res)),
            ):
                rc_miss = launch.main(
                    [
                        str(board_path),
                        "--live",
                        "--find",
                        "red star",
                        "--export",
                        str(tmp / "miss.png"),
                        "--headless",
                        "--no-audio",
                    ]
                )
            self.assertEqual(rc_miss, 2)

    def test_historical_verified_rank_and_failed_find_with_box_never_render_locked(self):
        board = Image.new("RGBA", (320, 180), (10, 12, 16, 255))
        app = LauncherApp(
            AppConfig(
                initial_scene="title",
                renderer="console",
                muted=True,
                allow_youtube=False,
                headless=True,
            )
        )
        comp = HDCompositor(1280, 720)

        # 1. Historical verified_rank carrying fabricated hidden=0.0 / causal_drop=0.86
        hist_rank = {
            "mode": "rank",
            "status": "found",
            "decision": "verified_rank",
            "model": "jev-1.14.0",
            "box_xywh": [40, 50, 24, 30],
            "hidden": 0.0,
            "causal_drop": 0.86,
            "matches": [
                {
                    "box_xywh": [40, 50, 24, 30],
                    "score": 0.86,
                    "hidden": 0.0,
                    "causal_drop": 0.86,
                }
            ],
            "metrics": {"requests": 1, "input_tokens": 2200},
        }
        rank_payload = tui_engine.payload_from_live_result(hist_rank, board, mode="rank")
        self.assertFalse(rank_payload.has_causal_proof)
        self.assertTrue(tui_compositor.is_rank_payload(rank_payload))
        # Even if a caller manually forces has_causal_proof=True on a verified_rank payload,
        # is_rank_payload must still classify it honestly as rank.
        self.assertTrue(
            tui_compositor.is_rank_payload(
                tui_compositor.ScenePayload(
                    scene_kind="rank_hit",
                    title="HIST",
                    decision="verified_rank",
                    has_causal_proof=True,
                )
            )
        )
        rank_console = app._build_console_screen(rank_payload)
        self.assertIn("RANK VERIFIED · EXIT 0", rank_console)
        self.assertIn(" << RANK", rank_console)
        self.assertNotIn("LOCKED", rank_console)
        self.assertNotIn(" << LOCK", rank_console)
        self.assertNotIn("CAUSAL DROP", "\n".join(rank_payload.extra_notes))

        pills: list[str] = []
        brackets: list[str] = []
        texts: list[str] = []
        orig_pill = tui_compositor.draw_pill
        orig_bracket = tui_compositor.draw_cv_bracket_box
        orig_text = tui_compositor.draw_tracked_text

        with (
            mock.patch.object(
                tui_compositor,
                "draw_pill",
                side_effect=lambda img, pos, text, *a, **kw: (pills.append(text), orig_pill(img, pos, text, *a, **kw))[1],
            ),
            mock.patch.object(
                tui_compositor,
                "draw_cv_bracket_box",
                side_effect=lambda img, box, *a, **kw: (
                    brackets.append(str(kw.get("label_top", ""))),
                    orig_bracket(img, box, *a, **kw),
                )[1],
            ),
            mock.patch.object(
                tui_compositor,
                "draw_tracked_text",
                side_effect=lambda draw, pos, text, *a, **kw: (
                    texts.append(text),
                    orig_text(draw, pos, text, *a, **kw),
                )[1],
            ),
        ):
            comp.render(rank_payload)
        self.assertIn("RANK VERIFIED · EXIT 0", pills)
        self.assertNotIn("LOCKED · EXIT 0", pills)
        self.assertFalse(any("LOCKED" in b for b in brackets), brackets)
        self.assertFalse(any(t.endswith(" LOCK") for t in texts), texts)

        # 2. Failed Find payload retaining a selected box MUST NEVER display << LOCK or LOCKED
        failed_find = {
            "mode": "find",
            "status": "failed",
            "decision": "timeout",
            "error": "request timeout",
            "box_xywh": [40, 50, 24, 30],
            "matches": [{"box_xywh": [40, 50, 24, 30], "score": 0.91}],
            "model": "jev-1.16.0",
        }
        failed_payload = tui_engine.payload_from_live_result(failed_find, board, mode="find")
        self.assertEqual(failed_payload.epistemic_status, "failed")
        self.assertEqual(failed_payload.exit_code, 1)
        self.assertIsNone(failed_payload.selected_box)
        self.assertFalse(any(c.selected for c in failed_payload.candidates))
        failed_console = app._build_console_screen(failed_payload)
        self.assertIn("FAILED · EXIT 1", failed_console)
        self.assertNotIn("<< LOCK", failed_console)
        self.assertNotIn("LOCKED", failed_console)

        # Even if a ScenePayload is manually constructed with failed status + selected=True candidate!
        manual_failed = tui_compositor.ScenePayload(
            scene_kind="rank_hit",
            title="FAILED FIND",
            status="failed",
            epistemic_status="failed",
            decision="error",
            exit_code=1,
            board_image=board,
            selected_box=(40, 50, 24, 30),
            candidates=[
                tui_compositor.CandidateTelemetry(
                    label="CANDIDATE #01",
                    short="TARGET",
                    box_xywh=(40, 50, 24, 30),
                    context_box_xywh=(0, 0, 120, 90),
                    visual_score=0.91,
                    selected=True,
                )
            ],
        )
        manual_console = app._build_console_screen(manual_failed)
        self.assertIn("FAILED · EXIT 1", manual_console)
        self.assertNotIn("<< LOCK", manual_console)
        self.assertNotIn("LOCKED", manual_console)

    def test_old_worker_paused_before_write_publishes_zero_files_when_replacement_fails(self):
        paused_before_write = threading.Event()
        release_old_write = threading.Event()
        orig_write_text = Path.write_text

        with TemporaryDirectory() as td:
            tmp = Path(td)
            board_path = tmp / "board.png"
            shared_out = tmp / "shared_out"
            Image.new("RGB", (160, 120), (30, 50, 70)).save(board_path)

            def _fake_find_anything(board_cv, query, key, **_kw):
                if query == "old_target":
                    return {
                        "mode": "find",
                        "find_query": "old_target",
                        "status": "found",
                        "decision": "causal_verified",
                        "size_wh": [160, 120],
                        "box_xywh": [10, 10, 20, 20],
                        "model": "jev-1.16.0",
                        "search_ms": 150.0,
                        "metrics": {"requests": 1, "input_tokens": 900},
                    }
                raise RuntimeError("replacement search failed")

            def _gated_write_text(path_self: Path, data: str, *args, **kwargs):
                if path_self.parent == shared_out and ".result." in path_self.name:
                    paused_before_write.set()
                    release_old_write.wait(timeout=5.0)
                return orig_write_text(path_self, data, *args, **kwargs)

            app = LauncherApp(
                AppConfig(
                    initial_scene="title",
                    renderer="console",
                    muted=True,
                    allow_youtube=False,
                    headless=True,
                    live_board=board_path,
                    out_dir=shared_out,
                )
            )
            with (
                mock.patch.object(finder, "find_anything", side_effect=_fake_find_anything),
                mock.patch.object(Path, "write_text", autospec=True, side_effect=_gated_write_text),
            ):
                app.trigger_live_search(
                    api_key="placeholder-key",
                    find_query="old_target",
                    interactive_prompt=False,
                )
                old_thread = app._live_thread
                assert old_thread is not None
                self.assertTrue(paused_before_write.wait(timeout=5.0))

                # Replacement search advances generation monotonically and fails.
                app.trigger_live_search(
                    api_key="placeholder-key",
                    find_query="failing_replacement",
                    interactive_prompt=False,
                )
                new_thread = app._live_thread
                assert new_thread is not None
                new_thread.join(timeout=5.0)
                self.assertEqual(app._current_payload().epistemic_status, "failed")
                self.assertEqual(app._live_generation, 2)

                # Release old worker right before writing — it MUST publish ZERO files!
                release_old_write.set()
                old_thread.join(timeout=5.0)

            self.assertFalse((shared_out / "result.json").exists())
            self.assertFalse((shared_out / "replay.html").exists())
            if shared_out.exists():
                self.assertEqual(list(shared_out.iterdir()), [])

    def test_archived_usage_removed_preserves_none_and_title_uses_actual_114_model(self):
        board = Image.new("RGBA", (320, 180), (10, 12, 16, 255))

        # 1. Default tracked 1.14 receipts: Title payload MUST report jev-1.14.0 (never Jev 1.16!)
        default_title = tui_engine.build_title_payload(board)
        self.assertEqual(default_title.model, "jev-1.14.0")
        app = LauncherApp(
            AppConfig(
                initial_scene="title",
                renderer="console",
                muted=True,
                allow_youtube=False,
                headless=True,
            )
        )
        title_console = app._build_console_screen(default_title)
        self.assertIn("JEV-1.14.0", title_console)
        self.assertNotIn("JEV-1.16.0", title_console)

        drawn_title: list[str] = []
        orig_text = tui_compositor.draw_tracked_text
        comp = HDCompositor(1280, 720)
        with mock.patch.object(
            tui_compositor,
            "draw_tracked_text",
            side_effect=lambda draw, pos, text, *a, **kw: (
                drawn_title.append(text),
                orig_text(draw, pos, text, *a, **kw),
            )[1],
        ):
            comp.render(default_title)
        title_drawn_all = "\n".join(drawn_title)
        self.assertIn("TYPESAFE // JEV-1.14.0", title_drawn_all)
        self.assertNotIn("JEV-1.16.0", title_drawn_all)

        # 2. Removing usage from archived auto, pure, absent, and title receipts preserves None!
        auto_no_usage = json.loads((ROOT / "example/auto.json").read_bytes())
        auto_no_usage.pop("metrics", None)
        rank_no_usage = json.loads((ROOT / "example/rank.json").read_bytes())
        rank_no_usage.pop("metrics", None)
        pure_no_usage = json.loads((ROOT / "example/pure.json").read_bytes())
        pure_no_usage.pop("metrics", None)
        absent_no_usage = json.loads((ROOT / "example/absent.json").read_bytes())
        absent_no_usage.pop("calls", None)
        absent_no_usage.pop("metrics", None)

        fake_map = {
            tui_engine.AUTO_JSON: auto_no_usage,
            tui_engine.RANK_JSON: rank_no_usage,
            tui_engine.PURE_JSON: pure_no_usage,
            tui_engine.ABSENT_JSON: absent_no_usage,
        }
        with mock.patch.object(tui_engine, "_load_json", side_effect=lambda p: dict(fake_map[p])):
            auto_p = tui_engine.build_auto_payload(board)
            pure_p = tui_engine.build_pure_erasure_payload(board)
            absent_p = tui_engine.build_absent_veto_payload(board)
            title_p = tui_engine.build_title_payload(board)

        for name, payload in (
            ("auto", auto_p),
            ("pure", pure_p),
            ("absent", absent_p),
            ("title", title_p),
        ):
            with self.subTest(scene=name):
                self.assertIsNone(payload.requests)
                self.assertIsNone(payload.input_tokens)
                self.assertIsNone(payload.cost_usd)
                self.assertEqual(payload.model, "jev-1.14.0")
                console = app._build_console_screen(payload)
                self.assertIn("— req · — tok · $—", console)
                self.assertNotIn("0 tok", console)
                self.assertNotIn("$0.000000", console)
                frame = comp.render(payload)
                self.assertEqual(frame.size, (1280, 720))
        self.assertIsNone(title_p.auto_tokens)
        self.assertIsNone(title_p.auto_cost_usd)
        self.assertIsNone(title_p.rank_tokens)
        self.assertIsNone(title_p.rank_cost_usd)

        # Title frame with unknown usage must not claim hardcoded '1 AI call ($0.00004)'.
        from jev_finder.tui import compositor as comp_mod

        drawn_no_usage: list[str] = []
        with mock.patch.object(
            comp_mod,
            "draw_tracked_text",
            side_effect=lambda draw, pos, text, *a, **kw: (
                drawn_no_usage.append(text),
                orig_text(draw, pos, text, *a, **kw),
            )[1],
        ):
            comp.render(title_p)
        no_usage_txt = "\n".join(drawn_no_usage)
        self.assertNotIn("1 AI call ($0.00004)", no_usage_txt)

    def test_terminal_sparse_causal_neutral_verified_unbounded_headless_exit_and_legacy_cleanup(self):
        """Astra v3 P1-2 & P2: neutral verified without causal proof, unbounded headless exit, clear_pair/screen cleanup."""
        from jev_finder.tui import compositor as comp_mod

        board = Image.new("RGB", (320, 200), (14, 16, 24))
        app = LauncherApp(AppConfig(headless=True, max_frames=1, open_browser=False, muted=True))
        comp = HDCompositor()

        # 1. Sparse causal result (null hidden/drop) and generic verified_find render neutral VERIFIED, never LOCKED / << LOCK!
        for case_name, raw_res in (
            (
                "sparse_causal",
                {
                    "mode": "find",
                    "status": "found",
                    "decision": "causal_verified",
                    "box_xywh": [40, 50, 30, 30],
                    "presence": 0.69,
                    "hidden": None,
                    "causal_drop": None,
                    "matches": [{"box_xywh": [40, 50, 30, 30], "score": 0.69, "hidden": None, "causal_drop": None}],
                },
            ),
            (
                "generic_verified_find",
                {
                    "mode": "find",
                    "status": "found",
                    "decision": "verified_find",
                    "box_xywh": [40, 50, 30, 30],
                    "presence": 0.78,
                    "matches": [{"box_xywh": [40, 50, 30, 30], "score": 0.78}],
                },
            ),
        ):
            with self.subTest(case=case_name):
                payload = tui_engine.payload_from_live_result(raw_res, board, mode="find")
                payload.progress = 1.0
                self.assertFalse(payload.has_causal_proof)
                console = app._build_console_screen(payload)
                self.assertIn("VERIFIED · EXIT 0", console)
                self.assertIn("<< VERIFIED", console)
                self.assertNotIn("LOCKED", console)
                self.assertNotIn("<< LOCK", console)
                drawn_labels: list[str] = []
                orig_text = comp_mod.draw_tracked_text
                orig_pill = comp_mod.draw_pill
                with (
                    mock.patch.object(
                        comp_mod,
                        "draw_tracked_text",
                        side_effect=lambda draw, pos, text, *a, _dl=drawn_labels, _ot=orig_text, **kw: (
                            _dl.append(text),
                            _ot(draw, pos, text, *a, **kw),
                        )[1],
                    ),
                    mock.patch.object(
                        comp_mod,
                        "draw_pill",
                        side_effect=lambda img, pos, text, *a, _dl=drawn_labels, _op=orig_pill, **kw: (
                            _dl.append(text),
                            _op(img, pos, text, *a, **kw),
                        )[1],
                    ),
                ):
                    comp.render(payload)
                rendered = "\n".join(drawn_labels)
                self.assertIn("VERIFIED · EXIT 0", rendered)
                self.assertNotIn("LOCKED", rendered)

        # 2. Default unbounded headless live loop (max_frames=None) exits cleanly once live worker finishes with exit 1!
        from jev_finder.tui import app as tui_app_mod

        unbounded_app = LauncherApp(
            AppConfig(
                headless=True,
                live_mode=True,
                max_frames=None,
                open_browser=False,
                muted=True,
                live_board=ROOT / "assets" / "HZicDELakAAsa1W.jpg",
            )
        )

        def _delayed_cv_error(*_args, **_kwargs):
            import time

            time.sleep(0.15)
            raise cv.error("simulated delayed cv2 failure")

        with (
            mock.patch.dict(os.environ, {"TYPESAFE_API_KEY": "unit-test-unbounded-key"}),
            mock.patch.object(tui_app_mod, "run_live_search", side_effect=_delayed_cv_error) as mock_live,
        ):
            rc = unbounded_app.run()
        mock_live.assert_called_once()
        self.assertEqual(rc, 1)

        # 3. Legacy mode=logo, decision=clear_pair strips fabricated hidden/causal_drop from verified_matches.
        clear_pair_rec = evidence.normalize_evidence(
            {
                "mode": "logo",
                "status": "found",
                "decision": "clear_pair",
                "box_xywh": [10, 20, 30, 40],
                "matches": [{"box_xywh": [10, 20, 30, 40], "score": 0.91, "hidden": 0.0, "causal_drop": 0.91}],
            }
        )
        self.assertEqual(clear_pair_rec["epistemic_status"], "verified")
        self.assertEqual(len(clear_pair_rec["verified_matches"]), 1)
        self.assertIsNone(clear_pair_rec["verified_matches"][0]["hidden"])
        self.assertIsNone(clear_pair_rec["verified_matches"][0]["causal_drop"])

        # 4. Sparse historical rank screen rows strip fabricated hidden/causal_drop in replay.evidence().
        ev_rank = replay.evidence(
            {
                "mode": "rank",
                "status": "found",
                "decision": "verified_rank",
                "box_xywh": [10, 20, 30, 40],
                "screen": [
                    {"box_xywh": [10, 20, 30, 40], "score": 0.88, "hidden": 0.0, "causal_drop": 0.88}
                ],
            }
        )
        self.assertIsNone(ev_rank["screen"][0]["hidden"])
        self.assertIsNone(ev_rank["screen"][0]["causal_drop"])

        # 5. Astra v4 counterexamples: winner-specific max-drop proof, unrelated accepted check, NaN/inf safety,
        # legacy clear_pair non-LOCKED, fallback rank screen cleanup, and ANSI title unknown usage copy.
        # 5a. Two accepted checks refining to same box: highest causal drop (97% / 20% / 77%) wins in narrative!
        two_acc_res = {
            "mode": "pure",
            "status": "found",
            "decision": "causal_verified",
            "box_xywh": [40, 50, 30, 30],
            "presence": 0.97,
            "checks": [
                {"estimate": [40, 50, 30, 30], "score": 0.86, "hidden": 0.31, "causal_drop": 0.55, "accepted": True},
                {"estimate": [40, 50, 30, 30], "score": 0.97, "hidden": 0.20, "causal_drop": 0.77, "accepted": True},
            ],
        }
        p_two = tui_engine.payload_from_live_result(two_acc_res, board, mode="pure")
        self.assertIn("97% -> 20%", p_two.narrative_headline)
        self.assertNotIn("86% -> 31%", p_two.narrative_headline)

        # 5b. Unrelated accepted check for a different box MUST NOT activate LOCKED on sparse winner; NaN/inf must not crash!
        unrelated_res = {
            "mode": "find",
            "status": "found",
            "decision": "verified_find",
            "box_xywh": [40, 50, 30, 30],
            "presence": float("nan"),
            "hidden": float("inf"),
            "checks": [
                {"estimate": [200, 120, 30, 30], "score": 0.95, "hidden": 0.05, "causal_drop": 0.90, "accepted": True},
            ],
        }
        p_unrel = tui_engine.payload_from_live_result(unrelated_res, board, mode="find")
        self.assertFalse(p_unrel.has_causal_proof)
        self.assertNotIn("LOCKED", app._build_console_screen(p_unrel))

        # 5c. Legacy clear_pair live payload is non-causal (never LOCKED) and fallback rank screen clears hidden/drop.
        cp_payload = tui_engine.payload_from_live_result(
            {
                "mode": "logo",
                "status": "found",
                "decision": "clear_pair",
                "box_xywh": [40, 50, 30, 30],
                "presence": 0.91,
                "hidden": 0.0,
                "causal_drop": 0.91,
            },
            board,
            mode="logo",
        )
        self.assertFalse(cp_payload.has_causal_proof)
        self.assertNotIn("LOCKED", app._build_console_screen(cp_payload))

        ev_fb = replay.evidence(
            {
                "mode": "pure",
                "status": "found",
                "box_xywh": [40, 50, 30, 30],
                "fallback_from": {
                    "mode": "rank",
                    "decision": "ambiguous_rank",
                    "screen": [{"box_xywh": [40, 50, 30, 30], "score": 0.80, "hidden": 0.0, "causal_drop": 0.80}],
                },
            }
        )
        self.assertIsNone(ev_fb["screen"][0]["hidden"])
        self.assertIsNone(ev_fb["screen"][0]["causal_drop"])

        # 5d. ANSI title screen omits hardcoded '1 Jev call ($0.00004)' when usage is None.
        title_unknown = tui_engine.ScenePayload(
            scene_kind="title",
            title="TYPESAFE LOGO FINDER",
            requests=None,
            input_tokens=None,
            cost_usd=None,
        )
        ansi_title = app._build_console_screen(title_unknown)
        self.assertNotIn("1 Jev call ($0.00004)", ansi_title)

    def test_canonical_winner_identity_across_solver_evidence_codec_and_tui(self):
        """Astra v5 P1 #1: solver, evidence, codec, and TUI agree on canonical winning check."""
        board_arr = np.full((320, 320, 3), 24, dtype=np.uint8)
        ref_arr = np.full((64, 64, 3), 200, dtype=np.uint8)
        board_pil = Image.new("RGB", (320, 320), (24, 24, 24))
        app = LauncherApp(AppConfig(headless=True, max_frames=1, open_browser=False, muted=True))
        ansi_re = re.compile(r"\x1b\[[0-9;]*m")

        def _make_check(
            score: float,
            hidden: float,
            *,
            coarse: list[int],
            identity_choice: str,
        ) -> dict[str, object]:
            return {
                "box_xywh": [92, 92, 128, 128],
                "coarse": list(coarse),
                "proposal": [124, 124, 64, 64],
                "estimate": [124, 124, 64, 64],
                "score": score,
                "hidden": hidden,
                "causal_drop": round(score - hidden, 4),
                "overlap": 0.85,
                "support": 2,
                "accepted": True,
                "identity_choice": identity_choice,
            }

        def _run_search(checks_factory):
            with (
                mock.patch.object(pyramid, "frontier", return_value=([(0, 0, 320, 320)], [])),
                mock.patch.object(
                    pyramid,
                    "locate",
                    return_value={
                        "box_xywh": [0, 0, 320, 320],
                        "score": 0.9,
                        "proposal": [124, 124, 64, 64],
                    },
                ),
                mock.patch.object(pyramid, "cluster", return_value=[((124, 124, 64, 64), 2)]),
                mock.patch.object(pyramid, "verify", side_effect=lambda *_a, **_kw: checks_factory()),
            ):
                return pyramid.search(object(), board_arr, ref_arr)

        # (a) 86/31/55 first vs 97/20/77 second -> solver returns 97/20/77 with winner=True.
        res_a = _run_search(
            lambda: [
                _make_check(0.86, 0.31, coarse=[110, 110, 60, 60], identity_choice="loser_86"),
                _make_check(0.97, 0.20, coarse=[120, 120, 64, 64], identity_choice="winner_97"),
            ]
        )
        self.assertEqual(res_a["box_xywh"], [124, 124, 64, 64])
        self.assertAlmostEqual(res_a["presence"], 0.97, places=6)
        self.assertAlmostEqual(res_a["hidden"], 0.20, places=6)
        self.assertAlmostEqual(res_a["causal_drop"], 0.77, places=4)
        self.assertIsNot(res_a["checks"][0].get("winner"), True)
        self.assertIs(res_a["checks"][1].get("winner"), True)
        norm_a = evidence.normalize_evidence(res_a)
        self.assertEqual(norm_a["identity_choice"], "winner_97")
        self.assertIs(norm_a["checks"][1].get("winner"), True)
        self.assertNotIn("winner", norm_a["checks"][0])

        # (b) Higher visible-score loser 98/31/67 vs higher-drop winner 97/20/77.
        res_b = _run_search(
            lambda: [
                _make_check(0.98, 0.31, coarse=[110, 110, 60, 60], identity_choice="loser_98"),
                _make_check(0.97, 0.20, coarse=[120, 120, 64, 64], identity_choice="winner_97"),
            ]
        )
        self.assertAlmostEqual(res_b["presence"], 0.97, places=6)
        self.assertAlmostEqual(res_b["hidden"], 0.20, places=6)
        self.assertAlmostEqual(res_b["causal_drop"], 0.77, places=4)
        self.assertIs(res_b["checks"][1].get("winner"), True)
        self.assertIsNot(res_b["checks"][0].get("winner"), True)

        legacy_b = {
            **res_b,
            "checks": [{k: v for k, v in c.items() if k != "winner"} for c in res_b["checks"]],
        }
        for label, payload_src in (("stamped", res_b), ("legacy", legacy_b)):
            with self.subTest(case="loser_98_vs_winner_97", variant=label):
                matches_b = hunt_codec.normalize_matches(payload_src)
                self.assertEqual(len(matches_b), 1)
                self.assertAlmostEqual(matches_b[0]["score"], 0.97, places=6)
                self.assertAlmostEqual(matches_b[0]["hidden"], 0.20, places=6)
                self.assertAlmostEqual(matches_b[0]["causal_drop"], 0.77, places=4)
                self.assertEqual(matches_b[0]["identity_choice"], "winner_97")

                tui_payload = tui_engine.payload_from_live_result(payload_src, board_pil, mode="pure")
                self.assertIn("97% -> 20%", tui_payload.narrative_headline)
                self.assertNotIn("98% -> 31%", tui_payload.narrative_headline)
                self.assertEqual(tui_payload.candidates[0].short, "TARGET")
                self.assertTrue(tui_payload.candidates[0].selected)
                self.assertAlmostEqual(tui_payload.candidates[0].visual_score, 0.97, places=6)
                self.assertFalse(tui_payload.candidates[1].selected)

                plain_console = ansi_re.sub("", app._build_console_screen(tui_payload))
                self.assertIn("97% -> 20%", plain_console)
                target_lines = [
                    ln
                    for ln in plain_console.splitlines()
                    if "TARGET" in ln and "TARGET BOX" not in ln
                ]
                lock_lines = [ln for ln in plain_console.splitlines() if "<< LOCK" in ln]
                self.assertEqual(len(target_lines), 1, target_lines)
                self.assertEqual(lock_lines, target_lines)
                self.assertIn("97% (0.97)", target_lines[0])
                self.assertIn("<< LOCK", target_lines[0])
                self.assertNotIn("98%", target_lines[0])

        # (c) Equal-drop ties: 0.875/0.125 vs 1.0/0.25 AND 0.8/0.1 vs 0.9/0.2.
        for tie_name, loser_pair, winner_pair, exp_drop in (
            ("exact_binary_075", (0.875, 0.125), (1.0, 0.25), 0.75),
            ("float_rounding_070", (0.8, 0.1), (0.9, 0.2), 0.7),
        ):
            with self.subTest(tie=tie_name):
                res_tie = _run_search(
                    lambda lp=loser_pair, wp=winner_pair: [
                        _make_check(lp[0], lp[1], coarse=[110, 110, 60, 60], identity_choice="tie_loser"),
                        _make_check(wp[0], wp[1], coarse=[120, 120, 64, 64], identity_choice="tie_winner"),
                    ]
                )
                self.assertAlmostEqual(res_tie["presence"], winner_pair[0], places=6)
                self.assertAlmostEqual(res_tie["hidden"], winner_pair[1], places=6)
                self.assertAlmostEqual(res_tie["causal_drop"], exp_drop, places=4)
                self.assertIs(res_tie["checks"][1].get("winner"), True)
                self.assertIsNot(res_tie["checks"][0].get("winner"), True)

                legacy_tie = {
                    **res_tie,
                    "checks": [{k: v for k, v in c.items() if k != "winner"} for c in res_tie["checks"]],
                }
                for variant_name, variant_res in (("stamped", res_tie), ("legacy", legacy_tie)):
                    with self.subTest(tie=tie_name, variant=variant_name):
                        norm_tie = evidence.normalize_evidence(variant_res)
                        self.assertEqual(norm_tie["identity_choice"], "tie_winner")

                        # Also verify codec lookup when top-level hidden is absent.
                        sparse_variant = {k: v for k, v in variant_res.items() if k != "hidden"}
                        m_tie = hunt_codec.normalize_matches(sparse_variant)
                        self.assertEqual(len(m_tie), 1)
                        self.assertAlmostEqual(m_tie[0]["score"], winner_pair[0], places=6)
                        self.assertAlmostEqual(m_tie[0]["hidden"], winner_pair[1], places=6)
                        self.assertAlmostEqual(m_tie[0]["causal_drop"], exp_drop, places=4)
                        self.assertEqual(m_tie[0]["identity_choice"], "tie_winner")

                        p_tie = tui_engine.payload_from_live_result(sparse_variant, board_pil, mode="pure")
                        exp_head = f"{round(winner_pair[0] * 100)}% -> {round(winner_pair[1] * 100)}%"
                        self.assertIn(exp_head, p_tie.narrative_headline)
                        self.assertEqual(p_tie.candidates[0].short, "TARGET")
                        self.assertTrue(p_tie.candidates[0].selected)
                        self.assertAlmostEqual(p_tie.candidates[0].visual_score, winner_pair[0], places=6)

    def test_v6_sparse_winner_identity_and_multicategory_same_box_primary(self):
        """Astra v6 P1 #1: resolve winner identity before proof recovery, and preserve primary batch-match identity."""
        from jev_finder.tui import hunt_codec

        board_pil = Image.new("RGB", (256, 256), (14, 16, 24))
        app = LauncherApp(AppConfig(headless=True, max_frames=1, open_browser=False, muted=True))
        ansi_re = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
        target_box = [124, 124, 64, 64]

        # 1. Sparse winner (97 / None / 77) alongside same-box loser (98 / 31 / 67):
        #    MUST NEVER steal loser's hidden=0.31 or give TARGET << LOCK to 98%!
        for stamped_winner in (True, False):
            for top_hidden in (None, 0.20):
                with self.subTest(stamped_winner=stamped_winner, top_hidden=top_hidden):
                    winner_ck: dict[str, object] = {
                        "box_xywh": [88, 88, 128, 128],
                        "coarse": [120, 120, 64, 64],
                        "proposal": target_box,
                        "estimate": target_box,
                        "score": 0.97,
                        "hidden": None,
                        "causal_drop": 0.77,
                        "overlap": 0.90,
                        "accepted": True,
                        "identity_choice": "winner_97_sparse",
                    }
                    if stamped_winner:
                        winner_ck["winner"] = True
                    res: dict[str, object] = {
                        "mode": "pure",
                        "status": "found",
                        "decision": "causal_verified",
                        "box_xywh": target_box,
                        "presence": 0.97,
                        "hidden": top_hidden,
                        "causal_drop": 0.77,
                        "checks": [
                            {
                                "box_xywh": [80, 80, 120, 120],
                                "coarse": [110, 110, 60, 60],
                                "proposal": target_box,
                                "estimate": target_box,
                                "score": 0.98,
                                "hidden": 0.31,
                                "causal_drop": 0.67,
                                "overlap": 0.72,
                                "accepted": True,
                                "identity_choice": "loser_98",
                            },
                            winner_ck,
                        ],
                    }

                    norm = evidence.normalize_evidence(res)
                    self.assertEqual(norm["identity_choice"], "winner_97_sparse")

                    codec_matches = hunt_codec.normalize_matches(res)
                    self.assertEqual(len(codec_matches), 1)
                    self.assertAlmostEqual(codec_matches[0]["score"], 0.97, places=6)
                    self.assertAlmostEqual(codec_matches[0]["hidden"], 0.20, places=4)
                    self.assertAlmostEqual(codec_matches[0]["causal_drop"], 0.77, places=4)
                    self.assertEqual(codec_matches[0]["identity_choice"], "winner_97_sparse")

                    payload = tui_engine.payload_from_live_result(res, board_pil, mode="pure")
                    self.assertNotIn("97% -> 31%", payload.narrative_headline)
                    self.assertEqual(payload.candidates[0].short, "TARGET")
                    self.assertTrue(payload.candidates[0].selected)
                    self.assertAlmostEqual(payload.candidates[0].visual_score, 0.97, places=6)
                    self.assertFalse(payload.candidates[1].selected)

                    plain = ansi_re.sub("", app._build_console_screen(payload))
                    self.assertNotIn("97% -> 31%", plain)
                    target_lines = [
                        ln for ln in plain.splitlines() if "TARGET" in ln and "TARGET BOX" not in ln
                    ]
                    self.assertEqual(len(target_lines), 1, target_lines)
                    self.assertIn("97% (0.97)", target_lines[0])
                    self.assertNotIn("98%", target_lines[0])
                    if top_hidden is None:
                        self.assertFalse(payload.has_causal_proof)
                        self.assertIn("<< VERIFIED", target_lines[0])
                        self.assertNotIn("<< LOCK", plain)
                    else:
                        self.assertTrue(payload.has_causal_proof)
                        self.assertIn("97% -> 20%", plain)
                        self.assertIn("<< LOCK", target_lines[0])

        # 2. Multi-category batch with two categories matching the SAME box [124,124,64,64]:
        #    primary cat 0 (97/20/77) vs secondary cat 1 (98/31/67) MUST lock 97%, NEVER 98%!
        batch_res = {
            "mode": "find",
            "find_query": "alpha, beta",
            "find_all": True,
            "status": "found",
            "decision": "causal_verified_batch",
            "box_xywh": target_box,
            "presence": 0.97,
            "hidden": 0.20,
            "causal_drop": 0.77,
            "match_count": 2,
            "total_count": 2,
            "matches": [
                {
                    "box_xywh": target_box,
                    "score": 0.97,
                    "hidden": 0.20,
                    "causal_drop": 0.77,
                    "category": "alpha",
                    "category_index": 0,
                    "category_rank": 1,
                    "identity_choice": "exact_alpha",
                },
                {
                    "box_xywh": target_box,
                    "score": 0.98,
                    "hidden": 0.31,
                    "causal_drop": 0.67,
                    "category": "beta",
                    "category_index": 1,
                    "category_rank": 1,
                    "identity_choice": "exact_beta",
                },
            ],
        }
        norm_batch = evidence.normalize_evidence(batch_res)
        self.assertEqual(norm_batch["identity_choice"], "exact_alpha")

        batch_payload = tui_engine.payload_from_live_result(batch_res, board_pil, mode="find")
        self.assertTrue(batch_payload.has_causal_proof)
        self.assertEqual(batch_payload.candidates[0].short, "TARGET")
        self.assertTrue(batch_payload.candidates[0].selected)
        self.assertAlmostEqual(batch_payload.candidates[0].visual_score, 0.97, places=6)
        self.assertFalse(batch_payload.candidates[1].selected)
        plain_batch = ansi_re.sub("", app._build_console_screen(batch_payload))
        target_batch = [
            ln for ln in plain_batch.splitlines() if "TARGET" in ln and "TARGET BOX" not in ln
        ]
        self.assertEqual(len(target_batch), 1, target_batch)
        self.assertIn("97% (0.97)", target_batch[0])
        self.assertIn("<< LOCK", target_batch[0])
        self.assertNotIn("98%", target_batch[0])
