"""Offline end-to-end tests for reference-free --find / find_anything search."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2 as cv
import numpy as np

import finder
import jev
import pyramid
import replay
from scripts import check_repo_hygiene as hygiene


def _norm_box(left, top, right, bottom):
    return {"left": left, "top": top, "right": right, "bottom": bottom}


def _find_red_striped_target(pixels_bgr):
    """Deterministic stand-in detector for a bright red-and-white striped tiny target."""
    b, g, r = cv.split(pixels_bgr)
    red_mask = ((r > 190) & (g < 80) & (b < 80)).astype(np.uint8)
    nz = cv.findNonZero(red_mask)
    if nz is None:
        return None
    x, y, w, h = cv.boundingRect(nz)
    if w < 3 or h < 3:
        return None
    ph, pw = pixels_bgr.shape[:2]
    return _norm_box(x / pw, y / ph, (x + w) / pw, (y + h) / ph)


class FindAnythingTests(unittest.TestCase):
    def setUp(self):
        # Crowded 1000x760 synthetic scene with colorful background clutter + tiny Waldo figure.
        rng = np.random.default_rng(7)
        self.scene = np.full((760, 1000, 3), (45, 52, 60), dtype=np.uint8)
        for _ in range(180):
            cx = int(rng.integers(20, 980))
            cy = int(rng.integers(20, 740))
            rad = int(rng.integers(6, 18))
            col = (
                int(rng.integers(70, 210)),
                int(rng.integers(90, 220)),
                int(rng.integers(30, 140)),
            )
            cv.circle(self.scene, (cx, cy), rad, col, -1)

        # Tiny 24x36 "Waldo" red-and-white striped target at (710, 480).
        self.target_box = [710, 480, 24, 36]
        tx, ty, tw, th = self.target_box
        self.scene[ty : ty + th, tx : tx + tw] = (245, 245, 245)
        for dy in range(0, th, 6):
            self.scene[ty + dy : ty + min(th, dy + 3), tx : tx + tw] = (25, 25, 235)

        ask_patch = patch.object(finder.Jev, "ask")
        self.ask = ask_patch.start()
        self.addCleanup(ask_patch.stop)

    def _validate_wire_contract(self, state, questions, assets):
        # Reference-free mode must NEVER send a reference logo image in state.
        self.assertNotIn("reference", state)
        self.assertNotIn(pyramid.REF, assets)
        self.assertIn("target", state)
        parts = jev.multipart(state, questions, assets)
        self.assertEqual(parts[0][0], "request")
        for img in assets.values():
            mime, w, h = jev.validate_image_bytes(img.data)
            self.assertEqual(mime, "image/jpeg")
            self.assertGreaterEqual(min(w, h), 280)
            self.assertLessEqual(max(w, h), 1568)

    def test_waldo_tiny_target_locks_with_zoom_refine_and_causal_proof(self):
        query = "Waldo in a red-and-white striped shirt"
        saw_show_and_hide = []

        def mock_jev(state, questions, assets):
            self._validate_wire_contract(state, questions, assets)
            self.assertEqual(state["target"], query)
            answers = {}
            if "tile" in state:
                raw = assets[state["tile"]].data
                pixels = cv.imdecode(np.frombuffer(raw, np.uint8), cv.IMREAD_COLOR)
                detected = _find_red_striped_target(pixels)
                if detected is not None:
                    answers["present"] = {"noul": 0.84}
                    answers["locate"] = {"box": detected, "confidence": 0.88}
                else:
                    answers["present"] = {"noul": 0.04}
                    answers["locate"] = {
                        "box": _norm_box(0.1, 0.1, 0.2, 0.2),
                        "confidence": 0.12,
                    }
                return {"answers": answers}

            for qid, q in questions.items():
                if qid.startswith("present"):
                    tag = q["instructions"]["crop"]
                    pixels = cv.imdecode(
                        np.frombuffer(assets[tag].data, np.uint8), cv.IMREAD_COLOR
                    )
                    hit = _find_red_striped_target(pixels) is not None
                    answers[qid] = {"noul": 0.89 if hit else 0.05}
                elif qid.startswith("box"):
                    inst = q["instructions"]
                    tag = inst.get("crop") or inst.get("closeup")
                    pixels = cv.imdecode(
                        np.frombuffer(assets[tag].data, np.uint8), cv.IMREAD_COLOR
                    )
                    detected = _find_red_striped_target(pixels) or _norm_box(
                        0.4, 0.4, 0.6, 0.6
                    )
                    answers[qid] = {"box": detected, "confidence": 0.93}
                elif qid.startswith("show"):
                    tag = q["instructions"]["closeup"]
                    pixels = cv.imdecode(
                        np.frombuffer(assets[tag].data, np.uint8), cv.IMREAD_COLOR
                    )
                    hit = _find_red_striped_target(pixels) is not None
                    answers[qid] = {"noul": 0.91 if hit else 0.06}
                    saw_show_and_hide.append(("show", hit))
                elif qid.startswith("hide"):
                    tag = q["instructions"]["closeup"]
                    pixels = cv.imdecode(
                        np.frombuffer(assets[tag].data, np.uint8), cv.IMREAD_COLOR
                    )
                    hit = _find_red_striped_target(pixels) is not None
                    answers[qid] = {"noul": 0.88 if hit else 0.06}
                    saw_show_and_hide.append(("hide", hit))
            return {"answers": answers}

        self.ask.side_effect = mock_jev

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            scene_path = root / "crowded_scene.jpg"
            key_path = root / "key.txt"
            out_dir = root / "out"
            json_path = root / "waldo.json"
            cv.imwrite(str(scene_path), self.scene)
            key_path.write_text("mock-key\n", encoding="utf-8")

            with patch("builtins.print"):
                finder.main(
                    [
                        str(scene_path),
                        "--find",
                        query,
                        "--key-file",
                        str(key_path),
                        "--out",
                        str(out_dir),
                        "--json",
                        str(json_path),
                        "--replay",
                    ]
                )

            result = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(result["mode"], "find")
            self.assertEqual(result["requested_mode"], "find")
            self.assertEqual(result["find_query"], query)
            self.assertEqual(result["status"], "found")
            self.assertEqual(result["decision"], "causal_verified")
            self.assertIsNotNone(result["box_xywh"])
            self.assertGreaterEqual(
                pyramid.iou(result["box_xywh"], self.target_box), 0.75
            )
            self.assertAlmostEqual(result["presence"], 0.91)
            self.assertAlmostEqual(result["causal_drop"], 0.85)
            self.assertEqual(result["metrics"]["waves"], 3)
            self.assertTrue(any(k == "show" and v for k, v in saw_show_and_hide))
            self.assertTrue(any(k == "hide" and not v for k, v in saw_show_and_hide))

            # Validate full schema compatibility with check_repo_hygiene.
            findings = []
            hygiene._validate_run_dict(result, "example/waldo.json", findings)
            self.assertEqual(findings, [])

            # Validate generated replay.html works cleanly with reference=None.
            replay_html = (out_dir / "replay.html").read_text(encoding="utf-8")
            self.assertIn("default-src 'none'", replay_html)
            self.assertIn("data:image/png;base64,", replay_html)
            self.assertEqual(replay_html.count("</script>"), 1)
            self.assertIn(query, replay_html)

    def test_absent_target_abstains_cleanly_on_low_coarse_noul(self):
        def absent_jev(state, questions, assets):
            self._validate_wire_contract(state, questions, assets)
            return {
                "answers": {
                    "present": {"noul": 0.08},
                    "locate": {
                        "box": _norm_box(0.2, 0.2, 0.4, 0.4),
                        "confidence": 0.2,
                    },
                }
            }

        self.ask.side_effect = absent_jev

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            scene_path = root / "scene.png"
            key_path = root / "key.txt"
            json_path = root / "absent.json"
            cv.imwrite(str(scene_path), self.scene)
            key_path.write_text("mock-key\n", encoding="utf-8")

            with patch("builtins.print"), self.assertRaises(SystemExit) as ctx:
                finder.main(
                    [
                        str(scene_path),
                        "--find",
                        "a golden submarine",
                        "--key-file",
                        str(key_path),
                        "--out",
                        str(root / "out"),
                        "--json",
                        str(json_path),
                    ]
                )
            self.assertEqual(ctx.exception.code, 2)
            result = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(result["status"], "uncertain")
            self.assertEqual(result["decision"], "no_coarse_match")
            self.assertIsNone(result["box_xywh"])
            self.assertEqual(result["metrics"]["waves"], 1)
            self.assertEqual(result["refinements"], [])
            self.assertEqual(result["checks"], [])

    def test_causal_veto_rejects_candidate_when_masking_does_not_drop_noul(self):
        def stubborn_jev(state, questions, assets):
            self._validate_wire_contract(state, questions, assets)
            if "tile" in state:
                return {
                    "answers": {
                        "present": {"noul": 0.78},
                        "locate": {
                            "box": _norm_box(0.4, 0.4, 0.55, 0.55),
                            "confidence": 0.8,
                        },
                    }
                }
            answers = {}
            for qid in questions:
                if qid.startswith("present"):
                    answers[qid] = {"noul": 0.75}
                elif qid.startswith("box"):
                    answers[qid] = {
                        "box": _norm_box(0.35, 0.35, 0.65, 0.65),
                        "confidence": 0.85,
                    }
                elif qid.startswith("show"):
                    answers[qid] = {"noul": 0.72}
                elif qid.startswith("hide"):
                    # Masking the predicted box fails to drop Noul -> causal veto!
                    answers[qid] = {"noul": 0.70}
            return {"answers": answers}

        self.ask.side_effect = stubborn_jev
        small_scene = self.scene[:360, :360]
        result = finder.find_anything(small_scene, "a phantom beacon", "mock-key")
        self.assertEqual(result["status"], "uncertain")
        self.assertEqual(result["decision"], "causal_veto")
        self.assertIsNone(result["box_xywh"])
        self.assertIsNone(result["presence"])
        self.assertAlmostEqual(result["peak_visible"], 0.72)
        self.assertEqual(len(result["checks"]), 1)
        self.assertFalse(result["checks"][0]["accepted"])
        self.assertAlmostEqual(result["checks"][0]["causal_drop"], 0.02)

    def test_verify_query_paints_candidate_box_neutral_in_hide_control(self):
        board = np.full((360, 360, 3), (20, 40, 220), dtype=np.uint8)
        seen_views = {}

        def capture(state, questions, assets):
            self._validate_wire_contract(state, questions, assets)
            for tag in ("img-view-0", "img-hide-0"):
                seen_views[tag] = cv.imdecode(
                    np.frombuffer(assets[tag].data, np.uint8), cv.IMREAD_COLOR
                )
            return {
                "answers": {
                    "show0": {"noul": 0.91},
                    "hide0": {"noul": 0.06},
                    "box0": {"box": _norm_box(0.28, 0.28, 0.72, 0.72)},
                }
            }

        self.ask.side_effect = capture
        checks = pyramid.verify_query(
            finder.Jev("mock-key"), board, "bright target", [((140, 140, 80, 80), 1)]
        )
        self.assertTrue(checks[0]["accepted"])
        center_show = seen_views["img-view-0"][224, 224]
        center_hide = seen_views["img-hide-0"][224, 224]
        # Unmasked view keeps red BGR (~20, 40, 220); hide control is painted neutral ~128 gray.
        self.assertGreater(int(center_show[2]) - int(center_show[0]), 120)
        self.assertLess(abs(int(center_hide[0]) - pyramid.NEUTRAL_MASK_VALUE), 8)
        self.assertLess(abs(int(center_hide[1]) - pyramid.NEUTRAL_MASK_VALUE), 8)
        self.assertLess(abs(int(center_hide[2]) - pyramid.NEUTRAL_MASK_VALUE), 8)

    def test_multiple_distinct_causal_hits_abstain_as_ambiguous(self):
        # Two separated boxes on a 500x500 board both pass show->hide deletion.
        board = np.zeros((500, 500, 3), dtype=np.uint8)

        def two_hits(state, questions, assets):
            self._validate_wire_contract(state, questions, assets)
            if "tile" in state:
                return {
                    "answers": {
                        "present": {"noul": 0.9},
                        "locate": {
                            "box": _norm_box(0.1, 0.1, 0.25, 0.25),
                            "confidence": 0.9,
                        },
                    }
                }
            answers = {}
            for qid in questions:
                if qid.startswith("present"):
                    answers[qid] = {"noul": 0.9}
                elif qid.startswith("box"):
                    answers[qid] = {"box": _norm_box(0.35, 0.35, 0.65, 0.65)}
                elif qid.startswith("show"):
                    answers[qid] = {"noul": 0.9}
                elif qid.startswith("hide"):
                    answers[qid] = {"noul": 0.05}
            return {"answers": answers}

        self.ask.side_effect = two_hits
        result = finder.find_anything(board, "duplicate red icons", "mock-key")
        self.assertEqual(result["status"], "uncertain")
        self.assertEqual(result["decision"], "ambiguous_match")
        self.assertIsNone(result["box_xywh"])

    def test_causal_veto_rejects_weak_drop_even_below_half(self):
        def weak_drop_jev(state, questions, assets):
            self._validate_wire_contract(state, questions, assets)
            if "tile" in state:
                return {
                    "answers": {
                        "present": {"noul": 0.6},
                        "locate": {"box": _norm_box(0.4, 0.4, 0.6, 0.6)},
                    }
                }
            answers = {}
            for qid in questions:
                if qid.startswith("present"):
                    answers[qid] = {"noul": 0.58}
                elif qid.startswith("box"):
                    answers[qid] = {"box": _norm_box(0.35, 0.35, 0.65, 0.65)}
                elif qid.startswith("show"):
                    answers[qid] = {"noul": 0.56}
                elif qid.startswith("hide"):
                    answers[qid] = {"noul": 0.44}
            return {"answers": answers}

        self.ask.side_effect = weak_drop_jev
        result = finder.find_anything(self.scene[:400, :400], "weak hint", "mock-key")
        self.assertEqual(result["status"], "uncertain")
        self.assertEqual(result["decision"], "causal_veto")
        self.assertIsNone(result["box_xywh"])

    def test_huge_board_uses_hierarchical_frontier_beam_pruning(self):
        big_board = np.zeros((2160, 3840, 3), dtype=np.uint8)

        def beam_jev(state, questions, assets):
            self._validate_wire_contract(state, questions, assets)
            self.assertLessEqual(len(questions), 8)
            return {"answers": {q: {"noul": 0.65} for q in questions}}

        self.ask.side_effect = beam_jev
        tiles, levels = pyramid.frontier_query(
            finder.Jev("mock-key"), big_board, "tiny red figure"
        )
        self.assertGreater(len(levels), 0)
        self.assertTrue(1 <= len(tiles) <= pyramid.MAX_TILES)
        for x, y, w, h in tiles:
            self.assertTrue(0 <= x < x + w <= 3840 and 0 <= y < y + h <= 2160)

    def test_replay_renders_valid_csp_html_without_reference_image(self):
        xss_query = "</script><img src=x onerror=alert(1)> Waldo"
        report = {
            "mode": "find",
            "requested_mode": "find",
            "find_query": xss_query,
            "status": "found",
            "decision": "causal_verified",
            "size_wh": [1000, 760],
            "box_xywh": self.target_box,
            "center_xy": [722, 498],
            "presence": 0.91,
            "causal_drop": 0.85,
            "regions": [
                {
                    "box_xywh": [500, 380, 500, 380],
                    "score": 0.84,
                    "proposal": self.target_box,
                }
            ],
            "checks": [
                {
                    "box_xywh": [680, 450, 84, 84],
                    "coarse": self.target_box,
                    "proposal": self.target_box,
                    "estimate": self.target_box,
                    "score": 0.91,
                    "hidden": 0.06,
                    "overlap": 0.95,
                    "accepted": True,
                }
            ],
            "metrics": {
                "requests": 6,
                "input_tokens": 12400,
                "upload_bytes": 180000,
                "waves": 3,
            },
            "model": "jev-1.14.0",
            "search_ms": 912.4,
        }
        with tempfile.TemporaryDirectory() as td:
            scene_path = Path(td) / "scene.png"
            cv.imwrite(str(scene_path), self.scene)
            html = replay.render(scene_path, None, report)
        self.assertIn("default-src 'none'", html)
        self.assertIn("data:image/png;base64,", html)
        self.assertEqual(html.count("</script>"), 1)
        data, _ = json.JSONDecoder().raw_decode(html.split("const data=", 1)[1])
        self.assertEqual(data["find_query"], xss_query)
        self.assertEqual(data["causal_drop"], 0.85)
        self.assertEqual(data["box_xywh"], self.target_box)

    def test_validation_rejects_missing_target_or_conflicting_find_options(self):
        for kwargs in (
            {"reference": None, "find_query": None},
            {"reference": self.scene[:40, :40], "find_query": "Waldo"},
            {"reference": None, "find_query": "   "},
            {"reference": None, "find_query": "x" * 257},
            {"reference": None, "find_query": "Waldo", "key": None},
            {"reference": None, "find_query": "Waldo", "mode": "rank"},
            {"reference": None, "find_query": "Waldo", "mode": "auto"},
            {"reference": None, "find_query": "Waldo", "where": "left half"},
            {"reference": None, "find_query": "Waldo", "screen": 8},
            {"reference": None, "find_query": "Waldo", "quarter_turns": True},
            {"reference": None, "find_query": "Waldo", "any_angle": True},
            {"reference": self.scene[:40, :40], "mode": "find"},
        ):
            call = {"key": "mock-key", **kwargs}
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                finder.find(self.scene[:120, :120], **call)
        self.ask.assert_not_called()

    def test_cli_exits_1_when_both_reference_and_find_are_omitted(self):
        with tempfile.TemporaryDirectory() as td:
            scene_path = Path(td) / "scene.png"
            cv.imwrite(str(scene_path), self.scene[:120, :120])
            with patch("sys.stderr"), self.assertRaises(SystemExit) as ctx:
                finder.main([str(scene_path), "--offline"])
            self.assertEqual(ctx.exception.code, 1)
        self.ask.assert_not_called()


if __name__ == "__main__":
    unittest.main()
