"""Offline end-to-end tests for reference-free --find / find_anything search."""

import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2 as cv
import numpy as np

from jev_finder import finder, jev, pyramid, replay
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


def _find_all_red_striped_targets(pixels_bgr):
    """Return exact normalized boxes for every red-and-white striped figure."""
    b, g, r = cv.split(pixels_bgr)
    red_mask = ((r > 190) & (g < 80) & (b < 80)).astype(np.uint8)
    ph, pw = pixels_bgr.shape[:2]
    # Join stripes within one figure, then bound the exact un-dilated red pixels per group.
    ky = max(15, round(ph * 0.04))
    joined = cv.dilate(red_mask, np.ones((ky, 5), np.uint8), iterations=1)
    num, labels = cv.connectedComponents(joined, connectivity=8)
    boxes = []
    for i in range(1, num):
        nz = cv.findNonZero(((labels == i) & (red_mask > 0)).astype(np.uint8))
        if nz is None:
            continue
        x, y, w, h = cv.boundingRect(nz)
        if w >= 6 and h >= 6:
            boxes.append((int(x), int(y), int(w), int(h)))
    boxes.sort(key=lambda t: (t[1], t[0]))
    return [_norm_box(x / pw, y / ph, (x + w) / pw, (y + h) / ph) for x, y, w, h in boxes]


def _draw_striped_figure(canvas, box):
    tx, ty, tw, th = box
    canvas[ty : ty + th, tx : tx + tw] = (245, 245, 245)
    for dy in range(0, th, 6):
        canvas[ty + dy : ty + min(th, dy + 3), tx : tx + tw] = (25, 25, 235)


def _identity_answers(
    questions,
    assets=None,
    *,
    state=None,
    choice="exact_match",
    exact_prob=0.92,
    score=2.9,
    subject_prob=None,
    tight_box=None,
    detect_fn=None,
):
    """Build valid Wave-3 identity answers for id_choice/id_score/id_subject/tight_box."""
    out = {}
    rem = round(max(0.0, 1.0 - exact_prob) / 2.0, 4)
    probs = (
        {"wrong_object": rem, "similar_decoy": rem, "exact_match": exact_prob}
        if choice == "exact_match"
        else {
            "wrong_object": 0.85 if choice == "wrong_object" else 0.05,
            "similar_decoy": 0.85 if choice == "similar_decoy" else 0.05,
            "exact_match": exact_prob,
        }
    )
    ok_identity = choice == "exact_match" and exact_prob >= 0.52 and score >= 2.15
    subj_val = (0.90 if ok_identity else 0.15) if subject_prob is None else subject_prob
    for qid, q in questions.items():
        if qid.startswith("id_choice"):
            out[qid] = {
                "choice": choice,
                "confidence": max(probs.values()),
                "probabilities": probs,
            }
        elif qid.startswith("id_score"):
            out[qid] = {"score": score, "confidence": 0.88}
        elif qid.startswith(("id_subject", "id_literal", "id_pattern")):
            out[qid] = {"noul": subj_val}
        elif qid.startswith("tight_box"):
            box = tight_box
            if box is None and detect_fn is not None and assets is not None:
                tag = q["instructions"].get("specimen") or (
                    (state or {}).get("specimen") or (state or {}).get("closeup")
                )
                px = cv.imdecode(
                    np.frombuffer(assets[tag].data, np.uint8), cv.IMREAD_COLOR
                )
                box = detect_fn(px)
            if box is None:
                # Default neutral fallback that unmaps cleanly or falls back to coarse/midpoint.
                box = _norm_box(0.0, 0.0, 0.01, 0.01)
            out[qid] = {"box": box, "confidence": 0.92}
    return out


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
        if not all(qid.startswith("cat_") for qid in questions):
            self.assertIn("target", state)
        parts = jev.multipart(state, questions, assets)
        self.assertEqual(parts[0][0], "request")
        ref_counts = jev.count_asset_references(state, questions, list(assets))
        for tag, count in ref_counts.items():
            self.assertEqual(count, 1, f"asset {tag} referenced {count} times")
        if any(qid.startswith("hide") for qid in questions):
            # P1 #4: causal deletion controls must never share a request with unmasked views.
            self.assertNotIn("closeup", state)
            self.assertNotIn("specimen", state)
            self.assertNotIn("view", state)
            self.assertFalse(
                any(k.startswith(("img-view-", "img-tight-")) for k in assets),
                f"unmasked asset leaked into isolated hide call: {sorted(assets)}",
            )
            for qid, q in questions.items():
                if qid.startswith("hide"):
                    self.assertNotIn(
                        "ignoring any images",
                        q["instructions"]["question"].lower(),
                    )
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
                    tag = q["instructions"].get("crop") or state["crop"]
                    pixels = cv.imdecode(
                        np.frombuffer(assets[tag].data, np.uint8), cv.IMREAD_COLOR
                    )
                    hit = _find_red_striped_target(pixels) is not None
                    answers[qid] = {"noul": 0.89 if hit else 0.05}
                elif qid.startswith("box"):
                    inst = q["instructions"]
                    tag = (
                        inst.get("crop")
                        or inst.get("closeup")
                        or state.get("crop")
                        or state.get("closeup")
                    )
                    pixels = cv.imdecode(
                        np.frombuffer(assets[tag].data, np.uint8), cv.IMREAD_COLOR
                    )
                    detected = _find_red_striped_target(pixels) or _norm_box(
                        0.4, 0.4, 0.6, 0.6
                    )
                    answers[qid] = {"box": detected, "confidence": 0.93}
                elif qid.startswith("show"):
                    tag = q["instructions"].get("closeup") or state["closeup"]
                    pixels = cv.imdecode(
                        np.frombuffer(assets[tag].data, np.uint8), cv.IMREAD_COLOR
                    )
                    hit = _find_red_striped_target(pixels) is not None
                    answers[qid] = {"noul": 0.91 if hit else 0.06}
                    saw_show_and_hide.append(("show", hit))
                elif qid.startswith("hide"):
                    tag = q["instructions"].get("closeup") or state["closeup"]
                    pixels = cv.imdecode(
                        np.frombuffer(assets[tag].data, np.uint8), cv.IMREAD_COLOR
                    )
                    hit = _find_red_striped_target(pixels) is not None
                    answers[qid] = {"noul": 0.88 if hit else 0.06}
                    saw_show_and_hide.append(("hide", hit))
            answers.update(
                _identity_answers(
                    questions, assets, state=state, detect_fn=_find_red_striped_target
                )
            )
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
            answers.update(_identity_answers(questions))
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
        seen_lock = threading.Lock()

        def capture(state, questions, assets):
            self._validate_wire_contract(state, questions, assets)
            with seen_lock:
                for tag in ("img-view-0", "img-hide-0"):
                    if tag in assets:
                        seen_views[tag] = cv.imdecode(
                            np.frombuffer(assets[tag].data, np.uint8), cv.IMREAD_COLOR
                        )
            if set(questions) == {"hide0"}:
                return {"answers": {"hide0": {"noul": 0.06}}}
            return {
                "answers": {
                    "show0": {"noul": 0.91},
                    "box0": {"box": _norm_box(0.28, 0.28, 0.72, 0.72)},
                    **_identity_answers(questions),
                }
            }

        self.ask.side_effect = capture
        checks = pyramid.verify_query(
            finder.Jev("mock-key"), board, "bright target", [((140, 140, 80, 80), 1)]
        )
        self.assertTrue(checks[0]["accepted"])
        self.assertEqual(set(seen_views), {"img-view-0", "img-hide-0"})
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
            answers.update(_identity_answers(questions))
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
            answers.update(_identity_answers(questions))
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

    def test_strong_causal_deletion_accepts_coarse_box_when_wave3_box_drifts(self):
        # Crowded closeup where Wave 3 box0 drifts onto a bystander (overlap < 0.2),
        # yet masking the coarse box produces overwhelming causal deletion (0.91 -> 0.07).
        board = np.zeros((832, 1248, 3), dtype=np.uint8)
        coarse = (902, 496, 29, 71)

        def drifted_box_jev(state, questions, assets):
            self._validate_wire_contract(state, questions, assets)
            return {
                "answers": {
                    "show0": {"noul": 0.91},
                    "hide0": {"noul": 0.07},
                    "box0": {"box": _norm_box(0.55, 0.04, 0.67, 0.56)},
                    **_identity_answers(questions),
                }
            }

        self.ask.side_effect = drifted_box_jev
        checks = pyramid.verify_query(
            finder.Jev("mock-key"), board, "striped figure", [(coarse, 4)]
        )
        self.assertEqual(len(checks), 1)
        check = checks[0]
        self.assertLess(check["overlap"], 0.2)
        self.assertTrue(check["causal_passed"])
        self.assertTrue(check["accepted"])
        self.assertTrue(check["causal_override"])
        self.assertAlmostEqual(check["causal_drop"], 0.84)
        self.assertEqual(check["estimate"], list(coarse))

        # Guard against trivial full-frame masking: area_frac > 0.60 must NOT override.
        small = np.zeros((100, 100, 3), dtype=np.uint8)
        full_box = (5, 5, 90, 90)
        self.ask.side_effect = lambda s, q, a: {
            "answers": {
                "show0": {"noul": 0.95},
                "hide0": {"noul": 0.02},
                "box0": {"box": _norm_box(0.0, 0.0, 0.04, 0.04)},
                **_identity_answers(q),
            }
        }
        guarded = pyramid.verify_query(
            finder.Jev("mock-key"), small, "giant mask", [(full_box, 1)]
        )
        self.assertTrue(guarded[0]["causal_passed"])
        self.assertFalse(guarded[0]["accepted"])
        self.assertNotIn("estimate", guarded[0])

    def test_moderate_causal_with_drift_recenters_and_reports_overlap_veto(self):
        board = np.zeros((280, 280, 3), dtype=np.uint8)

        def make_mock(succeed_on_recenter):
            verify_calls = {"count": 0}

            def mock_jev(state, questions, assets):
                self._validate_wire_contract(state, questions, assets)
                if "tile" in state:
                    return {
                        "answers": {
                            "present": {"noul": 0.72},
                            "locate": {
                                "box": _norm_box(0.4, 0.4, 0.55, 0.55),
                                "confidence": 0.85,
                            },
                        }
                    }
                answers = {}
                if all(q.startswith("hide") for q in questions):
                    return {"answers": {q: {"noul": 0.24} for q in questions}}
                if any(q.startswith("show") for q in questions):
                    verify_calls["count"] += 1
                    aligned = succeed_on_recenter and verify_calls["count"] >= 2
                    for qid in questions:
                        if qid.startswith("show"):
                            answers[qid] = {"noul": 0.64}
                        elif qid.startswith("box"):
                            # First pass: partial overlap (~0.08 < 0.20); second pass aligns or keeps drifting.
                            answers[qid] = {
                                "box": _norm_box(0.30, 0.30, 0.70, 0.70)
                                if aligned
                                else _norm_box(0.05, 0.05, 0.42, 0.42)
                            }
                    answers.update(_identity_answers(questions))
                    return {"answers": answers}
                for qid in questions:
                    if qid.startswith("present"):
                        answers[qid] = {"noul": 0.7}
                    elif qid.startswith("box"):
                        answers[qid] = {
                            "box": _norm_box(0.35, 0.35, 0.65, 0.65),
                            "confidence": 0.8,
                        }
                return {"answers": answers}

            return mock_jev

        # Case A: recenter retry aligns and verifies on wave 4.
        self.ask.side_effect = make_mock(succeed_on_recenter=True)
        found = finder.find_anything(board, "off-center mark", "mock-key")
        self.assertEqual(found["status"], "found")
        self.assertEqual(found["decision"], "causal_verified")
        self.assertEqual(found["metrics"]["waves"], 4)
        self.assertTrue(any(c.get("recentered") for c in found["checks"]))

        # Case B: recenter retry still fails geometric overlap -> overlap_veto (not causal_veto).
        self.ask.side_effect = make_mock(succeed_on_recenter=False)
        vetoed = finder.find_anything(board, "off-center mark", "mock-key")
        self.assertEqual(vetoed["status"], "uncertain")
        self.assertEqual(vetoed["decision"], "overlap_veto")
        self.assertIsNone(vetoed["box_xywh"])
        self.assertEqual(vetoed["metrics"]["waves"], 4)
        self.assertTrue(any(c.get("recentered") for c in vetoed["checks"]))
        self.assertTrue(all(c["causal_passed"] for c in vetoed["checks"]))

    def test_dominant_causal_hit_beats_weak_decoy_while_close_hits_abstain(self):
        # Leader dominates distinct decoy by >= 0.20 in BOTH show and causal_drop -> accepted.
        leader = {
            "estimate": [100, 100, 24, 30],
            "score": 0.90,
            "hidden": 0.08,
            "causal_drop": 0.82,
        }
        weak_decoy = {
            "estimate": [400, 100, 24, 30],
            "score": 0.60,
            "hidden": 0.04,
            "causal_drop": 0.56,
        }
        self.assertIs(pyramid._select_dominant_hit([leader, weak_decoy]), leader)

        # Close runner-up (+0.13 show, +0.12 drop) -> must abstain as ambiguous.
        close_leader = {
            "estimate": [100, 100, 24, 30],
            "score": 0.85,
            "hidden": 0.07,
            "causal_drop": 0.78,
        }
        close_runner = {
            "estimate": [400, 100, 24, 30],
            "score": 0.72,
            "hidden": 0.06,
            "causal_drop": 0.66,
        }
        self.assertIsNone(pyramid._select_dominant_hit([close_leader, close_runner]))

        # Sufficient show gap (+0.25) but insufficient causal_drop gap (+0.08) -> must abstain.
        weak_drop_leader = {
            "estimate": [100, 100, 24, 30],
            "score": 0.90,
            "hidden": 0.22,
            "causal_drop": 0.68,
        }
        strong_drop_runner = {
            "estimate": [400, 100, 24, 30],
            "score": 0.65,
            "hidden": 0.05,
            "causal_drop": 0.60,
        }
        self.assertIsNone(
            pyramid._select_dominant_hit([weak_drop_leader, strong_drop_runner])
        )

        # End-to-end check on a two-candidate board where check0 dominates check1.
        board = np.zeros((500, 500, 3), dtype=np.uint8)
        # Distinct green background in the top-left candidate's window lets isolated
        # unmasked & hide calls deterministically identify the leader across threads.
        board[:160, :160] = (0, 200, 0)
        dom_lock = threading.Lock()
        dom_counts = {"refine": 0}

        def dominant_two_hits(state, questions, assets):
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
            if "present0" in questions:
                with dom_lock:
                    idx = dom_counts["refine"]
                    dom_counts["refine"] += 1
                return {
                    "answers": {
                        "present0": {"noul": 0.9 if idx == 0 else 0.55},
                        "box0": {
                            "box": _norm_box(0.35, 0.35, 0.65, 0.65),
                            "confidence": 0.9,
                        },
                    }
                }

            def is_leader_crop(tag):
                px = cv.imdecode(
                    np.frombuffer(assets[tag].data, np.uint8), cv.IMREAD_COLOR
                )
                return bool((px[:, :, 1] > 150).any())

            if all(q.startswith("hide") for q in questions):
                return {
                    "answers": {
                        qid: {
                            "noul": 0.08
                            if is_leader_crop(q["instructions"]["closeup"])
                            else 0.04
                        }
                        for qid, q in questions.items()
                    }
                }
            leader_hit = is_leader_crop(state["closeup"])
            answers = {
                "box0": {
                    "box": _norm_box(0.35, 0.35, 0.65, 0.65),
                    "confidence": 0.9,
                },
                "show0": {"noul": 0.90 if leader_hit else 0.60},
            }
            answers.update(_identity_answers(questions, state=state))
            return {"answers": answers}

        self.ask.side_effect = dominant_two_hits
        result = finder.find_anything(board, "distinct icon with weak decoy", "mock-key")
        self.assertEqual(result["status"], "found")
        self.assertEqual(result["decision"], "causal_verified")
        self.assertAlmostEqual(result["presence"], 0.90)
        self.assertAlmostEqual(result["causal_drop"], 0.82)

    def test_low_confidence_wave2_stretch_preserves_high_support_wave1_consensus(self):
        board_shape = (832, 1248, 3)
        # Wave 1 support=4 consensus vs Wave 2 low-confidence (0.33) 2x vertical stretch.
        entry_multi = {
            "coarse": [909, 500, 38, 59],
            "proposal": [914, 446, 27, 117],
            "confidence": 0.33,
            "support": 4,
        }
        self.assertEqual(
            pyramid._stabilize_refined(entry_multi, board_shape), [909, 500, 38, 59]
        )

        # Single-tile Wave 1 support with overlapping low-confidence Wave 2 blends via midpoint.
        entry_single = {**entry_multi, "support": 1}
        blended = pyramid._stabilize_refined(entry_single, board_shape)
        self.assertEqual(
            blended,
            list(pyramid.midpoint((909, 500, 38, 59), (914, 446, 27, 117), board_shape)),
        )

        # High-confidence Wave 2 refinement is trusted as-is.
        entry_confident = {**entry_multi, "confidence": 0.82}
        self.assertEqual(
            pyramid._stabilize_refined(entry_confident, board_shape),
            [914, 446, 27, 117],
        )

        # End-to-end: verify Wave 1 multi-tile support survives Wave 2 clustering into checks.
        board = np.zeros((760, 1000, 3), dtype=np.uint8)
        target_xywh = (480, 360, 40, 60)

        def multi_support_jev(state, questions, assets):
            self._validate_wire_contract(state, questions, assets)
            if "tile" in state:
                # Every tile proposes the exact same box near the center if it overlaps.
                answers = {
                    "present": {"noul": 0.85},
                    "locate": {
                        "box": _norm_box(0.45, 0.45, 0.55, 0.55),
                        "confidence": 0.8,
                    },
                }
                return {"answers": answers}
            answers = {}
            for qid in questions:
                if qid.startswith("present"):
                    answers[qid] = {"noul": 0.89}
                elif qid.startswith("box"):
                    answers[qid] = {
                        "box": _norm_box(0.35, 0.35, 0.65, 0.65),
                        "confidence": 0.85,
                    }
                elif qid.startswith("show"):
                    answers[qid] = {"noul": 0.90}
                elif qid.startswith("hide"):
                    answers[qid] = {"noul": 0.06}
            answers.update(_identity_answers(questions))
            return {"answers": answers}

        with (
            patch.object(
                pyramid,
                "cluster",
                side_effect=[
                    iter([(target_xywh, 4)]),
                    iter([(target_xywh, 1)]),
                ],
            ),
            patch.object(self.ask, "side_effect", None),
        ):
            self.ask.side_effect = multi_support_jev
            res = pyramid.search_query(finder.Jev("mock-key"), board, "consensus figure")
        self.assertEqual(res["checks"][0]["support"], 4)

    def test_replay_find_mode_exports_check_causal_drop_and_neutral_gray_mask(self):
        report = {
            "mode": "find",
            "requested_mode": "find",
            "find_query": "striped pedestrian",
            "status": "uncertain",
            "decision": "overlap_veto",
            "size_wh": [1000, 760],
            "box_xywh": None,
            "center_xy": None,
            "presence": None,
            "causal_drop": None,
            "regions": [],
            "checks": [
                {
                    "box_xywh": [680, 450, 84, 84],
                    "coarse": self.target_box,
                    "proposal": [690, 460, 20, 30],
                    "score": 0.71,
                    "hidden": 0.17,
                    "causal_drop": 0.54,
                    "overlap": 0.11,
                    "accepted": False,
                }
            ],
            "metrics": {"requests": 14, "input_tokens": 22759, "waves": 3},
            "model": "jev-1.14.0",
            "search_ms": 973.1,
        }
        with tempfile.TemporaryDirectory() as td:
            scene_path = Path(td) / "scene.png"
            cv.imwrite(str(scene_path), self.scene)
            html = replay.render(scene_path, None, report)
        data, _ = json.JSONDecoder().raw_decode(html.split("const data=", 1)[1])
        self.assertEqual(data["checks"][0]["causal_drop"], 0.54)
        self.assertEqual(data["decision"], "overlap_veto")
        self.assertIn("data.mode==='find'?'#808080'", html)
        self.assertIn("neutral gray", html)
        self.assertIn("overlap_veto:'Geometric overlap vetoed'", html)

    def test_4k_spread_screens_native_res_tiles_and_finds_tiny_target_without_downscaling(
        self,
    ):
        board_4k = np.full((2160, 3840, 3), (45, 52, 60), dtype=np.uint8)
        target_4k = [2610, 1420, 30, 45]
        tx, ty, tw, th = target_4k
        board_4k[ty : ty + th, tx : tx + tw] = (245, 245, 245)
        for dy in range(0, th, 6):
            board_4k[ty + dy : ty + min(th, dy + 3), tx : tx + tw] = (25, 25, 235)

        screen_dims = []

        def mock_4k_jev(state, questions, assets):
            self._validate_wire_contract(state, questions, assets)
            if "tile" in state:
                raw = assets[state["tile"]].data
                pixels = cv.imdecode(np.frombuffer(raw, np.uint8), cv.IMREAD_COLOR)
                detected = _find_red_striped_target(pixels)
                if detected is not None:
                    return {
                        "answers": {
                            "present": {"noul": 0.86},
                            "locate": {"box": detected, "confidence": 0.88},
                        }
                    }
                return {
                    "answers": {
                        "present": {"noul": 0.04},
                        "locate": {
                            "box": _norm_box(0.1, 0.1, 0.2, 0.2),
                            "confidence": 0.1,
                        },
                    }
                }
            answers = {}
            for qid, q in questions.items():
                if qid.isdigit():
                    tag = q["instructions"]["tile"]
                    _, w, h = jev.validate_image_bytes(assets[tag].data)
                    screen_dims.append((w, h))
                    pixels = cv.imdecode(
                        np.frombuffer(assets[tag].data, np.uint8), cv.IMREAD_COLOR
                    )
                    hit = _find_red_striped_target(pixels) is not None
                    answers[qid] = {"noul": 0.84 if hit else 0.04}
                elif qid.startswith("present"):
                    tag = q["instructions"].get("crop") or state["crop"]
                    pixels = cv.imdecode(
                        np.frombuffer(assets[tag].data, np.uint8), cv.IMREAD_COLOR
                    )
                    hit = _find_red_striped_target(pixels) is not None
                    answers[qid] = {"noul": 0.90 if hit else 0.04}
                elif qid.startswith("box"):
                    inst = q["instructions"]
                    tag = (
                        inst.get("crop")
                        or inst.get("closeup")
                        or state.get("crop")
                        or state.get("closeup")
                    )
                    pixels = cv.imdecode(
                        np.frombuffer(assets[tag].data, np.uint8), cv.IMREAD_COLOR
                    )
                    detected = _find_red_striped_target(pixels) or _norm_box(
                        0.4, 0.4, 0.6, 0.6
                    )
                    answers[qid] = {"box": detected, "confidence": 0.92}
                elif qid.startswith("show"):
                    tag = q["instructions"].get("closeup") or state["closeup"]
                    pixels = cv.imdecode(
                        np.frombuffer(assets[tag].data, np.uint8), cv.IMREAD_COLOR
                    )
                    hit = _find_red_striped_target(pixels) is not None
                    answers[qid] = {"noul": 0.92 if hit else 0.05}
                elif qid.startswith("hide"):
                    tag = q["instructions"].get("closeup") or state["closeup"]
                    pixels = cv.imdecode(
                        np.frombuffer(assets[tag].data, np.uint8), cv.IMREAD_COLOR
                    )
                    hit = _find_red_striped_target(pixels) is not None
                    answers[qid] = {"noul": 0.85 if hit else 0.05}
            answers.update(
                _identity_answers(
                    questions, assets, state=state, detect_fn=_find_red_striped_target
                )
            )
            return {"answers": answers}

        self.ask.side_effect = mock_4k_jev
        result = finder.find_anything(
            board_4k, "tiny red-and-white striped figure", "mock-key"
        )
        self.assertEqual(result["status"], "found")
        self.assertEqual(result["decision"], "causal_verified")
        self.assertGreaterEqual(pyramid.iou(result["box_xywh"], target_4k), 0.75)
        self.assertEqual(len(result["levels"]), 1)
        self.assertEqual(len(result["levels"][0]), 32)
        self.assertTrue(1 <= len(result["regions"]) <= pyramid.MAX_TILES)
        # Verify 1:1 native-res screening (615x665 tiles sent un-downscaled, never 3x squashed).
        self.assertEqual(len(screen_dims), 32)
        self.assertTrue(all(w == 615 and h == 665 for w, h in screen_dims))

    def test_4k_absent_target_abstains_after_screen_wave_without_locate_calls(self):
        board_4k = np.zeros((2160, 3840, 3), dtype=np.uint8)
        saw_locate = False

        def absent_4k_jev(state, questions, assets):
            nonlocal saw_locate
            self._validate_wire_contract(state, questions, assets)
            if "tile" in state:
                saw_locate = True
            return {"answers": {q: {"noul": 0.06} for q in questions}}

        self.ask.side_effect = absent_4k_jev
        result = finder.find_anything(
            board_4k, "bright yellow school bus", "mock-key"
        )
        self.assertFalse(saw_locate)
        self.assertEqual(result["status"], "uncertain")
        self.assertEqual(result["decision"], "no_coarse_match")
        self.assertIsNone(result["box_xywh"])
        self.assertAlmostEqual(result["peak_visible"], 0.06)
        self.assertEqual(result["metrics"]["waves"], 1)
        self.assertEqual(result["regions"], [])
        self.assertEqual(result["checks"], [])

    def test_8k_board_prunes_coarse_quadrants_at_1024px_before_native_screen(self):
        board_8k = np.zeros((4320, 7680, 3), dtype=np.uint8)
        seen_max_sides = []

        def mock_8k_jev(state, questions, assets):
            self._validate_wire_contract(state, questions, assets)
            self.assertLessEqual(len(questions), pyramid.SCREEN_CHUNK_SIZE)
            for img in assets.values():
                _, w, h = jev.validate_image_bytes(img.data)
                seen_max_sides.append(max(w, h))
            return {"answers": {q: {"noul": 0.55} for q in questions}}

        self.ask.side_effect = mock_8k_jev
        tiles, levels = pyramid.frontier_query(
            finder.Jev("mock-key"), board_8k, "tiny striped wizard"
        )
        # Coarse 2x2 quadrants at 1024 px prune down until native screen fits <= MAX_SCREEN_TILES.
        self.assertGreaterEqual(len(levels), 2)
        self.assertEqual(len(levels[0]), 4)
        self.assertLessEqual(len(levels[-1]), pyramid.MAX_SCREEN_TILES)
        self.assertTrue(1 <= len(tiles) <= pyramid.MAX_TILES)
        self.assertEqual(seen_max_sides[:4], [1024, 1024, 1024, 1024])

    def test_find_all_masked_ior_uncovers_multiple_targets_in_same_tile_and_emits_events(
        self,
    ):
        # Single 280x280 tile containing 3 separate red-striped figures -> IOR must uncover all 3.
        scene = np.full((280, 280, 3), (45, 52, 60), dtype=np.uint8)
        gt_boxes = [
            [24, 28, 26, 36],
            [126, 34, 26, 36],
            [208, 178, 26, 36],
        ]
        for box in gt_boxes:
            _draw_striped_figure(scene, box)

        seen_center_focus = False

        def mock_ior_jev(state, questions, assets):
            nonlocal seen_center_focus
            self._validate_wire_contract(state, questions, assets)
            if "tile" in state:
                self.assertIn("multi", questions)
                pixels = cv.imdecode(
                    np.frombuffer(assets[state["tile"]].data, np.uint8), cv.IMREAD_COLOR
                )
                found = _find_all_red_striped_targets(pixels)
                if len(found) >= 2:
                    multi = "several"
                elif len(found) == 1:
                    multi = "one"
                else:
                    multi = "none"
                return {
                    "answers": {
                        "present": {"noul": 0.91 if found else 0.05},
                        "locate": {
                            "box": found[0] if found else _norm_box(0.1, 0.1, 0.2, 0.2),
                            "confidence": 0.9 if found else 0.1,
                        },
                        "multi": {"choice": multi},
                    }
                }
            answers = {}
            for qid, q in questions.items():
                if qid.startswith("present"):
                    tag = q["instructions"].get("crop") or state["crop"]
                    pixels = cv.imdecode(
                        np.frombuffer(assets[tag].data, np.uint8), cv.IMREAD_COLOR
                    )
                    found = _find_all_red_striped_targets(pixels)
                    answers[qid] = {"noul": 0.90 if found else 0.05}
                elif qid.startswith("box"):
                    inst = q["instructions"]
                    tag = (
                        inst.get("crop")
                        or inst.get("closeup")
                        or state.get("crop")
                        or state.get("closeup")
                    )
                    pixels = cv.imdecode(
                        np.frombuffer(assets[tag].data, np.uint8), cv.IMREAD_COLOR
                    )
                    h, w = pixels.shape[:2]
                    # Bound the centered figure in the zoomed crop/closeup.
                    sub = pixels[h // 5 : 4 * h // 5, w // 5 : 4 * w // 5]
                    inner = _find_red_striped_target(sub)
                    if inner is not None:
                        best = _norm_box(
                            0.2 + 0.6 * inner["left"],
                            0.2 + 0.6 * inner["top"],
                            0.2 + 0.6 * inner["right"],
                            0.2 + 0.6 * inner["bottom"],
                        )
                    else:
                        best = _norm_box(0.4, 0.4, 0.6, 0.6)
                    answers[qid] = {"box": best, "confidence": 0.92}
                elif qid.startswith(("show", "hide")):
                    if "center of `closeup`" in q["instructions"]["question"]:
                        seen_center_focus = True
                    tag = q["instructions"].get("closeup") or state["closeup"]
                    pixels = cv.imdecode(
                        np.frombuffer(assets[tag].data, np.uint8), cv.IMREAD_COLOR
                    )
                    h, w = pixels.shape[:2]
                    center_patch = pixels[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4]
                    hit = _find_red_striped_target(center_patch) is not None
                    answers[qid] = {"noul": 0.92 if hit else 0.05}
            answers.update(
                _identity_answers(
                    questions, assets, state=state, detect_fn=_find_red_striped_target
                )
            )
            return {"answers": answers}

        self.ask.side_effect = mock_ior_jev
        events = []
        result = finder.find_anything(
            scene,
            "red-and-white striped figure",
            "mock-key",
            find_all=True,
            max_matches=10,
            on_event=events.append,
        )
        self.assertTrue(seen_center_focus)
        self.assertTrue(result["find_all"])
        self.assertEqual(result["status"], "found")
        self.assertEqual(result["decision"], "causal_verified_all")
        self.assertEqual(result["match_count"], 3)
        self.assertEqual(len(result["matches"]), 3)
        self.assertEqual(result["box_xywh"], result["matches"][0]["box_xywh"])
        for gt in gt_boxes:
            best_iou = max(pyramid.iou(m["box_xywh"], gt) for m in result["matches"])
            self.assertGreaterEqual(best_iou, 0.65)

        # Verify event stream order, IOR masks, and JSON serializability.
        json.dumps(events)
        types = [e["type"] for e in events]
        self.assertEqual(types[0], "init")
        self.assertEqual(events[0]["mode"], "find_all")
        self.assertIn("locate_tile", types)
        self.assertIn("ior_mask", types)
        self.assertIn("refine_candidate", types)
        self.assertIn("causal_check", types)
        self.assertEqual(types[-1], "complete")
        self.assertEqual(events[-1]["match_count"], 3)
        ior_events = [e for e in events if e["type"] == "ior_mask"]
        self.assertGreaterEqual(len(ior_events), 2)
        self.assertEqual(len(ior_events[0]["masked_boxes"]), 1)
        self.assertEqual(len(ior_events[1]["masked_boxes"]), 2)

        findings = []
        hygiene._validate_run_dict(result, "example/find_all.json", findings)
        self.assertEqual(findings, [])

    def test_find_all_causal_deletion_vetoes_decoys_while_keeping_real_matches(self):
        # Two real targets + one decoy whose Noul refuses to drop under masking.
        scene = np.full((280, 280, 3), (45, 52, 60), dtype=np.uint8)
        real_boxes = [[24, 30, 24, 34], [206, 180, 24, 34]]
        decoy_box = [120, 90, 26, 36]
        for box in real_boxes:
            _draw_striped_figure(scene, box)
        # Bright blue marker stands in for a deceptive lookalike decoy, surrounded by
        # a persistent green context halo so the isolated hide control stays high (0.74).
        dx, dy, dw, dh = decoy_box
        scene[dy - 8 : dy + dh + 8, dx - 8 : dx + dw + 8] = (40, 195, 40)
        scene[dy : dy + dh, dx : dx + dw] = (235, 60, 20)

        def _detect_any(pixels):
            boxes = _find_all_red_striped_targets(pixels)
            b, _g, r = cv.split(pixels)
            blue_mask = ((b > 190) & (r < 60)).astype(np.uint8)
            nz = cv.findNonZero(blue_mask)
            if nz is not None:
                x, y, w, h = cv.boundingRect(nz)
                if w >= 6 and h >= 6:
                    ph, pw = pixels.shape[:2]
                    boxes.append(_norm_box(x / pw, y / ph, (x + w) / pw, (y + h) / ph))
            return boxes

        def mock_decoy_jev(state, questions, assets):
            self._validate_wire_contract(state, questions, assets)
            if "tile" in state:
                pixels = cv.imdecode(
                    np.frombuffer(assets[state["tile"]].data, np.uint8), cv.IMREAD_COLOR
                )
                found = _detect_any(pixels)
                return {
                    "answers": {
                        "present": {"noul": 0.88 if found else 0.05},
                        "locate": {
                            "box": found[0] if found else _norm_box(0.1, 0.1, 0.2, 0.2),
                            "confidence": 0.9 if found else 0.1,
                        },
                        "multi": {
                            "choice": "several"
                            if len(found) >= 2
                            else ("one" if len(found) == 1 else "none")
                        },
                    }
                }
            answers = {}
            for qid, q in questions.items():
                if qid.startswith("present"):
                    answers[qid] = {"noul": 0.86}
                elif qid.startswith("box"):
                    inst = q["instructions"]
                    tag = (
                        inst.get("crop")
                        or inst.get("closeup")
                        or state.get("crop")
                        or state.get("closeup")
                    )
                    pixels = cv.imdecode(
                        np.frombuffer(assets[tag].data, np.uint8), cv.IMREAD_COLOR
                    )
                    h, w = pixels.shape[:2]
                    sub = pixels[h // 5 : 4 * h // 5, w // 5 : 4 * w // 5]
                    inner = _find_red_striped_target(sub)
                    if inner is not None:
                        best = _norm_box(
                            0.2 + 0.6 * inner["left"],
                            0.2 + 0.6 * inner["top"],
                            0.2 + 0.6 * inner["right"],
                            0.2 + 0.6 * inner["bottom"],
                        )
                    else:
                        found = _detect_any(pixels)
                        best = found[0] if found else _norm_box(0.35, 0.35, 0.65, 0.65)
                    answers[qid] = {
                        "box": best,
                        "confidence": 0.9,
                    }
                elif qid.startswith("show"):
                    tag = q["instructions"].get("closeup") or state["closeup"]
                    pixels = cv.imdecode(
                        np.frombuffer(assets[tag].data, np.uint8), cv.IMREAD_COLOR
                    )
                    answers[qid] = {"noul": 0.90 if _find_red_striped_target(pixels) else 0.78}
                elif qid.startswith("hide"):
                    hide_tag = q["instructions"]["closeup"]
                    hide_px = cv.imdecode(
                        np.frombuffer(assets[hide_tag].data, np.uint8), cv.IMREAD_COLOR
                    )
                    # Real red targets drop cleanly to 0.05; decoy context halo stays high at 0.74 (veto!).
                    has_decoy_halo = bool(
                        ((hide_px[:, :, 1] > 160) & (hide_px[:, :, 2] < 80)).any()
                    )
                    answers[qid] = {"noul": 0.74 if has_decoy_halo else 0.05}
            answers.update(
                _identity_answers(
                    questions, assets, state=state, detect_fn=_find_red_striped_target
                )
            )
            return {"answers": answers}

        self.ask.side_effect = mock_decoy_jev
        result = finder.find_anything(scene, "striped target", "mock-key", find_all=True)
        self.assertEqual(result["status"], "found")
        self.assertEqual(result["decision"], "causal_verified_all")
        self.assertEqual(result["match_count"], 2)
        self.assertTrue(any(not c["accepted"] for c in result["checks"]))
        for m in result["matches"]:
            self.assertLess(pyramid.iou(m["box_xywh"], decoy_box), 0.1)

    def test_find_all_absent_target_exits_2_with_zero_matches(self):
        ior_called = False

        def absent_all_jev(state, questions, assets):
            nonlocal ior_called
            self._validate_wire_contract(state, questions, assets)
            if "ignoring any solid gray" in questions.get("locate", {}).get(
                "instructions", ""
            ):
                ior_called = True
            return {
                "answers": {
                    "present": {"noul": 0.05},
                    "locate": {
                        "box": _norm_box(0.2, 0.2, 0.4, 0.4),
                        "confidence": 0.1,
                    },
                    "multi": {"choice": "none"},
                }
            }

        self.ask.side_effect = absent_all_jev
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            scene_path = root / "scene.png"
            key_path = root / "key.txt"
            json_path = root / "absent_all.json"
            cv.imwrite(str(scene_path), self.scene[:320, :320])
            key_path.write_text("mock-key\n", encoding="utf-8")

            with patch("builtins.print"), self.assertRaises(SystemExit) as ctx:
                finder.main(
                    [
                        str(scene_path),
                        "--find",
                        "vikings under umbrellas with red hair and one hand visible",
                        "--all",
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
            self.assertFalse(ior_called)
            self.assertTrue(result["find_all"])
            self.assertEqual(result["status"], "uncertain")
            self.assertEqual(result["decision"], "no_coarse_match")
            self.assertIsNone(result["box_xywh"])
            self.assertEqual(result["matches"], [])
            self.assertEqual(result["match_count"], 0)

    def test_find_all_validation_rejects_all_without_find_and_bad_max_matches(self):
        for kwargs in (
            {"reference": self.scene[:40, :40], "find_all": True},
            {
                "reference": None,
                "find_query": "umbrellas",
                "find_all": True,
                "max_matches": 0,
            },
            {
                "reference": None,
                "find_query": "umbrellas",
                "find_all": True,
                "max_matches": 201,
            },
            {
                "reference": None,
                "find_query": "umbrellas",
                "find_all": True,
                "max_matches": True,
            },
        ):
            call = {"key": "mock-key", **kwargs}
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                finder.find(self.scene[:120, :120], **call)

        # High-recall caps up to 200 are valid through shared option validation.
        for valid_cap in (1, 48, 120, 200):
            finder.validate_options(
                "find",
                None,
                False,
                offline=False,
                find_query="umbrellas",
                find_all=True,
                max_matches=valid_cap,
                has_reference=False,
            )

        with tempfile.TemporaryDirectory() as td:
            scene_path = Path(td) / "scene.png"
            ref_path = Path(td) / "ref.png"
            cv.imwrite(str(scene_path), self.scene[:120, :120])
            cv.imwrite(str(ref_path), self.scene[:40, :40])
            with patch("sys.stderr"), self.assertRaises(SystemExit) as ctx:
                finder.main([str(scene_path), str(ref_path), "--all", "--offline"])
            self.assertEqual(ctx.exception.code, 1)
        self.ask.assert_not_called()

    def test_on_event_callback_exception_is_isolated_and_4k_emits_screen_tile(self):
        board_4k = np.zeros((2160, 3840, 3), dtype=np.uint8)
        self.ask.side_effect = lambda s, q, a: {
            "answers": {qid: {"noul": 0.04} for qid in q}
        }

        def exploding_listener(_ev):
            raise RuntimeError("broken stream consumer")

        # Broken callback must never crash search.
        res = finder.find_anything(
            board_4k, "ghost target", "mock-key", on_event=exploding_listener
        )
        self.assertEqual(res["decision"], "no_coarse_match")

        # Healthy listener receives monotonic screen_tile events covering all 32 4K tiles.
        events = []
        res2 = finder.find_anything(
            board_4k, "ghost target", "mock-key", on_event=events.append
        )
        self.assertEqual(res2["decision"], "no_coarse_match")
        screen_evs = [e for e in events if e["type"] == "screen_tile"]
        self.assertEqual(len(screen_evs), 32)
        self.assertEqual(sorted(e["done"] for e in screen_evs), list(range(1, 33)))
        self.assertTrue(all(e["total"] == 32 for e in screen_evs))
        self.assertEqual(events[0]["type"], "init")
        self.assertEqual(events[-1]["type"], "complete")

    def test_find_all_save_result_draws_numbered_boxes_and_replay_renders_all_matches(
        self,
    ):
        matches = [
            {
                "box_xywh": [120, 100, 60, 50],
                "center_xy": [150, 125],
                "score": 0.93,
                "hidden": 0.05,
                "causal_drop": 0.88,
                "overlap": 0.72,
                "support": 2,
            },
            {
                "box_xywh": [420, 260, 70, 55],
                "center_xy": [455, 287],
                "score": 0.89,
                "hidden": 0.07,
                "causal_drop": 0.82,
                "overlap": 0.65,
                "support": 2,
            },
            {
                "box_xywh": [740, 480, 64, 48],
                "center_xy": [772, 504],
                "score": 0.84,
                "hidden": 0.08,
                "causal_drop": 0.76,
                "overlap": 0.58,
                "support": 1,
            },
        ]
        report = {
            "mode": "find",
            "requested_mode": "find",
            "find_query": "striped market canopies",
            "find_all": True,
            "status": "found",
            "decision": "causal_verified_all",
            "size_wh": [1000, 760],
            "box_xywh": matches[0]["box_xywh"],
            "center_xy": matches[0]["center_xy"],
            "matches": matches,
            "match_count": 3,
            "presence": 0.93,
            "causal_drop": 0.88,
            "regions": [],
            "checks": [
                {
                    "box_xywh": [90, 70, 120, 120],
                    "coarse": m["box_xywh"],
                    "proposal": m["box_xywh"],
                    "estimate": m["box_xywh"],
                    "score": m["score"],
                    "hidden": m["hidden"],
                    "causal_drop": m["causal_drop"],
                    "overlap": m["overlap"],
                    "accepted": True,
                }
                for m in matches
            ],
            "metrics": {"requests": 18, "input_tokens": 31000, "waves": 3},
            "model": "jev-1.14.0",
            "search_ms": 1120.5,
        }
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            scene_path = root / "scene.png"
            out_dir = root / "out"
            cv.imwrite(str(scene_path), self.scene)
            html = replay.render(scene_path, None, report)
            finder.save_result(out_dir, self.scene, report, html=html)

            marked = cv.imread(str(out_dir / "marked.jpg"))
            crop_img = cv.imread(str(out_dir / "crop.png"))
            self.assertIsNotNone(marked)
            self.assertIsNotNone(crop_img)
            self.assertLessEqual(max(crop_img.shape[:2]), 768)
            # Verify every match region was visibly annotated on marked.jpg.
            diff = np.abs(marked.astype(int) - self.scene.astype(int)).max(axis=2)
            for m in matches:
                mx, my, mw, mh = m["box_xywh"]
                patch_diff = diff[max(0, my - 6) : my + mh + 6, max(0, mx - 6) : mx + mw + 6]
                self.assertGreater(int(patch_diff.max()), 60)

            self.assertIn("default-src 'none'", html)
            self.assertEqual(html.count("</script>"), 1)
            self.assertIn("causal_verified_all:'All matches causally verified'", html)
            data, _ = json.JSONDecoder().raw_decode(html.split("const data=", 1)[1])
            self.assertTrue(data["find_all"])
            self.assertEqual(data["match_count"], 3)
            self.assertEqual(len(data["matches"]), 3)

    def test_parse_find_queries_trims_drops_empties_and_deduplicates_case_insensitively(
        self,
    ):
        self.assertEqual(
            finder.parse_find_queries(" robot , octopus, ROBOT, , robots with stripes "),
            ["robot", "octopus", "robots with stripes"],
        )
        # Oxford-comma descriptive sentences stay one single query (never split 'and mustache').
        prose = "Odlaw in a yellow-and-black striped shirt, yellow-and-black bobble hat, dark round glasses, and mustache"
        self.assertEqual(finder.parse_find_queries(prose), [prose])
        self.assertEqual(
            finder.parse_find_queries("a dog, wearing a blue collar, sitting on grass"),
            ["a dog, wearing a blue collar, sitting on grass"],
        )
        self.assertEqual(finder.parse_find_queries(" , , "), [])
        for bad_query in (" , , ", ",".join(f"cat{i}" for i in range(13))):
            with self.subTest(bad_query=bad_query), self.assertRaises(ValueError):
                finder.find(self.scene[:120, :120], None, "mock-key", find_query=bad_query)
        self.ask.assert_not_called()

    def test_multi_category_comma_batch_counts_mixed_present_and_absent_and_emits_events(
        self,
    ):
        scene = np.full((280, 280, 3), (45, 52, 60), dtype=np.uint8)
        striped_boxes = [[24, 28, 26, 36], [190, 178, 26, 36]]
        green_box = [120, 44, 30, 30]
        for box in striped_boxes:
            _draw_striped_figure(scene, box)
        gx, gy, gw, gh = green_box
        scene[gy : gy + gh, gx : gx + gw] = (30, 235, 30)

        def _detect_green(pixels):
            b, g, r = cv.split(pixels)
            mask = ((g > 190) & (r < 80) & (b < 80)).astype(np.uint8)
            nz = cv.findNonZero(mask)
            if nz is None:
                return []
            x, y, w, h = cv.boundingRect(nz)
            if w < 6 or h < 6:
                return []
            ph, pw = pixels.shape[:2]
            return [_norm_box(x / pw, y / ph, (x + w) / pw, (y + h) / ph)]

        def mock_batch_jev(state, questions, assets):
            self._validate_wire_contract(state, questions, assets)
            target = state["target"]

            def detect_for(pixels):
                if target == "striped figure":
                    return _find_all_red_striped_targets(pixels)
                if target == "green cube":
                    return _detect_green(pixels)
                return []

            if "tile" in state:
                pixels = cv.imdecode(
                    np.frombuffer(assets[state["tile"]].data, np.uint8), cv.IMREAD_COLOR
                )
                found = detect_for(pixels)
                multi = (
                    "several"
                    if len(found) >= 2
                    else ("one" if len(found) == 1 else "none")
                )
                return {
                    "answers": {
                        "present": {"noul": 0.90 if found else 0.04},
                        "locate": {
                            "box": found[0] if found else _norm_box(0.1, 0.1, 0.2, 0.2),
                            "confidence": 0.9 if found else 0.1,
                        },
                        "multi": {"choice": multi},
                    }
                }
            answers = {}
            for qid, q in questions.items():
                if qid.startswith("present"):
                    tag = q["instructions"].get("crop") or state["crop"]
                    pixels = cv.imdecode(
                        np.frombuffer(assets[tag].data, np.uint8), cv.IMREAD_COLOR
                    )
                    answers[qid] = {"noul": 0.89 if detect_for(pixels) else 0.05}
                elif qid.startswith("box"):
                    inst = q["instructions"]
                    tag = (
                        inst.get("crop")
                        or inst.get("closeup")
                        or state.get("crop")
                        or state.get("closeup")
                    )
                    pixels = cv.imdecode(
                        np.frombuffer(assets[tag].data, np.uint8), cv.IMREAD_COLOR
                    )
                    h, w = pixels.shape[:2]
                    sub = pixels[h // 5 : 4 * h // 5, w // 5 : 4 * w // 5]
                    if target == "striped figure":
                        inner = _find_red_striped_target(sub)
                        found = [inner] if inner is not None else []
                    else:
                        found = detect_for(sub)
                    if found:
                        b0 = found[0]
                        best = _norm_box(
                            0.2 + 0.6 * b0["left"],
                            0.2 + 0.6 * b0["top"],
                            0.2 + 0.6 * b0["right"],
                            0.2 + 0.6 * b0["bottom"],
                        )
                    else:
                        best = _norm_box(0.4, 0.4, 0.6, 0.6)
                    answers[qid] = {"box": best, "confidence": 0.91}
                elif qid.startswith(("show", "hide")):
                    tag = q["instructions"].get("closeup") or state["closeup"]
                    pixels = cv.imdecode(
                        np.frombuffer(assets[tag].data, np.uint8), cv.IMREAD_COLOR
                    )
                    h, w = pixels.shape[:2]
                    center = pixels[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4]
                    hit = (
                        _find_red_striped_target(center) is not None
                        if target == "striped figure"
                        else bool(detect_for(center))
                    )
                    answers[qid] = {"noul": 0.91 if hit else 0.05}
            answers.update(_identity_answers(questions, state=state))
            return {"answers": answers}

        self.ask.side_effect = mock_batch_jev
        events = []
        result = finder.find_anything(
            scene,
            "striped figure, green cube, purple elephant",
            "mock-key",
            on_event=events.append,
        )
        self.assertEqual(result["status"], "found")
        self.assertEqual(result["decision"], "causal_verified_batch")
        self.assertTrue(result["find_all"])
        self.assertEqual(
            result["category_counts"],
            {"striped figure": 2, "green cube": 1, "purple elephant": 0},
        )
        self.assertEqual(result["total_count"], 3)
        self.assertEqual(result["match_count"], 3)
        self.assertEqual(len(result["matches"]), 3)
        self.assertEqual(len(result["categories"]), 3)
        self.assertEqual(result["categories"][2]["status"], "uncertain")
        self.assertEqual(result["categories"][2]["count"], 0)
        self.assertEqual(result["categories"][2]["matches"], [])
        self.assertIsNotNone(result["hidden"])
        for m in result["matches"]:
            self.assertIn("category", m)
            self.assertIn("category_index", m)
            self.assertIn("category_rank", m)
            self.assertIn("hidden", m)

        # Verify category-tagged live event stream.
        json.dumps(events)
        self.assertEqual(events[0]["type"], "init")
        self.assertEqual(events[0]["mode"], "find_batch")
        self.assertEqual(events[0]["total_categories"], 3)
        self.assertEqual(events[-1]["type"], "complete")
        self.assertEqual(events[-1]["total_count"], 3)
        self.assertEqual(
            len([e for e in events if e["type"] == "category_start"]), 3
        )
        self.assertEqual(len([e for e in events if e["type"] == "category_done"]), 3)
        wave_evs = [
            e
            for e in events
            if e["type"]
            in ("locate_tile", "ior_mask", "refine_candidate", "causal_check")
        ]
        self.assertTrue(wave_evs)
        self.assertTrue(all("category" in e and "category_index" in e for e in wave_evs))

        findings = []
        hygiene._validate_run_dict(result, "example/toys_batch.json", findings)
        self.assertEqual(findings, [])

    def test_multi_category_all_absent_returns_uncertain_and_zero_counts(self):
        self.ask.side_effect = lambda s, q, a: {
            "answers": {
                "present": {"noul": 0.04},
                "locate": {"box": _norm_box(0.2, 0.2, 0.3, 0.3), "confidence": 0.1},
                "multi": {"choice": "none"},
            }
        }
        res = finder.find_anything(
            self.scene[:280, :280], "purple elephant, flying teapot", "mock-key"
        )
        self.assertEqual(res["status"], "uncertain")
        self.assertEqual(res["decision"], "no_coarse_match")
        self.assertIsNone(res["box_xywh"])
        self.assertEqual(res["total_count"], 0)
        self.assertEqual(res["match_count"], 0)
        self.assertEqual(res["matches"], [])
        self.assertEqual(
            res["category_counts"], {"purple elephant": 0, "flying teapot": 0}
        )

    def test_4k_micro_target_triggers_2x2_subdivision_and_confidence_floor(self):
        # Verify cluster() confidence floor keeps strong Noul ahead of weak distractor.
        ranked = list(
            pyramid.cluster(
                [
                    {"proposal": [10, 10, 30, 30], "score": 0.80, "confidence": 0.05},
                    {"proposal": [200, 200, 30, 30], "score": 0.25, "confidence": 0.50},
                ]
            )
        )
        self.assertEqual(ranked[0][0], (10, 10, 30, 30))

        # 3564x2256 4K scene with tiny 36x48 micro-target at (2068, 2003).
        board_4k = np.full((2256, 3564, 3), (45, 52, 60), dtype=np.uint8)
        micro_target = [2068, 2003, 36, 48]
        _draw_striped_figure(board_4k, micro_target)

        def mock_micro_4k_jev(state, questions, assets):
            self._validate_wire_contract(state, questions, assets)
            if "tile" in state:
                raw = assets[state["tile"]].data
                _, tw, th = jev.validate_image_bytes(raw)
                pixels = cv.imdecode(np.frombuffer(raw, np.uint8), cv.IMREAD_COLOR)
                detected = _find_red_striped_target(pixels)
                # Large 648x564 tile (upscaled 1.5x -> ~972 px) fails to lock confidently;
                # 2x2 subdivided 371x323 sub-tile (upscaled 1.5x -> ~560 px) locks dead-on!
                if max(tw, th) > 700:
                    return {
                        "answers": {
                            "present": {"noul": 0.22 if detected else 0.04},
                            "locate": {
                                "box": _norm_box(0.05, 0.05, 0.15, 0.15),
                                "confidence": 0.05,
                            },
                        }
                    }
                if detected is not None:
                    return {
                        "answers": {
                            "present": {"noul": 0.82},
                            "locate": {"box": detected, "confidence": 0.88},
                        }
                    }
                return {
                    "answers": {
                        "present": {"noul": 0.04},
                        "locate": {
                            "box": _norm_box(0.1, 0.1, 0.2, 0.2),
                            "confidence": 0.1,
                        },
                    }
                }
            answers = {}
            for qid, q in questions.items():
                if qid.isdigit():
                    tag = q["instructions"]["tile"]
                    pixels = cv.imdecode(
                        np.frombuffer(assets[tag].data, np.uint8), cv.IMREAD_COLOR
                    )
                    hit = _find_red_striped_target(pixels) is not None
                    answers[qid] = {"noul": 0.40 if hit else 0.04}
                elif qid.startswith("present"):
                    tag = q["instructions"].get("crop") or state["crop"]
                    pixels = cv.imdecode(
                        np.frombuffer(assets[tag].data, np.uint8), cv.IMREAD_COLOR
                    )
                    answers[qid] = {
                        "noul": 0.88 if _find_red_striped_target(pixels) else 0.04
                    }
                elif qid.startswith("box"):
                    inst = q["instructions"]
                    tag = (
                        inst.get("crop")
                        or inst.get("closeup")
                        or state.get("crop")
                        or state.get("closeup")
                    )
                    pixels = cv.imdecode(
                        np.frombuffer(assets[tag].data, np.uint8), cv.IMREAD_COLOR
                    )
                    det = _find_red_striped_target(pixels) or _norm_box(
                        0.4, 0.4, 0.6, 0.6
                    )
                    answers[qid] = {"box": det, "confidence": 0.90}
                elif qid.startswith(("show", "hide")):
                    tag = q["instructions"].get("closeup") or state["closeup"]
                    pixels = cv.imdecode(
                        np.frombuffer(assets[tag].data, np.uint8), cv.IMREAD_COLOR
                    )
                    answers[qid] = {
                        "noul": 0.86 if _find_red_striped_target(pixels) else 0.08
                    }
            answers.update(
                _identity_answers(
                    questions, assets, state=state, detect_fn=_find_red_striped_target
                )
            )
            return {"answers": answers}

        self.ask.side_effect = mock_micro_4k_jev
        res = finder.find_anything(board_4k, "tiny micro character", "mock-key")
        self.assertEqual(res["status"], "found")
        self.assertEqual(res["decision"], "causal_verified")
        self.assertGreaterEqual(pyramid.iou(res["box_xywh"], micro_target), 0.70)
        self.assertAlmostEqual(res["hidden"], 0.08)
        subdivided = [r for r in res["regions"] if r.get("subdivided")]
        self.assertTrue(1 <= len(subdivided) <= pyramid.SUBDIVIDE_MAX_LOCATE)

    def test_multi_category_save_result_draws_color_coded_legend_and_replay_catbar(
        self,
    ):
        matches = [
            {
                "box_xywh": [120, 160, 50, 50],
                "center_xy": [145, 185],
                "score": 0.92,
                "hidden": 0.04,
                "causal_drop": 0.88,
                "overlap": 0.70,
                "support": 2,
                "category": "octopus",
                "category_index": 0,
                "category_rank": 1,
            },
            {
                "box_xywh": [420, 260, 44, 56],
                "center_xy": [442, 288],
                "score": 0.85,
                "hidden": 0.06,
                "causal_drop": 0.79,
                "overlap": 0.62,
                "support": 2,
                "category": "striped figure",
                "category_index": 1,
                "category_rank": 1,
            },
        ]
        categories = [
            {
                "index": 0,
                "query": "octopus",
                "status": "found",
                "decision": "causal_verified_all",
                "count": 1,
                "peak_visible": 0.92,
                "matches": [matches[0]],
            },
            {
                "index": 1,
                "query": "striped figure",
                "status": "found",
                "decision": "causal_verified_all",
                "count": 1,
                "peak_visible": 0.85,
                "matches": [matches[1]],
            },
            {
                "index": 2,
                "query": "absent dragon",
                "status": "uncertain",
                "decision": "no_coarse_match",
                "count": 0,
                "peak_visible": 0.05,
                "matches": [],
            },
        ]
        report = {
            "mode": "find",
            "requested_mode": "find",
            "find_query": "octopus, striped figure, absent dragon",
            "find_all": True,
            "status": "found",
            "decision": "causal_verified_batch",
            "size_wh": [1000, 760],
            "box_xywh": matches[0]["box_xywh"],
            "center_xy": matches[0]["center_xy"],
            "presence": 0.92,
            "hidden": 0.04,
            "causal_drop": 0.88,
            "categories": categories,
            "category_counts": {"octopus": 1, "striped figure": 1, "absent dragon": 0},
            "total_count": 2,
            "match_count": 2,
            "matches": matches,
            "regions": [],
            "checks": [],
            "metrics": {"requests": 24, "input_tokens": 42000, "waves": 3},
            "model": "jev-1.14.0",
            "search_ms": 1410.0,
        }
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            scene_path = root / "scene.png"
            out_dir = root / "out"
            cv.imwrite(str(scene_path), self.scene)
            html = replay.render(scene_path, None, report)
            finder.save_result(out_dir, self.scene, report, html=html)

            marked = cv.imread(str(out_dir / "marked.jpg"))
            diff = np.abs(marked.astype(int) - self.scene.astype(int)).max(axis=2)
            # Top-left legend card and both category match boxes must be visibly drawn.
            self.assertGreater(int(diff[10:70, 10:120].max()), 30)
            for m in matches:
                mx, my, mw, mh = m["box_xywh"]
                self.assertGreater(
                    int(diff[my - 4 : my + mh + 4, mx - 4 : mx + mw + 4].max()), 60
                )
            self.assertIn("default-src 'none'", html)
            self.assertEqual(html.count("</script>"), 1)
            self.assertIn('id="catbar"', html)
            self.assertIn("causal_verified_batch:'All categories causally verified'", html)
            data, _ = json.JSONDecoder().raw_decode(html.split("const data=", 1)[1])
            self.assertEqual(len(data["categories"]), 3)
            self.assertEqual(data["total_count"], 2)
            self.assertEqual(data["category_counts"]["absent dragon"], 0)

    def test_verify_query_premasks_nearby_sibling_in_both_show_and_hide_crops(self):
        # Two matching targets only 10 px apart share each other's 1.75x closeup window.
        # Pre-masking the sibling in BOTH show and hide prevents cross-talk veto!
        board = np.full((400, 400, 3), (45, 52, 60), dtype=np.uint8)
        sib_a = (160, 180, 32, 46)
        sib_b = (202, 180, 32, 46)
        _draw_striped_figure(board, sib_a)
        _draw_striped_figure(board, sib_b)

        seen_views = []
        seen_hides = []
        seen_lock = threading.Lock()

        def strict_whole_crop_jev(state, questions, assets):
            self._validate_wire_contract(state, questions, assets)
            answers = {}
            for qid, q in questions.items():
                inst = q["instructions"]
                tag = (
                    inst.get("closeup")
                    or inst.get("specimen")
                    or state.get("closeup")
                    or state.get("specimen")
                )
                px = cv.imdecode(
                    np.frombuffer(assets[tag].data, np.uint8), cv.IMREAD_COLOR
                )
                if qid.startswith("show"):
                    with seen_lock:
                        seen_views.append(px)
                    hit = _find_red_striped_target(px) is not None
                    answers[qid] = {"noul": 0.90 if hit else 0.05}
                elif qid.startswith("hide"):
                    with seen_lock:
                        seen_hides.append(px)
                    # Whole-crop detector: would fail hide if sibling wasn't pre-masked!
                    hit = _find_red_striped_target(px) is not None
                    answers[qid] = {"noul": 0.90 if hit else 0.05}
                elif qid.startswith("box"):
                    det = _find_red_striped_target(px) or _norm_box(0.3, 0.3, 0.7, 0.7)
                    answers[qid] = {"box": det, "confidence": 0.92}
            answers.update(
                _identity_answers(
                    questions, assets, state=state, detect_fn=_find_red_striped_target
                )
            )
            return {"answers": answers}

        self.ask.side_effect = strict_whole_crop_jev
        checks = pyramid.verify_query(
            finder.Jev("mock-key"),
            board,
            "red-and-white striped figure",
            [(sib_a, 2), (sib_b, 2)],
            center_focus=True,
        )
        self.assertEqual(len(checks), 2)
        self.assertTrue(checks[0]["accepted"])
        self.assertTrue(checks[1]["accepted"])
        self.assertAlmostEqual(checks[0]["causal_drop"], 0.85)
        self.assertAlmostEqual(checks[1]["causal_drop"], 0.85)
        # Each candidate has sibling pre-masked gray in both unmasked view and isolated hide batch.
        self.assertEqual(len(seen_views), 2)
        self.assertEqual(len(seen_hides), 2)
        for view_px in seen_views:
            self.assertIsNotNone(_find_red_striped_target(view_px))
        for hide_px in seen_hides:
            self.assertIsNone(_find_red_striped_target(hide_px))

    def test_2k_spread_uses_520px_dense_screening_grid_within_jev_bounds(self):
        board_2k = np.zeros((1595, 2560, 3), dtype=np.uint8)
        seen_dims = []

        def mock_2k_jev(state, questions, assets):
            self._validate_wire_contract(state, questions, assets)
            for img in assets.values():
                _, w, h = jev.validate_image_bytes(img.data)
                seen_dims.append((w, h))
            return {"answers": {q: {"noul": 0.5} for q in questions}}

        self.ask.side_effect = mock_2k_jev
        tiles, levels = pyramid.frontier_query(
            finder.Jev("mock-key"),
            board_2k,
            "toy octopus",
            max_hot_tiles=pyramid.MAX_TILES_ALL,
            min_screen_score=pyramid.MIN_SCREEN_SCORE_ALL,
        )
        self.assertEqual(len(levels), 1)
        # 2560x1595 fits 7x4 = 28 crisp 466x491 tiles at side=520 (<= MAX_SCREEN_TILES=36).
        self.assertEqual(pyramid.MAX_TILES_ALL, 36)
        self.assertEqual(len(levels[0]), 28)
        self.assertEqual(len(tiles), 28)
        self.assertEqual(len(seen_dims), 28)
        self.assertTrue(all(280 <= min(w, h) and max(w, h) <= 1568 for w, h in seen_dims))
        self.assertEqual(
            finder.build_parser().parse_args(["board.png", "--find", "target"]).max_matches,
            64,
        )

    def test_decoy_veto_rejects_high_causal_drop_when_identity_fails_and_orders_choice_safely(
        self,
    ):
        board = np.zeros((280, 280, 3), dtype=np.uint8)
        seen_choice_order = []
        seen_score_levels = []

        def make_mock(choice, exact_prob, score):
            def mock_jev(state, questions, assets):
                self._validate_wire_contract(state, questions, assets)
                if "tile" in state:
                    return {
                        "answers": {
                            "present": {"noul": 0.85},
                            "locate": {
                                "box": _norm_box(0.35, 0.35, 0.60, 0.60),
                                "confidence": 0.88,
                            },
                        }
                    }
                answers = {}
                for qid, q in questions.items():
                    if qid.startswith("present"):
                        answers[qid] = {"noul": 0.84}
                    elif qid.startswith("box"):
                        answers[qid] = {
                            "box": _norm_box(0.30, 0.30, 0.70, 0.70),
                            "confidence": 0.90,
                        }
                    elif qid.startswith("show"):
                        answers[qid] = {"noul": 0.88}
                    elif qid.startswith("hide"):
                        answers[qid] = {"noul": 0.02}
                    elif qid.startswith("id_choice"):
                        seen_choice_order.append(list(q["criteria"].keys()))
                    elif qid.startswith("id_score"):
                        seen_score_levels.append(len(q["criteria"]))
                answers.update(
                    _identity_answers(
                        questions, choice=choice, exact_prob=exact_prob, score=score
                    )
                )
                return {"answers": answers}

            return mock_jev

        # Case A: Bear-as-octopus / redcoat-as-stripes decoy or disembodied scrap with huge 0.88->0.02 drop.
        for label, ch, prob, sc in (
            ("similar_decoy", "similar_decoy", 0.12, 1.3),
            ("wrong_object", "wrong_object", 0.05, 0.4),
            ("low_exact_prob", "exact_match", 0.40, 2.4),
            ("low_rubric_score", "exact_match", 0.75, 1.85),
            ("borderline_scrap_score", "exact_match", 0.75, 2.05),
        ):
            with self.subTest(case=label):
                self.ask.side_effect = make_mock(ch, prob, sc)
                res = finder.find_anything(board, "green octopus", "mock-key")
                self.assertEqual(res["status"], "uncertain")
                self.assertEqual(res["decision"], "decoy_veto")
                self.assertIsNone(res["box_xywh"])
                self.assertTrue(res["checks"][0]["causal_passed"])
                self.assertFalse(res["checks"][0]["identity_passed"])
                self.assertFalse(res["checks"][0]["accepted"])

        # Verify AGENTS.md Rule #5 option-order balancing: BOTH fwd & rev orders in every Wave-3 call.
        self.assertTrue(seen_choice_order)
        fwd_order = ["wrong_object", "similar_decoy", "exact_match"]
        rev_order = ["exact_match", "similar_decoy", "wrong_object"]
        self.assertEqual(
            seen_choice_order.count(fwd_order),
            seen_choice_order.count(rev_order),
        )
        self.assertEqual(
            len(seen_choice_order),
            seen_choice_order.count(fwd_order) + seen_choice_order.count(rev_order),
        )
        self.assertTrue(all(n == 4 for n in seen_score_levels))

    def test_tight_box_tightens_sloppy_coarse_box_to_exact_subject_silhouette(self):
        board = np.full((400, 400, 3), (45, 52, 60), dtype=np.uint8)
        true_silhouette = [180, 170, 30, 48]
        _draw_striped_figure(board, true_silhouette)
        # Coarse proposal is oversized (includes generous surrounding clutter).
        sloppy_coarse = (160, 155, 70, 80)

        def mock_tight_jev(state, questions, assets):
            self._validate_wire_contract(state, questions, assets)
            answers = {
                "show0": {"noul": 0.92},
                "hide0": {"noul": 0.04},
                "box0": {"box": _norm_box(0.25, 0.25, 0.75, 0.75)},
            }
            answers.update(
                _identity_answers(
                    questions,
                    assets,
                    state=state,
                    choice="exact_match",
                    exact_prob=0.94,
                    score=2.95,
                    detect_fn=_find_red_striped_target,
                )
            )
            return {"answers": answers}

        self.ask.side_effect = mock_tight_jev
        checks = pyramid.verify_query(
            finder.Jev("mock-key"),
            board,
            "red-and-white striped figure",
            [(sloppy_coarse, 2)],
            center_focus=True,
        )
        chk = checks[0]
        self.assertTrue(chk["accepted"])
        self.assertTrue(chk["identity_passed"])
        self.assertEqual(chk["identity_choice"], "exact_match")
        self.assertAlmostEqual(chk["identity_exact_prob"], 0.94)
        self.assertAlmostEqual(chk["identity_score"], 2.95)
        self.assertEqual(chk["estimate"], chk["tight_box"])
        raw_detected = [180, 170, 30, 45]  # _draw_striped_figure bottom 3px are white
        expected_expanded = list(
            pyramid._expand_box(
                raw_detected,
                board.shape,
                frac=pyramid.TIGHT_BOX_MARGIN_FRAC,
                min_pad=1,
            )
        )
        self.assertEqual(chk["tight_box"], expected_expanded)
        # Gentle symmetric outward margin avoids clipping while staying far tighter than coarse.
        self.assertGreaterEqual(pyramid.iou(chk["estimate"], true_silhouette), 0.78)
        self.assertLess(
            chk["estimate"][2] * chk["estimate"][3],
            0.5 * (sloppy_coarse[2] * sloppy_coarse[3]),
        )

        # Edge clamping check: box touching (0, 0) expands outward without negative origin.
        edge_expanded = pyramid._expand_box((0, 0, 20, 40), board.shape)
        self.assertEqual(edge_expanded, (0, 0, 21, 42))

    def test_crowded_several_2x2_subdivision_and_resilient_ior_retry(self):
        # 1) _locate_tile_with_ior: IOR_MAX_PER_TILE=8, probe at >=0.45 when multi=="one",
        # and repeat-mask retry when a round leaks onto an already-masked box (iou > 0.35).
        board = np.full((360, 360, 3), (45, 52, 60), dtype=np.uint8)
        gt8 = [
            (20 + (i % 4) * 80, 30 + (i // 4) * 140, 24, 34)
            for i in range(8)
        ]
        for b in gt8:
            _draw_striped_figure(board, b)

        # Case 1a: 8 targets on one tile -> IOR uncovers all 8 (IOR_MAX_PER_TILE == 8).
        def mock_8_ior(state, questions, assets):
            self._validate_wire_contract(state, questions, assets)
            px = cv.imdecode(
                np.frombuffer(assets[state["tile"]].data, np.uint8), cv.IMREAD_COLOR
            )
            found = _find_all_red_striped_targets(px)
            return {
                "answers": {
                    "present": {"noul": 0.90 if found else 0.04},
                    "locate": {
                        "box": found[0] if found else _norm_box(0.1, 0.1, 0.2, 0.2),
                        "confidence": 0.9 if found else 0.1,
                    },
                    "multi": {
                        "choice": "several"
                        if len(found) >= 2
                        else ("one" if len(found) == 1 else "none")
                    },
                }
            }

        self.ask.side_effect = mock_8_ior
        dets = pyramid._locate_tile_with_ior(
            finder.Jev("mock-key"), board, "striped figure", (0, 0, 360, 360), find_all=True
        )
        self.assertEqual(len(dets), 8)

        # Case 1b: multi=="one" with score==0.46 (>=0.45) probes once, hits repeat once, expands mask,
        # retries 1 more round and uncovers hidden 2nd target!
        call_seq = {"n": 0}
        seen_masks = []

        def mock_repeat_retry(state, questions, assets):
            self._validate_wire_contract(state, questions, assets)
            px = cv.imdecode(
                np.frombuffer(assets[state["tile"]].data, np.uint8), cv.IMREAD_COLOR
            )
            gray_pixels = int(np.all(np.abs(px.astype(int) - 128) <= 6, axis=2).sum())
            seen_masks.append(gray_pixels)
            call_seq["n"] += 1
            if call_seq["n"] == 1:
                return {
                    "answers": {
                        "present": {"noul": 0.46},
                        "locate": {"box": _norm_box(0.10, 0.10, 0.25, 0.25), "confidence": 0.8},
                        "multi": {"choice": "one"},
                    }
                }
            if call_seq["n"] == 2:
                # Overlapping repeat (IoU > 0.35 with first box) triggers mask expansion + retry!
                return {
                    "answers": {
                        "present": {"noul": 0.62},
                        "locate": {"box": _norm_box(0.11, 0.11, 0.26, 0.26), "confidence": 0.8},
                        "multi": {"choice": "one"},
                    }
                }
            if call_seq["n"] == 3:
                return {
                    "answers": {
                        "present": {"noul": 0.81},
                        "locate": {"box": _norm_box(0.65, 0.65, 0.80, 0.80), "confidence": 0.85},
                        "multi": {"choice": "none"},
                    }
                }
            return {
                "answers": {
                    "present": {"noul": 0.04},
                    "locate": {"box": _norm_box(0.1, 0.1, 0.2, 0.2), "confidence": 0.1},
                    "multi": {"choice": "none"},
                }
            }

        self.ask.side_effect = mock_repeat_retry
        retry_dets = pyramid._locate_tile_with_ior(
            finder.Jev("mock-key"), board, "striped figure", (0, 0, 360, 360), find_all=True
        )
        self.assertEqual(len(retry_dets), 2)
        # Expanded mask on round 3 paints strictly more gray pixels than round 2.
        self.assertGreater(seen_masks[2], seen_masks[1])

        # 2) Crowded multi=="several" 2x2 subdivision triggers in find_all even with high score >= 0.45.
        big_board = np.full((1100, 1500, 3), (45, 52, 60), dtype=np.uint8)
        _draw_striped_figure(big_board, (120, 120, 24, 34))
        _draw_striped_figure(big_board, (180, 140, 24, 34))

        seen_screen_batches = []
        seen_sub_sizes = []

        def mock_crowded_subdiv(state, questions, assets):
            self._validate_wire_contract(state, questions, assets)
            if "tile" in state:
                px = cv.imdecode(
                    np.frombuffer(assets[state["tile"]].data, np.uint8), cv.IMREAD_COLOR
                )
                found = _find_all_red_striped_targets(px)
                return {
                    "answers": {
                        "present": {"noul": 0.90 if found else 0.04},
                        "locate": {
                            "box": found[0] if found else _norm_box(0.1, 0.1, 0.2, 0.2),
                            "confidence": 0.90 if found else 0.1,
                        },
                        "multi": {
                            "choice": "several"
                            if len(found) >= 2
                            else ("one" if len(found) == 1 else "none")
                        },
                    }
                }
            if all(qid.isdigit() for qid in questions):
                seen_screen_batches.append(len(questions))
                answers = {}
                for qid, q in questions.items():
                    px = cv.imdecode(
                        np.frombuffer(assets[q["instructions"]["tile"]].data, np.uint8),
                        cv.IMREAD_COLOR,
                    )
                    seen_sub_sizes.append(px.shape[:2])
                    answers[qid] = {"noul": 0.80 if _find_all_red_striped_targets(px) else 0.04}
                return {"answers": answers}
            answers = {}
            for qid, q in questions.items():
                inst = q["instructions"]
                tag = (
                    inst.get("crop")
                    or inst.get("closeup")
                    or inst.get("specimen")
                    or state.get("crop")
                    or state.get("closeup")
                    or state.get("specimen")
                )
                px = cv.imdecode(
                    np.frombuffer(assets[tag].data, np.uint8), cv.IMREAD_COLOR
                )
                if qid.startswith("present"):
                    answers[qid] = {"noul": 0.88 if _find_red_striped_target(px) else 0.04}
                elif qid.startswith("box"):
                    det = _find_red_striped_target(px) or _norm_box(0.3, 0.3, 0.7, 0.7)
                    answers[qid] = {"box": det, "confidence": 0.92}
                elif qid.startswith(("show", "hide")):
                    answers[qid] = {"noul": 0.90 if _find_red_striped_target(px) else 0.04}
            answers.update(
                _identity_answers(
                    questions, assets, state=state, detect_fn=_find_red_striped_target
                )
            )
            return {"answers": answers}

        self.ask.side_effect = mock_crowded_subdiv
        res = finder.find_anything(big_board, "striped figure", "mock-key", find_all=True)
        self.assertEqual(res["status"], "found")
        self.assertGreaterEqual(res["match_count"], 2)
        self.assertTrue(any(r.get("subdivided") for r in res["regions"]))
        self.assertTrue(seen_screen_batches and all(b <= 4 for b in seen_screen_batches))

    def test_global_masked_pass2_uncovers_shadowed_neighbor_on_multitile_board(self):
        # 1000x800 multi-tile board where Pass 1 only notices loud Figure A;
        # after Pass 1 paints Figure A gray (+4px), Global Pass 2 screens with the
        # masked-gray prompt, uncovers Figure B, and passes A as sibling_boxes.
        board = np.full((800, 1000, 3), (45, 52, 60), dtype=np.uint8)
        # Place fig_a + fig_b inside overlap of Tile 0 (x=0..308) and Tile 1 (x=231..539)
        # so >=2 tiles are active in Pass 1 and Pass 2 runs board-wide masked screening.
        fig_a = [232, 180, 24, 42]
        fig_b = [285, 180, 22, 42]
        _draw_striped_figure(board, fig_a)
        _draw_striped_figure(board, fig_b)

        saw_masked_screen = False
        saw_pass2_gray_mask = False

        def mock_pass2_jev(state, questions, assets):
            nonlocal saw_masked_screen, saw_pass2_gray_mask
            self._validate_wire_contract(state, questions, assets)
            if "tile" in state:
                px = cv.imdecode(
                    np.frombuffer(assets[state["tile"]].data, np.uint8), cv.IMREAD_COLOR
                )
                found = _find_all_red_striped_targets(px)
                # Pass 1 simulates missing shadowed neighbor fig_b until Global Pass 2's
                # board-wide masked screen runs and masks out locked Pass-1 hit fig_a.
                if not saw_masked_screen:
                    picked = [found[0]] if len(found) >= 2 else found
                    if picked:
                        gray_count = int(
                            np.all(np.abs(px.astype(int) - 128) <= 6, axis=2).sum()
                        )
                        if gray_count > 200:
                            picked = []
                else:
                    picked = found
                    if picked:
                        saw_pass2_gray_mask = True
                return {
                    "answers": {
                        "present": {"noul": 0.90 if picked else 0.04},
                        "locate": {
                            "box": picked[0] if picked else _norm_box(0.1, 0.1, 0.2, 0.2),
                            "confidence": 0.90 if picked else 0.1,
                        },
                        "multi": {"choice": "one" if picked else "none"},
                    }
                }
            if all(qid.isdigit() for qid in questions):
                answers = {}
                for qid, q in questions.items():
                    if "Ignoring any solid gray masked-out boxes" in q["instructions"]["question"]:
                        saw_masked_screen = True
                    px = cv.imdecode(
                        np.frombuffer(assets[q["instructions"]["tile"]].data, np.uint8),
                        cv.IMREAD_COLOR,
                    )
                    answers[qid] = {
                        "noul": 0.82 if _find_all_red_striped_targets(px) else 0.04
                    }
                return {"answers": answers}
            answers = {}
            for qid, q in questions.items():
                inst = q["instructions"]
                tag = (
                    inst.get("crop")
                    or inst.get("closeup")
                    or inst.get("specimen")
                    or state.get("crop")
                    or state.get("closeup")
                    or state.get("specimen")
                )
                px = cv.imdecode(
                    np.frombuffer(assets[tag].data, np.uint8), cv.IMREAD_COLOR
                )
                if qid.startswith("present"):
                    answers[qid] = {"noul": 0.90 if _find_red_striped_target(px) else 0.04}
                elif qid.startswith("box"):
                    det = _find_red_striped_target(px) or _norm_box(0.3, 0.3, 0.7, 0.7)
                    answers[qid] = {"box": det, "confidence": 0.92}
                elif qid.startswith(("show", "hide")):
                    answers[qid] = {"noul": 0.91 if _find_red_striped_target(px) else 0.04}
            answers.update(
                _identity_answers(
                    questions, assets, state=state, detect_fn=_find_red_striped_target
                )
            )
            return {"answers": answers}

        self.ask.side_effect = mock_pass2_jev
        res = finder.find_anything(board, "striped figure", "mock-key", find_all=True)
        self.assertTrue(saw_masked_screen)
        self.assertTrue(saw_pass2_gray_mask)
        self.assertEqual(res["status"], "found")
        self.assertEqual(res["match_count"], 2)
        self.assertGreaterEqual(
            max(pyramid.iou(m["box_xywh"], fig_a) for m in res["matches"]), 0.70
        )
        self.assertGreaterEqual(
            max(pyramid.iou(m["box_xywh"], fig_b) for m in res["matches"]), 0.70
        )
        self.assertTrue(any(c.get("global_pass") == 2 and c["accepted"] for c in res["checks"]))

    def test_wave2_single_instance_uses_185x_zoom_and_premasks_siblings(self):
        board = np.full((500, 500, 3), (45, 52, 60), dtype=np.uint8)
        cand_a = (180, 200, 32, 44)
        cand_b = (224, 200, 32, 44)
        _draw_striped_figure(board, cand_a)
        _draw_striped_figure(board, cand_b)

        seen_crops = []

        def mock_wave2(state, questions, assets):
            self._validate_wire_contract(state, questions, assets)
            answers = {}
            for qid, q in questions.items():
                if qid.startswith("present"):
                    self.assertIn("center of `crop`", q["instructions"]["question"])
                    tag = q["instructions"].get("crop") or state["crop"]
                    px = cv.imdecode(
                        np.frombuffer(assets[tag].data, np.uint8), cv.IMREAD_COLOR
                    )
                    seen_crops.append(px)
                    # Only the single centered target must remain unmasked inside the 1.85x crop!
                    det = _find_red_striped_target(px)
                    self.assertIsNotNone(det)
                    self.assertGreater(det["left"], 0.25)
                    self.assertLess(det["right"], 0.75)
                    answers[qid] = {"noul": 0.90}
                elif qid.startswith("box"):
                    answers[qid] = {
                        "box": _norm_box(0.30, 0.25, 0.70, 0.75),
                        "confidence": 0.91,
                    }
            return {"answers": answers}

        self.ask.side_effect = mock_wave2
        refined = pyramid.refine_query(
            finder.Jev("mock-key"),
            board,
            "striped figure",
            [(cand_a, 1), (cand_b, 1)],
            single_instance=True,
        )
        self.assertEqual(len(refined), 2)
        self.assertEqual(len(seen_crops), 2)
        self.assertEqual(tuple(refined[0]["box_xywh"]), pyramid.zoom(cand_a, board.shape, 1.85))
        self.assertEqual(tuple(refined[1]["box_xywh"]), pyramid.zoom(cand_b, board.shape, 1.85))

    def test_wave3_center_focus_138x_tight_agreement_and_order_balanced_choice_avg(self):
        board = np.full((400, 400, 3), (45, 52, 60), dtype=np.uint8)
        true_fig = [180, 175, 32, 48]
        _draw_striped_figure(board, true_fig)

        # Case A: box0 drifts onto corner clutter (iou < 0.2), while tight_box0 aligns with coarse;
        # plus fwd leans decoy (0.40) while rev leans exact_match (0.64) -> avg = 0.52 >= 0.45 passes!
        def mock_balanced_pass(state, questions, assets):
            self._validate_wire_contract(state, questions, assets)
            answers = {
                "show0": {"noul": 0.88},
                "hide0": {"noul": 0.05},
                "box0": {"box": _norm_box(0.01, 0.01, 0.14, 0.14)},
                "id_choice_fwd0": {
                    "choice": "similar_decoy",
                    "confidence": 0.52,
                    "probabilities": {
                        "wrong_object": 0.08,
                        "similar_decoy": 0.52,
                        "exact_match": 0.40,
                    },
                },
                "id_choice_rev0": {
                    "choice": "exact_match",
                    "confidence": 0.64,
                    "probabilities": {
                        "exact_match": 0.64,
                        "similar_decoy": 0.30,
                        "wrong_object": 0.06,
                    },
                },
                "id_score0": {"score": 2.45, "confidence": 0.85},
                "id_subject0": {"noul": 0.90},
                "id_literal0": {"noul": 0.90},
                "id_pattern0": {"noul": 0.90},
            }
            answers.update(
                _identity_answers(
                    {k: v for k, v in questions.items() if k.startswith("tight_box")},
                    assets,
                    state=state,
                    detect_fn=_find_red_striped_target,
                )
            )
            return {"answers": answers}

        self.ask.side_effect = mock_balanced_pass
        checks = pyramid.verify_query(
            finder.Jev("mock-key"),
            board,
            "striped figure",
            [(tuple(true_fig), 2)],
            center_focus=True,
        )
        chk = checks[0]
        self.assertEqual(tuple(chk["box_xywh"]), pyramid.zoom(tuple(true_fig), board.shape, 1.38))
        self.assertGreaterEqual(chk["overlap"], 0.78)
        self.assertEqual(chk["identity_choice"], "exact_match")
        self.assertAlmostEqual(chk["identity_exact_prob"], 0.52)
        self.assertTrue(chk["identity_passed"])
        self.assertTrue(chk["accepted"])

        # Case B: averaged P(exact_match) = (0.50 + 0.34)/2 = 0.42 < 0.52 -> rejected cleanly!
        def mock_balanced_reject(state, questions, assets):
            out = mock_balanced_pass(state, questions, assets)
            out["answers"]["id_choice_fwd0"]["probabilities"] = {
                "wrong_object": 0.05,
                "similar_decoy": 0.45,
                "exact_match": 0.50,
            }
            out["answers"]["id_choice_rev0"]["probabilities"] = {
                "exact_match": 0.34,
                "similar_decoy": 0.58,
                "wrong_object": 0.08,
            }
            return out

        self.ask.side_effect = mock_balanced_reject
        rejected = pyramid.verify_query(
            finder.Jev("mock-key"),
            board,
            "striped figure",
            [(tuple(true_fig), 2)],
            center_focus=True,
        )
        self.assertAlmostEqual(rejected[0]["identity_exact_prob"], 0.42)
        self.assertFalse(rejected[0]["identity_passed"])
        self.assertFalse(rejected[0]["accepted"])

        # Case C: disembodied scrap (id_subject < 0.58), wrong hue (id_literal < 0.50),
        # or 1-band/solid garment (id_pattern < 0.56) rejects cleanly
        # even when id_choice and id_score are borderline high.
        def mock_subject_veto(state, questions, assets):
            out = mock_balanced_pass(state, questions, assets)
            out["answers"]["id_subject0"] = {"noul": 0.25}
            return out

        self.ask.side_effect = mock_subject_veto
        veto_chk = pyramid.verify_query(
            finder.Jev("mock-key"),
            board,
            "striped figure",
            [(tuple(true_fig), 2)],
            center_focus=True,
        )[0]
        self.assertFalse(veto_chk["identity_passed"])
        self.assertFalse(veto_chk["accepted"])

        def mock_literal_veto(state, questions, assets):
            out = mock_balanced_pass(state, questions, assets)
            out["answers"]["id_literal0"] = {"noul": 0.30}
            return out

        self.ask.side_effect = mock_literal_veto
        lit_chk = pyramid.verify_query(
            finder.Jev("mock-key"),
            board,
            "striped figure",
            [(tuple(true_fig), 2)],
            center_focus=True,
        )[0]
        self.assertFalse(lit_chk["identity_passed"])
        self.assertFalse(lit_chk["accepted"])

        def mock_pattern_veto(state, questions, assets):
            out = mock_balanced_pass(state, questions, assets)
            out["answers"]["id_pattern0"] = {"noul": 0.28}
            return out

        self.ask.side_effect = mock_pattern_veto
        pat_chk = pyramid.verify_query(
            finder.Jev("mock-key"),
            board,
            "striped figure",
            [(tuple(true_fig), 2)],
            center_focus=True,
        )[0]
        self.assertFalse(pat_chk["identity_passed"])
        self.assertFalse(pat_chk["accepted"])

    def test_same_hit_box_dedupes_vertical_shifts_without_merging_peers(self):
        # Two vertically shifted boxes on the same slim subject (IoU ~0.27, ioa ~0.44) deduplicate cleanly.
        self.assertTrue(
            pyramid._same_hit_box((618, 893, 28, 69), (609, 924, 30, 61))
        )
        # Adjacent distinct figures on the crowd scene remain distinct.
        self.assertFalse(
            pyramid._same_hit_box((618, 893, 28, 69), (549, 993, 41, 84))
        )
        self.assertFalse(
            pyramid._same_hit_box((675, 1276, 37, 91), (808, 1303, 34, 73))
        )

    def test_specimen_pad_rescue_causal_and_fragment_collapse_guard(self):
        # 1) _tight_crop_region keeps focused isolation with >=4px minimum pad.
        tight = pyramid._tight_crop_region((100, 100, 30, 40), (400, 400, 3))
        self.assertEqual(tight, (95, 94, 40, 52))

        # 2) Partial/tiny Wave-2 crop (<38 or <20) expands to at least 92px context.
        board = np.full((360, 360, 3), (45, 52, 60), dtype=np.uint8)
        partial = (160, 160, 32, 18)
        _draw_striped_figure(board, (150, 130, 42, 60))

        def mock_small_wave2(state, questions, assets):
            self._validate_wire_contract(state, questions, assets)
            return {
                "answers": {
                    "present0": {"noul": 0.85},
                    "box0": {"box": _norm_box(0.3, 0.2, 0.7, 0.75), "confidence": 0.9},
                }
            }

        self.ask.side_effect = mock_small_wave2
        ref = pyramid.refine_query(
            finder.Jev("mock-key"), board, "striped figure", [(partial, 1)], single_instance=True
        )[0]
        self.assertGreaterEqual(ref["box_xywh"][2], 92)
        self.assertGreaterEqual(ref["box_xywh"][3], 92)

        # 3) Clean 4.5x+ causal contrast (0.48 -> 0.02, drop=0.46) passes causal gate,
        # while a <0.45*c_area torso sliver tight_box on a compact coarse (<68px) does NOT collapse base_est.
        _draw_striped_figure(board, (170, 160, 40, 60))

        def mock_rescue_and_guard(state, questions, assets):
            self._validate_wire_contract(state, questions, assets)
            answers = {
                "show0": {"noul": 0.48},
                "hide0": {"noul": 0.02},
                "box0": {"box": _norm_box(0.25, 0.20, 0.75, 0.80)},
                "tight_box0": {"box": _norm_box(0.40, 0.40, 0.56, 0.58)},
            }
            answers.update(
                _identity_answers(
                    {k: v for k, v in questions.items() if not k.startswith("tight_box")},
                    choice="exact_match",
                    exact_prob=0.60,
                    score=2.25,
                    subject_prob=0.62,
                )
            )
            return {"answers": answers}

        self.ask.side_effect = mock_rescue_and_guard
        chk = pyramid.verify_query(
            finder.Jev("mock-key"), board, "striped figure", [((170, 160, 40, 60), 2)], center_focus=True
        )[0]
        self.assertTrue(chk["causal_passed"])
        self.assertTrue(chk["accepted"])
        self.assertGreaterEqual(chk["estimate"][2] * chk["estimate"][3], 0.45 * 40 * 60)

    def test_cli_exits_1_when_both_reference_and_find_are_omitted(self):
        with tempfile.TemporaryDirectory() as td:
            scene_path = Path(td) / "scene.png"
            cv.imwrite(str(scene_path), self.scene[:120, :120])
            with patch("sys.stderr"), self.assertRaises(SystemExit) as ctx:
                finder.main([str(scene_path), "--offline"])
            self.assertEqual(ctx.exception.code, 1)
        self.ask.assert_not_called()

    def test_shared_state_packing_law_bills_each_image_once_across_verify_refine_relocate(
        self,
    ):
        board = np.full((500, 500, 3), (45, 52, 60), dtype=np.uint8)
        cands = [((100, 120, 40, 50), 2), ((260, 240, 40, 50), 1)]
        captured = []
        cap_lock = threading.Lock()

        def spy_ask(state, questions, assets):
            self._validate_wire_contract(state, questions, assets)
            with cap_lock:
                captured.append((dict(state), dict(questions), sorted(assets)))
            answers = {}
            for qid in questions:
                if qid.startswith(("present", "show", "detail")):
                    answers[qid] = {"noul": 0.90}
                elif qid.startswith("hide"):
                    answers[qid] = {"noul": 0.05}
                elif qid.startswith("box"):
                    answers[qid] = {"box": _norm_box(0.3, 0.3, 0.7, 0.7), "confidence": 0.9}
            answers.update(_identity_answers(questions, state=state))
            return {"answers": answers}

        self.ask.side_effect = spy_ask
        client = finder.Jev("mock-key")

        # 1) verify_query (standard): 2 unmasked shared-state requests + 1 isolated hide batch.
        captured.clear()
        pyramid.verify_query(client, board, "striped figure", cands)
        unmasked_calls = [c for c in captured if "show0" in c[1]]
        hide_calls = [c for c in captured if "hide0" in c[1]]
        self.assertEqual(len(unmasked_calls), 2)
        self.assertEqual(len(hide_calls), 1)
        for state, questions, asset_keys in unmasked_calls:
            self.assertEqual(state["closeup"], "img-view-0")
            self.assertEqual(state["specimen"], "img-tight-0")
            self.assertEqual(asset_keys, ["img-tight-0", "img-view-0"])
            self.assertNotIn("hide0", questions)
            for q in questions.values():
                self.assertNotIn("closeup", q["instructions"])
                self.assertNotIn("specimen", q["instructions"])
        h_state, h_questions, h_assets = hide_calls[0]
        self.assertEqual(h_state, {"target": "striped figure"})
        self.assertEqual(h_assets, ["img-hide-0", "img-hide-1"])
        self.assertEqual(set(h_questions), {"hide0", "hide1"})
        self.assertEqual(h_questions["hide0"]["instructions"]["closeup"], "img-hide-0")
        self.assertEqual(h_questions["hide1"]["instructions"]["closeup"], "img-hide-1")

        # 2) verify_query (context_review=True): omit duplicate specimen key + isolate hide batch.
        captured.clear()
        pyramid.verify_query(client, board, "striped figure", cands, context_review=True)
        unmasked_calls = [c for c in captured if "show0" in c[1]]
        hide_calls = [c for c in captured if "hide0" in c[1]]
        self.assertEqual(len(unmasked_calls), 2)
        self.assertEqual(len(hide_calls), 1)
        for state, questions, asset_keys in unmasked_calls:
            self.assertEqual(state["closeup"], "img-view-0")
            self.assertNotIn("specimen", state)
            self.assertEqual(asset_keys, ["img-view-0"])
            self.assertNotIn("tight_box0", questions)
            self.assertNotIn("hide0", questions)
        h_state, h_questions, h_assets = hide_calls[0]
        self.assertEqual(h_state, {"target": "striped figure"})
        self.assertEqual(h_assets, ["img-hide-0", "img-hide-1"])
        self.assertEqual(set(h_questions), {"hide0", "hide1"})

        # 3) refine_query: 1 parallel request per candidate, crop in state (paid 1x instead of 2x).
        captured.clear()
        pyramid.refine_query(client, board, "striped figure", cands)
        self.assertEqual(len(captured), 2)
        for state, questions, asset_keys in captured:
            self.assertEqual(state["crop"], "img-zoom-0")
            self.assertEqual(asset_keys, ["img-zoom-0"])
            self.assertNotIn("crop", questions["present0"]["instructions"])
            self.assertNotIn("crop", questions["box0"]["instructions"])

        # 4) _relocate_query: 2 unmasked shared-state view requests + 1 isolated mask batch.
        captured.clear()
        views = pyramid._relocate_query(client, board, "striped figure", cands[0][0], [])
        self.assertEqual(len(views), 2)
        unmasked_views = [c for c in captured if "detail0" in c[1]]
        mask_batches = [c for c in captured if "hide0" in c[1]]
        self.assertEqual(len(unmasked_views), 2)
        self.assertEqual(len(mask_batches), 1)
        for state, questions, asset_keys in unmasked_views:
            self.assertEqual(state["view"], "img-view-0")
            self.assertEqual(asset_keys, ["img-view-0"])
            self.assertNotIn("hide0", questions)
            for qid in ("show0", "detail0", "box0"):
                self.assertNotIn("view", questions[qid]["instructions"])
        m_state, m_questions, m_assets = mask_batches[0]
        self.assertEqual(m_state, {"target": "striped figure"})
        self.assertEqual(m_assets, ["img-mask-0", "img-mask-1"])
        self.assertEqual(set(m_questions), {"hide0", "hide1"})
        self.assertEqual(m_questions["hide0"]["instructions"]["view"], "img-mask-0")
        self.assertEqual(m_questions["hide1"]["instructions"]["view"], "img-mask-1")

    def test_calibrated_choice_mad_veto_and_balanced_multi_rev(self):
        # 1) _choice_prob_map uses jev.choice_probabilities formula inversion:
        # for K=3 and confidence=0.4, p_max = (1 + 2*0.4)/3 = 0.6 (not 0.4).
        probs = pyramid._choice_prob_map({"choice": "exact_match", "confidence": 0.4})
        self.assertAlmostEqual(probs["exact_match"], 0.6, places=6)
        self.assertAlmostEqual(probs["similar_decoy"], 0.2, places=6)
        self.assertAlmostEqual(probs["wrong_object"], 0.2, places=6)

        # 2) Bimodal score distribution vetoes identity_ok via score_mad_confidence < 0.30.
        board = np.zeros((320, 320, 3), dtype=np.uint8)
        client = finder.Jev("mock-key")

        def run_with_score_probs(score_val, score_probs):
            self.ask.side_effect = lambda s, q, a: {
                "answers": {
                    "show0": {"noul": 0.92},
                    "hide0": {"noul": 0.03},
                    "box0": {"box": _norm_box(0.25, 0.25, 0.75, 0.75)},
                    **_identity_answers(q, state=s),
                    "id_score0": {
                        "score": score_val,
                        "probabilities": score_probs,
                    },
                }
            }
            return pyramid.verify_query(
                client, board, "striped figure", [((120, 120, 80, 80), 1)]
            )[0]

        bimodal = run_with_score_probs(
            2.01, {"0": 0.33, "1": 0.0, "2": 0.0, "3": 0.67}
        )
        self.assertLess(bimodal["identity_score_mad_conf"], 0.30)
        self.assertFalse(bimodal["identity_passed"])
        self.assertFalse(bimodal["accepted"])
        self.assertIn("bimodal score", bimodal["rejection_reasons"])

        split_50_50 = run_with_score_probs(
            1.50, {"0": 0.5, "1": 0.0, "2": 0.0, "3": 0.5}
        )
        self.assertAlmostEqual(split_50_50["identity_score_mad_conf"], 0.0, places=4)
        self.assertFalse(split_50_50["identity_passed"])
        self.assertIn("bimodal score", split_50_50["rejection_reasons"])

        peaked = run_with_score_probs(
            2.60, {"0": 0.0, "1": 0.1, "2": 0.2, "3": 0.7}
        )
        self.assertGreaterEqual(peaked["identity_score_mad_conf"], 0.30)
        self.assertTrue(peaked["identity_passed"])
        self.assertTrue(peaked["accepted"])

        # 3) locate_query(detect_multi=True) sends reversed multi_rev and averages probabilities.
        seen_qs = {}

        def mock_balanced_multi(state, questions, assets):
            self._validate_wire_contract(state, questions, assets)
            seen_qs.update(questions)
            return {
                "answers": {
                    "present": {"noul": 0.88},
                    "locate": {"box": _norm_box(0.2, 0.2, 0.4, 0.4), "confidence": 0.9},
                    # Order-biased forward leans "one" (0.52 vs 0.40); reversed strongly picks "several" (0.82).
                    "multi": {
                        "choice": "one",
                        "probabilities": {"none": 0.08, "one": 0.52, "several": 0.40},
                    },
                    "multi_rev": {
                        "choice": "several",
                        "probabilities": {"several": 0.82, "one": 0.14, "none": 0.04},
                    },
                }
            }

        self.ask.side_effect = mock_balanced_multi
        res = pyramid.locate_query(
            client, board, "striped figure", (0, 0, 320, 320), detect_multi=True
        )
        self.assertEqual(list(seen_qs["multi"]["criteria"]), ["none", "one", "several"])
        self.assertEqual(
            list(seen_qs["multi_rev"]["criteria"]), ["several", "one", "none"]
        )
        self.assertEqual(res["multi"], "several")
        self.assertAlmostEqual(res["multi_probabilities"]["several"], 0.61, places=4)

        # Legacy mock returning only `multi` (without `multi_rev`) still works cleanly.
        self.ask.side_effect = lambda s, q, a: {
            "answers": {
                "present": {"noul": 0.85},
                "locate": {"box": _norm_box(0.2, 0.2, 0.4, 0.4)},
                "multi": {"choice": "one"},
            }
        }
        legacy = pyramid.locate_query(
            client, board, "striped figure", (0, 0, 320, 320), detect_multi=True
        )
        self.assertEqual(legacy["multi"], "one")

    def test_over_5k_find_all_frontier_keeps_all_four_hot_quadrants(self):
        # 6000x3600 (>5K) board with 4 solid red targets in ALL 4 corners
        # (solid blocks survive 3.3x coarse quadrant downscaling cleanly).
        big_board = np.full((3600, 6000, 3), (45, 52, 60), dtype=np.uint8)
        corners = [
            (180, 180, 80, 100),
            (5720, 180, 80, 100),
            (180, 3300, 80, 100),
            (5720, 3300, 80, 100),
        ]
        for cx, cy, cw, ch in corners:
            big_board[cy : cy + ch, cx : cx + cw] = (25, 25, 235)

        def mock_5k_screen(state, questions, assets):
            self._validate_wire_contract(state, questions, assets)
            answers = {}
            for qid, q in questions.items():
                px = cv.imdecode(
                    np.frombuffer(assets[q["instructions"]["tile"]].data, np.uint8),
                    cv.IMREAD_COLOR,
                )
                answers[qid] = {"noul": 0.88 if _find_red_striped_target(px) else 0.02}
            return {"answers": answers}

        self.ask.side_effect = mock_5k_screen
        tiles, levels = pyramid.frontier_query(
            finder.Jev("mock-key"),
            big_board,
            "red striped figure",
            max_hot_tiles=pyramid.MAX_TILES_ALL,
            min_screen_score=pyramid.MIN_SCREEN_SCORE_ALL,
            find_all=True,
        )
        # Level 0 screened all 4 coarse quadrants; all 4 stayed hot (never truncated to [:2]).
        self.assertEqual(len(levels[0]), 4)
        self.assertEqual(len(levels[1]), 16)
        # Returned hot tiles cover all 4 corner targets across the entire >5K board.
        for cx, cy, cw, ch in corners:
            self.assertTrue(
                any(
                    tx <= cx and ty <= cy and tx + tw >= cx + cw and ty + th >= cy + ch
                    for tx, ty, tw, th in tiles
                ),
                f"Corner target {(cx, cy, cw, ch)} missed by find_all frontier tiles",
            )

    def test_find_all_budget_and_stop_reasons(self):
        # 1) SearchBudget.exhausted covers requests, tokens, and elapsed seconds.
        fake_client = Mock()
        fake_client.metrics.return_value = {"requests": 5, "input_tokens": 25000}
        now = time.monotonic()
        self.assertFalse(
            pyramid.SearchBudget(max_requests=6, max_tokens=30000, max_seconds=60.0).exhausted(
                fake_client, now
            )
        )
        self.assertTrue(pyramid.SearchBudget(max_requests=5).exhausted(fake_client, now))
        self.assertTrue(pyramid.SearchBudget(max_tokens=25000).exhausted(fake_client, now))
        self.assertTrue(pyramid.SearchBudget(max_seconds=0.0).exhausted(fake_client, now - 0.01))

        # 2) budget_exhausted stops search cleanly with truncated=True, stop_reason="budget_exhausted".
        scene = np.full((280, 280, 3), (45, 52, 60), dtype=np.uint8)
        for box in ([24, 28, 26, 36], [126, 34, 26, 36], [208, 178, 26, 36]):
            _draw_striped_figure(scene, box)

        budget_client = Mock()
        budget_state = {"requests": 0}
        budget_client.metrics.side_effect = lambda: {
            "requests": budget_state["requests"],
            "input_tokens": budget_state["requests"] * 1000,
        }

        def counted_ask(state, questions, assets):
            budget_state["requests"] += 1
            if "tile" in state:
                return {
                    "answers": {
                        "present": {"noul": 0.90},
                        "locate": {"box": _norm_box(0.08, 0.10, 0.18, 0.23), "confidence": 0.9},
                        "multi": {"choice": "several"},
                    }
                }
            return {"answers": {}}

        budget_client.ask.side_effect = counted_ask
        budget_res = pyramid.search_query(
            budget_client,
            scene,
            "striped figure",
            find_all=True,
            budget=pyramid.SearchBudget(max_requests=1),
        )
        self.assertTrue(budget_res["truncated"])
        self.assertEqual(budget_res["stop_reason"], "budget_exhausted")
        self.assertEqual(budget_state["requests"], 1)

        # 3) max_matches caps a 3-target board at 2 -> truncated=True, stop_reason="max_matches".
        def mock_3_targets(state, questions, assets):
            self._validate_wire_contract(state, questions, assets)
            if "tile" in state:
                px = cv.imdecode(
                    np.frombuffer(assets[state["tile"]].data, np.uint8), cv.IMREAD_COLOR
                )
                found = _find_all_red_striped_targets(px)
                multi = (
                    "several"
                    if len(found) >= 2
                    else ("one" if len(found) == 1 else "none")
                )
                return {
                    "answers": {
                        "present": {"noul": 0.91 if found else 0.04},
                        "locate": {
                            "box": found[0] if found else _norm_box(0.1, 0.1, 0.2, 0.2),
                            "confidence": 0.9 if found else 0.1,
                        },
                        "multi": {"choice": multi},
                    }
                }
            answers = {}
            for qid, q in questions.items():
                inst = q["instructions"]
                tag = (
                    inst.get("crop")
                    or inst.get("closeup")
                    or state.get("crop")
                    or state.get("closeup")
                )
                px = cv.imdecode(
                    np.frombuffer(assets[tag].data, np.uint8), cv.IMREAD_COLOR
                )
                h, w = px.shape[:2]
                sub = px[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4]
                if qid.startswith("present"):
                    answers[qid] = {"noul": 0.90 if _find_red_striped_target(px) else 0.04}
                elif qid.startswith("box"):
                    inner = _find_red_striped_target(sub)
                    best = (
                        _norm_box(
                            0.25 + 0.5 * inner["left"],
                            0.25 + 0.5 * inner["top"],
                            0.25 + 0.5 * inner["right"],
                            0.25 + 0.5 * inner["bottom"],
                        )
                        if inner
                        else _norm_box(0.35, 0.35, 0.65, 0.65)
                    )
                    answers[qid] = {"box": best, "confidence": 0.92}
                elif qid.startswith(("show", "hide")):
                    answers[qid] = {"noul": 0.92 if _find_red_striped_target(sub) else 0.05}
            answers.update(
                _identity_answers(
                    questions, assets, state=state, detect_fn=_find_red_striped_target
                )
            )
            return {"answers": answers}

        self.ask.side_effect = mock_3_targets
        capped = pyramid.search_query(
            finder.Jev("mock-key"), scene, "striped figure", find_all=True, max_matches=2
        )
        self.assertEqual(capped["match_count"], 2)
        self.assertTrue(capped["truncated"])
        self.assertEqual(capped["stop_reason"], "max_matches")

        complete = pyramid.search_query(
            finder.Jev("mock-key"), scene, "striped figure", find_all=True, max_matches=10
        )
        self.assertEqual(complete["match_count"], 3)
        self.assertFalse(complete["truncated"])
        self.assertIsNone(complete["stop_reason"])

        # 4) tile_ior_cap on an unsubdividable <420 px tile hitting IOR_MAX_PER_TILE.
        crowded_small = np.full((360, 360, 3), (45, 52, 60), dtype=np.uint8)
        for i in range(9):
            _draw_striped_figure(
                crowded_small, (18 + (i % 3) * 110, 20 + (i // 3) * 110, 24, 34)
            )
        with patch.object(pyramid, "MAX_GLOBAL_PASSES", 1):
            ior_capped = pyramid.search_query(
                finder.Jev("mock-key"),
                crowded_small,
                "striped figure",
                find_all=True,
                max_matches=64,
            )
        self.assertTrue(ior_capped["truncated"])
        self.assertEqual(ior_capped["stop_reason"], "tile_ior_cap")

        # 5) global_pass_cap when MAX_GLOBAL_PASSES ends while still_hot tiles yield new hits.
        board_p2 = np.full((800, 1000, 3), (45, 52, 60), dtype=np.uint8)
        _draw_striped_figure(board_p2, [232, 180, 24, 42])
        _draw_striped_figure(board_p2, [285, 180, 22, 42])
        saw_masked = {"flag": False}

        def mock_global_cap(state, questions, assets):
            self._validate_wire_contract(state, questions, assets)
            if "tile" in state:
                px = cv.imdecode(
                    np.frombuffer(assets[state["tile"]].data, np.uint8), cv.IMREAD_COLOR
                )
                found = _find_all_red_striped_targets(px)
                if not saw_masked["flag"]:
                    picked = [found[0]] if len(found) >= 2 else found
                    gray_px = int(np.all(np.abs(px.astype(int) - 128) <= 6, axis=2).sum())
                    if gray_px > 200:
                        picked = []
                else:
                    picked = found
                return {
                    "answers": {
                        "present": {"noul": 0.90 if picked else 0.04},
                        "locate": {
                            "box": picked[0] if picked else _norm_box(0.1, 0.1, 0.2, 0.2),
                            "confidence": 0.9 if picked else 0.1,
                        },
                        "multi": {"choice": "one" if picked else "none"},
                    }
                }
            if all(qid.isdigit() for qid in questions):
                out = {}
                for qid, q in questions.items():
                    if "Ignoring any solid gray" in q["instructions"]["question"]:
                        saw_masked["flag"] = True
                    px = cv.imdecode(
                        np.frombuffer(assets[q["instructions"]["tile"]].data, np.uint8),
                        cv.IMREAD_COLOR,
                    )
                    out[qid] = {"noul": 0.82 if _find_all_red_striped_targets(px) else 0.04}
                return {"answers": out}
            return mock_3_targets(state, questions, assets)

        self.ask.side_effect = mock_global_cap
        gp_res = pyramid.search_query(
            finder.Jev("mock-key"), board_p2, "striped figure", find_all=True
        )
        self.assertEqual(gp_res["match_count"], 2)
        self.assertTrue(gp_res["truncated"])
        self.assertEqual(gp_res["stop_reason"], "global_pass_cap")

    def test_tile_first_multi_category_screening_uploads_each_tile_once(self):
        # 2560x1595 2K spread enters the 28-tile screening regime (MAX_TILES < 28 <= MAX_SCREEN_TILES).
        board_2k = np.full((1595, 2560, 3), (45, 52, 60), dtype=np.uint8)
        striped_box = [220, 240, 30, 44]
        green_box = [1920, 1120, 34, 34]
        _draw_striped_figure(board_2k, striped_box)
        gx, gy, gw, gh = green_box
        board_2k[gy : gy + gh, gx : gx + gw] = (30, 235, 30)

        def detect_green(pixels):
            b, g, r = cv.split(pixels)
            mask = ((g > 190) & (r < 80) & (b < 80)).astype(np.uint8)
            nz = cv.findNonZero(mask)
            if nz is None:
                return None
            x, y, w, h = cv.boundingRect(nz)
            if w < 4 or h < 4:
                return None
            ph, pw = pixels.shape[:2]
            return _norm_box(x / pw, y / ph, (x + w) / pw, (y + h) / ph)

        tile_first_calls = []
        locate_targets = []
        lock = threading.Lock()

        def mock_tile_first(state, questions, assets):
            self._validate_wire_contract(state, questions, assets)
            if all(qid.startswith("cat_") for qid in questions):
                self.assertEqual(state, {"tile": "img-tile"})
                self.assertEqual(list(assets), ["img-tile"])
                self.assertEqual(set(questions), {"cat_0", "cat_1", "cat_2"})
                px = cv.imdecode(
                    np.frombuffer(assets["img-tile"].data, np.uint8), cv.IMREAD_COLOR
                )
                with lock:
                    tile_first_calls.append(len(questions))
                answers = {}
                for qid, q in questions.items():
                    cat = q["instructions"]["target"]
                    if cat == "striped figure":
                        hit = _find_red_striped_target(px) is not None
                    elif cat == "green cube":
                        hit = detect_green(px) is not None
                    else:
                        hit = False
                    answers[qid] = {"noul": 0.88 if hit else 0.03}
                return {"answers": answers}

            target = state["target"]
            detect = _find_red_striped_target if target == "striped figure" else detect_green
            if "tile" in state:
                with lock:
                    locate_targets.append(target)
                px = cv.imdecode(
                    np.frombuffer(assets[state["tile"]].data, np.uint8), cv.IMREAD_COLOR
                )
                det = detect(px)
                return {
                    "answers": {
                        "present": {"noul": 0.90 if det else 0.04},
                        "locate": {
                            "box": det or _norm_box(0.1, 0.1, 0.2, 0.2),
                            "confidence": 0.9 if det else 0.1,
                        },
                        "multi": {"choice": "one" if det else "none"},
                    }
                }
            if all(qid.isdigit() for qid in questions):
                answers = {}
                for qid, q in questions.items():
                    px = cv.imdecode(
                        np.frombuffer(assets[q["instructions"]["tile"]].data, np.uint8),
                        cv.IMREAD_COLOR,
                    )
                    answers[qid] = {"noul": 0.86 if detect(px) else 0.03}
                return {"answers": answers}
            answers = {}
            for qid, q in questions.items():
                inst = q["instructions"]
                tag = (
                    inst.get("crop")
                    or inst.get("closeup")
                    or state.get("crop")
                    or state.get("closeup")
                )
                px = cv.imdecode(
                    np.frombuffer(assets[tag].data, np.uint8), cv.IMREAD_COLOR
                )
                if qid.startswith("present"):
                    answers[qid] = {"noul": 0.90 if detect(px) else 0.04}
                elif qid.startswith("box"):
                    det = detect(px) or _norm_box(0.35, 0.35, 0.65, 0.65)
                    answers[qid] = {"box": det, "confidence": 0.92}
                elif qid.startswith(("show", "hide")):
                    answers[qid] = {"noul": 0.92 if detect(px) else 0.05}
            answers.update(
                _identity_answers(questions, assets, state=state, detect_fn=detect)
            )
            return {"answers": answers}

        self.ask.side_effect = mock_tile_first
        res = pyramid.search_queries(
            finder.Jev("mock-key"),
            board_2k,
            "striped figure, green cube, purple elephant",
        )
        # Exactly 28 shared tile uploads for ALL 3 categories (3x reduction vs 84!).
        self.assertEqual(len(tile_first_calls), 28)
        self.assertTrue(all(n == 3 for n in tile_first_calls))
        # Absent category skipped Wave 1 completely!
        self.assertNotIn("purple elephant", locate_targets)
        self.assertEqual(res["status"], "found")
        self.assertEqual(res["decision"], "causal_verified_batch")
        self.assertEqual(
            res["category_counts"],
            {"striped figure": 1, "green cube": 1, "purple elephant": 0},
        )
        self.assertFalse(res["truncated"])
        self.assertIsNone(res["stop_reason"])

    def test_budget_exhaustion_fails_closed_on_unconfirmed_provisional_decoy(self):
        # P1 #2 regression: an unconfirmed provisional candidate (identity_score < 2.5
        # or exact_prob < STRONG_IDENTITY_MIN_EXACT_PROB) that context_review / relocation
        # rejects without a budget MUST NEVER upgrade into status="found" when budget
        # runs out before or partway through _review_in_context.
        scene = np.full((280, 280, 3), (45, 52, 60), dtype=np.uint8)
        _draw_striped_figure(scene, [110, 100, 26, 36])

        def make_decoy_client(*, init_score=2.2, init_exact=0.91, wide_rejects=True):
            client = Mock()
            lock = threading.Lock()
            counts = {"requests": 0}
            client.metrics.side_effect = lambda: {
                "requests": counts["requests"],
                "input_tokens": counts["requests"] * 500,
            }

            def ask(state, questions, assets):
                self._validate_wire_contract(state, questions, assets)
                with lock:
                    counts["requests"] += 1
                if "tile" in state:
                    px = cv.imdecode(
                        np.frombuffer(assets[state["tile"]].data, np.uint8),
                        cv.IMREAD_COLOR,
                    )
                    det = _find_red_striped_target(px)
                    return {
                        "answers": {
                            "present": {"noul": 0.88 if det else 0.04},
                            "locate": {
                                "box": det or _norm_box(0.1, 0.1, 0.2, 0.2),
                                "confidence": 0.9 if det else 0.1,
                            },
                            **(
                                {"multi": {"choice": "one" if det else "none"}}
                                if "multi" in questions
                                else {}
                            ),
                        }
                    }
                if "present0" in questions:
                    return {
                        "answers": {
                            "present0": {"noul": 0.88},
                            "box0": {
                                "box": _norm_box(0.35, 0.35, 0.65, 0.65),
                                "confidence": 0.9,
                            },
                        }
                    }
                if set(questions) == {"hide0", "hide1"}:
                    return {
                        "answers": {"hide0": {"noul": 0.12}, "hide1": {"noul": 0.14}}
                    }
                if "detail0" in questions:
                    return {
                        "answers": {
                            # Negative shifted views reject a centered lookalike.
                            "show0": {"noul": 0.20},
                            "detail0": {"noul": 0.18},
                            "box0": {"box": _norm_box(0.35, 0.35, 0.65, 0.65)},
                        }
                    }
                if all(q.startswith("hide") for q in questions):
                    return {"answers": {q: {"noul": 0.04} for q in questions}}
                is_context = "tight_box0" not in questions
                if is_context:
                    if wide_rejects:
                        id_ans = _identity_answers(
                            questions,
                            state=state,
                            choice="similar_decoy",
                            exact_prob=0.12,
                            score=1.1,
                        )
                    else:
                        # Centered lookalike passes wide (2.3) and is only caught by relocation.
                        id_ans = _identity_answers(
                            questions, state=state, exact_prob=0.91, score=2.3
                        )
                else:
                    id_ans = _identity_answers(
                        questions, state=state, exact_prob=init_exact, score=init_score
                    )
                return {
                    "answers": {
                        "show0": {"noul": 0.90},
                        "box0": {"box": _norm_box(0.30, 0.30, 0.70, 0.70)},
                        **id_ans,
                    }
                }

            client.ask.side_effect = ask
            return client, counts

        for find_all in (False, True):
            # Baseline without budget: cleanly rejected by context_review.
            base_client, _ = make_decoy_client(init_score=2.2, init_exact=0.91)
            base_res = pyramid.search_query(
                base_client, scene, "striped figure", find_all=find_all
            )
            self.assertEqual(base_res["status"], "uncertain")

            # Sweep every budget cut-off point (pre-refine, mid-verify, pre-review, mid-review).
            saw_budget_unconfirmed = False
            for max_req in (1, 2, 3, 4, 5, 6, 7):
                with self.subTest(find_all=find_all, max_requests=max_req):
                    c, counts = make_decoy_client(init_score=2.2, init_exact=0.91)
                    res = pyramid.search_query(
                        c,
                        scene,
                        "striped figure",
                        find_all=find_all,
                        budget=pyramid.SearchBudget(max_requests=max_req),
                    )
                    self.assertLessEqual(counts["requests"], max_req)
                    self.assertEqual(res["status"], "uncertain")
                    self.assertIsNone(res["box_xywh"])
                    if find_all:
                        self.assertEqual(res["matches"], [])
                    self.assertTrue(res["truncated"])
                    self.assertEqual(res["stop_reason"], "budget_exhausted")
                    for chk in res["checks"]:
                        self.assertFalse(chk["accepted"])
                        self.assertNotIn("estimate", chk)
                        if "budget_unconfirmed" in chk["rejection_reasons"]:
                            saw_budget_unconfirmed = True
            # At the pre-review cut-off (locate + refine + verify, before _review_in_context),
            # provisional candidate MUST explicitly fail closed with "budget_unconfirmed".
            self.assertTrue(saw_budget_unconfirmed)

        # Also fail closed on low exact_prob (< STRONG_IDENTITY_MIN_EXACT_PROB) even when score >= 2.5.
        c_prob, _ = make_decoy_client(init_score=2.6, init_exact=0.60)
        res_prob = pyramid.search_query(
            c_prob,
            scene,
            "striped figure",
            find_all=False,
            budget=pyramid.SearchBudget(max_requests=4),
        )
        self.assertEqual(res_prob["status"], "uncertain")
        self.assertIn("budget_unconfirmed", res_prob["checks"][0]["rejection_reasons"])

        # Also fail closed when budget cuts off _relocate_query for a centered lookalike
        # that passes context_review (wide_rejects=False) and would have been caught by relocation.
        c_reloc, counts_reloc = make_decoy_client(
            init_score=2.2, init_exact=0.91, wide_rejects=False
        )
        res_reloc = pyramid.search_query(
            c_reloc,
            scene,
            "striped figure",
            find_all=True,
            budget=pyramid.SearchBudget(max_requests=6),
        )
        self.assertLessEqual(counts_reloc["requests"], 6)
        self.assertEqual(res_reloc["status"], "uncertain")
        self.assertEqual(res_reloc["matches"], [])
        self.assertTrue(res_reloc["truncated"])
        self.assertEqual(res_reloc["stop_reason"], "budget_exhausted")

    def test_budgeted_client_atomic_concurrency_delta_reuse_and_retries(self):
        # P1 #5 regression: atomic per-search _BudgetedClient enforces max_requests
        # under heavy concurrency, computes deltas for reused clients, and counts retries.
        # 1) 24 concurrent workers racing against max_requests=1 -> <= 1 actual call!
        raw_concurrent = Mock()
        call_lock = threading.Lock()
        actual_calls = {"n": 0}
        raw_concurrent.metrics.side_effect = lambda: {
            "requests": actual_calls["n"],
            "input_tokens": actual_calls["n"] * 1000,
        }

        def slow_ask(state, questions, assets):
            time.sleep(0.015)
            with call_lock:
                actual_calls["n"] += 1
            return {
                "answers": {
                    "present": {"noul": 0.9},
                    "locate": {"box": _norm_box(0.2, 0.2, 0.4, 0.4)},
                    "multi": {"choice": "one"},
                }
            }

        raw_concurrent.ask.side_effect = slow_ask
        board_24 = np.zeros((2160, 3840, 3), dtype=np.uint8)
        # Feed 24 hot tiles directly into Wave 1 ThreadPoolExecutor(24).
        tiles_24 = [(i * 120, 0, 400, 400) for i in range(24)]
        res_conc = pyramid._search_single_query(
            raw_concurrent,
            board_24,
            "striped figure",
            find_all=True,
            budget=pyramid.SearchBudget(max_requests=1),
            precomputed_frontier=(tiles_24, []),
        )
        self.assertEqual(actual_calls["n"], 1)
        self.assertTrue(res_conc["truncated"])
        self.assertEqual(res_conc["stop_reason"], "budget_exhausted")

        # 2) Multi-category search_queries enforces shared budget atomically across categories.
        raw_multi = Mock()
        multi_calls = {"n": 0}
        raw_multi.metrics.side_effect = lambda: {
            "requests": multi_calls["n"],
            "input_tokens": multi_calls["n"] * 500,
        }

        def multi_ask(state, questions, assets):
            time.sleep(0.01)
            with call_lock:
                multi_calls["n"] += 1
            return {"answers": {q: {"noul": 0.85} for q in questions}}

        raw_multi.ask.side_effect = multi_ask
        board_2k = np.zeros((1595, 2560, 3), dtype=np.uint8)
        res_multi = pyramid.search_queries(
            raw_multi,
            board_2k,
            "cat a, cat b, cat c, cat d",
            budget=pyramid.SearchBudget(max_requests=2),
        )
        self.assertLessEqual(multi_calls["n"], 2)
        self.assertTrue(res_multi["truncated"])
        self.assertEqual(res_multi["stop_reason"], "budget_exhausted")

        # 3) Reused client with prior requests=10, input_tokens=50_000 gets full delta=3.
        reused = Mock()
        reused_state = {"requests": 10, "input_tokens": 50_000}
        reused.metrics.side_effect = lambda: dict(reused_state)

        def reused_ask(state, questions, assets):
            with call_lock:
                reused_state["requests"] += 1
                reused_state["input_tokens"] += 1000
            if "tile" in state:
                return {
                    "answers": {
                        "present": {"noul": 0.9},
                        "locate": {"box": _norm_box(0.3, 0.3, 0.5, 0.5)},
                    }
                }
            if "present0" in questions:
                return {
                    "answers": {
                        "present0": {"noul": 0.9},
                        "box0": {"box": _norm_box(0.3, 0.3, 0.6, 0.6)},
                    }
                }
            return {
                "answers": {
                    q: (
                        {"noul": 0.05}
                        if q.startswith("hide")
                        else {"noul": 0.9}
                    )
                    for q in questions
                }
            }

        reused.ask.side_effect = reused_ask
        res_reused = pyramid.search_query(
            reused,
            np.zeros((280, 280, 3), dtype=np.uint8),
            "striped figure",
            budget=pyramid.SearchBudget(max_requests=3, max_tokens=10_000),
        )
        self.assertEqual(reused_state["requests"], 13)
        self.assertTrue(res_reused["truncated"])
        self.assertEqual(res_reused["stop_reason"], "budget_exhausted")

        # 4) Underlying client retry (+2 requests on a single ask) is accounted on next call.
        retry_client = Mock()
        retry_state = {"requests": 0, "input_tokens": 0, "invocations": 0}
        retry_client.metrics.side_effect = lambda: {
            "requests": retry_state["requests"],
            "input_tokens": retry_state["input_tokens"],
        }

        def retry_ask(state, questions, assets):
            retry_state["invocations"] += 1
            retry_state["requests"] += 2  # Simulates 1 initial attempt + 1 HTTP retry.
            return {"answers": {}}

        retry_client.ask.side_effect = retry_ask
        wrapped = pyramid._wrap_budget_client(
            retry_client, pyramid.SearchBudget(max_requests=2)
        )
        wrapped.ask({}, {}, {})
        self.assertEqual(retry_state["invocations"], 1)
        with self.assertRaises(pyramid._BudgetExhausted):
            wrapped.ask({}, {}, {})
        self.assertEqual(retry_state["invocations"], 1)

    def test_truncation_telemetry_and_spatial_stratification_for_frontier_subdivision_and_beam(
        self,
    ):
        # P1 #6 regression:
        # 1) All-hot 8192x8192 find_all search sets truncated=True, stop_reason="frontier_cap"
        # AND selects tiles spanning ALL 4 board quadrants instead of top-left bias!
        board_8k = np.zeros((8192, 8192, 3), dtype=np.uint8)
        located_tiles = []
        loc_lock = threading.Lock()

        def mock_all_hot_8k(state, questions, assets):
            if "tile" in state:
                return {
                    "answers": {
                        "present": {"noul": 0.05},
                        "locate": {"box": _norm_box(0.1, 0.1, 0.2, 0.2)},
                        "multi": {"choice": "none"},
                    }
                }
            # Every coarse node & leaf tile scores identically hot (0.90).
            return {"answers": {qid: {"noul": 0.90} for qid in questions}}

        orig_locate = pyramid._locate_tile_with_ior

        def spy_locate(client, board, query, region, **kwargs):
            with loc_lock:
                located_tiles.append(region)
            return orig_locate(client, board, query, region, **kwargs)

        self.ask.side_effect = mock_all_hot_8k
        with patch.object(pyramid, "_locate_tile_with_ior", side_effect=spy_locate):
            res_8k = pyramid.search_query(
                finder.Jev("mock-key"), board_8k, "striped figure", find_all=True
            )
        self.assertTrue(res_8k["truncated"])
        self.assertEqual(res_8k["stop_reason"], "frontier_cap")
        self.assertEqual(len(located_tiles), pyramid.MAX_TILES_ALL)
        centers = [(x + w / 2, y + h / 2) for x, y, w, h in located_tiles]
        self.assertTrue(any(cx < 4096 and cy < 4096 for cx, cy in centers))
        self.assertTrue(any(cx >= 4096 and cy < 4096 for cx, cy in centers))
        self.assertTrue(any(cx < 4096 and cy >= 4096 for cx, cy in centers))
        self.assertTrue(any(cx >= 4096 and cy >= 4096 for cx, cy in centers))

        # 2) subdivision_cap propagated cleanly when hot sub-tiles exceed SUBDIVIDE_MAX_LOCATE_ALL.
        # 1200x1200 tiles into 3x3 480px tiles (>= SUBDIVIDE_MIN_TILE_SIDE=420) that subdivide cleanly.
        board_sub = np.zeros((1200, 1200, 3), dtype=np.uint8)

        def mock_sub_cap(state, questions, assets):
            if "tile" in state:
                return {
                    "answers": {
                        "present": {"noul": 0.85},
                        "locate": {"box": _norm_box(0.2, 0.2, 0.3, 0.3)},
                        "multi": {"choice": "several"},
                    }
                }
            if all(qid.isdigit() for qid in questions):
                return {"answers": {qid: {"noul": 0.85} for qid in questions}}
            if "present0" in questions:
                return {
                    "answers": {
                        "present0": {"noul": 0.05},
                        "box0": {"box": _norm_box(0.3, 0.3, 0.6, 0.6)},
                    }
                }
            if all(q.startswith("hide") for q in questions):
                return {"answers": {q: {"noul": 0.80} for q in questions}}
            return {
                "answers": {
                    "show0": {"noul": 0.10},
                    "box0": {"box": _norm_box(0.3, 0.3, 0.6, 0.6)},
                    **_identity_answers(questions, state=state, exact_prob=0.1, score=0.5),
                }
            }

        self.ask.side_effect = mock_sub_cap
        with (
            patch.object(pyramid, "SUBDIVIDE_MAX_LOCATE_ALL", 2),
            patch.object(pyramid, "IOR_MAX_PER_TILE", 1),
        ):
            res_sub = pyramid.search_query(
                finder.Jev("mock-key"), board_sub, "striped figure", find_all=True
            )
        self.assertTrue(res_sub["truncated"])
        self.assertEqual(res_sub["stop_reason"], "subdivision_cap")

        # 3) beam_cap propagated cleanly when clustered coarse proposals exceed coarse_limit.
        board_beam = np.zeros((280, 280, 3), dtype=np.uint8)
        fake_clusters = [((i * 2, 0, 12, 12), 1) for i in range(105)]

        def mock_beam(state, questions, assets):
            if "tile" in state:
                return {
                    "answers": {
                        "present": {"noul": 0.85},
                        "locate": {"box": _norm_box(0.1, 0.1, 0.2, 0.2)},
                        "multi": {"choice": "one"},
                    }
                }
            if "present0" in questions:
                return {
                    "answers": {
                        "present0": {"noul": 0.05},
                        "box0": {"box": _norm_box(0.3, 0.3, 0.6, 0.6)},
                    }
                }
            if all(q.startswith("hide") for q in questions):
                return {"answers": {q: {"noul": 0.80} for q in questions}}
            return {
                "answers": {
                    "show0": {"noul": 0.10},
                    "box0": {"box": _norm_box(0.3, 0.3, 0.6, 0.6)},
                    **_identity_answers(questions, state=state, exact_prob=0.1, score=0.5),
                }
            }

        self.ask.side_effect = mock_beam
        with (
            patch.object(pyramid, "cluster", side_effect=[fake_clusters, []]),
            patch.object(pyramid, "refine_query", return_value=[]),
        ):
            res_beam = pyramid.search_query(
                finder.Jev("mock-key"),
                board_beam,
                "striped figure",
                find_all=True,
                max_matches=2,
            )
        self.assertTrue(res_beam["truncated"])
        self.assertEqual(res_beam["stop_reason"], "beam_cap")


if __name__ == "__main__":
    unittest.main()
