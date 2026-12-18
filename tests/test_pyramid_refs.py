"""Offline unit tests for Jev 1.16 multimodal reference-image search (Issue #103)."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2 as cv
import numpy as np

from jev_finder import finder, jev, pyramid
from scripts import check_repo_hygiene as hygiene


def _norm_box(left, top, right, bottom):
    return {"left": left, "top": top, "right": right, "bottom": bottom}


def _draw_striped_figure(canvas, box):
    tx, ty, tw, th = box
    canvas[ty : ty + th, tx : tx + tw] = (245, 245, 245)
    for dy in range(0, th, 6):
        canvas[ty + dy : ty + min(th, dy + 3), tx : tx + tw] = (25, 25, 235)


def _find_red_striped(pixels_bgr):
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


def _find_green_cube(pixels_bgr):
    b, g, r = cv.split(pixels_bgr)
    mask = ((g > 190) & (r < 80) & (b < 80)).astype(np.uint8)
    nz = cv.findNonZero(mask)
    if nz is None:
        return None
    x, y, w, h = cv.boundingRect(nz)
    if w < 4 or h < 4:
        return None
    ph, pw = pixels_bgr.shape[:2]
    return _norm_box(x / pw, y / ph, (x + w) / pw, (y + h) / ph)


def _make_ref_patch(color_bgr=(25, 25, 235), size=(48, 36)):
    h, w = size
    patch = np.full((h, w, 3), (245, 245, 245), dtype=np.uint8)
    for dy in range(0, h, 6):
        patch[dy : min(h, dy + 3), :] = color_bgr
    return patch


def _identity_answers(questions, assets=None, detect_fn=None, *, state=None):
    out = {}
    probs = {"wrong_object": 0.04, "similar_decoy": 0.04, "exact_match": 0.92}
    for qid, q in questions.items():
        if qid.startswith("id_choice"):
            out[qid] = {
                "choice": "exact_match",
                "confidence": 0.92,
                "probabilities": probs,
            }
        elif qid.startswith("id_score"):
            out[qid] = {"score": 2.9, "confidence": 0.9}
        elif qid.startswith(("id_subject", "id_literal", "id_pattern")):
            out[qid] = {"noul": 0.91}
        elif qid.startswith("tight_box"):
            box = None
            if detect_fn is not None and assets is not None:
                tag = q["instructions"].get("specimen") or (
                    (state or {}).get("specimen") or (state or {}).get("closeup")
                )
                px = cv.imdecode(
                    np.frombuffer(assets[tag].data, np.uint8), cv.IMREAD_COLOR
                )
                box = detect_fn(px)
            if box is None:
                box = _norm_box(0.0, 0.0, 0.01, 0.01)
            out[qid] = {"box": box, "confidence": 0.92}
    return out


class PyramidReferenceAssetsTests(unittest.TestCase):
    def setUp(self):
        self.ask_patch = patch.object(finder.Jev, "ask")
        self.ask = self.ask_patch.start()
        self.addCleanup(self.ask_patch.stop)

    def _validate_multimodal_wire(self, state, questions, assets, expected_ref_count):
        parts = jev.multipart(state, questions, assets)
        self.assertEqual(parts[0][0], "request")
        ref_counts = jev.count_asset_references(state, questions, list(assets.keys()))
        for tag, count in ref_counts.items():
            self.assertEqual(count, 1, f"asset {tag} referenced {count} times")
        self.assertIn("target", state)
        if any(qid.startswith("hide") for qid in questions):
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
        if expected_ref_count == 0:
            self.assertNotIn("reference_image", state)
            self.assertNotIn("reference_images", state)
            self.assertFalse(any(k.startswith("img-ref-") for k in assets))
        elif expected_ref_count == 1:
            self.assertEqual(state.get("reference_image"), "img-ref-0")
            self.assertNotIn("reference_images", state)
            self.assertIn("img-ref-0", assets)
            mime, w, h = jev.validate_image_bytes(assets["img-ref-0"].data)
            self.assertEqual(mime, "image/png")
            self.assertGreaterEqual(min(w, h), 280)
            self.assertLessEqual(max(w, h), 1568)
            # Referenced once in state, never duplicated inside instructions/criteria.
            self.assertEqual(ref_counts["img-ref-0"], 1)
        else:
            expected_tags = [f"img-ref-{i}" for i in range(expected_ref_count)]
            self.assertEqual(state.get("reference_images"), expected_tags)
            self.assertNotIn("reference_image", state)
            for tag in expected_tags:
                self.assertIn(tag, assets)
                mime, w, h = jev.validate_image_bytes(assets[tag].data)
                self.assertEqual(mime, "image/png")
                self.assertGreaterEqual(min(w, h), 280)
                self.assertLessEqual(max(w, h), 1568)
                self.assertEqual(ref_counts[tag], 1)

    def test_prepare_reference_assets_bounds_and_cap(self):
        # Zero refs -> empty tuple, zero behavioral change.
        self.assertEqual(pyramid._prepare_reference_assets(None), ({}, {}, False))
        self.assertEqual(pyramid._prepare_reference_assets([]), ({}, {}, False))
        self.assertEqual(
            pyramid._prepare_reference_assets([np.empty((0, 0, 3), dtype=np.uint8)]),
            ({}, {}, False),
        )

        # Single tiny ref (<280 px) encodes to valid 280x280 still PNG.
        tiny = _make_ref_patch(size=(24, 18))
        state1, imgs1, has1 = pyramid._prepare_reference_assets([tiny])
        self.assertTrue(has1)
        self.assertEqual(state1, {"reference_image": "img-ref-0"})
        self.assertEqual(list(imgs1.keys()), ["img-ref-0"])
        self.assertEqual(jev.validate_image_bytes(imgs1["img-ref-0"].data), ("image/png", 280, 280))

        # Oversized (>1568 px), grayscale 2D, and BGRA 4-channel refs also encode inside bounds.
        oversized = np.full((1800, 1900, 3), 90, dtype=np.uint8)
        gray = np.full((60, 40), 180, dtype=np.uint8)
        bgra = np.full((50, 50, 4), 200, dtype=np.uint8)
        state3, imgs3, has3 = pyramid._prepare_reference_assets([oversized, gray, bgra])
        self.assertTrue(has3)
        self.assertEqual(state3, {"reference_images": ["img-ref-0", "img-ref-1", "img-ref-2"]})
        for tag in ("img-ref-0", "img-ref-1", "img-ref-2"):
            self.assertEqual(jev.validate_image_bytes(imgs3[tag].data), ("image/png", 280, 280))

        # Cap at 6 non-empty arrays even when 9 items (including empties/None) are supplied.
        many = [
            None,
            np.empty((0, 10, 3), dtype=np.uint8),
            *[_make_ref_patch(size=(30 + i, 30)) for i in range(8)],
        ]
        state6, imgs6, has6 = pyramid._prepare_reference_assets(many)
        self.assertTrue(has6)
        self.assertEqual(
            state6,
            {"reference_images": [f"img-ref-{i}" for i in range(6)]},
        )
        self.assertEqual(len(imgs6), 6)

    def test_bgra_transparent_black_silhouette_preserves_full_contrast(self):
        # Black silhouette strokes (0, 0, 0, 255) on transparent black (0, 0, 0, 0).
        dark_bgra = np.zeros((64, 64, 4), dtype=np.uint8)
        dark_bgra[16:48, 20:44, 3] = 255
        (dark_bgr,) = pyramid._extract_valid_reference_arrays([dark_bgra])
        self.assertEqual(dark_bgr.shape, (64, 64, 3))
        self.assertEqual(int(dark_bgr[32, 32].max()), 0)
        self.assertEqual(int(dark_bgr[0, 0].min()), 255)
        self.assertEqual(int(dark_bgr.min()), 0)
        self.assertEqual(int(dark_bgr.max()), 255)

        # Bright white silhouette strokes (255, 255, 255, 255) on transparent white (255, 255, 255, 0).
        light_bgra = np.full((64, 64, 4), (255, 255, 255, 0), dtype=np.uint8)
        light_bgra[16:48, 20:44, 3] = 255
        (light_bgr,) = pyramid._extract_valid_reference_arrays([light_bgra])
        self.assertEqual(int(light_bgr[32, 32].min()), 255)
        self.assertEqual(int(light_bgr[0, 0].max()), 0)
        self.assertEqual(int(light_bgr.min()), 0)
        self.assertEqual(int(light_bgr.max()), 255)

    def test_single_reference_with_text_injects_into_all_four_waves_and_encodes_once(self):
        # 4K board exercises Wave 0 (screen), Wave 1 (locate), Wave 2 (refine), and Wave 3 (verify).
        board_4k = np.full((2160, 3840, 3), (45, 52, 60), dtype=np.uint8)
        target_box = [2610, 1420, 32, 48]
        _draw_striped_figure(board_4k, target_box)
        ref = _make_ref_patch(size=(48, 32))

        seen_waves = set()
        seen_prompts = []

        def mock_4k_ref(state, questions, assets):
            self._validate_multimodal_wire(state, questions, assets, expected_ref_count=1)
            self.assertEqual(state["target"], "red striped figure")
            if "tile" in state:
                seen_waves.add("wave1_locate")
                seen_prompts.append(questions["locate"]["instructions"])
                seen_prompts.append(questions["present"]["instructions"])
                px = cv.imdecode(
                    np.frombuffer(assets[state["tile"]].data, np.uint8), cv.IMREAD_COLOR
                )
                det = _find_red_striped(px)
                if det is not None:
                    return {
                        "answers": {
                            "present": {"noul": 0.88},
                            "locate": {"box": det, "confidence": 0.90},
                        }
                    }
                return {
                    "answers": {
                        "present": {"noul": 0.04},
                        "locate": {"box": _norm_box(0.1, 0.1, 0.2, 0.2), "confidence": 0.1},
                    }
                }

            answers = {}
            for qid, q in questions.items():
                if qid.isdigit():
                    seen_waves.add("wave0_screen")
                    seen_prompts.append(q["instructions"]["question"])
                    px = cv.imdecode(
                        np.frombuffer(assets[q["instructions"]["tile"]].data, np.uint8),
                        cv.IMREAD_COLOR,
                    )
                    answers[qid] = {"noul": 0.86 if _find_red_striped(px) else 0.04}
                elif qid.startswith("present"):
                    seen_waves.add("wave2_refine")
                    seen_prompts.append(q["instructions"]["question"])
                    tag = q["instructions"].get("crop") or state["crop"]
                    px = cv.imdecode(
                        np.frombuffer(assets[tag].data, np.uint8),
                        cv.IMREAD_COLOR,
                    )
                    answers[qid] = {"noul": 0.90 if _find_red_striped(px) else 0.04}
                elif qid.startswith("box"):
                    inst = q["instructions"]
                    seen_prompts.append(inst["task"])
                    tag = (
                        inst.get("crop")
                        or inst.get("closeup")
                        or state.get("crop")
                        or state.get("closeup")
                    )
                    px = cv.imdecode(
                        np.frombuffer(assets[tag].data, np.uint8), cv.IMREAD_COLOR
                    )
                    det = _find_red_striped(px) or _norm_box(0.4, 0.4, 0.6, 0.6)
                    answers[qid] = {"box": det, "confidence": 0.92}
                elif qid.startswith(("show", "hide")):
                    seen_waves.add("wave3_verify")
                    seen_prompts.append(q["instructions"]["question"])
                    tag = q["instructions"].get("closeup") or state["closeup"]
                    px = cv.imdecode(
                        np.frombuffer(assets[tag].data, np.uint8),
                        cv.IMREAD_COLOR,
                    )
                    answers[qid] = {"noul": 0.92 if _find_red_striped(px) else 0.05}
                elif qid.startswith(("id_choice", "id_score", "id_subject", "id_literal")):
                    seen_prompts.append(q["instructions"]["question"])
                elif qid.startswith("tight_box"):
                    seen_prompts.append(q["instructions"]["task"])
            answers.update(
                _identity_answers(
                    questions, assets, detect_fn=_find_red_striped, state=state
                )
            )
            return {"answers": answers}

        self.ask.side_effect = mock_4k_ref
        orig_frame = pyramid.frame
        ref_frame_calls = []

        def spy_frame(image, side, *, jpeg=False):
            if side == 280 and not jpeg:
                ref_frame_calls.append(image.shape)
            return orig_frame(image, side, jpeg=jpeg)

        with patch.object(pyramid, "frame", side_effect=spy_frame):
            res = finder.find_anything(
                board_4k,
                "red striped figure",
                "mock-key",
                reference_images=[ref],
            )

        self.assertEqual(res["status"], "found")
        self.assertEqual(res["decision"], "causal_verified")
        self.assertEqual(res["reference_count"], 1)
        self.assertGreaterEqual(pyramid.iou(res["box_xywh"], target_box), 0.75)
        self.assertEqual(
            seen_waves, {"wave0_screen", "wave1_locate", "wave2_refine", "wave3_verify"}
        )
        # Reference image is encoded ONCE across all 4 waves (never re-encoded per tile).
        self.assertEqual(len(ref_frame_calls), 1)
        self.assertTrue(seen_prompts)
        self.assertTrue(all("`reference_image`" in text for text in seen_prompts))
        self.assertTrue(all("img-ref-0" not in text for text in seen_prompts))

        findings = []
        hygiene._validate_run_dict(res, "example/multimodal_single.json", findings)
        self.assertEqual(findings, [])

    def test_multiple_references_across_multi_category_search_queries_and_all_waves(self):
        board = np.full((280, 280, 3), (45, 52, 60), dtype=np.uint8)
        striped_box = [28, 32, 26, 36]
        green_box = [190, 170, 30, 30]
        _draw_striped_figure(board, striped_box)
        gx, gy, gw, gh = green_box
        board[gy : gy + gh, gx : gx + gw] = (30, 235, 30)

        refs = [
            _make_ref_patch(color_bgr=(25, 25, 235), size=(36, 26)),
            _make_ref_patch(color_bgr=(30, 235, 30), size=(30, 30)),
        ]
        seen_targets = set()
        seen_prompts = []

        def mock_multi_ref(state, questions, assets):
            self._validate_multimodal_wire(state, questions, assets, expected_ref_count=2)
            target = state["target"]
            seen_targets.add(target)
            detect = _find_red_striped if target == "striped figure" else _find_green_cube

            if "tile" in state:
                seen_prompts.append(questions["locate"]["instructions"])
                seen_prompts.append(questions["present"]["instructions"])
                seen_prompts.append(questions["multi"]["instructions"])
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

            answers = {}
            for qid, q in questions.items():
                inst = q["instructions"]
                if "question" in inst and not qid.startswith("id_pattern"):
                    seen_prompts.append(inst["question"])
                if "task" in inst:
                    seen_prompts.append(inst["task"])
                if qid.startswith("present"):
                    tag = inst.get("crop") or state["crop"]
                    px = cv.imdecode(
                        np.frombuffer(assets[tag].data, np.uint8),
                        cv.IMREAD_COLOR,
                    )
                    answers[qid] = {"noul": 0.90 if detect(px) else 0.04}
                elif qid.startswith("box"):
                    tag = (
                        inst.get("crop")
                        or inst.get("closeup")
                        or state.get("crop")
                        or state.get("closeup")
                    )
                    px = cv.imdecode(
                        np.frombuffer(assets[tag].data, np.uint8), cv.IMREAD_COLOR
                    )
                    det = detect(px) or _norm_box(0.35, 0.35, 0.65, 0.65)
                    answers[qid] = {"box": det, "confidence": 0.92}
                elif qid.startswith(("show", "hide")):
                    tag = inst.get("closeup") or state["closeup"]
                    px = cv.imdecode(
                        np.frombuffer(assets[tag].data, np.uint8),
                        cv.IMREAD_COLOR,
                    )
                    answers[qid] = {"noul": 0.91 if detect(px) else 0.05}
            answers.update(
                _identity_answers(questions, assets, detect_fn=detect, state=state)
            )
            return {"answers": answers}

        self.ask.side_effect = mock_multi_ref
        orig_frame = pyramid.frame
        ref_frame_calls = []

        def spy_frame(image, side, *, jpeg=False):
            if side == 280 and not jpeg:
                ref_frame_calls.append(image.shape)
            return orig_frame(image, side, jpeg=jpeg)

        with patch.object(pyramid, "frame", side_effect=spy_frame):
            res = pyramid.search_queries(
                finder.Jev("mock-key"),
                board,
                "striped figure, green cube",
                reference_images=refs,
            )

        self.assertEqual(res["status"], "found")
        self.assertEqual(res["decision"], "causal_verified_batch")
        self.assertEqual(res["reference_count"], 2)
        self.assertEqual(res["category_counts"], {"striped figure": 1, "green cube": 1})
        self.assertEqual(seen_targets, {"striped figure", "green cube"})
        # Encoded ONCE per reference image (2 total), shared across all categories & waves.
        self.assertEqual(len(ref_frame_calls), 2)
        self.assertTrue(seen_prompts)

        # Also verify Wave 0 screen directly with multiple references.
        seen_screen = []

        def capture_screen(state, questions, assets):
            self._validate_multimodal_wire(state, questions, assets, expected_ref_count=2)
            seen_screen.append((state, questions))
            return {"answers": {q: {"noul": 0.5} for q in questions}}

        self.ask.side_effect = capture_screen
        pyramid._screen_query_tiles(
            finder.Jev("mock-key"),
            board,
            "striped figure",
            [(0, 0, 280, 280)],
            reference_images=refs,
        )
        self.assertEqual(len(seen_screen), 1)
        seen_prompts.append(seen_screen[0][1]["0"]["instructions"]["question"])
        for prompt in seen_prompts:
            self.assertIn("`target`", prompt)
            self.assertIn("any relevant example in `reference_images`", prompt)

    def test_reference_generator_survives_validation(self):
        board = np.zeros((280, 280, 3), dtype=np.uint8)
        ref = _make_ref_patch()
        self.ask.return_value = {
            "answers": {
                "present": {"noul": 0.01},
                "locate": {"box": _norm_box(0.1, 0.1, 0.2, 0.2), "confidence": 0.01},
            }
        }
        result = finder.find_anything(
            board, "striped figure", "mock-key", reference_images=(img for img in [ref])
        )
        self.assertEqual(result.get("reference_count"), 1)
        self._validate_multimodal_wire(*self.ask.call_args.args, expected_ref_count=1)

    def test_image_only_search_allows_blank_query_and_defaults_target_cleanly(self):
        board = np.full((280, 280, 3), (45, 52, 60), dtype=np.uint8)
        target_box = [110, 100, 26, 36]
        _draw_striped_figure(board, target_box)
        ref1 = _make_ref_patch()
        ref2 = _make_ref_patch(size=(40, 30))

        def make_mock(expected_count, expected_target):
            def mock_jev(state, questions, assets):
                self._validate_multimodal_wire(
                    state, questions, assets, expected_ref_count=expected_count
                )
                self.assertEqual(state["target"], expected_target)
                if "tile" in state:
                    px = cv.imdecode(
                        np.frombuffer(assets[state["tile"]].data, np.uint8),
                        cv.IMREAD_COLOR,
                    )
                    det = _find_red_striped(px)
                    return {
                        "answers": {
                            "present": {"noul": 0.90 if det else 0.04},
                            "locate": {
                                "box": det or _norm_box(0.1, 0.1, 0.2, 0.2),
                                "confidence": 0.9,
                            },
                            **(
                                {"multi": {"choice": "one" if det else "none"}}
                                if "multi" in questions
                                else {}
                            ),
                        }
                    }
                answers = {}
                for qid, q in questions.items():
                    inst = q["instructions"]
                    if qid.startswith("present"):
                        tag = inst.get("crop") or state["crop"]
                        px = cv.imdecode(
                            np.frombuffer(assets[tag].data, np.uint8),
                            cv.IMREAD_COLOR,
                        )
                        answers[qid] = {"noul": 0.90 if _find_red_striped(px) else 0.04}
                    elif qid.startswith("box"):
                        tag = (
                            inst.get("crop")
                            or inst.get("closeup")
                            or state.get("crop")
                            or state.get("closeup")
                        )
                        px = cv.imdecode(
                            np.frombuffer(assets[tag].data, np.uint8), cv.IMREAD_COLOR
                        )
                        answers[qid] = {
                            "box": _find_red_striped(px) or _norm_box(0.3, 0.3, 0.7, 0.7),
                            "confidence": 0.92,
                        }
                    elif qid.startswith(("show", "hide")):
                        tag = inst.get("closeup") or state["closeup"]
                        px = cv.imdecode(
                            np.frombuffer(assets[tag].data, np.uint8),
                            cv.IMREAD_COLOR,
                        )
                        answers[qid] = {"noul": 0.92 if _find_red_striped(px) else 0.05}
                answers.update(
                    _identity_answers(
                        questions, assets, detect_fn=_find_red_striped, state=state
                    )
                )
                return {"answers": answers}

            return mock_jev

        # 1 ref + empty string query via finder.find_anything
        self.ask.side_effect = make_mock(1, "the subject shown in reference_image")
        res1 = finder.find_anything(board, "", "mock-key", reference_images=[ref1])
        self.assertEqual(res1["status"], "found")
        self.assertEqual(res1["find_query"], "the subject shown in reference_image")
        self.assertEqual(res1["reference_count"], 1)

        # 2 refs + whitespace query + find_all=True via finder.find_anything
        self.ask.side_effect = make_mock(2, "the subject shown in reference_images")
        res2 = finder.find_anything(
            board, "   ", "mock-key", find_all=True, reference_images=[ref1, ref2]
        )
        self.assertEqual(res2["status"], "found")
        self.assertEqual(res2["find_query"], "the subject shown in reference_images")
        self.assertEqual(res2["reference_count"], 2)
        self.assertEqual(res2["match_count"], 1)

        # 2 refs + empty query via pyramid.search_queries directly
        res3 = pyramid.search_queries(
            finder.Jev("mock-key"), board, "", reference_images=[ref1, ref2]
        )
        self.assertEqual(res3["status"], "found")
        self.assertEqual(res3["find_query"], "the subject shown in reference_images")
        self.assertEqual(res3["reference_count"], 2)

        # Blank query with NO valid reference images MUST still raise ValueError.
        for bad_refs in (None, [], [np.empty((0, 0, 3), dtype=np.uint8)]):
            with self.subTest(bad_refs=type(bad_refs).__name__), self.assertRaises(ValueError):
                finder.find_anything(board, "   ", "mock-key", reference_images=bad_refs)
            with self.assertRaises(ValueError):
                pyramid.search_query(
                    finder.Jev("mock-key"), board, "", reference_images=bad_refs
                )

    def _verify_one(
        self, target="food", *, show=0.90, hide=0.03, exact=0.88, score=1.74,
        subject=0.90, literal=0.90, pattern=0.95, decoy=None,
    ):
        other = (1 - exact) / 2
        probs = {"wrong_object": other, "similar_decoy": other, "exact_match": exact}
        if decoy:
            probs.update(wrong_object=0.0, similar_decoy=0.0)
            probs[decoy] = 1 - exact
        choice = {"choice": max(probs, key=probs.get), "probabilities": probs}
        self.ask.return_value = {
            "answers": {
                "show0": {"noul": show},
                "hide0": {"noul": hide},
                "box0": {"box": _norm_box(0.25, 0.25, 0.75, 0.75)},
                "tight_box0": {"box": _norm_box(0.12, 0.12, 0.88, 0.88)},
                "id_choice_fwd0": choice,
                "id_choice_rev0": choice,
                "id_score0": {"score": score},
                "id_subject0": {"noul": subject},
                "id_literal0": {"noul": literal},
                "id_pattern0": {"noul": pattern},
            }
        }
        board = np.zeros((320, 320, 3), dtype=np.uint8)
        check, = pyramid.verify_query(
            finder.Jev("mock-key"), board, target, [((120, 120, 80, 80), 1)]
        )
        return check

    def test_strong_deletion_accepts_recognizable_food_below_standard_score(self):
        check = self._verify_one("food")
        self.assertTrue(check["identity_passed"])
        self.assertTrue(check["accepted"])
        self.assertIn("estimate", check)

    def test_strong_deletion_still_rejects_decoys(self):
        for decoy in ("similar_decoy", "wrong_object"):
            with self.subTest(decoy=decoy):
                check = self._verify_one(show=0.80, hide=0.04, exact=0.10, decoy=decoy)
                self.assertEqual(check["identity_choice"], decoy)
                self.assertTrue(check["causal_passed"])
                self.assertFalse(check["identity_passed"])
                self.assertFalse(check["accepted"])

    def test_strong_identity_requires_all_evidence(self):
        self.assertTrue(self._verify_one(show=0.70, hide=0.12, exact=0.70, score=1.45)["accepted"])
        for weak in (
            {"exact": 0.51, "score": 2.5}, {"exact": 0.69}, {"score": 1.44},
            {"subject": 0.57}, {"literal": 0.49}, {"pattern": 0.57},
            {"show": 0.69}, {"hide": 0.13},
        ):
            with self.subTest(weak=weak):
                check = self._verify_one("person in a striped shirt", **weak)
                self.assertTrue(check["causal_passed"])
                self.assertFalse(check["identity_passed"])
                self.assertFalse(check["accepted"])

    def test_low_show_corroboration_requires_standard_identity_score(self):
        self.assertFalse(self._verify_one(show=0.40, score=1.99)["accepted"])
        self.assertTrue(self._verify_one(show=0.40, score=2.0)["accepted"])

    def test_identity_rubric_does_not_require_clothing(self):
        self._verify_one()
        unmasked_calls = [
            call.args[1]
            for call in self.ask.call_args_list
            if "id_score0" in call.args[1]
        ]
        self.assertTrue(unmasked_calls)
        questions = unmasked_calls[-1]
        levels = questions["id_score0"]["criteria"]
        self.assertEqual(len(levels), 4)
        self.assertNotIn("attire or body", levels[3])
        self.assertNotIn("body/garments", questions["id_subject0"]["instructions"]["question"])

    def test_zero_references_keeps_state_and_prompts_byte_identical(self):
        board = np.full((360, 360, 3), (45, 52, 60), dtype=np.uint8)
        _draw_striped_figure(board, (150, 150, 26, 36))
        client = finder.Jev("mock-key")

        def record_calls(fn):
            captured = []

            def recorder(state, questions, assets):
                captured.append(
                    (
                        json.dumps(state, sort_keys=True),
                        json.dumps(questions, sort_keys=True),
                        sorted(assets.keys()),
                    )
                )
                if "tile" in state:
                    return {
                        "answers": {
                            "present": {"noul": 0.9},
                            "locate": {"box": _norm_box(0.4, 0.4, 0.55, 0.55)},
                        }
                    }
                answers = {}
                for qid in questions:
                    if qid.isdigit() or qid.startswith("present"):
                        answers[qid] = {"noul": 0.9}
                    elif qid.startswith("box"):
                        answers[qid] = {"box": _norm_box(0.35, 0.35, 0.65, 0.65)}
                    elif qid.startswith("show"):
                        answers[qid] = {"noul": 0.9}
                    elif qid.startswith("hide"):
                        answers[qid] = {"noul": 0.05}
                answers.update(_identity_answers(questions))
                return {"answers": answers}

            self.ask.side_effect = recorder
            res = fn()
            return res, captured

        # Compare explicit reference_images=None vs reference_images=[] across all 4 waves.
        _, screen_none = record_calls(
            lambda: pyramid._screen_query_tiles(
                client, board, "red striped figure", [(0, 0, 360, 360)]
            )
        )
        _, screen_empty = record_calls(
            lambda: pyramid._screen_query_tiles(
                client,
                board,
                "red striped figure",
                [(0, 0, 360, 360)],
                reference_images=[],
            )
        )
        self.assertEqual(screen_none, screen_empty)
        self.assertNotIn("reference_image", screen_none[0][0])

        res_none, full_none = record_calls(
            lambda: pyramid.search_query(client, board, "red striped figure")
        )
        res_empty, full_empty = record_calls(
            lambda: pyramid.search_query(
                client, board, "red striped figure", reference_images=[]
            )
        )
        self.assertEqual(sorted(full_none), sorted(full_empty))
        self.assertNotIn("reference_count", res_none)
        self.assertNotIn("reference_count", res_empty)
        # Confirm exact legacy prompt wording is untouched.
        locate_q = next(
            json.loads(c[1]) for c in full_none if "locate" in json.loads(c[1])
        )
        self.assertEqual(
            locate_q["locate"]["instructions"],
            "Tightly bound `target` inside `tile`.",
        )
        self.assertEqual(
            locate_q["present"]["instructions"],
            "Is `target` clearly visible anywhere inside `tile`?",
        )

    def test_cli_ref_parsing_and_execution(self):
        parser = finder.build_parser()
        args_none = parser.parse_args(["board.jpg", "--find", "octopus"])
        self.assertIsNone(args_none.ref)

        args_multi = parser.parse_args(
            ["board.jpg", "--find", "", "--all", "--ref", "a.png", "--ref", "b.jpg"]
        )
        self.assertEqual(args_multi.find_query, "")
        self.assertTrue(args_multi.find_all)
        self.assertEqual(args_multi.ref, [Path("a.png"), Path("b.jpg")])

        # --ref without --find must fail cleanly.
        with self.assertRaises(ValueError):
            finder.validate_options(
                "hybrid",
                None,
                False,
                offline=False,
                find_query=None,
                has_reference=False,
                has_find_refs=True,
            )

        # End-to-end CLI execution with --find "" --all --ref <p1> --ref <p2>.
        board = np.full((280, 280, 3), (45, 52, 60), dtype=np.uint8)
        _draw_striped_figure(board, (110, 100, 26, 36))

        def mock_cli_jev(state, questions, assets):
            self._validate_multimodal_wire(state, questions, assets, expected_ref_count=2)
            self.assertEqual(state["target"], "the subject shown in reference_images")
            if "tile" in state:
                px = cv.imdecode(
                    np.frombuffer(assets[state["tile"]].data, np.uint8), cv.IMREAD_COLOR
                )
                det = _find_red_striped(px)
                return {
                    "answers": {
                        "present": {"noul": 0.90 if det else 0.04},
                        "locate": {
                            "box": det or _norm_box(0.1, 0.1, 0.2, 0.2),
                            "confidence": 0.9,
                        },
                        "multi": {"choice": "one" if det else "none"},
                    }
                }
            answers = {}
            for qid, q in questions.items():
                inst = q["instructions"]
                if qid.startswith("present"):
                    tag = inst.get("crop") or state["crop"]
                    px = cv.imdecode(
                        np.frombuffer(assets[tag].data, np.uint8),
                        cv.IMREAD_COLOR,
                    )
                    answers[qid] = {"noul": 0.90 if _find_red_striped(px) else 0.04}
                elif qid.startswith("box"):
                    tag = (
                        inst.get("crop")
                        or inst.get("closeup")
                        or state.get("crop")
                        or state.get("closeup")
                    )
                    px = cv.imdecode(
                        np.frombuffer(assets[tag].data, np.uint8), cv.IMREAD_COLOR
                    )
                    answers[qid] = {
                        "box": _find_red_striped(px) or _norm_box(0.3, 0.3, 0.7, 0.7),
                        "confidence": 0.92,
                    }
                elif qid.startswith(("show", "hide")):
                    tag = inst.get("closeup") or state["closeup"]
                    px = cv.imdecode(
                        np.frombuffer(assets[tag].data, np.uint8),
                        cv.IMREAD_COLOR,
                    )
                    answers[qid] = {"noul": 0.92 if _find_red_striped(px) else 0.05}
            answers.update(
                _identity_answers(
                    questions, assets, detect_fn=_find_red_striped, state=state
                )
            )
            return {"answers": answers}

        self.ask.side_effect = mock_cli_jev

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            board_path = root / "board.png"
            ref1_path = root / "ref1.png"
            ref2_path = root / "ref2.png"
            key_path = root / "key.txt"
            out_dir = root / "out"
            json_path = root / "result.json"
            cv.imwrite(str(board_path), board)
            cv.imwrite(str(ref1_path), _make_ref_patch())
            cv.imwrite(str(ref2_path), _make_ref_patch(size=(40, 30)))
            key_path.write_text("mock-key\n", encoding="utf-8")

            with patch("builtins.print"):
                finder.main(
                    [
                        str(board_path),
                        "--find",
                        "",
                        "--all",
                        "--ref",
                        str(ref1_path),
                        "--ref",
                        str(ref2_path),
                        "--key-file",
                        str(key_path),
                        "--out",
                        str(out_dir),
                        "--json",
                        str(json_path),
                    ]
                )

            result = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(result["status"], "found")
            self.assertEqual(result["reference_count"], 2)
            self.assertEqual(result["find_query"], "the subject shown in reference_images")
            self.assertEqual(result["match_count"], 1)

            # --ref without --find exits with code 1.
            with patch("sys.stderr"), self.assertRaises(SystemExit) as ctx:
                finder.main(
                    [
                        str(board_path),
                        "--ref",
                        str(ref1_path),
                        "--key-file",
                        str(key_path),
                    ]
                )
            self.assertEqual(ctx.exception.code, 1)


if __name__ == "__main__":
    unittest.main()
