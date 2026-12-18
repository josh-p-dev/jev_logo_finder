"""One-request search with real proposals, generated glyphs and offline Jev replies."""

import json
import tempfile
import unittest
from pathlib import Path
from threading import Barrier
from unittest.mock import patch

import cv2 as cv
import numpy as np

from jev_finder import fast_cv, finder, jev, ranking


class RankTests(unittest.TestCase):
    def setUp(self):
        self.board = np.zeros((120, 200, 3), np.uint8)
        for x in range(20, 200, 40):
            for y in range(20, 120, 40):
                cv.circle(self.board, (x, y), 10, (255, 255, 255), 3)
        self.ref = np.zeros((40, 40, 3), np.uint8)
        self.ref[8:32, 17:23] = self.ref[17:23, 8:32] = 255
        self.board[40:80, 40:80] = self.ref
        ask = patch.object(finder.Jev, "ask")
        self.ask = ask.start()
        self.addCleanup(ask.stop)
        grid = patch.object(finder, "judge")
        judge = grid.start()
        self.addCleanup(grid.stop)
        self.addCleanup(judge.assert_not_called)

    def search(
        self,
        scores,
        where=None,
        *,
        needs_visual=0.1,
        needs_position=0.9,
        visual_elig=None,
        pos_elig=None,
    ):
        def reply(state, questions, assets):
            # Shared state must never leak `--where` into visual similarity questions.
            self.assertEqual(state, {"reference": "img-target"})
            # Validate full Jev multipart wire contract on every mock call.
            parts = jev.multipart(state, questions, assets)
            self.assertEqual(parts[0][0], "request")
            for key, img in assets.items():
                mime, w, h = jev.validate_image_bytes(img.data)
                if key.startswith("img-context-"):
                    self.assertGreaterEqual(min(w, h), 280)
                    self.assertLessEqual(max(w, h), 1568)
                    self.assertEqual(mime, "image/jpeg")
                else:
                    self.assertEqual((w, h), (280, 280))
                    # Reference and candidate identity tiles stay lossless PNG even with `--where`.
                    self.assertEqual(mime, "image/png")

            answers = {}
            if where:
                self.assertEqual(len(assets), 25)
                self.assertIn("need_visual", questions)
                self.assertIn("need_position", questions)
                self.assertIn(
                    "center, middle, edge, side, half, corner, or quadrant",
                    questions["need_position"]["instructions"],
                )
                answers["need_visual"] = {"noul": needs_visual}
                answers["need_position"] = {"noul": needs_position}
                pos_keys = [k for k in questions if k.startswith("pos_")]
                self.assertGreaterEqual(len(pos_keys), 1)
                self.assertLessEqual(len(pos_keys), len(scores))
                for pk in pos_keys:
                    q = questions[pk]
                    self.assertEqual(q["type"], "noul")
                    body = pk.removeprefix("pos_")
                    quad_part, sep, region_part = body.partition("__")
                    self.assertTrue(sep)
                    quad = quad_part.replace("_", " ")
                    region = region_part.replace("_", " ")
                    self.assertIn(quad, q["instructions"])
                    self.assertIn(region, q["instructions"])
                    self.assertIn(where, q["instructions"])
                    if pos_elig is not None:
                        try:
                            val = pos_elig(quad, region)
                        except TypeError:
                            val = pos_elig(quad)
                    else:
                        val = 0.99 if quad.endswith("right") else 0.01
                    answers[pk] = {"noul": val}
                for i in range(len(scores)):
                    ctx_key = f"img-context-{i:02d}"
                    self.assertIn(ctx_key, assets)
                    wq = questions[f"w{i}"]
                    self.assertEqual(wq["type"], "noul")
                    self.assertIn(ctx_key, wq["instructions"])
                    self.assertIn(where, wq["instructions"])
                    self.assertIn("criteria", wq)
                    val = visual_elig[i] if visual_elig is not None else 0.05
                    answers[f"w{i}"] = {"noul": val}
            else:
                self.assertEqual(len(assets), 13)
                self.assertEqual(len(questions), 12)

            for i, score in enumerate(scores):
                image = f"img-option-{i:02d}"
                self.assertIn(image, assets)
                q = questions[str(i)]
                self.assertEqual(q["type"], "noul")
                self.assertIn(image, q["instructions"])
                answers[str(i)] = {"noul": score}
                if where:
                    self.assertNotIn(where, q["instructions"])
            return {"answers": answers}

        self.ask.side_effect = reply
        result = finder.find(self.board, self.ref, "mock", mode="rank", where=where)
        self.ask.assert_called_once()
        self.assertEqual(result["metrics"]["waves"], 1)
        self.assertEqual(len(result["screen"]), 12)
        if where:
            self.assertEqual(result["where"], where)
            self.assertEqual(result["context_mode"], "visual_context")
            for row in result["screen"]:
                self.assertIn("context_box_xywh", row)
                self.assertIn("board_position", row)
                self.assertIn("visual_context_score", row)
                self.assertIn("position_score", row)
                cx, cy, cw, ch = row["context_box_xywh"]
                bw, bh = result["size_wh"]
                self.assertGreaterEqual(cx, 0)
                self.assertGreaterEqual(cy, 0)
                self.assertLessEqual(cx + cw, bw)
                self.assertLessEqual(cy + ch, bh)
        else:
            self.assertNotIn("where", result)
            self.assertNotIn("context_mode", result)
            self.assertNotIn("eligible_score", result["screen"][0])
            self.assertNotIn("context_box_xywh", result["screen"][0])
        return result

    def test_weak_relative_leader_can_win(self):
        result = self.search([0.18] + [0.01] * 11)
        self.assertEqual(result["selected_rank"], 1)
        self.assertEqual(result["center_xy"], [60, 60])

    def test_clear_hit_needs_no_grid_confirmation(self):
        result = self.search([0.99] + [0.01] * 11)
        self.assertEqual(result["center_xy"], [60, 60])

    def test_absent_target_rejects_confident_winner(self):
        self.board[40:80, 40:80] = self.board[:40, :40]
        result = self.search([0.99] + [0.01] * 11)
        self.assertEqual(result["status"], "uncertain")
        self.assertIsNone(result["box_xywh"])

    def test_bad_geometry_vetoes_confident_leader_but_preserves_rank(self):
        result = self.search([0.18, 0.99] + [0.01] * 10)
        self.assertEqual(result["selected_rank"], 2)
        self.assertEqual(result["center_xy"], [60, 60])
        self.assertEqual(result["screen"][1]["rank"], 1)
        self.assertGreater(
            result["screen"][1]["stroke_distance"], result["max_distance"]
        )

    def test_no_verified_shortlist_abstains_without_grid(self):
        result = self.search([0.18, 0.99, 0.98, 0.97] + [0.01] * 8)
        self.assertEqual(result["decision"], "no_verified_match")
        self.assertIsNone(result["box_xywh"])

    def test_empty_board_skips_jev(self):
        self.board.fill(0)
        result = finder.find(self.board, self.ref, "mock", mode="rank")
        self.ask.assert_not_called()
        self.assertEqual(result["status"], "no_candidates")
        self.assertEqual(result["metrics"]["waves"], 0)

    def test_equal_verified_glyphs_abstain(self):
        self.board[40:80, 120:160] = self.ref
        result = self.search([0.9, 0.9] + [0.1] * 10)
        self.assertEqual(result["decision"], "ambiguous_rank")
        self.assertIsNone(result["box_xywh"])

    def test_tie_straddling_shortlist_cannot_decide_the_winner(self):
        rows = [
            {"score": p, "stroke_distance": d, "box_xywh": [i, 0, 1, 1]}
            for i, (p, d) in enumerate([(0.9, 7), (0.8, 6), (0.7, 3), (0.7, 3)])
        ]
        self.assertEqual(ranking.decide(rows)["decision"], "ambiguous_rank")

    def test_spatial_questions_disambiguate_in_same_request(self):
        self.board[40:80, 120:160] = self.ref
        result = self.search(
            [0.9, 0.9] + [0.1] * 10,
            where="right half",
            needs_visual=0.15,
            needs_position=0.92,
        )
        self.assertEqual(result["center_xy"], [140, 60])
        self.assertEqual(result["where_routing"]["active_gates"], ["board_position"])

    def test_visual_context_disambiguates_identical_copies_in_one_request(self):
        self.board[40:80, 120:160] = self.ref
        # Give candidate 0 low visual context and candidate 1 high visual context.
        result = self.search(
            [0.95, 0.95] + [0.02] * 10,
            where="the copy next to the warning triangle",
            needs_visual=0.94,
            needs_position=0.12,
            visual_elig=[0.04, 0.93] + [0.02] * 10,
        )
        self.assertEqual(result["status"], "found")
        self.assertEqual(result["decision"], "verified_rank")
        self.assertEqual(result["where_routing"]["active_gates"], ["visual_context"])
        self.assertEqual(result["eligible_count"], 1)
        self.assertEqual(result["verified_visual_count"], 2)
        self.assertEqual(result["box_xywh"], result["screen"][1]["box_xywh"])

    def test_hybrid_visual_and_spatial_filter_requires_both_gates(self):
        self.board[40:80, 120:160] = self.ref
        # Candidate 0 passes visual but fails position; candidate 1 passes both.
        result = self.search(
            [0.95, 0.95] + [0.02] * 10,
            where="right half inside the alert card",
            needs_visual=0.88,
            needs_position=0.86,
            visual_elig=[0.91, 0.89] + [0.01] * 10,
            pos_elig=lambda quad: 0.95 if quad.endswith("right") else 0.05,
        )
        self.assertEqual(
            result["where_routing"]["active_gates"],
            ["visual_context", "board_position"],
        )
        self.assertEqual(result["status"], "found")
        self.assertEqual(result["center_xy"], [140, 60])
        for row in result["screen"]:
            self.assertAlmostEqual(
                row["eligible_score"],
                min(row["visual_context_score"], row["position_score"]),
            )

    def test_semantic_abstention_when_all_verified_copies_fail_context(self):
        self.board[40:80, 120:160] = self.ref
        result = self.search(
            [0.96, 0.96] + [0.02] * 10,
            where="inside a dashed blue frame",
            needs_visual=0.89,
            needs_position=0.08,
            visual_elig=[0.05] * 12,
        )
        self.assertEqual(result["status"], "uncertain")
        self.assertEqual(result["decision"], "no_verified_match")
        self.assertIsNone(result["box_xywh"])
        self.assertEqual(result["eligible_count"], 0)
        self.assertEqual(result["verified_visual_count"], 2)

    def test_joint_ranking_lets_strong_context_beat_minor_visual_jitter(self):
        rows = [
            {
                "score": 0.68,
                "eligible_score": 0.64,
                "stroke_distance": 1.4,
                "box_xywh": [10, 10, 44, 64],
            },
            {
                "score": 0.66,
                "eligible_score": 0.92,
                "stroke_distance": 1.4,
                "box_xywh": [200, 10, 44, 64],
            },
        ]
        decision = ranking.decide(rows)
        self.assertEqual(decision["status"], "found")
        self.assertEqual(decision["box_xywh"], [200, 10, 44, 64])
        self.assertEqual(decision["selected_rank"], 2)

    def test_context_crop_clamps_edges_and_supports_grayscale_and_narrow_boards(self):
        gray = np.full((180, 240), 40, dtype=np.uint8)
        for box in ((0, 0, 20, 24), (218, 152, 22, 28), (100, 70, 30, 30)):
            crop_img, ctx_box = ranking.context_crop(gray, box)
            ch_out, cw_out, channels = crop_img.shape
            self.assertEqual(channels, 3)
            self.assertGreaterEqual(min(cw_out, ch_out), 280)
            self.assertLessEqual(max(cw_out, ch_out), 1568)
            cx, cy, cw, ch = ctx_box
            x, y, w, h = box
            self.assertGreaterEqual(cx, 0)
            self.assertGreaterEqual(cy, 0)
            self.assertLessEqual(cx + cw, 240)
            self.assertLessEqual(cy + ch, 180)
            self.assertLessEqual(cx, x)
            self.assertLessEqual(cy, y)
            self.assertGreaterEqual(cx + cw, x + w)
            self.assertGreaterEqual(cy + ch, y + h)

        strip = np.zeros((30, 300, 3), dtype=np.uint8)
        crop_strip, ctx_strip = ranking.context_crop(strip, (100, 2, 50, 26))
        self.assertEqual(crop_strip.shape[2], 3)
        self.assertGreaterEqual(min(crop_strip.shape[:2]), 280)
        self.assertEqual(ctx_strip[3], 30)

    def test_legacy_quadrant_fallback_without_board_argument(self):
        def reply(state, questions, assets):
            self.assertEqual(state["location_request"], "right half")
            self.assertEqual(len(assets), 3)
            answers = {"0": {"noul": 0.9}, "1": {"noul": 0.9}}
            for name in questions:
                if not name.isdigit():
                    answers[name] = {"noul": 0.95 if name.endswith("right") else 0.05}
            return {"answers": answers}

        self.ask.side_effect = reply
        ref_ink = fast_cv.foreground(self.ref)[0]
        items = [
            {"box_xywh": (20, 20, 40, 40), "correlation": 0.99},
            {"box_xywh": (140, 20, 40, 40), "correlation": 0.99},
        ]
        res = ranking.search(
            finder.Jev("mock"),
            ref_ink,
            [ref_ink, ref_ink],
            items,
            (120, 200, 3),
            "right half",
            fit=finder.fit,
            tile=finder.tile,
        )
        self.assertEqual(res["context_mode"], "quadrant")
        self.assertEqual(res["box_xywh"], (140, 20, 40, 40))

    def test_cli_json_flag_writes_report_for_hit_and_abstention(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            board_path = root / "board.png"
            ref_path = root / "ref.png"
            key_path = root / "key.txt"
            cv.imwrite(str(board_path), self.board)
            cv.imwrite(str(ref_path), self.ref)
            key_path.write_text("mock-key\n", encoding="utf-8")

            def absent_reply(state, questions, assets):
                answers = {str(i): {"noul": 0.9 if i == 0 else 0.01} for i in range(12)}
                answers["need_visual"] = {"noul": 0.9}
                answers["need_position"] = {"noul": 0.1}
                for qid in questions:
                    if qid.startswith(("pos_", "w")):
                        answers[qid] = {"noul": 0.02}
                return {"answers": answers}

            self.ask.side_effect = absent_reply
            out_json = root / "nested/semantic_absent.json"
            with patch("builtins.print"), self.assertRaises(SystemExit) as ctx:
                finder.main(
                    [
                        str(board_path),
                        str(ref_path),
                        "--mode",
                        "rank",
                        "--where",
                        "inside a dashed blue frame",
                        "--key-file",
                        str(key_path),
                        "--out",
                        str(root / "out"),
                        "--json",
                        str(out_json),
                    ]
                )
            self.assertEqual(ctx.exception.code, 2)
            self.assertTrue(out_json.is_file())
            saved = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(saved["status"], "uncertain")
            self.assertIsNone(saved["box_xywh"])
            self.assertEqual(saved["where"], "inside a dashed blue frame")

    def test_geometry_and_jev_receive_the_same_derotated_ink(self):
        glyph = np.zeros((54, 36), dtype=np.uint8)
        glyph[:, :8] = glyph[:8] = glyph[22:30, :26] = 255
        rotated = fast_cv.rotate_tight(glyph, 35)
        h, w = rotated.shape
        item = {"box_xywh": (0, 0, w, h), "angle_deg": 35}
        patch = finder.patches_for([rotated], [item])[0]
        np.testing.assert_array_equal(
            finder.make_tiles([rotated], [item])[0], finder.tile(patch)
        )
        target = ranking._shape(glyph, finder.fit)
        self.assertLessEqual(
            ranking._distance(target, ranking._shape(patch, finder.fit)),
            ranking.MAX_DISTANCE,
        )
        self.assertGreater(
            ranking._distance(target, ranking._shape(rotated, finder.fit)),
            ranking.MAX_DISTANCE,
        )

    def test_invalid_options_never_call_jev(self):
        for options in (
            {"mode": "unknown"},
            {"mode": "rank", "key": None},
            {"mode": "rank", "screen": 4},
            {"mode": "rank", "screen": 8},
            {"mode": "rank", "where": " "},
            {"mode": "rank", "where": "x" * 257},
            {"mode": "auto", "where": "right half"},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                finder.find(self.board, self.ref, **{"key": "mock", **options})
        self.ask.assert_not_called()

    def test_mask_dust_filter_and_exact_edt_parity(self):
        # 1. Isolated 1-2 px corner speck on a clean glyph is filtered -> 0.0 px Hausdorff.
        ref_glyph = np.zeros((56, 56), dtype=np.uint8)
        cv.rectangle(ref_glyph, (12, 12), (44, 44), 255, 4)
        noisy = ref_glyph.copy()
        noisy[0, 0] = 255
        noisy[0, 1] = 255

        dist_clean = ranking._stroke_distances(ref_glyph, [noisy], fast_cv.fit)[0]
        self.assertAlmostEqual(dist_clean, 0.0, delta=1e-4)

        # 2. If all components are tiny (< 4 px), none are dropped so tiny strokes survive.
        tiny = np.zeros((56, 56), dtype=np.uint8)
        tiny[28, 28] = 255
        tiny_mask = ranking._mask(tiny, fast_cv.fit)
        self.assertTrue(tiny_mask.any())
        self.assertAlmostEqual(
            ranking._stroke_distances(tiny, [tiny], fast_cv.fit)[0], 0.0, delta=1e-4
        )

        # 3. Genuine extra stroke (O vs Q tail) stays well above MAX_DISTANCE (>= 5.66 px).
        glyph_o = np.zeros((64, 64), dtype=np.uint8)
        cv.circle(glyph_o, (32, 32), 20, 255, 4)
        glyph_q = glyph_o.copy()
        cv.line(glyph_q, (38, 38), (54, 54), 255, 4)
        dist_oq = ranking._stroke_distances(glyph_o, [glyph_q], fast_cv.fit)[0]
        self.assertGreaterEqual(dist_oq, 5.66)

        # 4. Python DIST_MASK_PRECISE fallback matches exact Rust FH EDT within < 1e-4 px.
        clean_patches = [ref_glyph, glyph_o, glyph_q]
        with patch.dict("os.environ", {"JEV_DISABLE_RUST": "1"}):
            py_clean = ranking._stroke_distances(glyph_o, clean_patches, fast_cv.fit)
        ref_mask = ranking._mask(glyph_o, fast_cv.fit)
        for cand, py_d in zip(clean_patches, py_clean, strict=True):
            cand_mask = ranking._mask(cand, fast_cv.fit)
            da = cv.distanceTransform(1 - ref_mask, cv.DIST_L2, cv.DIST_MASK_PRECISE)
            db = cv.distanceTransform(1 - cand_mask, cv.DIST_L2, cv.DIST_MASK_PRECISE)
            exact_d = float(max((ref_mask * db).max(), (cand_mask * da).max()))
            self.assertLess(abs(py_d - exact_d), 1e-4)

        all_patches = [ref_glyph, noisy, glyph_o, glyph_q]
        with patch.dict("os.environ", {"JEV_DISABLE_RUST": "1"}):
            py_dists = ranking._stroke_distances(glyph_o, all_patches, fast_cv.fit)
        active_dists = ranking._stroke_distances(glyph_o, all_patches, fast_cv.fit)
        for act_d, py_d in zip(active_dists, py_dists, strict=True):
            self.assertLess(abs(act_d - py_d), 1e-4)

    def test_reference_aware_dust_filter_preserves_small_features(self):
        # 1. White ring with radius-2 center dot resized 180^2 -> 135^2 must NOT drop dot.
        ring_ref = np.zeros((180, 180), dtype=np.uint8)
        cv.circle(ring_ref, (90, 90), 70, 255, 10)
        cv.circle(ring_ref, (90, 90), 2, 255, -1)
        ring_cand = cv.resize(ring_ref, (135, 135), interpolation=cv.INTER_AREA)
        d_ring_active = ranking._stroke_distances(ring_ref, [ring_cand], fast_cv.fit)[0]
        with patch.dict("os.environ", {"JEV_DISABLE_RUST": "1"}):
            d_ring_py = ranking._stroke_distances(ring_ref, [ring_cand], fast_cv.fit)[0]
        self.assertLessEqual(d_ring_active, 1.5)
        self.assertLess(abs(d_ring_active - d_ring_py), 1e-4)

        # 2. Outlined square with 5 legitimate 3-px pips vs empty outlined square must reject.
        sq_empty = np.zeros((64, 64), dtype=np.uint8)
        cv.rectangle(sq_empty, (6, 6), (57, 57), 255, 3)
        sq_pips = sq_empty.copy()
        for px, py in ((20, 20), (43, 20), (32, 32), (20, 43), (43, 43)):
            sq_pips[py, px] = 255
            sq_pips[py, px + 1] = 255
            sq_pips[py + 1, px] = 255
        d_pips_vs_empty = ranking._stroke_distances(sq_pips, [sq_empty], fast_cv.fit)[0]
        d_empty_vs_pips = ranking._stroke_distances(sq_empty, [sq_pips], fast_cv.fit)[0]
        self.assertGreaterEqual(d_pips_vs_empty, 15.0)
        self.assertGreaterEqual(d_empty_vs_pips, 15.0)
        with patch.dict("os.environ", {"JEV_DISABLE_RUST": "1"}):
            d_pips_py = ranking._stroke_distances(sq_pips, [sq_empty], fast_cv.fit)[0]
        self.assertLess(abs(d_pips_vs_empty - d_pips_py), 1e-4)

        # 3. Three scattered 1-px specks (> 1 speck) are NOT suppressed.
        ref_sq = np.zeros((56, 56), dtype=np.uint8)
        cv.rectangle(ref_sq, (12, 12), (44, 44), 255, 4)
        three_specks = ref_sq.copy()
        three_specks[0, 0] = 255
        three_specks[0, 55] = 255
        three_specks[55, 0] = 255
        self.assertGreater(
            ranking._stroke_distances(ref_sq, [three_specks], fast_cv.fit)[0],
            ranking.MAX_DISTANCE,
        )

        # 4. Exact 112x112 empty-square ref vs 5-pip candidate (CC areas [632, 1, 1] on 64x64)
        #    must NOT delete interior pips: dist == 25.0 in Rust & Python, Rank search -> uncertain.
        sq112_empty = np.zeros((112, 112), dtype=np.uint8)
        cv.rectangle(sq112_empty, (6, 6), (105, 105), 255, 3)
        sq112_pips = sq112_empty.copy()
        for px, py in ((20, 20), (91, 20), (56, 56), (20, 91), (91, 91)):
            sq112_pips[py, px] = 255
            sq112_pips[py, px + 1] = 255
            sq112_pips[py + 1, px] = 255
        ref112 = sq112_empty[4:-4, 4:-4]
        cand112 = sq112_pips[4:-4, 4:-4]
        d112_active = ranking._stroke_distances(ref112, [cand112], fast_cv.fit)[0]
        with patch.dict("os.environ", {"JEV_DISABLE_RUST": "1"}):
            d112_py = ranking._stroke_distances(ref112, [cand112], fast_cv.fit)[0]
        self.assertAlmostEqual(d112_active, 25.0, delta=1e-4)
        self.assertAlmostEqual(d112_py, 25.0, delta=1e-4)

        # Mocked Rank search with empty-square ref on a board containing only 5-pip square -> uncertain.
        board112 = np.zeros((200, 200, 3), dtype=np.uint8)
        board112[44:156, 44:156] = cv.cvtColor(sq112_pips, cv.COLOR_GRAY2BGR)
        ref112_bgr = cv.cvtColor(sq112_empty, cv.COLOR_GRAY2BGR)
        self.ask.side_effect = lambda state, questions, assets: {
            "answers": {k: {"noul": 0.99 if k == "0" else 0.01} for k in questions}
        }
        res112 = finder.find(board112, ref112_bgr, "mock", mode="rank")
        self.assertEqual(res112["status"], "uncertain")
        self.assertIsNone(res112["box_xywh"])

        # 5. Even a SINGLE 1-px interior dot inside the convex hull is NEVER deleted.
        single_inner = sq_empty.copy()
        single_inner[32, 32] = 255
        d_inner_active = ranking._stroke_distances(sq_empty, [single_inner], fast_cv.fit)[0]
        with patch.dict("os.environ", {"JEV_DISABLE_RUST": "1"}):
            d_inner_py = ranking._stroke_distances(sq_empty, [single_inner], fast_cv.fit)[0]
        self.assertGreater(d_inner_active, 15.0)
        self.assertLess(abs(d_inner_active - d_inner_py), 1e-4)

    def test_where_identity_tiles_stay_bit_identical_png_and_route_3x3_regions(self):
        # Place two copies of ref BOTH inside the top-left quadrant:
        # one in the corner (`top left` 3x3 region) and one near the middle (`middle center` 3x3).
        board = np.zeros((240, 240, 3), dtype=np.uint8)
        for x in range(20, 240, 40):
            for y in range(20, 240, 40):
                cv.circle(board, (x, y), 10, (255, 255, 255), 3)
        board[0:40, 0:40] = self.ref  # center (20, 20) -> top left / top left
        board[80:120, 80:120] = self.ref  # center (100, 100) -> top left / middle center

        captured = []

        def capture_reply(state, questions, assets):
            jev.multipart(state, questions, assets)
            captured.append((state, questions, assets))
            answers = {}
            for qid in questions:
                if qid.isdigit():
                    answers[qid] = {"noul": 0.95 if int(qid) < 2 else 0.02}
                elif qid == "need_visual":
                    answers[qid] = {"noul": 0.08}
                elif qid == "need_position":
                    answers[qid] = {"noul": 0.94}
                elif qid.startswith("pos_"):
                    answers[qid] = {
                        "noul": 0.96 if qid.endswith("__middle_center") else 0.04
                    }
                elif qid.startswith("w"):
                    answers[qid] = {"noul": 0.10}
            return {"answers": answers}

        self.ask.side_effect = capture_reply
        plain = finder.find(board, self.ref, "mock", mode="rank")
        routed = finder.find(board, self.ref, "mock", mode="rank", where="near the middle")
        self.assertEqual(len(captured), 2)
        self.assertEqual(plain["decision"], "ambiguous_rank")
        self.assertEqual(routed["status"], "found")
        self.assertEqual(routed["center_xy"], [100, 100])
        self.assertEqual(routed["where_routing"]["active_gates"], ["board_position"])

        _, _, plain_assets = captured[0]
        _, where_questions, where_assets = captured[1]
        self.assertIn("pos_top_left__top_left", where_questions)
        self.assertIn("pos_top_left__middle_center", where_questions)
        self.assertIn(
            "center, middle, edge, side, half, corner, or quadrant",
            where_questions["need_position"]["instructions"],
        )
        # Identity tiles must have zero compression perturbation vs plain rank.
        for key, plain_img in plain_assets.items():
            self.assertEqual(where_assets[key].mime, "image/png")
            self.assertEqual(where_assets[key].data, plain_img.data)
        for key, img in where_assets.items():
            if key.startswith("img-context-"):
                self.assertEqual(img.mime, "image/jpeg")

    def test_ask_preserves_plain_string_position_fallback_with_contexts(self):
        tile_img = np.zeros((280, 280), dtype=np.uint8)
        ctx_img = np.zeros((280, 280, 3), dtype=np.uint8)
        seen_questions = {}

        def reply(state, questions, assets):
            jev.multipart(state, questions, assets)
            seen_questions.update(questions)
            for key, img in assets.items():
                expected_mime = "image/jpeg" if key.startswith("img-context-") else "image/png"
                self.assertEqual(img.mime, expected_mime)
            return {"answers": {qid: {"noul": 0.5} for qid in questions}}

        self.ask.side_effect = reply
        ranking.ask(
            finder.Jev("mock"),
            tile_img,
            [tile_img, tile_img],
            positions=["top left", "top right"],
            where="right half",
            contexts=[ctx_img, ctx_img],
        )
        self.assertIn("pos_top_left", seen_questions)
        self.assertIn("pos_top_right", seen_questions)
        self.assertNotIn("pos_top_left__top_left", seen_questions)

    def _make_comparative_tiles(self, count=3):
        ref_tile = np.zeros((280, 280), dtype=np.uint8)
        cv.rectangle(ref_tile, (80, 80), (200, 200), 255, -1)
        tiles = []
        for idx in range(count):
            t = np.zeros((280, 280), dtype=np.uint8)
            # Encode candidate index into unique white pixel count so tests can
            # verify Pass B actually reversed image order in `state`.
            cv.rectangle(t, (40, 40), (40 + 30 * (idx + 1), 120), 255, -1)
            tiles.append(t)
        return ref_tile, tiles

    def test_comparative_verify_accepts_winner_across_parallel_flipped_passes(self):
        ref_tile, tiles = self._make_comparative_tiles(3)
        screen = [
            {"rank": 1, "score": 0.85, "stroke_distance": 1.2, "box_xywh": [0, 0, 20, 20]},
            {"rank": 2, "score": 0.80, "stroke_distance": 1.4, "box_xywh": [40, 0, 20, 20]},
            {"rank": 3, "score": 0.72, "stroke_distance": 1.8, "box_xywh": [80, 0, 20, 20]},
        ]
        # Candidate 1 (medium rectangle) is the true exact match despite Wave-1 rank 2.
        target_pixels = int(np.count_nonzero(tiles[1]))
        # K=3 runs 3 parallel Latin-square cyclic shifts so every candidate visits every slot.
        barrier = Barrier(3, timeout=5)
        seen_slot_orders = []

        def reply(state, questions, assets):
            barrier.wait()
            jev.multipart(state, questions, assets)
            for img in assets.values():
                mime, w, h = jev.validate_image_bytes(img.data)
                self.assertEqual((mime, w, h), ("image/png", 280, 280))
            self.assertEqual(list(questions["pick_fwd"]["criteria"]), ["A", "B", "C", "none"])
            self.assertEqual(list(questions["pick_rev"]["criteria"]), ["none", "C", "B", "A"])
            # Decode each candidate PNG to locate which slot holds candidate 1.
            slot_areas = {}
            target_letter = None
            for letter, asset_key in state["candidates"].items():
                decoded = cv.imdecode(np.frombuffer(assets[asset_key].data, np.uint8), 0)
                area = int(np.count_nonzero(decoded))
                slot_areas[letter] = area
                if area == target_pixels:
                    target_letter = letter
            seen_slot_orders.append(tuple(slot_areas[k] for k in ("A", "B", "C")))
            self.assertIsNotNone(target_letter)
            fwd_probs = {k: (0.84 if k == target_letter else 0.05) for k in ("A", "B", "C")}
            fwd_probs["none"] = 0.06
            rev_probs = {k: (0.80 if k == target_letter else 0.07) for k in ("A", "B", "C")}
            rev_probs["none"] = 0.06
            return {
                "answers": {
                    "pick_fwd": {"choice": target_letter, "probabilities": fwd_probs},
                    "pick_rev": {"choice": target_letter, "probabilities": rev_probs},
                    "any_exact": {"noul": 0.90},
                    "best_grade": {
                        "score": 2.75,
                        "probabilities": {"0": 0.0, "1": 0.05, "2": 0.15, "3": 0.80},
                    },
                }
            }

        self.ask.side_effect = reply
        comp = ranking.comparative_verify(
            finder.Jev("mock"), ref_tile, tiles, [0, 1, 2], screen=screen
        )
        self.assertEqual(self.ask.call_count, 3)
        self.assertEqual(comp["passes"], 3)
        self.assertEqual(len(seen_slot_orders), 3)
        # Every slot (A, B, C) must see all 3 distinct candidate tiles exactly once.
        for slot_pos in range(3):
            self.assertEqual(len({order[slot_pos] for order in seen_slot_orders}), 3)
        self.assertTrue(comp["accepted"])
        self.assertEqual(comp["selected_index"], 1)
        self.assertGreater(comp["p_best"], 0.80)
        self.assertGreaterEqual(comp["min_mad_confidence"], 0.25)
        self.assertEqual(comp["reasons"], [])

    def test_comparative_verify_abstains_on_slot_order_bias_and_absent_crowded_board(self):
        ref_tile, tiles = self._make_comparative_tiles(3)
        screen = [
            {"rank": 1, "score": 0.82, "stroke_distance": 1.5, "box_xywh": [0, 0, 20, 20]},
            {"rank": 2, "score": 0.79, "stroke_distance": 1.6, "box_xywh": [40, 0, 20, 20]},
            {"rank": 3, "score": 0.75, "stroke_distance": 1.7, "box_xywh": [80, 0, 20, 20]},
        ]
        # 1. Pure slot-A order bias on an absent board cancels out across forward & reversed passes.
        self.ask.side_effect = lambda state, questions, assets: {
            "answers": {
                "pick_fwd": {
                    "choice": "A",
                    "probabilities": {"A": 0.74, "B": 0.10, "C": 0.08, "none": 0.08},
                },
                "pick_rev": {
                    "choice": "A",
                    "probabilities": {"A": 0.74, "B": 0.10, "C": 0.08, "none": 0.08},
                },
                "any_exact": {"noul": 0.70},
                "best_grade": {
                    "score": 2.2,
                    "probabilities": {"0": 0.0, "1": 0.2, "2": 0.4, "3": 0.4},
                },
            }
        }
        bias_res = ranking.comparative_verify(
            finder.Jev("mock"), ref_tile, tiles, [0, 1, 2], screen=screen
        )
        self.assertFalse(bias_res["accepted"])
        self.assertIsNone(bias_res["selected_index"])
        self.assertIn("margin_vs_second", bias_res["reasons"])

        # 2. Absent crowded board with flat probabilities / near-tie with `none`.
        self.ask.reset_mock()
        self.ask.side_effect = lambda state, questions, assets: {
            "answers": {
                "pick_fwd": {
                    "choice": "none",
                    "probabilities": {"A": 0.28, "B": 0.22, "C": 0.18, "none": 0.32},
                },
                "pick_rev": {
                    "choice": "none",
                    "probabilities": {"A": 0.24, "B": 0.22, "C": 0.20, "none": 0.34},
                },
                "any_exact": {"noul": 0.22},
                "best_grade": {
                    "score": 1.05,
                    "probabilities": {"0": 0.15, "1": 0.65, "2": 0.20, "3": 0.0},
                },
            }
        }
        absent_res = ranking.comparative_verify(
            finder.Jev("mock"), ref_tile, tiles, [0, 1, 2], screen=screen
        )
        self.assertFalse(absent_res["accepted"])
        self.assertIsNone(absent_res["selected_index"])
        self.assertIn("margin_vs_none", absent_res["reasons"])
        self.assertIn("any_exact", absent_res["reasons"])
        self.assertIn("grade_mean", absent_res["reasons"])

    def test_comparative_verify_vetoes_bimodal_best_grade_and_caps_4_finalists(self):
        ref_tile, tiles = self._make_comparative_tiles(6)
        screen = [
            {
                "rank": i + 1,
                "score": round(0.90 - 0.03 * i, 2),
                "stroke_distance": 1.0,
                "box_xywh": [i * 20, 0, 20, 20],
            }
            for i in range(6)
        ]
        target_area = int(np.count_nonzero(tiles[0]))

        def bimodal_reply(state, questions, assets):
            self.assertEqual(len(state["candidates"]), 4)
            self.assertEqual(
                list(questions["pick_fwd"]["criteria"]), ["A", "B", "C", "D", "none"]
            )
            winner_letter = next(
                letter
                for letter, asset_key in state["candidates"].items()
                if int(
                    np.count_nonzero(
                        cv.imdecode(np.frombuffer(assets[asset_key].data, np.uint8), 0)
                    )
                )
                == target_area
            )
            probs = {k: (0.86 if k == winner_letter else 0.03) for k in ("A", "B", "C", "D")}
            probs["none"] = 0.05
            return {
                "answers": {
                    "pick_fwd": {"choice": winner_letter, "probabilities": probs},
                    "pick_rev": {"choice": winner_letter, "probabilities": probs},
                    "any_exact": {"noul": 0.85},
                    "best_grade": {
                        "score": 1.5,
                        "probabilities": {"0": 0.5, "1": 0.0, "2": 0.0, "3": 0.5},
                    },
                }
            }

        self.ask.side_effect = bimodal_reply
        comp = ranking.comparative_verify(
            finder.Jev("mock"), ref_tile, tiles, [5, 4, 3, 2, 1, 0], screen=screen
        )
        self.assertEqual(comp["finalist_indices"], [0, 1, 2, 3])
        self.assertFalse(comp["accepted"])
        self.assertIsNone(comp["selected_index"])
        self.assertAlmostEqual(comp["min_mad_confidence"], 0.0)
        self.assertIn("bimodal_grade", comp["reasons"])

    def test_comparative_verify_odds_ratio_vetoes_absent_8k_lookalike_and_accepts_present(self):
        ref_tile, tiles = self._make_comparative_tiles(3)
        screen = [
            {"rank": 1, "score": 0.78, "stroke_distance": 1.4, "box_xywh": [0, 0, 20, 20]},
            {"rank": 2, "score": 0.71, "stroke_distance": 1.8, "box_xywh": [40, 0, 20, 20]},
            {"rank": 3, "score": 0.65, "stroke_distance": 2.1, "box_xywh": [80, 0, 20, 20]},
        ]
        target_area = int(np.count_nonzero(tiles[0]))
        second_area = int(np.count_nonzero(tiles[1]))

        def _make_reply(p_best, p_none, p_any_exact, p_second=0.10):
            def _reply(state, questions, assets):
                areas = {
                    letter: int(
                        np.count_nonzero(
                            cv.imdecode(np.frombuffer(assets[asset_key].data, np.uint8), 0)
                        )
                    )
                    for letter, asset_key in state["candidates"].items()
                }
                winner_letter = next(k for k, a in areas.items() if a == target_area)
                second_letter = next(k for k, a in areas.items() if a == second_area)
                third_letter = next(
                    k for k in areas if k not in (winner_letter, second_letter)
                )
                rem = max(0.0, 1.0 - p_best - p_none - p_second)
                probs = {
                    winner_letter: p_best,
                    second_letter: p_second,
                    third_letter: rem,
                    "none": p_none,
                }
                return {
                    "answers": {
                        "pick_fwd": {"choice": winner_letter, "probabilities": probs},
                        "pick_rev": {"choice": winner_letter, "probabilities": probs},
                        "any_exact": {"noul": p_any_exact},
                        "best_grade": {
                            "score": 2.3,
                            "probabilities": {"0": 0.0, "1": 0.1, "2": 0.5, "3": 0.4},
                        },
                    }
                }

            return _reply

        # 1. Exact erased absent-8K stress case: 0.4575 vs 0.3650 (1.25x odds, +0.0925 margin) -> veto.
        self.ask.side_effect = _make_reply(
            p_best=0.4575, p_none=0.3650, p_any_exact=0.655, p_second=0.10
        )
        absent = ranking.comparative_verify(
            finder.Jev("mock"), ref_tile, tiles, [0, 1, 2], screen=screen
        )
        self.assertFalse(absent["accepted"])
        self.assertIsNone(absent["selected_index"])
        self.assertAlmostEqual(absent["margin_vs_none"], 0.0925, places=4)
        self.assertAlmostEqual(absent["none_ratio"], round(0.4575 / 0.3650, 4), places=4)
        self.assertIn("margin_vs_none", absent["reasons"])
        self.assertIn("none_ratio", absent["reasons"])

        # 2. Clear present target: 0.48 vs 0.19 (2.53x odds, +0.29 margin) -> accept.
        self.ask.reset_mock()
        self.ask.side_effect = _make_reply(
            p_best=0.48, p_none=0.19, p_any_exact=0.76, p_second=0.20
        )
        present = ranking.comparative_verify(
            finder.Jev("mock"), ref_tile, tiles, [0, 1, 2], screen=screen
        )
        self.assertTrue(present["accepted"])
        self.assertEqual(present["selected_index"], 0)
        self.assertAlmostEqual(present["margin_vs_none"], 0.29, places=4)
        self.assertAlmostEqual(present["none_ratio"], round(0.48 / 0.19, 4), places=4)
        self.assertEqual(present["reasons"], [])

        # 3. Tight runner-up (< 0.10) or weak any_exact (< 0.55) also vetoes cleanly.
        self.ask.reset_mock()
        self.ask.side_effect = _make_reply(
            p_best=0.48, p_none=0.10, p_any_exact=0.50, p_second=0.40
        )
        tight = ranking.comparative_verify(
            finder.Jev("mock"), ref_tile, tiles, [0, 1, 2], screen=screen
        )
        self.assertFalse(tight["accepted"])
        self.assertIn("margin_vs_second", tight["reasons"])
        self.assertIn("any_exact", tight["reasons"])

    def test_comparative_verify_cancels_slot_b_bias_across_three_finalists(self):
        ref_tile, tiles = self._make_comparative_tiles(3)
        screen = [
            {"rank": 1, "score": 0.84, "stroke_distance": 1.2, "box_xywh": [0, 0, 20, 20]},
            {"rank": 2, "score": 0.80, "stroke_distance": 1.3, "box_xywh": [40, 0, 20, 20]},
            {"rank": 3, "score": 0.76, "stroke_distance": 1.4, "box_xywh": [80, 0, 20, 20]},
        ]
        # Fixed slot-B bias (0.85 on B with passing any_exact & MAD) MUST NOT lock candidate 1.
        self.ask.side_effect = lambda state, questions, assets: {
            "answers": {
                "pick_fwd": {
                    "choice": "B",
                    "probabilities": {"A": 0.05, "B": 0.85, "C": 0.05, "none": 0.05},
                },
                "pick_rev": {
                    "choice": "B",
                    "probabilities": {"A": 0.05, "B": 0.85, "C": 0.05, "none": 0.05},
                },
                "any_exact": {"noul": 0.88},
                "best_grade": {
                    "score": 2.7,
                    "probabilities": {"0": 0.0, "1": 0.05, "2": 0.20, "3": 0.75},
                },
            }
        }
        res = ranking.comparative_verify(
            finder.Jev("mock"), ref_tile, tiles, [0, 1, 2], screen=screen
        )
        self.assertEqual(self.ask.call_count, 3)
        self.assertEqual(res["passes"], 3)
        self.assertFalse(res["accepted"])
        self.assertIsNone(res["selected_index"])
        self.assertAlmostEqual(res["margin_vs_second"], 0.0, places=4)
        self.assertIn("margin_vs_second", res["reasons"])

    def test_comparative_verify_vetoes_missing_choice_probabilities_dict(self):
        ref_tile, tiles = self._make_comparative_tiles(2)
        screen = [
            {"rank": 1, "score": 0.86, "stroke_distance": 1.1, "box_xywh": [0, 0, 20, 20]},
            {"rank": 2, "score": 0.81, "stroke_distance": 1.2, "box_xywh": [40, 0, 20, 20]},
        ]
        target_area = int(np.count_nonzero(tiles[0]))

        def _missing_probs_reply(state, questions, assets):
            winner_letter = next(
                letter
                for letter, asset_key in state["candidates"].items()
                if int(
                    np.count_nonzero(
                        cv.imdecode(np.frombuffer(assets[asset_key].data, np.uint8), 0)
                    )
                )
                == target_area
            )
            # Equivalent to [0.55, 0.01, 0.44] (confidence=0.325 for K=3 options)
            # with `probabilities` omitted — must NOT invent P(none)=0.225 and accept!
            return {
                "answers": {
                    "pick_fwd": {"choice": winner_letter, "confidence": 0.325},
                    "pick_rev": {"choice": winner_letter, "confidence": 0.325},
                    "any_exact": {"noul": 0.80},
                    "best_grade": {
                        "score": 2.4,
                        "probabilities": {"0": 0.0, "1": 0.1, "2": 0.4, "3": 0.5},
                    },
                }
            }

        self.ask.side_effect = _missing_probs_reply
        res = ranking.comparative_verify(
            finder.Jev("mock"), ref_tile, tiles, [0, 1], screen=screen
        )
        self.assertFalse(res["accepted"])
        self.assertIsNone(res["selected_index"])
        self.assertIn("missing_probabilities", res["reasons"])
