"""One-request search with real proposals, generated glyphs and offline Jev replies."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2 as cv
import numpy as np

import fast_cv
import finder
import jev
import ranking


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
                else:
                    self.assertEqual((w, h), (280, 280))
                if where:
                    self.assertEqual(mime, "image/jpeg")
                else:
                    self.assertEqual(mime, "image/png")

            answers = {}
            if where:
                self.assertEqual(len(assets), 25)
                self.assertIn("need_visual", questions)
                self.assertIn("need_position", questions)
                answers["need_visual"] = {"noul": needs_visual}
                answers["need_position"] = {"noul": needs_position}
                pos_keys = [k for k in questions if k.startswith("pos_")]
                self.assertGreaterEqual(len(pos_keys), 1)
                self.assertLessEqual(len(pos_keys), 4)
                for pk in pos_keys:
                    q = questions[pk]
                    self.assertEqual(q["type"], "noul")
                    quad = pk.removeprefix("pos_").replace("_", " ")
                    self.assertIn(quad, q["instructions"])
                    self.assertIn(where, q["instructions"])
                    if pos_elig is not None:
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
