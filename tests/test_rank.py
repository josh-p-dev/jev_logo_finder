"""One-request search with real proposals, generated glyphs and offline Jev replies."""

import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

import fast_cv
import finder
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

    def search(self, scores, where=None):
        def reply(state, questions, assets):
            self.assertEqual(state["reference"], "img-target")
            self.assertEqual(len(assets), 13)
            self.assertEqual(state.get("location_request"), where)
            sides = {name for name in questions if not name.isdigit()}
            self.assertEqual(len(questions), 12 + len(sides))
            self.assertLessEqual(len(sides), 4 if where else 0)
            answers = {}
            if where:
                for side in sides:
                    spatial = questions[side]
                    self.assertEqual(spatial["type"], "noul")
                    self.assertIn(side.replace("_", " "), spatial["instructions"])
                    answers[side] = {"noul": 0.99 if side.endswith("right") else 0.01}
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
            positions = {row["position"].replace(" ", "_") for row in result["screen"]}
            names = self.ask.call_args.args[1]
            self.assertEqual(positions, {n for n in names if not n.isdigit()})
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
        result = self.search([0.9, 0.9] + [0.1] * 10, where="right half")
        self.assertEqual(result["center_xy"], [140, 60])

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
