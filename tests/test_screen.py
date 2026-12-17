"""Screening and fallback checks with generated icons and offline Jev replies."""

import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

from jev_finder import finder


class ScreenTests(unittest.TestCase):
    def setUp(self):
        self.board = np.zeros((128, 208, 3), np.uint8)
        white = (255, 255, 255)
        for x in range(24, 205, 40):
            for y in (24, 64, 104):
                cv.circle(self.board, (x, y), 9, white, 3)
        self.ref = np.zeros((40, 40, 3), np.uint8)
        for x in (8, 26):
            cv.rectangle(self.ref, (x, 8), (x + 4, 30), white, -1)
        cv.circle(self.ref, (19, 18), 3, white, -1)
        self.board[44:84, 84:124] = self.ref
        self.target = (92, 52, 23, 23)
        stub = patch.object(finder.Jev, "ask")
        self.ask = stub.start()
        self.addCleanup(stub.stop)

    def screen(self, scores, mode="hybrid"):
        self.ask.return_value = {
            "answers": {str(i): {"noul": p} for i, p in enumerate(scores)}
        }
        result = finder.find(self.board, self.ref, "mock", screen=12, mode=mode)
        self.ask.assert_called_once()
        state, questions, images = self.ask.call_args.args
        self.assertEqual(len(questions), len(scores))
        self.assertEqual(len(images), len(scores) + 1)
        self.assertIn(state["reference"], images)
        return result

    def test_disconnected_target_recovered_in_one_screen(self):
        contours = finder.shortlist(self.board, self.ref, limit=12)[2]
        self.assertNotIn(self.target, [box for _, box in contours])
        with patch.object(finder.pyramid, "search") as fallback:
            hit = self.screen([0.9] + [0.1] * 11, mode="auto")
            fallback.assert_not_called()
        self.assertEqual(hit["screen"][0]["source"], "window")
        self.assertEqual(hit["box_xywh"], self.target)
        self.assertEqual(hit["metrics"]["waves"], 1)

    def test_auto_reuses_local_proposals_and_always_rechecks_with_jev(self):
        cache = finder.AutoProposalCache()
        self.ask.side_effect = [
            {"answers": {str(i): {"noul": p} for i, p in enumerate(scores)}}
            for scores in ([0.9] + [0.1] * 11, [0.1] * 12)
        ]
        with patch.object(finder, "windows", wraps=finder.windows) as scan:
            first, second = [
                finder.find(self.board.copy(), self.ref.copy(), "mock", mode="auto", proposal_cache=cache)
                for _ in range(2)
            ]
            scan.assert_called_once()
        self.assertFalse(first["window_cache_hit"])
        self.assertTrue(second["window_cache_hit"])
        self.assertEqual(first["box_xywh"], self.target)
        self.assertEqual(first["candidates"], second["candidates"])
        self.assertEqual(self.ask.call_count, 2)
        self.assertEqual(self.ask.call_args_list[0], self.ask.call_args_list[1])
        self.assertIsNone(second["box_xywh"])
        self.assertEqual(second["decision"], "no_screen_support")

    def test_local_proposal_cache_requires_the_same_board_and_reference(self):
        cache = finder.AutoProposalCache()
        board, ref = self.board, self.ref
        first = cache.get(board, ref)
        self.assertIs(first, cache.get(board.copy(), ref.copy()))
        board[0, 0, 0] ^= 1
        second = cache.get(board, ref)
        self.assertIsNot(first, second)
        ref[0, 0, 0] ^= 1
        third = cache.get(board, ref)
        self.assertIsNot(second, third)
        self.assertIsNot(third, cache.get(board.reshape(64, -1, 3), ref))

    def test_explicit_screen_does_not_reuse_default_auto_pool(self):
        cache = finder.AutoProposalCache()
        self.ask.return_value = {
            "answers": {str(i): {"noul": p} for i, p in enumerate([0.9] + [0.1] * 7)}
        }
        with patch.object(cache, "get", side_effect=AssertionError("unexpected cache lookup")):
            hit = finder.find(self.board, self.ref, "mock", mode="auto", screen=8, proposal_cache=cache)
        self.assertEqual(len(hit["candidates"]), 8)

    def test_first_auto_click_uses_local_preview_and_fresh_rank(self):
        cache = finder.AutoProposalCache()
        self.ask.return_value = {
            "answers": {str(i): {"noul": p} for i, p in enumerate([0.9] + [0.1] * 11)}
        }
        with (
            patch.object(finder, "windows", wraps=finder.windows) as scan,
            patch.object(finder, "shortlist", wraps=finder.shortlist) as contours,
        ):
            cache.prepare(self.board, self.ref)
            self.ask.assert_not_called()
            hit = finder.find(self.board, self.ref, "mock", mode="auto", proposal_cache=cache)
            scan.assert_called_once()
            contours.assert_called_once()
        self.ask.assert_called_once()
        self.assertTrue(hit["window_cache_hit"])
        self.assertEqual(hit["decision"], "verified_rank")
        self.assertEqual(hit["box_xywh"], self.target)

    def test_consensus_accepts_moderate_positive(self):
        # Connect the three strokes so both retrieval methods can find the mark.
        cv.line(self.ref, (10, 18), (28, 18), (255, 255, 255), 2)
        self.board[44:84, 84:124] = self.ref
        hit = self.screen([0.65] + [0.1] * 11)
        self.assertEqual(hit["decision"], "two_retrievers_and_jev")
        self.assertEqual(hit["box_xywh"], self.target)

    def test_frame_does_not_set_the_minimum_glyph_size(self):
        ref = np.zeros((11, 7), np.uint8)
        ref[:, :2] = ref[:2, :] = ref[5:7, :] = ref[9:, :] = 255
        board = np.zeros((103, 103), np.uint8)
        board[50:61, 11:18] = ref
        cv.rectangle(board, (0, 0), (102, 102), 255, 2)
        score, box = finder.windows(board, ref)[0]
        self.assertEqual(box, (11, 50, 7, 11))
        self.assertGreater(score, 0.99)

    def test_conflicting_positive_goes_to_grid_and_negative_vetoes(self):
        cv.line(self.ref, (10, 18), (28, 18), (255, 255, 255), 2)
        self.board[44:84, 84:124] = self.ref
        cv.rectangle(self.board, (111, 69), (112, 70), (0, 0, 0), -1)
        self.board[4:44, 4:44] = cv.GaussianBlur(self.ref, (3, 3), 0)
        for scores, vote in [([0.65, 0.88], 0), ([0.44, 0.19], 1)]:
            replies = [
                {
                    "box_vote": vote,
                    "choice_vote": vote,
                    "answers": {"present": {"noul": 0.9}},
                }
            ] * 4
            self.ask.reset_mock()
            with patch.object(finder, "judge", return_value=replies) as judge:
                result = self.screen(scores + [0.1] * 10)
                judge.assert_called_once()
            if vote == 0:
                self.assertLess(result["box_xywh"][0], 44)
            else:
                self.assertIsNone(result["box_xywh"])
                self.assertEqual(result["decision"], "conflicting_crop")

    def test_position_bias_cannot_rescue_padding(self):
        board = np.zeros_like(self.board)
        cv.circle(board, (32, 32), 10, (255, 255, 255), 2)
        replies = [
            {"box_vote": v, "choice_vote": v, "answers": {"present": {"noul": 0.9}}}
            for v in range(4)
        ]
        with patch.object(finder, "judge", return_value=replies):
            result = finder.find(board, self.ref, "test")
        self.assertEqual(result["votes"], [2])
        self.assertIsNone(result["box_xywh"])
        self.ask.assert_not_called()

    def test_ambiguous_screen_reorders_and_reuses_scores_on_split(self):
        scores = [0.1] * 12
        scores[10], scores[7] = 0.7, 0.4
        replies = [
            {"box_vote": v, "choice_vote": v, "answers": {"present": {"noul": 0.9}}}
            for v in (1, 1, 1, 0)
        ]
        with patch.object(finder, "judge", return_value=replies):
            hit = self.screen(scores)
        self.assertEqual(hit["votes"], [2, 6, 0, 0])
        self.assertEqual(hit["box_xywh"], hit["screen"][10]["box_xywh"])
        self.assertEqual(hit["metrics"]["waves"], 2)

    def test_auto_stops_after_a_full_negative_screen(self):
        result = self.screen([0.18] + [0.1] * 11, mode="auto")
        self.assertIsNone(result["box_xywh"])
        self.assertNotIn("selected_rank", result)
        self.assertEqual(result["decision"], "no_screen_support")

    def test_auto_ranks_close_shapes_without_pair_or_grid(self):
        cv.line(self.ref, (10, 18), (28, 18), (255, 255, 255), 2)
        self.board[44:84, 84:124] = self.ref
        self.board[4:44, 84:124] = self.ref
        cv.rectangle(self.board, (111, 15), (113, 18), (0, 0, 0), -1)
        self.ask.return_value = {
            "answers": {str(i): {"noul": p} for i, p in enumerate([0.89, 0.84] + [0.1] * 10)}
        }
        with patch.object(finder, "judge") as grid, patch.object(finder.pyramid, "search") as pure:
            hit = finder.find(self.board, self.ref, "mock", mode="auto")
            grid.assert_not_called()
            pure.assert_not_called()
        self.ask.assert_called_once()
        self.assertEqual(len(self.ask.call_args.args[1]), 12)
        self.assertEqual((hit["requested_mode"], hit["mode"]), ("auto", "rank"))
        self.assertEqual(hit["decision"], "verified_rank")
        self.assertEqual(hit["selected_rank"], 1)
        self.assertEqual(hit["box_xywh"], self.target)
        self.assertEqual(hit["metrics"]["waves"], 1)
        for item in hit["screen"][:2]:
            self.assertLessEqual(item["stroke_distance"], hit["max_distance"])

    def test_auto_counts_inconclusive_pair_then_rank_wave(self):
        cv.line(self.ref, (10, 18), (28, 18), (255, 255, 255), 2)
        self.board[44:84, 84:124] = self.ref
        self.ask.side_effect = [
            {"answers": {str(i): {"noul": p} for i, p in enumerate(scores)}}
            for scores in ([0.8, 0.7], [0.85, 0.95] + [0.1] * 10)
        ]
        hit = finder.find(self.board, self.ref, "mock", mode="auto")
        self.assertEqual([len(call.args[1]) for call in self.ask.call_args_list], [2, 12])
        self.assertEqual(hit["metrics"]["waves"], 2)
        self.assertEqual(len(hit["initial_pair"]), 2)
        self.assertEqual(hit["box_xywh"], self.target)
        self.assertEqual(hit["selected_rank"], 2)
        self.assertEqual(hit["presence"], 0.85)

    def test_auto_respects_rank_abstention_and_explicit_screen(self):
        self.board[4:44, 84:124] = self.ref
        for decision, scores in (
            ("ambiguous_rank", [0.9, 0.9] + [0.1] * 6),
            ("no_verified_match", [0.1, 0.1, 0.99, 0.92, 0.8, 0.1, 0.1, 0.1]),
        ):
            with self.subTest(decision=decision), patch.object(finder.pyramid, "search") as pure:
                self.ask.return_value = {
                    "answers": {str(i): {"noul": p} for i, p in enumerate(scores)}
                }
                hit = finder.find(self.board, self.ref, "mock", mode="auto", screen=8)
                pure.assert_not_called()
                self.assertEqual(len(self.ask.call_args.args[1]), 8)
                self.assertEqual(hit["decision"], decision)
                self.assertEqual(hit["status"], "uncertain")
                self.assertIsNone(hit["box_xywh"])

    def test_split_cannot_rescue_a_near_tie(self):
        replies = [
            {"box_vote": a, "choice_vote": b, "answers": {"present": {"noul": 0.9}}}
            for a, b in [(0, 0), (0, 0), (0, 1), (1, 1)]
        ]
        with patch.object(finder, "judge", return_value=replies):
            result = self.screen([0.55, 0.50] + [0.03] * 10)
        self.assertIsNone(result["box_xywh"])
        self.assertEqual(result["votes"], [5, 3, 0, 0])

    def test_auto_uses_pure_if_local_retrieval_is_empty(self):
        pure = {"status": "found", "mode": "pure", "box_xywh": self.target, "waves": 2}
        with patch.object(finder.pyramid, "search", return_value=pure) as fallback:
            hit = finder.find(np.zeros_like(self.board), self.ref, "mock", mode="auto")
            fallback.assert_called_once()
        self.assertEqual(hit["fallback_from"]["status"], "no_candidates")
        self.assertEqual(hit["metrics"]["waves"], 2)

    def test_auto_shortcut_needs_separation_and_two_jev_answers(self):
        cv.line(self.ref, (10, 18), (28, 18), (255, 255, 255), 2)
        board = self.board.copy()
        board[44:84, 84:124] = self.ref
        self.ask.return_value = {"answers": {"0": {"noul": 0.9}, "1": {"noul": 0.02}}}
        hit = finder.find(board, self.ref, "mock", mode="auto")
        self.assertEqual(hit["decision"], "clear_pair")
        self.assertEqual(hit["box_xywh"], self.target)
        self.assertEqual(len(self.ask.call_args.args[1]), 2)
        self.ask.assert_called_once()

    def test_offline_rejects_network_modes(self):
        for options in ({"screen": 12}, {"mode": "pure"}, {"mode": "auto"}):
            with self.assertRaises(ValueError):
                finder.find(self.board, self.ref, **options)
        self.ask.assert_not_called()
