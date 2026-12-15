"""Screening and fallback checks with generated icons and offline Jev replies."""

import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

import finder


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

    def test_consensus_accepts_moderate_positive(self):
        # Connect the three strokes so both retrieval methods can find the mark.
        cv.line(self.ref, (10, 18), (28, 18), (255, 255, 255), 2)
        self.board[44:84, 84:124] = self.ref
        hit = self.screen([0.65] + [0.1] * 11)
        self.assertEqual(hit["decision"], "two_retrievers_and_jev")
        self.assertEqual(hit["box_xywh"], self.target)

    def test_ambiguous_screen_reorders_and_reuses_scores_on_split(self):
        scores = [0.1] * 12
        scores[10], scores[7] = 0.7, 0.4
        replies = [
            dict(box_vote=v, choice_vote=v, answers=dict(present=dict(noul=0.9)))
            for v in (1, 1, 1, 0)
        ]
        with patch.object(finder, "judge", return_value=replies):
            hit = self.screen(scores)
        self.assertEqual(hit["votes"], [2, 6, 0, 0])
        self.assertEqual(hit["box_xywh"], hit["screen"][10]["box_xywh"])
        self.assertEqual(hit["metrics"]["waves"], 2)

    def test_auto_stops_after_a_full_negative_screen(self):
        result = self.screen([0.1] * 12, mode="auto")
        self.assertIsNone(result["box_xywh"])
        self.assertEqual(result["decision"], "no_screen_support")

    def test_auto_uses_pure_if_local_retrieval_is_empty(self):
        pure = dict(status="found", mode="pure", box_xywh=self.target, waves=2)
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
        for options in (dict(screen=12), dict(mode="pure"), dict(mode="auto")):
            with self.assertRaises(ValueError):
                finder.find(self.board, self.ref, **options)
        self.ask.assert_not_called()
