"""Check coordinate decoding, parallel dispatch and abstention without HTTP."""

import unittest
from threading import Barrier
from unittest.mock import patch

import cv2 as cv
import numpy as np

from jev_finder import finder


class JevTests(unittest.TestCase):
    def test_constant_quadrant_cannot_trigger_split_rescue(self):
        for count in (3, 4):
            board = np.zeros((48, 48 * count, 3), np.uint8)
            for i in range(count):
                cv.circle(board, (24 + 48 * i, 24), 15, (255, 255, 255), 3)
            answers = {
                "locate": {"box": {"left": 0, "right": 0.4, "top": 0, "bottom": 0.4}},
                "pick": {"choice": "upper_left"},
                "present": {"noul": 0.9},
            }
            with (
                patch.object(finder.Jev, "ask", return_value={"answers": answers}),
                patch.object(
                    finder, "verify_split", return_value=[0.9] + [0.05] * (count - 1)
                ) as rescue,
            ):
                result = finder.find(board, board[:, :48], "test")
            self.assertEqual(result["votes"], [2] * count)
            self.assertIsNone(result["box_xywh"])
            rescue.assert_not_called()

    def test_split_requires_one_individually_confirmed_match(self):
        board = np.zeros((64, 128, 3), np.uint8)
        cv.circle(board, (32, 32), 17, (255, 255, 255), 3)
        cv.rectangle(board, (78, 15), (112, 49), (255, 255, 255), 3)
        ref = board[:, :64]
        votes = [(0, 0), (1, 1), (1, 0), (1, 1)]
        replies = [
            {"box_vote": a, "choice_vote": b, "answers": {"present": {"noul": 0.9}}}
            for a, b in votes
        ]
        with (
            patch.object(finder, "judge", return_value=replies),
            patch.object(finder, "verify_split", side_effect=[[0.8, 0.2], [0.8, 0.8]]),
        ):
            hit = finder.find(board, ref, "test")
            self.assertEqual(hit["votes"], [3, 5])
            self.assertEqual(hit["center_xy"], [32, 32])
            self.assertIsNone(finder.find(board, ref, "test")["box_xywh"])

    def test_balanced_views_can_overrule_the_first_proposal(self):
        # Force all four workers to rendezvous. A serial implementation fails.
        barrier = Barrier(4, timeout=5)
        seen = []
        ink = np.zeros((32, 128), np.uint8)
        for i in range(4):
            cv.circle(ink, (16 + 32 * i, 16), 10, 255, -1 if i == 2 else 2)
        candidates = [(1 - i / 10, (32 * i, 0, 32, 32)) for i in range(4)]

        def answer(state, questions, images):
            barrier.wait()
            encoded = images[state["grid"]].data
            grid = cv.imdecode(np.frombuffer(encoded, np.uint8), 0)
            # Inspect the actual PNG and choose the solid disk, ranked third.
            centers = grid[140::280, 140::280]
            self.assertEqual(np.count_nonzero(centers), 1)
            i = int(centers.argmax())
            seen.append(i)
            x, y = (i % 2) / 2, (i // 2) / 2
            box = {"left": x, "top": y, "right": x + 0.5, "bottom": y + 0.5}
            answers = {
                "locate": {"box": box},
                "pick": {"choice": finder.SLOTS[i]},
                "present": {"noul": 0.9},
            }
            return {"answers": answers}

        with patch.object(finder.Jev, "ask", side_effect=answer):
            tiles = finder.make_tiles([ink], [{"box_xywh": b} for _, b in candidates])
            calls = finder.judge(finder.Jev("test"), ink[:, 64:96], tiles)
        self.assertEqual(sorted(seen), list(range(4)))
        self.assertEqual(finder.decide(calls, 4), (2, [0, 0, 8, 0], 0.9))

    def test_abstain_if_missing_split_or_padding_wins(self):
        for a, b, p in [(0, 0, 0.1), (0, 1, 0.9), (3, 3, 0.9)]:
            calls = [
                {"box_vote": a, "choice_vote": b, "answers": {"present": {"noul": p}}}
            ] * 4
            self.assertIsNone(finder.decide(calls, 3)[0])

    def test_blank_board_skips_network(self):
        blank = np.zeros((64, 64, 3), np.uint8)
        ref = cv.circle(blank.copy(), (32, 32), 15, (255, 255, 255), -1)
        with patch.object(finder.Jev, "ask") as post:
            self.assertEqual(finder.find(blank, ref, "test")["status"], "no_candidates")
            post.assert_not_called()
