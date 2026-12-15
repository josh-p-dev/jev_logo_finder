"""Check coordinate decoding, parallel dispatch and abstention without HTTP."""

import base64
import unittest
from threading import Barrier
from unittest.mock import Mock, patch

import cv2 as cv
import numpy as np

import finder


class JevTests(unittest.TestCase):
    def test_split_requires_one_individually_confirmed_match(self):
        board = np.zeros((64, 128, 3), np.uint8)
        cv.circle(board, (32, 32), 17, (255, 255, 255), 3)
        cv.rectangle(board, (78, 15), (112, 49), (255, 255, 255), 3)
        ref = board[:, :64]
        votes = [(0, 0), (1, 1), (1, 0), (1, 1)]
        replies = [
            dict(box_vote=a, choice_vote=b, answers=dict(present=dict(noul=0.9)))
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

        def answer(url, *, json, **kwargs):
            barrier.wait()
            encoded = json["assets"][json["state"]["grid"]]["data_base64"]
            grid = cv.imdecode(np.frombuffer(base64.b64decode(encoded), np.uint8), 0)
            # Inspect the actual PNG and choose the solid disk, ranked third.
            centers = grid[140::280, 140::280]
            self.assertEqual(np.count_nonzero(centers), 1)
            i = int(centers.argmax())
            seen.append(i)
            x, y = (i % 2) / 2, (i // 2) / 2
            box = dict(left=x, top=y, right=x + 0.5, bottom=y + 0.5)
            answers = dict(
                locate=dict(box=box),
                pick=dict(choice=finder.SLOTS[i]),
                present=dict(noul=0.9),
            )
            return Mock(**{"json.return_value": {"answers": answers}})

        with patch.object(finder.requests, "post", side_effect=answer):
            tiles = finder.make_tiles(ink, candidates, [0] * 4)
            calls = finder.judge("test", ink[:, 64:96], tiles)
        self.assertEqual(sorted(seen), list(range(4)))
        self.assertEqual(finder.decide(calls, 4), (2, [0, 0, 8, 0], 0.9))

    def test_abstain_if_missing_split_or_padding_wins(self):
        for a, b, p in [(0, 0, 0.1), (0, 1, 0.9), (3, 3, 0.9)]:
            calls = [
                dict(box_vote=a, choice_vote=b, answers=dict(present=dict(noul=p)))
            ] * 4
            self.assertIsNone(finder.decide(calls, 3)[0])

    def test_blank_board_skips_network(self):
        blank = np.zeros((64, 64, 3), np.uint8)
        ref = cv.circle(blank.copy(), (32, 32), 15, (255, 255, 255), -1)
        with patch.object(finder.requests, "post") as post:
            self.assertEqual(finder.find(blank, ref, "test")["status"], "no_candidates")
            post.assert_not_called()
