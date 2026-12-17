"""Exercise the real JPEG, masking and board-coordinate path with synthetic marks."""

import unittest
from unittest.mock import Mock

import cv2 as cv
import numpy as np

from jev_finder import jev, pyramid


def _paint(board, rect, value):
    x, y, w, h = rect
    board[y : y + h, x : x + w] = value


class ContextGeometryTests(unittest.TestCase):
    def verify(self, board, anchor, *, center=False, peers=(), drift=False):
        def ask(state, questions, images):
            jev.multipart(state, questions, images)

            def decode(key):
                name = questions[key]["instructions"]["closeup"]
                return cv.imdecode(
                    np.frombuffer(images[name].data, np.uint8), cv.IMREAD_GRAYSCALE
                )

            show, hide = decode("show0"), decode("hide0")
            self.assertEqual(show.shape, hide.shape)
            self.assertLess(int(hide.max()), 210, "a target survived the mask")
            present = show.max() > 210
            # Derive Box from the actual transmitted frame, including letterboxing.
            # For an absent target, force an optimistic Box at the erased location.
            mask = cv.inRange(show, 210, 255) if present else cv.inRange(hide, 118, 138)
            if drift:
                mask = cv.inRange(show, 170, 190)
                _, _, stats, _ = cv.connectedComponentsWithStats(mask)
                x, y, w, h, _ = max(stats[1:], key=lambda row: row[cv.CC_STAT_AREA])
            else:
                x, y, w, h = cv.boundingRect(mask)
            height, width = show.shape
            box = {
                "left": x / width,
                "top": y / height,
                "right": (x + w) / width,
                "bottom": (y + h) / height,
            }
            probs = {"exact_match": 0.95, "similar_decoy": 0.03, "wrong_object": 0.02}
            answers = {
                "box0": {"box": box},
                "show0": {"noul": 0.95 if present else 0.04},
                "hide0": {"noul": 0.03},
                "id_score0": {"score": 2.8},
                "id_choice_fwd0": {"probabilities": probs},
                "id_choice_rev0": {"probabilities": probs},
            }
            for key in ("id_subject0", "id_literal0", "id_pattern0"):
                answers[key] = {"noul": 0.95}
            return {"answers": answers}

        client = Mock()
        client.ask.side_effect = ask
        (check,) = pyramid.verify_query(
            client,
            board,
            "marker",
            [(anchor, 1)],
            context_review=True,
            center_focus=center,
            sibling_boxes=peers,
        )
        return check

    def test_moving_resizing_and_erasing_the_target(self):
        # Include clipped windows on both axes, downscaling and sub-pixel rounding.
        for width, height, w, h in (
            (317, 509, 11, 9),
            (591, 123, 90, 23),
            (137, 511, 31, 108),
            (1121, 931, 259, 205),
            # The same elongated shape rotated a quarter turn must remain valid.
            (480, 480, 20, 120),
            (480, 480, 120, 20),
        ):
            for dx, dy in ((0, 0), (0, 1), (1, 0), (1, 1), (0.5, 0.5)):
                rect = round((width - w) * dx), round((height - h) * dy), w, h
                with self.subTest(rect=rect):
                    board = np.zeros((height, width, 3), np.uint8)
                    _paint(board, rect, 255)
                    for center in (False, True):
                        hit = self.verify(board, rect, center=center)
                        self.assertTrue(hit["accepted"], hit["rejection_reasons"])
                        np.testing.assert_allclose(hit["proposal"], rect, atol=2)
                        x, y, bw, bh = hit["estimate"]
                        self.assertTrue(0 <= x < x + bw <= width)
                        self.assertTrue(0 <= y < y + bh <= height)
                    _paint(board, rect, 0)
                    absent = self.verify(board, rect)
                    self.assertTrue(absent["geometry_passed"])
                    self.assertFalse(absent["accepted"])

    def test_sibling_is_hidden_and_unrelated_neighbor_cannot_steal_box(self):
        for size in (13, 44, 117):
            board = np.zeros((4 * size, 5 * size, 3), np.uint8)
            rect = (2 * size, size, size, size)
            other = (3 * size + 1, size, size // 2, size)
            _paint(board, rect, 255)
            _paint(board, other, 255)
            hit = self.verify(board, rect, peers=[other])
            self.assertTrue(hit["accepted"], hit["rejection_reasons"])
            np.testing.assert_allclose(hit["proposal"], rect, atol=2)
            _paint(board, other, 180)
            drift = self.verify(board, rect, drift=True)
            self.assertTrue(drift["causal_passed"] and drift["identity_passed"])
            self.assertIn("location", drift["rejection_reasons"])
            self.assertFalse(drift["accepted"])
