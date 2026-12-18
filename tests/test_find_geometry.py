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
        shapes = {}

        def _anchor_box_in_context_frame():
            max_dim = max(1, max(anchor[2], anchor[3]))
            eff_scale = 1.38 if center else 2.0
            min_ctx = min(120, min(board.shape[:2]))
            if max_dim * eff_scale < min_ctx:
                eff_scale = min(4.0, min_ctx / max_dim)
            eff_scale = max(3.0, eff_scale * 1.5)
            region = pyramid.zoom(anchor, board.shape, eff_scale)
            ref_board = np.zeros(board.shape, np.uint8)
            _paint(ref_board, anchor, 255)
            framed, _ = pyramid.frame(pyramid.cut(ref_board, region), 448, jpeg=True)
            gray = cv.imdecode(
                np.frombuffer(framed.data, np.uint8), cv.IMREAD_GRAYSCALE
            )
            return cv.inRange(gray, 210, 255)

        def ask(state, questions, images):
            jev.multipart(state, questions, images)
            ref_counts = jev.count_asset_references(state, questions, list(images))
            self.assertTrue(all(count == 1 for count in ref_counts.values()), ref_counts)
            if "hide0" in questions:
                # Causal deletion control MUST run isolated from unmasked views.
                self.assertEqual(set(questions), {"hide0"})
                self.assertNotIn("closeup", state)
                self.assertNotIn("specimen", state)
                self.assertNotIn("view", state)
                self.assertEqual(set(images), {"img-hide-0"})
                self.assertNotIn(
                    "ignoring any images",
                    questions["hide0"]["instructions"]["question"].lower(),
                )
                hide_tag = questions["hide0"]["instructions"]["closeup"]
                hide = cv.imdecode(
                    np.frombuffer(images[hide_tag].data, np.uint8), cv.IMREAD_GRAYSCALE
                )
                self.assertLess(int(hide.max()), 210, "a target survived the mask")
                shapes["hide"] = hide.shape
                return {"answers": {"hide0": {"noul": 0.03}}}

            self.assertNotIn("hide0", questions)
            self.assertFalse(any(k.startswith("img-hide-") for k in images))
            self.assertEqual(state["closeup"], "img-view-0")
            self.assertNotIn("specimen", state)
            show = cv.imdecode(
                np.frombuffer(images[state["closeup"]].data, np.uint8),
                cv.IMREAD_GRAYSCALE,
            )
            shapes["show"] = show.shape
            present = show.max() > 210
            # Derive Box from the actual transmitted frame, including letterboxing.
            # For an absent target, force an optimistic Box at the erased location.
            mask = (
                cv.inRange(show, 210, 255)
                if present
                else _anchor_box_in_context_frame()
            )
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
        self.assertEqual(client.ask.call_count, 2)
        self.assertEqual(shapes["show"], shapes["hide"])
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
