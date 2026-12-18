"""Offline geometric and decision checks for the Jev-only search."""

import unittest
from unittest.mock import Mock, patch

import cv2 as cv
import numpy as np

from jev_finder import pyramid as p


def box(left, top, right, bottom):
    return {"left": left, "top": top, "right": right, "bottom": bottom}


class PyramidTests(unittest.TestCase):
    def test_rounded_fusion_stays_on_right_edge(self):
        merged = p.fuse([(89, 1, 14, 20), (90, 1, 13, 20)])
        self.assertEqual(merged[0] + merged[2], 103)

    def test_rejected_peak_is_not_winner_presence(self):
        board = np.zeros((100, 100), np.uint8)
        winner = (30, 30, 10, 10)
        checks = [
            {"score": 0.99, "hidden": 0.99, "accepted": False},
            {"score": 0.64, "hidden": 0.01, "accepted": True, "estimate": winner},
        ]
        with (
            patch.object(
                p,
                "locate",
                return_value={"proposal": winner, "confidence": None, "score": 0.8},
            ),
            patch.object(p, "verify", return_value=checks),
        ):
            result = p.search(Mock(), board, board)
        self.assertEqual(result["presence"], 0.64)
        self.assertEqual(result["peak_visible"], 0.99)

    def test_partial_crop_cannot_pull_estimate_out_of_bounds(self):
        result = p.midpoint((80, 80, 20, 20), (91, 80, 9, 20), (100, 100))
        x, y, w, h = result
        self.assertTrue(0 <= x < x + w <= 100 and 0 <= y < y + h <= 100)

    def test_padding_clipped_before_unmapping(self):
        region = (43, 17, 200, 20)
        _, frame = p.frame(np.zeros((20, 200), np.uint8), 300)
        self.assertIsNone(p.unmap(box(0, 0, 1, 0.4), frame, region))
        self.assertIsNone(p.unmap(box(0.8, 0, 0.2, 1), frame, region))
        self.assertEqual(p.unmap(box(0, 0, 1, 1), frame, region), region)
        partial = box(0.25, 0.2, 1, 0.5)
        self.assertEqual(p.unmap(partial, frame, region), (93, 17, 150, 10))

    def test_cover_preserves_nonzero_origin_and_overlaps_seams(self):
        for h, w in [(1, 1), (33, 521), (911, 1301), (1140, 51)]:
            coverage = np.zeros((h, w), np.uint8)
            for x, y, a, b in p.split((7, 9, w, h)):
                self.assertTrue(7 <= x < x + a <= w + 7)
                self.assertTrue(9 <= y < y + b <= h + 9)
                self.assertLessEqual(max(a, b), 520)
                coverage[y - 9 : y - 9 + b, x - 7 : x - 7 + a] += 1
            self.assertTrue(coverage.all())
            if max(w, h) > 520:
                self.assertGreater(coverage.max(), 1)

    def test_large_search_bounds_leaf_calls_and_batches_each_level(self):
        client = Mock()

        def score(state, questions, images):
            self.assertLessEqual(len(questions), 8)
            return {"answers": {q: {"noul": 0.6} for q in questions}}

        client.ask.side_effect = score
        tiles, levels = p.frontier(client, np.zeros((2160, 3840), np.uint8), None)
        self.assertTrue(1 <= len(tiles) <= p.MAX_TILES)
        self.assertGreater(len(levels), 0)
        self.assertEqual(client.ask.call_count, len(levels))
        for x, y, w, h in tiles:
            self.assertTrue(0 <= x < x + w <= 3840 and 0 <= y < y + h <= 2160)

    def test_agreeing_views_fuse_without_absorbing_another_target(self):
        regions = [
            {"proposal": b, "confidence": None, "score": 0.8}
            for b in [None, (90, 8, 20, 20), (8, 8, 20, 20), (12, 8, 20, 20)]
        ]
        self.assertEqual(
            list(p.cluster(regions)), [((10, 8, 20, 20), 2), ((90, 8, 20, 20), 1)]
        )

    def test_edge_symbol_survives_two_coordinate_transforms_and_masking(self):
        board = np.zeros((120, 240), np.uint8)
        board[-24:, -24:] = 255

        def detect(state, questions, images):
            answers = {}
            for name, q in questions.items():
                ref = state["tile"] if "tile" in state else q["instructions"]["closeup"]
                data = np.frombuffer(images[ref].data, np.uint8)
                pixels = cv.imdecode(data, cv.IMREAD_GRAYSCALE)
                h, w = pixels.shape
                x, y, a, b = cv.boundingRect((pixels > 127).astype(np.uint8))
                if q["type"] == "box":
                    answers[name] = {"box": box(x / w, y / h, (x + a) / w, (y + b) / h)}
                else:
                    answers[name] = {"noul": 0.95 if a else 0.02}
            return {"answers": answers}

        client = Mock()
        client.ask.side_effect = detect
        result = p.search(client, board, board[-32:, -32:])
        self.assertEqual(result["box_xywh"], (216, 96, 24, 24))
        self.assertEqual(result["checks"][0]["hidden"], 0.02)
        self.assertEqual(client.ask.call_count, 2)

    def test_closeup_must_match_disappear_and_stay_in_place(self):
        board = np.zeros((100, 100), np.uint8)
        centered = box(0.2, 0.2, 0.8, 0.8)
        for visible, hidden, prediction in (
            (0.1, 0.0, centered),
            (0.9, 0.9, centered),
            (0.55, 0.45, centered),
            (0.9, 0.1, box(0, 0, 0.15, 0.15)),
        ):
            client = Mock()
            client.ask.return_value = {
                "answers": {
                    "show0": {"noul": visible},
                    "hide0": {"noul": hidden},
                    "box0": {"box": prediction},
                }
            }
            checks = p.verify(client, board, None, [((40, 40, 20, 20), 1)])
            self.assertFalse(checks[0]["accepted"])
            self.assertAlmostEqual(
                checks[0]["causal_drop"], round(visible - hidden, 4)
            )

    def test_pure_verify_accepts_when_causal_drop_meets_minimum_threshold(self):
        board = np.zeros((100, 100), np.uint8)
        centered = box(0.2, 0.2, 0.8, 0.8)
        for visible, hidden, expected in (
            (0.70, 0.46, False),
            (0.70, 0.45, True),
            (0.75, 0.45, True),
        ):
            client = Mock()
            client.ask.return_value = {
                "answers": {
                    "show0": {"noul": visible},
                    "hide0": {"noul": hidden},
                    "box0": {"box": centered},
                }
            }
            checks = p.verify(client, board, None, [((40, 40, 20, 20), 1)])
            self.assertEqual(checks[0]["accepted"], expected)
            self.assertAlmostEqual(
                checks[0]["causal_drop"], round(visible - hidden, 4)
            )
