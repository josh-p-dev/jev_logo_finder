"""Dense search should use the glyph scale even inside a board frame."""

import unittest

import cv2 as cv
import numpy as np

from jev_finder.fast_cv import _glyph_sizes as glyph_sizes
from jev_finder.fast_cv import windows


class WindowTests(unittest.TestCase):
    def test_inset_frame_and_exterior_speck_preserve_match(self):
        ref = np.zeros((11, 7), np.uint8)
        ref[:, :2] = ref[:2, :] = ref[5:7, :] = ref[9:, :] = 255
        for side, inset, scale, speck in [(120, 10, 1, False), (160, 4, 4, True)]:
            board = np.zeros((side, side), np.uint8)
            if speck:
                board[:3, :3] = 255
            glyph = cv.resize(
                ref, None, fx=scale, fy=scale, interpolation=cv.INTER_NEAREST
            )
            h, w = glyph.shape
            board[50 : 50 + h, 39 : 39 + w] = glyph
            for framed in (False, True):
                with self.subTest(side=side, framed=framed):
                    if framed:
                        edge = side - inset - 1
                        cv.rectangle(board, (inset, inset), (edge, edge), 255, 1)
                    score, box = windows(board, ref)[0]
                    self.assertEqual(box, (39, 50, w, h))
                    self.assertGreater(score, 0.99)

    def test_holes_do_not_count_as_components(self):
        board = np.zeros((120, 120), np.uint8)
        self.assertEqual(glyph_sizes(board), [])
        cv.circle(board, (50, 50), 20, 255, -1)
        for y in (42, 58):
            cv.circle(board, (50, y), 5, 0, -1)
        self.assertEqual(glyph_sizes(board), [41])
        cv.rectangle(board, (10, 10), (90, 90), 255, 2)
        self.assertEqual(glyph_sizes(board), [41])
