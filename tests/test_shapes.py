"""Offline checks with generated icons, independent of the contest artwork."""

import unittest

import cv2 as cv
import numpy as np

from jev_finder.finder import find, shortlist


def symbols():
    blank = np.zeros((96, 96), np.uint8)
    ring = cv.circle(blank.copy(), (48, 48), 32, 255, 8)
    cross = cv.line(blank.copy(), (48, 12), (48, 84), 255, 8)
    cv.line(cross, (12, 48), (84, 48), 255, 8)
    square = cv.rectangle(blank.copy(), (16, 16), (80, 80), 255, 8)
    fork = cv.line(blank.copy(), (16, 16), (48, 48), 255, 8)
    cv.line(fork, (80, 16), (48, 48), 255, 8)
    cv.line(fork, (48, 48), (48, 80), 255, 8)
    return ring, cross, square, fork


class ShapeSearch(unittest.TestCase):
    def test_quarter_turns_preserve_source_coordinates(self):
        _, cross, _, fork = symbols()
        ref = cv.cvtColor(fork, cv.COLOR_GRAY2BGR)
        for k in range(4):
            board = cv.cvtColor(
                np.hstack([cross, np.rot90(fork, k)]), cv.COLOR_GRAY2BGR
            )
            hit = find(board, ref, quarter_turns=True)
            self.assertEqual(hit["candidates"][0]["turns_ccw"], k)
            y, x = np.nonzero(np.rot90(fork, k))
            self.assertEqual(
                hit["center_xy"],
                [96 + (x.min() + x.max()) // 2, (y.min() + y.max()) // 2],
            )

    def test_small_icon_in_a_different_color(self):
        board = np.zeros((320, 320, 3), np.uint8)
        for x in range(40, 320, 80):
            for y in range(40, 320, 80):
                if (x, y) != (120, 200):
                    cv.circle(board, (x, y), 27, (0, 255, 0), -1)
        cv.rectangle(board, (110, 190), (130, 210), (255, 0, 0), -1)
        ref = np.full((80, 80, 3), 255, np.uint8)
        cv.rectangle(ref, (20, 20), (60, 60), (0, 0, 0), -1)
        self.assertEqual(shortlist(board, ref)[2][0][1], (110, 190, 21, 21))

    def test_reordered_scaled_and_recolored(self):
        icons = symbols()
        centers = [(56, 56), (168, 56), (56, 168), (168, 168)]
        for shift in range(len(icons)):
            board = np.zeros((224, 224, 3), np.uint8)
            for i, (x, y) in enumerate(centers):
                half = 16 + 6 * i
                icon = icons[(i + shift) % len(icons)]
                patch = cv.resize(
                    icon, (2 * half, 2 * half), interpolation=cv.INTER_AREA
                )
                board[y - half : y + half, x - half : x + half, shift % 3] = patch
            if shift % 2:
                board = 255 - board
            jpg = cv.imencode(".jpg", board, [cv.IMWRITE_JPEG_QUALITY, 82])[1]
            board = cv.imdecode(jpg, cv.IMREAD_COLOR)

            for i, icon in enumerate(icons):
                with self.subTest(shift=shift, icon=i):
                    reference = cv.cvtColor(255 - icon, cv.COLOR_GRAY2BGR)
                    _, _, candidates, _ = shortlist(board, reference)
                    _, (x, y, w, h) = candidates[0]
                    cx, cy = centers[(i - shift) % len(icons)]
                    self.assertAlmostEqual(x + w / 2, cx, delta=2)
                    self.assertAlmostEqual(y + h / 2, cy, delta=2)
