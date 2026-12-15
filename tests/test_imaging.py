"""Image I/O regressions using generated glyphs."""

import base64
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2 as cv
import numpy as np

import finder
import replay


class ImagingTests(unittest.TestCase):
    def test_solid_color_on_transparency_survives_search_and_replay(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "symbol.PNG"
            for value in (0, 255):
                image = np.full((40, 40, 4), value, np.uint8)
                image[:, :, 3] = 0
                image[10:30, 16:24, 3] = 255
                image[9, 16:24, 3] = 128
                self.assertTrue(cv.imwrite(str(path), image))
                ref = finder.read_image(path)
                self.assertEqual(ref[20, 20, 0], value)
                self.assertEqual(ref[0, 0, 0], 255 - value)
                self.assertIn(ref[9, 18, 0], (127, 128))
                self.assertEqual(finder.find(ref, ref)["center_xy"], [20, 19])
                encoded, _ = replay.picture(path)
                pixels = cv.imdecode(
                    np.frombuffer(base64.b64decode(encoded), np.uint8), cv.IMREAD_COLOR
                )
                np.testing.assert_array_equal(ref, pixels)

    def test_one_pixel_estimate_saves_a_nonempty_crop(self):
        with TemporaryDirectory() as folder:
            out = Path(folder)
            board = np.full((4, 4, 3), 125, np.uint8)
            result = {"box_xywh": [0, 0, 1, 1], "center_xy": [0, 0]}
            finder.save_result(out, board, result)
            self.assertEqual(finder.read_image(out / "crop.png").shape, (8, 8, 3))
