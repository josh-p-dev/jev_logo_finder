"""Image I/O regressions using generated glyphs."""

import base64
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2 as cv
import numpy as np
from PIL import Image

from jev_finder import finder, replay


class ImagingTests(unittest.TestCase):
    def test_exif_rotation_precedes_compositing_and_replay(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "rotated.png"
            for mode in ("RGB", "RGBA"):
                image = Image.new(mode, (16, 8))
                image.putpixel((0, 0), (255, 0, 0, 255)[: len(mode)])
                exif = Image.Exif()
                exif[274] = 6
                image.save(path, exif=exif)
                decoded = finder.read_image(path)
                self.assertEqual(decoded.shape, (16, 8, 3))
                self.assertEqual(decoded[0, -1].tolist(), [0, 0, 255])
                self.assertEqual(replay.picture(path)[1], [8, 16])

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
