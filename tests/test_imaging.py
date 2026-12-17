"""Image I/O regressions using generated glyphs."""

import base64
import io
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from unittest.mock import patch

import cv2 as cv
import numpy as np
from PIL import Image, ImageOps

from jev_finder import fast_cv, finder, imaging, proof, replay
from jev_finder.tui import web_preview


def _reference_rgba_bgr(path_or_stream):
    with Image.open(path_or_stream) as source:
        upright = ImageOps.exif_transpose(source)
        if upright.mode.startswith("I;16"):
            gray = (np.asarray(upright) >> 8).astype(np.uint8)
            return cv.cvtColor(gray, cv.COLOR_GRAY2BGR)
        rgba = np.asarray(upright.convert("RGBA"))
    color, alpha = cv.cvtColor(rgba, cv.COLOR_RGBA2BGR), rgba[:, :, 3]
    if alpha.min() == 255:
        return color
    gray = cv.cvtColor(color, cv.COLOR_BGR2GRAY)
    weight = alpha.astype(np.uint16)
    dark = (weight * gray).sum() < 128 * weight.sum()
    matte = 255 if dark else 0
    opacity = weight[:, :, None]
    return ((color * opacity + matte * (255 - opacity) + 127) // 255).astype(np.uint8)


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

    def test_non_ascii_windows_path_jpeg_and_exif(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "café_日本_board.jpg"
            image = Image.new("RGB", (24, 12), (0, 0, 0))
            for y in range(4):
                for x in range(4):
                    image.putpixel((x, y), (255, 0, 0))
            exif = Image.Exif()
            exif[274] = 6
            image.save(path, format="JPEG", quality=98, exif=exif)
            for arg in (path, str(path)):
                decoded = imaging.read_image(arg)
                self.assertEqual(decoded.shape, (24, 12, 3))
                self.assertGreater(int(decoded[1, -2, 2]), 200)
                self.assertLess(int(decoded[1, -2, 0]), 40)
                expected = cv.imdecode(
                    np.frombuffer(path.read_bytes(), np.uint8), cv.IMREAD_COLOR
                )
                np.testing.assert_array_equal(decoded, expected)

    def test_transparent_webp_tiff_gif_and_misnamed_png_alpha_matting(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            rgba = np.zeros((40, 40, 4), np.uint8)
            rgba[10:30, 16:24, 3] = 255
            rgba[9, 16:24, 3] = 128
            pil_rgba = Image.fromarray(rgba, "RGBA")

            png_path = root / "logo.png"
            webp_path = root / "café_日本_logo.webp"
            tiff_path = root / "logo.tiff"
            misnamed_jpg = root / "misnamed.jpg"
            no_ext = root / "logo_blob"
            unknown_ext = root / "logo.dat"

            pil_rgba.save(png_path, format="PNG")
            pil_rgba.save(webp_path, format="WEBP", lossless=True)
            pil_rgba.save(tiff_path, format="TIFF")
            png_bytes = png_path.read_bytes()
            misnamed_jpg.write_bytes(png_bytes)
            no_ext.write_bytes(png_bytes)
            unknown_ext.write_bytes(png_bytes)

            ref_png = imaging.read_image(png_path)
            self.assertEqual(ref_png[20, 20].tolist(), [0, 0, 0])
            self.assertEqual(ref_png[0, 0].tolist(), [255, 255, 255])
            self.assertIn(int(ref_png[9, 18, 0]), (127, 128))
            self.assertGreater(int(np.ptp(ref_png)), 200)

            for variant in (webp_path, tiff_path, misnamed_jpg, no_ext, unknown_ext):
                with self.subTest(variant=variant.name):
                    decoded = imaging.read_image(variant)
                    np.testing.assert_array_equal(decoded, ref_png)

            white_rgba = np.full((40, 40, 4), 255, np.uint8)
            white_rgba[:, :, 3] = 0
            white_rgba[10:30, 16:24, 3] = 255
            white_webp = root / "white_logo.webp"
            Image.fromarray(white_rgba, "RGBA").save(
                white_webp, format="WEBP", lossless=True
            )
            white_decoded = imaging.read_image(white_webp)
            self.assertEqual(white_decoded[20, 20].tolist(), [255, 255, 255])
            self.assertEqual(white_decoded[0, 0].tolist(), [0, 0, 0])

            gif_im = Image.new("P", (32, 32), 0)
            gif_im.putpalette([255, 255, 255, 0, 0, 0] + [0, 0, 0] * 254)
            for y in range(8, 24):
                for x in range(12, 20):
                    gif_im.putpixel((x, y), 1)
            gif_path = root / "logo.gif"
            gif_im.save(gif_path, format="GIF", transparency=0)
            gif_decoded = imaging.read_image(gif_path)
            self.assertEqual(gif_decoded[16, 16].tolist(), [0, 0, 0])
            self.assertEqual(gif_decoded[0, 0].tolist(), [255, 255, 255])

    def test_opaque_fast_paths_match_rgba_compositing_bit_for_bit(self):
        rng = np.random.default_rng(12345)
        rgb = rng.integers(0, 256, (28, 36, 3), dtype=np.uint8)
        gray = rng.integers(0, 256, (28, 36), dtype=np.uint8)
        exif = Image.Exif()
        exif[274] = 6

        samples = [
            ("RGB", Image.fromarray(rgb, "RGB"), {}),
            ("RGB_exif6", Image.fromarray(rgb, "RGB"), {"exif": exif}),
            ("L", Image.fromarray(gray, "L"), {}),
            ("L_exif6", Image.fromarray(gray, "L"), {"exif": exif}),
            ("P_opaque", Image.fromarray(rgb, "RGB").quantize(colors=64), {}),
            (
                "P_opaque_exif6",
                Image.fromarray(rgb, "RGB").quantize(colors=64),
                {"exif": exif},
            ),
        ]
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for label, im, save_kw in samples:
                with self.subTest(label=label):
                    path = root / f"{label}.png"
                    im.save(path, format="PNG", **save_kw)
                    expected = _reference_rgba_bgr(path)
                    np.testing.assert_array_equal(imaging.read_image(path), expected)
                    np.testing.assert_array_equal(imaging.read_pil_bgr(path), expected)

            # Alpha/16-bit modes retain exact matte and scaling parity.
            rgba = rng.integers(0, 256, (28, 36, 4), dtype=np.uint8)
            rgba[0:10, 0:10, 3] = 0
            rgba_path = root / "alpha.png"
            Image.fromarray(rgba, "RGBA").save(rgba_path, format="PNG")
            np.testing.assert_array_equal(
                imaging.read_image(rgba_path), _reference_rgba_bgr(rgba_path)
            )

            la = rng.integers(0, 256, (28, 36, 2), dtype=np.uint8)
            la[0:10, 0:10, 1] = 0
            la_path = root / "la.png"
            Image.fromarray(la, "LA").save(la_path, format="PNG")
            np.testing.assert_array_equal(
                imaging.read_image(la_path), _reference_rgba_bgr(la_path)
            )

            i16 = (rng.integers(0, 256, (20, 24), dtype=np.uint16) << 8) + 42
            i16_path = root / "i16.png"
            Image.fromarray(i16).save(i16_path, format="PNG")
            np.testing.assert_array_equal(
                imaging.read_image(i16_path), _reference_rgba_bgr(i16_path)
            )

    def test_transparency_metadata_and_rgba_palette_bypass_opaque_fast_path(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)

            rgb_trns = Image.new("RGB", (24, 24), (0, 0, 0))
            for y in range(6, 18):
                for x in range(8, 16):
                    rgb_trns.putpixel((x, y), (10, 20, 30))
            rgb_path = root / "rgb_trns.png"
            rgb_trns.save(rgb_path, format="PNG", transparency=(0, 0, 0))
            got_rgb = imaging.read_image(rgb_path)
            np.testing.assert_array_equal(got_rgb, _reference_rgba_bgr(rgb_path))
            self.assertEqual(got_rgb[0, 0].tolist(), [255, 255, 255])

            l_trns = Image.new("L", (24, 24), 255)
            for y in range(6, 18):
                for x in range(8, 16):
                    l_trns.putpixel((x, y), 240)
            l_path = root / "l_trns.png"
            l_trns.save(l_path, format="PNG", transparency=255)
            got_l = imaging.read_image(l_path)
            np.testing.assert_array_equal(got_l, _reference_rgba_bgr(l_path))
            self.assertEqual(got_l[0, 0].tolist(), [0, 0, 0])

            p_trns = Image.new("P", (24, 24), 0)
            p_trns.putpalette([0, 0, 0, 10, 10, 10] + [0, 0, 0] * 254)
            for y in range(6, 18):
                for x in range(8, 16):
                    p_trns.putpixel((x, y), 1)
            p_path = root / "p_trns.png"
            p_trns.save(p_path, format="PNG", transparency=0)
            got_p = imaging.read_image(p_path)
            np.testing.assert_array_equal(got_p, _reference_rgba_bgr(p_path))
            self.assertEqual(got_p[0, 0].tolist(), [255, 255, 255])

            # Manual P image with RGBA palette (no info['transparency']) via PIL save/stream.
            p_rgba = Image.new("P", (16, 16), 0)
            p_rgba.putpalette([0, 0, 0, 0, 10, 20, 30, 255], rawmode="RGBA")
            for y in range(4, 12):
                for x in range(4, 12):
                    p_rgba.putpixel((x, y), 1)
            buf = io.BytesIO()
            p_rgba.save(buf, format="PNG")
            buf.seek(0)
            got_p_rgba = imaging.read_pil_bgr(buf)
            buf.seek(0)
            np.testing.assert_array_equal(got_p_rgba, _reference_rgba_bgr(buf))

    def test_empty_corrupt_and_missing_files(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            empty_jpg = root / "empty.jpg"
            empty_jpg.write_bytes(b"")
            with self.assertRaises(ValueError):
                imaging.read_image(empty_jpg)

            corrupt_jpg = root / "corrupt.jpg"
            corrupt_jpg.write_bytes(b"not an image")
            with self.assertRaises(ValueError):
                imaging.read_image(corrupt_jpg)

            with self.assertRaises(FileNotFoundError):
                imaging.read_image(root / "does_not_exist.jpg")

    def test_transparent_black_webp_exif6_parity_across_imaging_and_web_preview(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "exif6_silhouette.webp"
            # Pre-rotation: width=32, height=16; EXIF 6 rotates 90 CW -> shape (32, 16, 3).
            rgba = np.zeros((16, 32, 4), np.uint8)
            rgba[2:8, 2:12, 3] = 255
            exif = Image.Exif()
            exif[274] = 6
            Image.fromarray(rgba, "RGBA").save(
                path, format="WEBP", lossless=True, exif=exif
            )

            raw = path.read_bytes()
            from_path = imaging.read_image(path)
            from_bytes = imaging.decode_image_bytes(raw)
            from_web = web_preview._decode_image_bgr(raw)

            self.assertEqual(from_path.shape, (32, 16, 3))
            # Original top-left block (rows 2..8, cols 2..12) rotates to top-right (rows 2..12, cols 8..14).
            self.assertEqual(from_path[6, 11].tolist(), [0, 0, 0])
            self.assertEqual(from_path[30, 1].tolist(), [255, 255, 255])
            np.testing.assert_array_equal(from_bytes, from_path)
            np.testing.assert_array_equal(from_web, from_path)

    def test_proof_uses_fast_cv_ink_layers(self):
        self.assertIs(proof.ink_layers, fast_cv.ink_layers)
        board = np.zeros((72, 72, 3), np.uint8)
        board[:, :] = (0, 200, 0)
        board[10:34, 10:34] = (0, 0, 220)
        for pt in ((50, 50), (58, 54), (54, 62)):
            board[pt[1], pt[0]] = (240, 0, 0)
        ref = board[10:34, 10:34].copy()
        report = {
            "status": "found",
            "size_wh": [72, 72],
            "box_xywh": [10, 10, 24, 24],
            "center_xy": [22, 22],
            "proposals": 2,
            "local_ms": 1.0,
            "search_ms": 2.0,
            "presence": 0.99,
            "model": "jev-1.16.0",
            "candidates": [{"box_xywh": [10, 10, 24, 24]}],
            "votes": [2],
            "calls": [
                {
                    "order": [0, 1, 2, 3],
                    "elapsed_ms": 10.0,
                    "answers": {
                        "locate": {"box": {"left": 0.1, "top": 0.1, "right": 0.4, "bottom": 0.4}},
                        "pick": {"choice": "top_left"},
                    },
                }
            ],
        }
        with patch.object(proof, "ink_layers", wraps=fast_cv.ink_layers) as layers_mock:
            rendered = proof.render(board, ref, report)
        layers_mock.assert_called_once()
        self.assertEqual(rendered.shape, (1000, 1600, 3))

    def test_16bit_pgm_and_pil_i_mode_decoding(self):
        arr = np.full((48, 48), 4096, dtype=">u2")
        arr[16:32, 16:32] = 61440
        pgm_bytes = b"P5\n48 48\n65535\n" + arr.tobytes()
        expected = cv.imdecode(np.frombuffer(pgm_bytes, np.uint8), cv.IMREAD_COLOR)

        with TemporaryDirectory() as folder:
            pgm_path = Path(folder) / "sample16.pgm"
            pgm_path.write_bytes(pgm_bytes)
            from_path = imaging.read_image(pgm_path)
            from_bytes_no_suffix = imaging.decode_image_bytes(pgm_bytes)
            from_bytes_suffix = imaging.decode_image_bytes(pgm_bytes, suffix=".pgm")
            from_pil_i = imaging.read_pil_bgr(io.BytesIO(pgm_bytes))

        for got in (from_path, from_bytes_no_suffix, from_bytes_suffix, from_pil_i):
            self.assertEqual(got.shape, (48, 48, 3))
            self.assertEqual(got.dtype, np.uint8)
            self.assertEqual(got[0, 0].tolist(), [16, 16, 16])
            self.assertEqual(got[20, 20].tolist(), [240, 240, 240])
            np.testing.assert_array_equal(got, expected)

    def test_proof_falls_back_to_legacy_layers_on_legacy_layer_index(self):
        rng = np.random.default_rng(7)
        board = rng.integers(100, 140, (72, 72, 3), dtype=np.uint8)
        board[10:34, 10:34] = (230, 230, 230)
        self.assertEqual(len(list(fast_cv.ink_layers(board))), 0)
        self.assertGreaterEqual(len(list(proof.legacy_ink_layers(board))), 1)

        ref = board[10:34, 10:34].copy()
        report = {
            "status": "found",
            "size_wh": [72, 72],
            "box_xywh": [10, 10, 24, 24],
            "center_xy": [22, 22],
            "proposals": 2,
            "local_ms": 1.0,
            "search_ms": 2.0,
            "presence": 0.99,
            "model": "jev-1.16.0",
            "candidates": [{"box_xywh": [10, 10, 24, 24], "layer": 1}],
            "votes": [2],
            "calls": [
                {
                    "order": [0, 1, 2, 3],
                    "elapsed_ms": 10.0,
                    "answers": {
                        "locate": {"box": {"left": 0.1, "top": 0.1, "right": 0.4, "bottom": 0.4}},
                        "pick": {"choice": "top_left"},
                    },
                }
            ],
        }
        rendered = proof.render(board, ref, report)
        self.assertEqual(rendered.shape, (1000, 1600, 3))
