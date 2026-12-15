"""Stdlib unittest parity, fallback, and FFI edge-case suite for jev_fast."""

from __future__ import annotations

import os
import re
import sys
import unittest
from pathlib import Path
from unittest import mock

import cv2 as cv
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from jev_finder import fast_cv, finder, jev_fast, ranking
from jev_finder.tui.renderer import SYNC_END, SYNC_START, TerminalDisplay, encode_sixel
from jev_finder.tui.shaders import (
    LiveGlitchBackdrop,
    bayer_dither_rgb,
    pixel_sort_glitch_rgb,
)

HERO_BOARD = REPO_ROOT / "assets" / "HZicDELakAAsa1W.jpg"
HERO_LOGO = REPO_ROOT / "assets" / "typesafeLogo.png"


def _decode_sixel(payload: str) -> np.ndarray:
    """Minimal spec-compliant DEC Sixel decoder for verifying Rust Sixel fidelity."""
    m = re.search(r'\x1bP0;1;0q"1;1;(\d+);(\d+)', payload)
    if m is None:
        raise AssertionError("Missing Sixel DCS raster attributes header")
    width, height = int(m.group(1)), int(m.group(2))
    st_pos = payload.index("\x1b\\", m.end())
    body = payload[m.end() : st_pos]

    palette: dict[int, tuple[int, int, int]] = {}
    idx = 0
    n = len(body)
    # Parse leading palette definitions: #ci;2;r;g;b
    pal_re = re.compile(r"#(\d+);2;(\d+);(\d+);(\d+)")
    while idx < n:
        pm = pal_re.match(body, idx)
        if pm is None:
            break
        ci = int(pm.group(1))
        r = round(int(pm.group(2)) * 255 / 100)
        g = round(int(pm.group(3)) * 255 / 100)
        b = round(int(pm.group(4)) * 255 / 100)
        palette[ci] = (r, g, b)
        idx = pm.end()

    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    band = 0
    x = 0
    cur_color = (0, 0, 0)
    data = body[idx:]
    i = 0
    dn = len(data)
    while i < dn:
        ch = data[i]
        if ch == "#":
            j = i + 1
            while j < dn and data[j].isdigit():
                j += 1
            cur_color = palette[int(data[i + 1 : j])]
            i = j
        elif ch == "$":
            x = 0
            i += 1
        elif ch == "-":
            band += 1
            x = 0
            i += 1
        elif ch == "!":
            j = i + 1
            while j < dn and data[j].isdigit():
                j += 1
            count = int(data[i + 1 : j])
            sixel_bits = ord(data[j]) - 63
            for dy in range(6):
                if (sixel_bits >> dy) & 1:
                    y = band * 6 + dy
                    if y < height:
                        canvas[y, x : min(width, x + count)] = cur_color
            x += count
            i = j + 1
        else:
            sixel_bits = ord(ch) - 63
            if 0 <= sixel_bits < 64:
                for dy in range(6):
                    if (sixel_bits >> dy) & 1:
                        y = band * 6 + dy
                        if y < height and x < width:
                            canvas[y, x] = cur_color
                x += 1
            i += 1
    return canvas


def _exact_cv_hausdorff(ref_mask: np.ndarray, cand_mask: np.ndarray) -> float:
    a = np.uint8(ref_mask != 0)
    b = np.uint8(cand_mask != 0)
    if not (a.any() and b.any()):
        return float(max(ref_mask.shape))
    da = cv.distanceTransform(1 - a, cv.DIST_L2, cv.DIST_MASK_PRECISE)
    db = cv.distanceTransform(1 - b, cv.DIST_L2, cv.DIST_MASK_PRECISE)
    return float(max((a * db).max(), (b * da).max()))


class TestRustAccelFallback(unittest.TestCase):
    """Tests that MUST pass identically whether or not the Rust library is built."""

    def test_disable_rust_env_forces_pure_python_fallback(self) -> None:
        with mock.patch.dict(os.environ, {"JEV_DISABLE_RUST": "1"}):
            self.assertFalse(jev_fast.available())
            self.assertEqual(jev_fast.backend_name(), "python")
            self.assertIsNone(jev_fast.library_path())
            self.assertIsNone(jev_fast.abi_version())

            rgb = np.full((12, 16, 3), 120, dtype=np.uint8)
            self.assertIsNone(jev_fast.encode_sixel_rgb(rgb))
            self.assertIsNone(jev_fast.bayer_dither_rgb(rgb))
            self.assertIsNone(jev_fast.pixel_sort_glitch_rgb(rgb))
            self.assertIsNone(jev_fast.ink_layers_bgr(rgb))
            self.assertIsNone(jev_fast.nms_xywh([[0, 0, 10, 10]], [0.9]))
            m = np.zeros((16, 16), dtype=np.uint8)
            self.assertIsNone(jev_fast.hausdorff_l2_masks(m, m))

            disp = TerminalDisplay(renderer="sixel", probe_tty=False)
            self.assertNotIn("RUST", disp.badge)

            # High-level callers seamlessly fall back to Python/NumPy.
            dithered = bayer_dither_rgb(rgb, levels=4, strength=1.0)
            self.assertEqual(dithered.shape, rgb.shape)
            glitched = pixel_sort_glitch_rgb(rgb, phase=0.5, strength=1.0)
            self.assertEqual(glitched.shape, rgb.shape)
            ch, dk, br = fast_cv.ink_layers_bgr(rgb)
            self.assertEqual(ch.shape, (12, 16))
            self.assertTrue(np.all(ch == 0))
            self.assertTrue(np.all(br == 120))
            self.assertTrue(np.all(dk == 135))
            self.assertEqual(fast_cv.nms_xywh([[0, 0, 10, 10]], [0.9]), [0])

    def test_python_fallback_handles_edge_cases(self) -> None:
        with mock.patch.dict(os.environ, {"JEV_DISABLE_RUST": "1"}):
            one = np.array([[[255, 30, 138]]], dtype=np.uint8)
            self.assertEqual(bayer_dither_rgb(one, levels=4).shape, (1, 1, 3))
            self.assertEqual(pixel_sort_glitch_rgb(one, phase=1.2).shape, (1, 1, 3))
            ch, dk, br = fast_cv.ink_layers_bgr(one)
            self.assertEqual((int(ch[0, 0]), int(dk[0, 0]), int(br[0, 0])), (225, 167, 88))
            self.assertEqual(fast_cv.nms_xywh([], []), [])

    def test_require_rust_gate_when_env_set(self) -> None:
        if os.environ.get("JEV_REQUIRE_RUST", "").strip() == "1":
            self.assertTrue(
                jev_fast.available(),
                "JEV_REQUIRE_RUST=1 set, but compiled jev_fast shared library was not loaded!",
            )
            self.assertEqual(jev_fast.backend_name(), "rust")
            self.assertEqual(jev_fast.abi_version(), jev_fast.EXPECTED_ABI_VERSION)
            lib_p = jev_fast.library_path()
            self.assertIsNotNone(lib_p)
            assert lib_p is not None
            self.assertTrue(lib_p.is_file())


class TestRustAccelParity(unittest.TestCase):
    """Strict Rust vs pure-Python/NumPy parity tests (active when native library is built)."""

    def setUp(self) -> None:
        if not jev_fast.available():
            self.skipTest("Native Rust jev_fast shared library not built or disabled via JEV_DISABLE_RUST")

    def test_badge_surfaces_rust_backend(self) -> None:
        disp = TerminalDisplay(renderer="sixel", probe_tty=False)
        self.assertIn("RUST", disp.badge)
        self.assertIn("SIXEL", disp.badge)

    def test_sixel_framing_decodability_and_visual_fidelity(self) -> None:
        rng = np.random.default_rng(42)
        arr = np.full((72, 120, 3), (6, 6, 10), dtype=np.uint8)
        arr[10:62, 16:56] = (255, 30, 138)
        arr[20:52, 64:108] = (0, 240, 255)
        arr[28:44, 42:78] = (204, 255, 0)
        img = Image.fromarray(arr, mode="RGB")

        for dither in (False, True):
            with self.subTest(dither=dither):
                rust_sixel = encode_sixel(img, max_width=120, max_height=72, colors=22, dither=dither)
                self.assertTrue(rust_sixel.startswith(SYNC_START))
                self.assertTrue(rust_sixel.endswith(SYNC_END))
                self.assertIn('\x1bP0;1;0q"1;1;120;72', rust_sixel)
                self.assertIn("#0;2;", rust_sixel)
                self.assertIn("\x1b\\", rust_sixel)

                decoded = _decode_sixel(rust_sixel)
                self.assertEqual(decoded.shape, arr.shape)
                mae = float(np.abs(decoded.astype(np.float32) - arr.astype(np.float32)).mean())
                self.assertLess(mae, 6.0, f"Decoded Sixel MAE too high: {mae:.2f}")

        # Edge cases: 1x1, non-multiple-of-6 height, downscaling, noisy input.
        one = np.array([[[200, 100, 50]]], dtype=np.uint8)
        s1 = jev_fast.encode_sixel_rgb(one, colors=16)
        self.assertIsNotNone(s1)
        assert s1 is not None
        self.assertIn('"1;1;1;6', s1)
        self.assertIn("#0;2;", s1)

        odd = rng.integers(0, 256, size=(17, 13, 3), dtype=np.uint8)
        s_odd = jev_fast.encode_sixel_rgb(odd, colors=22)
        self.assertIsNotNone(s_odd)
        assert s_odd is not None
        self.assertIn('"1;1;13;18', s_odd)
        self.assertEqual(_decode_sixel(s_odd).shape, (18, 13, 3))

        s_scaled = jev_fast.encode_sixel_rgb(arr, colors=22, max_width=60, max_height=36)
        self.assertIsNotNone(s_scaled)
        assert s_scaled is not None
        self.assertIn('"1;1;60;36', s_scaled)

    def test_bayer_dither_rgb_exact_parity(self) -> None:
        rng = np.random.default_rng(2007)
        for shape in ((1, 1, 3), (17, 13, 3), (96, 128, 3)):
            src = rng.integers(0, 256, size=shape, dtype=np.uint8)
            for levels, strength in ((2, 1.0), (4, 1.0), (6, 0.8), (16, 1.25), (4, 0.0)):
                with self.subTest(shape=shape, levels=levels, strength=strength):
                    rust_out = bayer_dither_rgb(src, levels=levels, strength=strength)
                    with mock.patch.dict(os.environ, {"JEV_DISABLE_RUST": "1"}):
                        py_out = bayer_dither_rgb(src, levels=levels, strength=strength)
                    np.testing.assert_array_equal(rust_out, py_out)

    def test_pixel_sort_glitch_rgb_parity(self) -> None:
        rng = np.random.default_rng(707)
        for shape in ((1, 1, 3), (17, 13, 3), (90, 160, 3)):
            src = rng.integers(0, 256, size=shape, dtype=np.uint8)
            for phase in (0.0, 0.65, 2.35):
                with self.subTest(shape=shape, phase=phase):
                    rust_out = pixel_sort_glitch_rgb(src, phase=phase, strength=1.05, seed=2007)
                    with mock.patch.dict(os.environ, {"JEV_DISABLE_RUST": "1"}):
                        py_out = pixel_sort_glitch_rgb(src, phase=phase, strength=1.05, seed=2007)
                    self.assertEqual(rust_out.shape, py_out.shape)
                    exact_frac = float(np.all(rust_out == py_out, axis=-1).mean())
                    self.assertGreaterEqual(exact_frac, 0.995)

    def test_live_glitch_backdrop_parity(self) -> None:
        rng = np.random.default_rng(1337)
        src_arr = rng.integers(0, 256, size=(180, 320, 3), dtype=np.uint8)
        src_img = Image.fromarray(src_arr, mode="RGB")

        for dims in ((320, 180), (640, 360)):
            with self.subTest(dims=dims):
                shader = LiveGlitchBackdrop(src_img, dims[0], dims[1], seed=2007)
                rust_img = shader.render(1.15)
                with mock.patch.dict(os.environ, {"JEV_DISABLE_RUST": "1"}):
                    py_img = shader.render(1.15)
                r_arr = np.asarray(rust_img, dtype=np.int16)
                p_arr = np.asarray(py_img, dtype=np.int16)
                self.assertEqual(r_arr.shape, p_arr.shape)
                self.assertTrue(np.all(r_arr[:, :, 3] == 255))
                mae = float(np.abs(r_arr - p_arr).mean())
                self.assertLess(mae, 1.5, f"LiveGlitchBackdrop Rust vs Python MAE too high: {mae:.3f}")

    def test_ink_layers_bgr_and_whitened_ink_layers_parity(self) -> None:
        rng = np.random.default_rng(99)
        for shape in ((1, 1, 3), (79, 113, 3)):
            bgr = rng.integers(0, 256, size=shape, dtype=np.uint8)
            r_ch, r_dk, r_br = fast_cv.ink_layers_bgr(bgr)
            with mock.patch.dict(os.environ, {"JEV_DISABLE_RUST": "1"}):
                p_ch, p_dk, p_br = fast_cv.ink_layers_bgr(bgr)
            np.testing.assert_array_equal(r_ch, p_ch)
            np.testing.assert_array_equal(r_dk, p_dk)
            np.testing.assert_array_equal(r_br, p_br)

        # Multi-ink board whitened projection parity vs cv.transform (within <= 1 LSB rounding).
        multi = np.zeros((64, 96, 3), dtype=np.uint8)
        multi[10:30, 10:40] = (240, 30, 20)
        multi[25:55, 50:85] = (20, 230, 50)
        r_planes = list(fast_cv.ink_layers(multi))
        with mock.patch.dict(os.environ, {"JEV_DISABLE_RUST": "1"}):
            p_planes = list(fast_cv.ink_layers(multi))
        self.assertEqual(len(r_planes), len(p_planes))
        for rp, pp in zip(r_planes, p_planes, strict=True):
            self.assertEqual(rp.shape, pp.shape)
            max_diff = int(np.max(np.abs(rp.astype(np.int16) - pp.astype(np.int16))))
            self.assertLessEqual(max_diff, 1)

        # Single-color board must still yield zero planes.
        flat = np.full((48, 48, 3), (30, 30, 30), dtype=np.uint8)
        self.assertEqual(list(fast_cv.ink_layers(flat)), [])

    def test_nms_xywh_exact_parity_and_edge_cases(self) -> None:
        rng = np.random.default_rng(2026)
        n = 500
        xs = rng.uniform(0.0, 200.0, size=n).astype(np.float32)
        ys = rng.uniform(0.0, 200.0, size=n).astype(np.float32)
        ws = rng.uniform(10.0, 50.0, size=n).astype(np.float32)
        hs = rng.uniform(10.0, 50.0, size=n).astype(np.float32)
        boxes = np.stack([xs, ys, ws, hs], axis=1)
        scores = rng.uniform(0.0, 1.0, size=n).astype(np.float32)
        # Inject exact ties, zero-area box, and NaN score.
        scores[10] = scores[5]
        scores[20] = float("nan")
        boxes[30, 2] = 0.0

        for thr, max_keep in ((0.3, 0), (0.5, 0), (0.5, 32), (0.75, 16)):
            with self.subTest(thr=thr, max_keep=max_keep):
                r_kept = fast_cv.nms_xywh(boxes, scores, iou_threshold=thr, max_keep=max_keep)
                with mock.patch.dict(os.environ, {"JEV_DISABLE_RUST": "1"}):
                    p_kept = fast_cv.nms_xywh(boxes, scores, iou_threshold=thr, max_keep=max_keep)
                self.assertEqual(r_kept, p_kept)

        self.assertEqual(fast_cv.nms_xywh([], []), [])
        self.assertEqual(fast_cv.nms_xywh([[5, 5, 10, 10]], [0.8]), [0])

    def test_hausdorff_l2_masks_exact_parity(self) -> None:
        rng = np.random.default_rng(314)
        ref = np.zeros((64, 64), dtype=np.uint8)
        cv.rectangle(ref, (14, 10), (50, 54), 1, 3)
        cv.line(ref, (14, 32), (50, 32), 1, 3)

        cands_list: list[np.ndarray] = [ref.copy(), np.zeros((64, 64), dtype=np.uint8)]
        for _ in range(16):
            m = np.zeros((64, 64), dtype=np.uint8)
            for _s in range(4):
                p1 = (int(rng.integers(4, 60)), int(rng.integers(4, 60)))
                p2 = (int(rng.integers(4, 60)), int(rng.integers(4, 60)))
                cv.line(m, p1, p2, 1, 2)
            cands_list.append(m)

        cands = np.stack(cands_list, axis=0)
        rust_dists = jev_fast.hausdorff_l2_masks(ref, cands)
        self.assertIsNotNone(rust_dists)
        assert rust_dists is not None
        self.assertEqual(rust_dists.shape, (len(cands_list),))
        self.assertAlmostEqual(float(rust_dists[0]), 0.0, places=5)
        self.assertAlmostEqual(float(rust_dists[1]), 64.0, places=5)

        for i, cm in enumerate(cands_list):
            expected = _exact_cv_hausdorff(ref, cm)
            self.assertAlmostEqual(float(rust_dists[i]), expected, delta=1e-4)

        # Empty ref returns CANVAS (64.0) for every candidate.
        empty_ref = np.zeros((64, 64), dtype=np.uint8)
        empty_dists = jev_fast.hausdorff_l2_masks(empty_ref, cands[:3])
        self.assertIsNotNone(empty_dists)
        assert empty_dists is not None
        np.testing.assert_allclose(empty_dists, np.full(3, 64.0, dtype=np.float32), atol=1e-5)

        # Single 2D mask input also works cleanly.
        single_d = jev_fast.hausdorff_l2_masks(ref, cands_list[2])
        self.assertIsNotNone(single_d)
        assert single_d is not None
        self.assertEqual(single_d.shape, (1,))
        self.assertAlmostEqual(float(single_d[0]), float(rust_dists[2]), delta=1e-6)

    def test_hero_board_zero_score_or_box_drift(self) -> None:
        if not (HERO_BOARD.is_file() and HERO_LOGO.is_file()):
            self.skipTest("Hero board assets missing")
        board = finder.read_image(HERO_BOARD)
        ref = finder.read_image(HERO_LOGO)

        # 1. Exact ink_layers_bgr parity on real 1671x941 hero board.
        r_ch, r_dk, r_br = fast_cv.ink_layers_bgr(board)
        with mock.patch.dict(os.environ, {"JEV_DISABLE_RUST": "1"}):
            p_ch, p_dk, p_br = fast_cv.ink_layers_bgr(board)
        np.testing.assert_array_equal(r_ch, p_ch)
        np.testing.assert_array_equal(r_dk, p_dk)
        np.testing.assert_array_equal(r_br, p_br)

        # 2. Exact shortlist + proposals + verified stroke-distance decision parity.
        ink_r, ref_r, cands_r, cnt_r = fast_cv.shortlist(board, ref, limit=12)
        layers_r, items_r = fast_cv.proposals(board, ink_r, ref_r, cands_r, limit=12)
        patches_r = fast_cv.patches_for(layers_r, items_r)
        dists_r = ranking._stroke_distances(ref_r, patches_r, fast_cv.fit)

        with mock.patch.dict(os.environ, {"JEV_DISABLE_RUST": "1"}):
            ink_p, ref_p, cands_p, cnt_p = fast_cv.shortlist(board, ref, limit=12)
            layers_p, items_p = fast_cv.proposals(board, ink_p, ref_p, cands_p, limit=12)
            patches_p = fast_cv.patches_for(layers_p, items_p)
            dists_p = ranking._stroke_distances(ref_p, patches_p, fast_cv.fit)

        self.assertEqual(cnt_r, cnt_p)
        self.assertEqual([b for _, b in cands_r], [b for _, b in cands_p])
        self.assertEqual([it["box_xywh"] for it in items_r], [it["box_xywh"] for it in items_p])
        self.assertEqual(items_r[0]["box_xywh"], (1176, 599, 21, 30))

        # Exact boolean stroke verification parity (<= MAX_DISTANCE) & tight distance match.
        for dr, dp in zip(dists_r, dists_p, strict=True):
            self.assertEqual(dr <= ranking.MAX_DISTANCE, dp <= ranking.MAX_DISTANCE)
            self.assertLess(abs(dr - dp), 0.35)
        self.assertLessEqual(dists_r[0], ranking.MAX_DISTANCE)

    def test_ffi_wrapper_validation_rejects_bad_shapes(self) -> None:
        with self.assertRaises(ValueError):
            jev_fast.encode_sixel_rgb(np.zeros((10, 10), dtype=np.uint8))
        with self.assertRaises(ValueError):
            jev_fast.bayer_dither_rgb(np.zeros((0, 10, 3), dtype=np.uint8))
        with self.assertRaises(ValueError):
            jev_fast.pixel_sort_glitch_rgb(np.zeros((10, 10, 4), dtype=np.uint8))
        with self.assertRaises(ValueError):
            jev_fast.ink_layers_bgr(np.zeros((10, 10, 2), dtype=np.uint8))
        with self.assertRaises(ValueError):
            jev_fast.nms_xywh(np.zeros((3, 3), dtype=np.float32), np.zeros(3, dtype=np.float32))
        with self.assertRaises(ValueError):
            jev_fast.hausdorff_l2_masks(
                np.zeros((64, 64), dtype=np.uint8),
                np.zeros((2, 32, 32), dtype=np.uint8),
            )


if __name__ == "__main__":
    unittest.main()
