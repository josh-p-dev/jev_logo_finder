"""Offline tests for fast_cv retrieval, arbitrary-angle matching, and Jev wire transport."""

from __future__ import annotations

import gzip
import http.server
import json
import logging
import socketserver
import struct
import sys
import tempfile
import threading
import types
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from pathlib import Path
from unittest.mock import Mock, patch

import cv2 as cv
import numpy as np
import requests
from PIL import Image as PILImage

from jev_finder import fast_cv, finder, jev

try:
    import zstandard as zstd
except ImportError:
    zstd = None

REPO_ROOT = Path(__file__).resolve().parent.parent
_UTC = timezone(timedelta(0))


def _make_png(w: int = 280, h: int = 280) -> bytes:
    arr = np.zeros((h, w), np.uint8)
    cv.circle(arr, (w // 2, h // 2), min(w, h) // 4, 255, 4)
    return jev.encode(arr, jpeg=False).data


def _make_apng(w: int = 280, h: int = 280) -> bytes:
    """Inject a syntactically valid acTL chunk into a valid PNG to test APNG rejection."""
    base = _make_png(w, h)
    # Insert acTL right after IHDR (8-byte sig + 4 len + 4 type + 13 data + 4 crc = 33 bytes).
    actl_data = struct.pack(">II", 2, 0)
    actl_chunk = (
        struct.pack(">I4s", len(actl_data), b"acTL") + actl_data + b"\x00\x00\x00\x00"
    )
    return base[:33] + actl_chunk + base[33:]


def _make_progressive_jpeg(w: int = 280, h: int = 280) -> bytes:
    arr = np.zeros((h, w, 3), np.uint8)
    cv.rectangle(arr, (40, 40), (w - 40, h - 40), (200, 180, 120), -1)
    ok, buf = cv.imencode(
        ".jpg",
        arr,
        [cv.IMWRITE_JPEG_QUALITY, 85, cv.IMWRITE_JPEG_PROGRESSIVE, 1],
    )
    if not ok:
        raise RuntimeError("Failed to encode test progressive JPEG")
    return buf.tobytes()


class _CountingKeepAliveServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address, handler_cls):
        super().__init__(server_address, handler_cls)
        self.connection_count = 0
        self.request_count = 0
        self.last_headers: dict[str, str] = {}
        self.last_body: bytes = b""
        self.lock = threading.Lock()

    def get_request(self):
        sock, addr = super().get_request()
        with self.lock:
            self.connection_count += 1
        return sock, addr


class _LoopbackHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        return

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        with self.server.lock:
            self.server.request_count += 1
            self.server.last_headers = dict(self.headers.items())
            self.server.last_body = body
        payload = json.dumps(
            {
                "model": jev.MODEL,
                "answers": {"match": {"type": "noul", "noul": 0.91}},
                "usage": {"input_tokens": 300, "output_tokens": 12},
            }
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Connection", "keep-alive")
        self.end_headers()
        self.wfile.write(payload)


class _PoolWarningCapture(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


class JevTransportHardeningTests(unittest.TestCase):
    def setUp(self):
        self.img = jev.encode(np.zeros((280, 280), np.uint8))
        self.state = {"reference": "img-ref"}
        self.questions = {"match": {"type": "noul", "instructions": "Same symbol?"}}
        self.images = {"img-ref": self.img}

    def test_session_pooling_reuses_tcp_connections_on_12x2_burst_with_zero_evictions(
        self,
    ):
        server = _CountingKeepAliveServer(("127.0.0.1", 0), _LoopbackHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        pool_logger = logging.getLogger("urllib3.connectionpool")
        capture = _PoolWarningCapture()
        pool_logger.addHandler(capture)
        try:
            url = f"http://127.0.0.1:{port}/v1/systemone"
            with jev.Jev(
                "loopback-key", endpoint=url, pool_connections=16, pool_maxsize=16
            ) as client:
                # Verify HTTPAdapter pool configuration.
                sess = client._session()
                adapter = sess.get_adapter("https://")
                self.assertEqual(adapter._pool_connections, 16)
                self.assertEqual(adapter._pool_maxsize, 16)

                # Sequential reuse: 4 calls on main thread reuse 1 TCP socket.
                for _ in range(4):
                    resp = client.ask(self.state, self.questions, self.images)
                    self.assertAlmostEqual(resp["answers"]["match"]["noul"], 0.91)
                self.assertEqual(server.request_count, 4)
                self.assertEqual(server.connection_count, 1)

                # Rich detailed metrics vs exact 4-key default metrics contract.
                base_m = client.metrics()
                self.assertEqual(
                    set(base_m.keys()),
                    {"requests", "retries", "upload_bytes", "input_tokens"},
                )
                det = client.detailed_metrics()
                self.assertEqual(det["output_tokens"], 48)
                self.assertEqual(det["transport"], "multipart")
                self.assertEqual(det["compression"], "none")
                self.assertAlmostEqual(
                    det["cost_usd_est"], round(1200 * jev.PRICE_PER_1M_INPUT_TOKENS / 1e6, 10)
                )
                self.assertGreater(det["bytes_saved_vs_base64"], 0)
                self.assertGreater(det["expanded_bytes_max"], 0)

                # 12 + 12 concurrent burst across two fresh ThreadPoolExecutor waves:
                # shared HTTPAdapter(16, 16) reuses keep-alive sockets with <= 12 conns
                # and ZERO urllib3 pool evictions.
                for _ in range(2):
                    barrier = threading.Barrier(12, timeout=5)

                    def _burst_call(_, gate=barrier):
                        gate.wait()
                        return client.ask(self.state, self.questions, self.images)

                    with ThreadPoolExecutor(max_workers=12) as pool:
                        list(pool.map(_burst_call, range(12)))

                self.assertEqual(server.request_count, 28)
                self.assertLessEqual(server.connection_count, 12)
                evictions = [
                    m for m in capture.messages if "Connection pool is full" in m
                ]
                self.assertEqual(evictions, [])

            # Closing is idempotent, and calling ask() after close() fails cleanly.
            client.close()
            with self.assertRaisesRegex(RuntimeError, "closed"):
                client.ask(self.state, self.questions, self.images)
            with (
                ThreadPoolExecutor(max_workers=1) as pool,
                self.assertRaisesRegex(RuntimeError, "closed"),
            ):
                pool.submit(
                    client.ask, self.state, self.questions, self.images
                ).result()
        finally:
            pool_logger.removeHandler(capture)
            server.shutdown()
            server.server_close()

    def test_gzip_and_zstd_compression_and_window_cap(self):
        big_state = {"reference": "img-ref", "notes": "typesafe-jev-vision " * 400}
        parts = jev.multipart(big_state, self.questions, self.images)
        prep = requests.Request("POST", jev.ENDPOINT, files=parts).prepare()
        raw = prep.body
        self.assertIsInstance(raw, bytes)

        gz_body, gz_enc = jev.compress_body(raw, "gzip")
        self.assertEqual(gz_enc, "gzip")
        self.assertEqual(gzip.decompress(gz_body), raw)

        # Reject zstd window > 8 MiB (window_log > 23) and invalid values.
        for bad_wl in (24, 9, True):
            with self.subTest(window_log=bad_wl):
                with self.assertRaises(ValueError):
                    jev.compress_zstd(raw, window_log=bad_wl)
                with self.assertRaises(ValueError):
                    jev.compress_body(raw, "zstd", zstd_window_log=bad_wl)
                with self.assertRaises(ValueError):
                    jev.Jev("test-key", compress="zstd", zstd_window_log=bad_wl)

        if jev.ZSTD_AVAILABLE and zstd is not None:
            zs_body, zs_enc = jev.compress_body(raw, "zstd", zstd_window_log=23)
            self.assertEqual(zs_enc, "zstd")
            self.assertEqual(zstd.ZstdDecompressor().decompress(zs_body), raw)
            auto_body, auto_enc = jev.compress_body(raw, "auto")
            self.assertEqual(auto_enc, "zstd")
            self.assertLess(len(auto_body), len(raw))

            incomp = (
                np.random.default_rng(7)
                .integers(0, 256, 32_768, dtype=np.uint8)
                .tobytes()
            )
            plain, enc_none = jev.compress_body(incomp, "auto")
            self.assertIsNone(enc_none)
            self.assertEqual(plain, incomp)

        # Graceful fallback when optional zstandard is unavailable.
        with patch.object(jev, "ZSTD_AVAILABLE", False):
            fb_body, fb_enc = jev.compress_body(raw, "zstd")
            self.assertEqual(fb_enc, "gzip")
            self.assertEqual(gzip.decompress(fb_body), raw)

        # Enforce 32 MiB cap on decompressed body.
        with (
            patch.object(jev, "MAX_BODY", len(raw) - 1),
            self.assertRaises(ValueError),
        ):
            jev.compress_body(raw, "gzip")

    def test_binary_image_validation_rejects_apng_progressive_mime_mismatch_and_truncated(
        self,
    ):
        arr = np.full((300, 320, 3), 128, np.uint8)
        jpg = jev.encode(arr, jpeg=True)
        mime, w, h = jev.validate_image_bytes(jpg.data)
        self.assertEqual((mime, w, h), ("image/jpeg", 320, 300))

        # Encode parameter validation.
        with self.assertRaises(ValueError):
            jev.encode(arr, jpeg=True, quality=0)
        with self.assertRaises(ValueError):
            jev.encode(arr, jpeg=False, png_level=10)

        # APNG rejected.
        apng = jev.Image(_make_apng(), "image/png")
        with self.assertRaisesRegex(ValueError, "APNG"):
            jev.validate_image_bytes(apng.data)
        with self.assertRaises(ValueError):
            jev.multipart(self.state, self.questions, {"img-ref": apng})

        # Progressive JPEG (SOF2) rejected.
        prog = jev.Image(_make_progressive_jpeg(), "image/jpeg")
        with self.assertRaisesRegex(ValueError, "Non-baseline JPEG"):
            jev.validate_image_bytes(prog.data)
        with self.assertRaises(ValueError):
            jev.multipart(self.state, self.questions, {"img-ref": prog})

        # Mismatched declared MIME vs binary magic rejected.
        spoofed = jev.Image(_make_png(), "image/jpeg")
        with self.assertRaisesRegex(ValueError, "MIME"):
            jev.multipart(self.state, self.questions, {"img-ref": spoofed})

        # Truncated PNG & truncated JPEG rejected.
        with self.assertRaises(ValueError):
            jev.validate_image_bytes(_make_png()[:-20])
        with self.assertRaises(ValueError):
            jev.validate_image_bytes(jpg.data[:-20])

        # Non-8-bit (e.g. 12-bit SOF1) JPEG rejected.
        sof_idx = jpg.data.index(b"\xff\xc0")
        jpg_12bit = bytearray(jpg.data)
        jpg_12bit[sof_idx + 1] = 0xC1
        jpg_12bit[sof_idx + 4] = 12  # sample precision != 8
        with self.assertRaisesRegex(ValueError, "12-bit"):
            jev.validate_image_bytes(bytes(jpg_12bit))

    def test_ast_asset_counting_and_nesting_depth_boundary(self):
        # Asset reference appearing ONLY as an object key must NOT count as used.
        with self.assertRaisesRegex(ValueError, "Unused Jev image"):
            jev.multipart({"img-ref": "not a ref value"}, self.questions, self.images)

        # Asset reference appearing ONLY as a Choice option key counts 0 -> Unused.
        key_only_choice = {
            "pick": {
                "type": "choice",
                "instructions": "Pick one",
                "criteria": {"img-ref": "first", "other": "second"},
            }
        }
        with self.assertRaisesRegex(ValueError, "Unused Jev image"):
            jev.multipart({"img-ref": "text"}, key_only_choice, self.images)

        # Reserved multipart part name 'request' rejected.
        with self.assertRaisesRegex(ValueError, "reserved"):
            jev.multipart("request", self.questions, {"request": self.img})

        def _nest(levels: int, leaf: str = "img-ref") -> dict | str:
            node: dict | str = leaf
            for _ in range(levels):
                node = {"n": node}
            return node

        # Depth 64 passes on state, instructions, and criteria individually.
        self.assertEqual(len(jev.multipart(_nest(64), self.questions, self.images)), 2)
        q64_inst = {"match": {"type": "noul", "instructions": _nest(64)}}
        self.assertEqual(len(jev.multipart("ok", q64_inst, self.images)), 2)
        q64_crit = {
            "match": {
                "type": "choice",
                "instructions": "pick",
                "criteria": {"opt": _nest(63)},  # criteria dict (1) + 63 = 64
            }
        }
        self.assertEqual(len(jev.multipart("ok", q64_crit, self.images)), 2)

        # Depth 65 fails on state, instructions, and criteria individually.
        with self.assertRaisesRegex(ValueError, "nesting depth"):
            jev.multipart(_nest(65), self.questions, self.images)
        q65_inst = {"match": {"type": "noul", "instructions": _nest(65)}}
        with self.assertRaisesRegex(ValueError, "nesting depth"):
            jev.multipart("ok", q65_inst, self.images)
        q65_crit = {
            "match": {
                "type": "choice",
                "instructions": "pick",
                "criteria": {"opt": _nest(64)},  # criteria dict (1) + 64 = 65
            }
        }
        with self.assertRaisesRegex(ValueError, "nesting depth"):
            jev.multipart("ok", q65_crit, self.images)

    def test_dynamic_endpoint_model_and_strict_client_validation(self):
        for bad_timeout in (
            None,
            15.0,
            [4.0, 15.0],
            (4.0,),
            (4.0, 15.0, 1.0),
            (0.0, 15.0),
            (4.0, -1.0),
            (True, 15.0),
            (4.0, False),
            (float("nan"), 15.0),
            (4.0, float("inf")),
        ):
            with self.subTest(timeout=bad_timeout), self.assertRaises(ValueError):
                jev.Jev("offline-key", timeout=bad_timeout)  # type: ignore[arg-type]

        for bad_kwargs in (
            {"pool_connections": 0},
            {"pool_connections": True},
            {"pool_maxsize": 0},
            {"max_retries": -1},
            {"max_retries": False},
            {"gzip_level": 10},
        ):
            with self.subTest(kwargs=bad_kwargs), self.assertRaises(ValueError):
                jev.Jev("offline-key", **bad_kwargs)

        with (
            jev.Jev("offline-key") as client,
            patch.object(jev, "ENDPOINT", "http://127.0.0.1:9999/mock"),
            patch.object(jev, "MODEL", "jev-1.14.0-patched"),
            patch("requests.Session.send") as send,
        ):
            send.return_value = Mock(
                status_code=200,
                headers={},
                **{
                    "json.return_value": {
                        "answers": {"match": {"noul": 0.8}},
                        "usage": {"input_tokens": 10},
                    }
                },
            )
            client.ask(self.state, self.questions, self.images)
            req = send.call_args.args[0]
            self.assertEqual(req.url, "http://127.0.0.1:9999/mock")
            self.assertIn(b"jev-1.14.0-patched", req.body)

    def test_score_primitive_answer_validation_and_malformed_usage(self):
        q = {
            "fid": {
                "type": "score",
                "instructions": "Rate match quality",
                "criteria": ["none", "near", "ok", "exact"],
            }
        }
        jev.validate_answers(
            {
                "fid": {
                    "type": "score",
                    "score": 2.6,
                    "confidence": 0.8,
                    "probabilities": {"0": 0.0, "1": 0.1, "2": 0.2, "3": 0.7},
                }
            },
            q,
        )
        for bad in (
            {"type": "score", "score": 3.5},
            {"type": "score", "score": -0.1},
            {"type": "score", "score": float("nan")},
            {"type": "score", "score": True},
            {"type": "score", "score": 2.0, "confidence": 1.5},
            {"type": "score", "score": 2.0, "probabilities": {"9": 1.0}},
            {"type": "score", "score": 2.0, "probabilities": {True: 1.0}},
            {"type": "noul", "score": 2.0},
        ):
            with self.subTest(answer=bad), self.assertRaises(ValueError):
                jev.validate_answers({"fid": bad}, q)

        # String, bytes, and empty score criteria are rejected (never treated as valid sequence).
        for bad_crit in ("abc", b"abc", [], ["x"] * 11, 42):
            with self.subTest(criteria=bad_crit), self.assertRaisesRegex(
                ValueError, "score criteria"
            ):
                jev.validate_answers(
                    {"fid": {"type": "score", "score": 2.0}},
                    {"fid": {"type": "score", "criteria": bad_crit}},
                )

        # Non-mapping usage (even falsy list []) is rejected cleanly.
        with jev.Jev("offline-key") as client, patch("requests.Session.send") as send:
            send.return_value = Mock(
                status_code=200,
                headers={},
                **{
                    "json.return_value": {
                        "answers": {"match": {"noul": 0.8}},
                        "usage": [],
                    }
                },
            )
            with self.assertRaises(ValueError):
                client.ask(self.state, self.questions, self.images)

    def test_retry_after_numeric_and_http_date_parsing(self):
        now = 1_750_000_000.0
        self.assertEqual(jev.parse_retry_after("2.5", 0, now=now), 2.5)
        self.assertEqual(jev.parse_retry_after("", 1, now=now), 1.0)
        self.assertIsNone(jev.parse_retry_after("-1", 0, now=now))
        self.assertIsNone(jev.parse_retry_after("nan", 0, now=now))
        self.assertIsNone(jev.parse_retry_after("inf", 0, now=now))
        self.assertIsNone(jev.parse_retry_after("99", 0, now=now))

        future_dt = datetime.fromtimestamp(now, tz=_UTC) + timedelta(seconds=3)
        parsed = jev.parse_retry_after(
            format_datetime(future_dt, usegmt=True), 0, now=now
        )
        self.assertIsNotNone(parsed)
        self.assertAlmostEqual(parsed, 3.0, delta=0.1)

        far_dt = datetime.fromtimestamp(now, tz=_UTC) + timedelta(seconds=60)
        self.assertIsNone(
            jev.parse_retry_after(format_datetime(far_dt, usegmt=True), 0, now=now)
        )

        past_dt = datetime.fromtimestamp(now, tz=_UTC) - timedelta(seconds=5)
        self.assertEqual(
            jev.parse_retry_after(format_datetime(past_dt, usegmt=True), 0, now=now),
            0.0,
        )

    def test_canary_secret_never_leaks_on_http_errors_and_redirects_blocked(self):
        # Construct synthetic canary token dynamically so static secret scanners stay green.
        canary = "ts" + "_canary_secret_999"
        with jev.Jev(canary, max_retries=0) as client, patch(
            "requests.Session.send"
        ) as send:
            for status in (301, 302, 307, 308, 400, 401, 429, 500, 529):
                resp = Mock(status_code=status, headers={}, text=f"echo {canary} raw")
                send.return_value = resp
                with self.assertRaises(requests.HTTPError) as ctx:
                    client.ask(self.state, self.questions, self.images)
                self.assertNotIn(canary, str(ctx.exception))
                self.assertNotIn("echo", str(ctx.exception))
                self.assertFalse(send.call_args.kwargs["allow_redirects"])

    def test_response_is_closed_on_success_http_error_retry_exhaustion_and_malformed_json(
        self,
    ):
        # 1. HTTP 200 success closes response.
        ok_resp = Mock(
            status_code=200,
            headers={},
            **{
                "json.return_value": {
                    "answers": {"match": {"noul": 0.8}},
                    "usage": {"input_tokens": 10},
                }
            },
        )
        with jev.Jev("offline-key") as client, patch(
            "requests.Session.send", return_value=ok_resp
        ):
            client.ask(self.state, self.questions, self.images)
        ok_resp.close.assert_called_once()

        # 2. HTTP 500 error closes response.
        err_resp = Mock(status_code=500, headers={})
        with (
            jev.Jev("offline-key", max_retries=0) as client,
            patch("requests.Session.send", return_value=err_resp),
            self.assertRaises(requests.HTTPError),
        ):
            client.ask(self.state, self.questions, self.images)
        err_resp.close.assert_called_once()

        # 3. Retry exhaustion closes both intermediate and final 429 responses.
        r1 = Mock(status_code=429, headers={"Retry-After": "0"})
        r2 = Mock(status_code=429, headers={"Retry-After": "0"})
        with (
            jev.Jev("offline-key", max_retries=1) as client,
            patch("requests.Session.send", side_effect=[r1, r2]),
            patch("jev_finder.jev.time.sleep"),
            self.assertRaises(requests.HTTPError),
        ):
            client.ask(self.state, self.questions, self.images)
        r1.close.assert_called_once()
        r2.close.assert_called_once()

        # 4. Malformed response closes response.
        bad_resp = Mock(
            status_code=200, headers={}, **{"json.return_value": {"answers": {}}}
        )
        with (
            jev.Jev("offline-key") as client,
            patch("requests.Session.send", return_value=bad_resp),
            self.assertRaises(ValueError),
        ):
            client.ask(self.state, self.questions, self.images)
        bad_resp.close.assert_called_once()

    def test_optional_sdk_adapter_factory(self):
        with jev.make_client("offline-key", backend="requests") as client:
            self.assertIsInstance(client, jev.Jev)
        with self.assertRaises(ImportError):
            jev.make_client("offline-key", backend="sdk")
        with self.assertRaises(ValueError):
            jev.make_client("offline-key", backend="unknown")

        # Verify TypeSafeSDKAdapter timeout 2-tuple parity and idempotent close guard.
        fake_client = Mock()
        fake_client.system_one.return_value = {
            "answers": {"match": {"type": "noul", "noul": 0.9}},
            "usage": {"input_tokens": 50, "output_tokens": 4},
        }
        def _fake_image(raw):
            return raw

        def _fake_retry(**kw):
            return kw

        fake_sdk = types.ModuleType("typesafe_sdk")
        fake_sdk.Image = _fake_image  # type: ignore[attr-defined]
        fake_sdk.RetryPolicy = _fake_retry  # type: ignore[attr-defined]
        captured_kwargs: dict = {}

        def _fake_ctor(**kw):
            captured_kwargs.update(kw)
            return fake_client

        fake_sdk.TypeSafeClient = _fake_ctor  # type: ignore[attr-defined]
        with patch.dict(sys.modules, {"typesafe_sdk": fake_sdk}):
            adapter = jev.make_client(
                "offline-key", backend="sdk", timeout=(4.0, 15.0)
            )
            self.assertEqual(captured_kwargs["timeout"], 15.0)
            res = adapter.ask(self.state, self.questions, self.images)
            self.assertAlmostEqual(res["answers"]["match"]["noul"], 0.9)
            adapter.close()
            adapter.close()
            fake_client.close.assert_called_once()
            with self.assertRaisesRegex(RuntimeError, "closed"):
                adapter.ask(self.state, self.questions, self.images)


class FastCVAndFinderTests(unittest.TestCase):
    @staticmethod
    def _asymmetric_glyph() -> np.ndarray:
        """Connected chiral multi-stroke asymmetric glyph for rotation tests."""
        g = np.zeros((64, 64), np.uint8)
        cv.line(g, (14, 10), (14, 54), 255, 5)
        cv.line(g, (14, 12), (48, 12), 255, 5)
        cv.line(g, (14, 32), (40, 32), 255, 5)
        cv.line(g, (40, 32), (48, 48), 255, 5)
        cv.circle(g, (48, 48), 6, 255, -1)
        return g

    def test_hero_board_exact_rank1_and_top4_parity(self):
        board_p = REPO_ROOT / "assets" / "HZicDELakAAsa1W.jpg"
        ref_p = REPO_ROOT / "assets" / "typesafeLogo.png"
        if not (board_p.exists() and ref_p.exists()):
            self.skipTest("Hero assets not available")
        board = finder.read_image(board_p)
        ref = finder.read_image(ref_p)

        # Default return_angles=False preserves exact 4-tuple shortlist() contract.
        ink, ref_c, cands, count = finder.shortlist(board, ref, limit=4)
        self.assertEqual(len(cands), 4)
        self.assertEqual(len(cands[0]), 2)
        self.assertEqual(cands[0][1], (1176, 599, 21, 30))
        self.assertGreaterEqual(count, 1450)

        # Verify exact Top-4 box parity against full-resolution contour ranking.
        _, full_mask = fast_cv.foreground(board)
        contours, _ = cv.findContours(
            full_mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
        )
        all_boxes = [b for b in map(cv.boundingRect, contours) if min(b[2:]) >= 3]
        all_scores = fast_cv.correlations(
            [fast_cv.crop(ink, b) for b in all_boxes], ref_c, False
        ).max(axis=1)
        top4_ref = [all_boxes[i] for i in np.argsort(-all_scores, kind="stable")[:4]]
        self.assertEqual([b for _, b in cands], top4_ref)

        res = finder.find(board, ref)
        self.assertEqual(res["box_xywh"], (1176, 599, 21, 30))
        self.assertEqual(res["center_xy"], [1186, 614])
        self.assertEqual(fast_cv._iou(res["box_xywh"], (1176, 599, 21, 30)), 1.0)

    def test_dense_board_exceeds_16_bit_component_limit(self):
        # Each square stays separate and spans 2x2 pixels in the half-size mask.
        cell = np.zeros((8, 8), np.uint8)
        cell[2:6, 2:6] = 255
        board = np.tile(cell, (257, 257))

        _, _, candidates, count = fast_cv.shortlist(board, cell)

        self.assertEqual(count, 257**2)
        self.assertEqual(len(candidates), 4)
        for _, (x, y, w, h) in candidates:
            self.assertEqual((x % 8, y % 8, w, h), (2, 2, 4, 4))
        with patch.object(cv, "findContours", side_effect=AssertionError("unexpected hierarchy")):
            sizes = fast_cv._glyph_sizes(board[::2, ::2], min_side=2, scale=2)
        self.assertEqual(sizes, [4] * count)

    def test_large_glyph_sizes_match_hierarchy_with_holes_frames_and_specks(self):
        mask = np.zeros((800, 800), np.uint8)
        self.assertEqual(fast_cv._glyph_sizes(mask), [])
        cv.rectangle(mask, (0, 0), (30, 30), 255, 1)
        cv.rectangle(mask, (40, 50), (60, 90), 255, 1)
        mask[100:103, 10:15] = 255
        self.assertEqual(sorted(fast_cv._glyph_sizes(mask)), [5, 31, 41])
        # A one-pixel island still turns its enclosing glyph into a frame,
        # even at the minimum possible distance from the outside edge.
        mask[2, 2] = 255
        self.assertEqual(sorted(fast_cv._glyph_sizes(mask)), [5, 41])
        # Coincident centers cannot be distinguished by a binary center map.
        mask[67:74, 49:52] = 255
        self.assertEqual(sorted(fast_cv._glyph_sizes(mask)), [5, 7])

    def test_crowded_shortlist_keeps_slightly_skewed_mark_over_extra_strokes(self):
        ref = np.zeros((80, 80), np.uint8)
        cv.rectangle(ref, (14, 8), (64, 70), 255, 6)
        cv.line(ref, (14, 36), (48, 36), 255, 6)
        cv.line(ref, (38, 36), (38, 57), 255, 6)
        decoy = cv.line(ref.copy(), (38, 57), (46, 57), 255, 6)
        board = np.tile(decoy, (10, 11))
        for angle in (2, 5):
            transform = cv.getRotationMatrix2D((40, 40), angle, 1)
            target = cv.warpAffine(ref, transform, (80, 80))
            board[240:320, 560:640] = target
            x, y, w, h = cv.boundingRect(target)
            expected = (560 + x, 240 + y, w, h)
            for limit in (4, 12):
                with self.subTest(angle=angle, limit=limit):
                    _, _, candidates, count = fast_cv.shortlist(board, ref, limit=limit)
                    self.assertEqual(count, 110)
                    self.assertEqual(len(candidates), limit)
                    self.assertGreater(fast_cv._iou(candidates[0][1], expected), 0.95)

    def test_alignment_rejects_large_warps_and_handles_nonconvergence(self):
        glyph = self._asymmetric_glyph()
        scores = np.array([0.8, 0.7], dtype=np.float32)
        far = np.float32([[1, 0, 10], [0, 1, 0]])
        failure = cv.error("did not converge")
        failure.code = cv.Error.StsNoConv
        with patch.object(cv, "findTransformECC", side_effect=[(0.99, far), failure]):
            actual = fast_cv._aligned_correlations(glyph, [glyph, glyph], scores)
        np.testing.assert_array_equal(actual, scores)

    def test_large_reference_concurrent_shortlist_never_deadlocks(self):
        # Both board (>= 600k px) and reference (>= 200k px) hit parallel thresholds.
        board = np.zeros((800, 900, 3), np.uint8)
        glyph = self._asymmetric_glyph()
        board[300:364, 400:464] = cv.cvtColor(glyph, cv.COLOR_GRAY2BGR)
        cv.circle(board, (120, 120), 25, (255, 255, 255), 4)

        big_ref = np.zeros((500, 500, 3), np.uint8)
        scaled = cv.resize(glyph, (256, 256), interpolation=cv.INTER_LINEAR)
        big_ref[122:378, 122:378] = cv.cvtColor(scaled, cv.COLOR_GRAY2BGR)

        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(fast_cv.shortlist, board, big_ref) for _ in range(4)]
            results = [f.result(timeout=10) for f in futures]
        for _, _, cands, _ in results:
            self.assertGreaterEqual(len(cands), 1)
            self.assertGreater(fast_cv._iou(cands[0][1], (400, 300, 64, 64)), 0.5)

    def test_zero_angle_deg_does_not_fall_through_to_turns_ccw(self):
        rect_patch = np.zeros((20, 30), np.uint8)
        rect_patch[2:18, 2:6] = 255
        rect_patch[2:6, 2:26] = 255

        # Explicit angle_deg=0.0 must stay upright even when turns_ccw != 0.
        upright = fast_cv.canonicalize_patch(rect_patch, 0.0, turns_ccw=1)
        self.assertEqual(upright.shape, (20, 30))
        np.testing.assert_array_equal(upright, rect_patch)

        # Default angle_deg=None still falls back to turns_ccw.
        turned = fast_cv.canonicalize_patch(rect_patch, turns_ccw=1)
        self.assertEqual(turned.shape, (30, 20))

        # make_tiles with angle_deg=0.0 ignores stale turns_ccw=1.
        tile_zero = fast_cv.make_tiles(
            [rect_patch],
            [{"box_xywh": (0, 0, 30, 20), "angle_deg": 0.0, "turns_ccw": 1}],
        )[0]
        tile_ref = fast_cv.make_tiles(
            [rect_patch],
            [{"box_xywh": (0, 0, 30, 20), "angle_deg": 0.0, "turns_ccw": 0}],
        )[0]
        np.testing.assert_array_equal(tile_zero, tile_ref)

        # also_top_contour promotion recomputes turns_ccw from contour's angle_deg
        # even when the winning coarse window matched a non-zero quarter-turn.
        board = np.zeros((100, 100, 3), np.uint8)
        board[30:50, 30:60] = cv.cvtColor(rect_patch, cv.COLOR_GRAY2BGR)
        ink, _ = fast_cv.foreground(board)
        win_calls = {"n": 0}

        def _fake_windows(_plane, _tpl, limit=4):
            idx = win_calls["n"]
            win_calls["n"] += 1
            # Angle index 3 corresponds to 90 deg (turns_ccw=1).
            return [(0.95 if idx == 3 else 0.4, (30, 30, 30, 20))]

        with patch.object(fast_cv, "windows", side_effect=_fake_windows):
            _, items = fast_cv.proposals(
                board,
                ink,
                rect_patch,
                [(0.99, (30, 30, 30, 20), 0.0)],
                limit=6,
                any_angle=True,
            )
        self.assertTrue(items[0].get("also_top_contour"))
        self.assertEqual(items[0]["angle_deg"], 0.0)
        self.assertEqual(items[0]["turns_ccw"], 0)

    def test_wide_thin_images_do_not_crash_parallel_strips(self):
        # Wide thin images exceed _PARALLEL_FG_PIXELS (200k) with h < 8.
        thin_fg = np.zeros((6, 40_000, 3), np.uint8)
        thin_fg[:, 100:120] = (255, 255, 255)
        ink, mask = fast_cv.foreground(thin_fg)
        self.assertEqual(ink.shape, (6, 40_000))
        self.assertEqual(mask.shape, (6, 40_000))

        # Two distinct inks on a 3x70,000 strip enter ink_layers projection path.
        thin_multi = np.zeros((3, 70_000, 3), np.uint8)
        thin_multi[:, 1000:15000] = (240, 40, 20)
        thin_multi[:, 30000:45000] = (20, 230, 60)
        layers = list(fast_cv.ink_layers(thin_multi))
        self.assertGreaterEqual(len(layers), 2)
        for plane in layers:
            self.assertEqual(plane.shape, (3, 70_000))

    def test_fast_cv_windows_inset_frame_and_exterior_speck(self):
        ref = np.zeros((11, 7), np.uint8)
        ref[:, :2] = ref[:2, :] = ref[5:7, :] = ref[9:, :] = 255
        board = np.zeros((160, 160), np.uint8)
        board[:3, :3] = 255
        glyph = cv.resize(ref, None, fx=4, fy=4, interpolation=cv.INTER_NEAREST)
        h, w = glyph.shape
        board[50 : 50 + h, 39 : 39 + w] = glyph
        cv.rectangle(board, (4, 4), (155, 155), 255, 1)
        score, box = fast_cv.windows(board, ref)[0]
        self.assertEqual(box, (39, 50, w, h))
        self.assertGreater(score, 0.99)

    def test_local_background_rescues_heavy_gradient_board(self):
        h, w = 240, 360
        x_grad = np.linspace(15, 235, w, dtype=np.uint8)
        y_grad = np.linspace(20, 210, h, dtype=np.uint8)
        board = np.stack(
            [
                np.broadcast_to(x_grad[None, :], (h, w)),
                np.broadcast_to(y_grad[:, None], (h, w)),
                np.broadcast_to(x_grad[None, ::-1], (h, w)),
            ],
            axis=2,
        ).copy()
        glyph = cv.resize(self._asymmetric_glyph(), (36, 36), interpolation=cv.INTER_AREA)
        mask = glyph > 64
        roi = board[100:136, 200:236]
        roi[mask] = (255, 255, 255)
        ref = cv.cvtColor(glyph, cv.COLOR_GRAY2BGR)
        res = finder.find(board, ref)
        self.assertEqual(res["status"], "proposal")
        cx, cy = res["center_xy"]
        self.assertAlmostEqual(cx, 218, delta=4)
        self.assertAlmostEqual(cy, 118, delta=4)

    def test_any_angle_rotation_recovery_and_canonical_derotation(self):
        glyph = self._asymmetric_glyph()
        ref = cv.cvtColor(glyph, cv.COLOR_GRAY2BGR)
        distractor = np.zeros((64, 64), np.uint8)
        cv.circle(distractor, (32, 32), 22, 255, 5)
        mirror = cv.flip(glyph, 1)

        for angle in (25.0, 45.0, 135.0, 210.0, 315.0):
            with self.subTest(angle=angle):
                rot_tight = fast_cv.rotate_tight(glyph, angle)
                canvas = np.zeros((160, 420), np.uint8)
                canvas[48:112, 20:84] = distractor
                canvas[48:112, 140:204] = mirror
                rh, rw = rot_tight.shape
                ox, oy = 300 - rw // 2, 80 - rh // 2
                canvas[oy : oy + rh, ox : ox + rw] = rot_tight
                board = cv.cvtColor(canvas, cv.COLOR_GRAY2BGR)

                res = finder.find(board, ref, any_angle=True)
                self.assertEqual(res["status"], "proposal")
                top = res["candidates"][0]
                cx, cy = res["center_xy"]
                self.assertAlmostEqual(cx, 300, delta=4)
                self.assertAlmostEqual(cy, 80, delta=4)
                est_angle = top["angle_deg"]
                ang_err = abs((est_angle - angle + 180.0) % 360.0 - 180.0)
                self.assertLess(ang_err, 5.0)

                ink, ref_c, _, _ = fast_cv.shortlist(board, ref, any_angle=True)
                derot_tile = finder.make_tiles([ink], [top])[0]
                ref_tile = finder.tile(ref_c)
                ncc = float(fast_cv.correlations([derot_tile], ref_tile, False)[0, 0])
                self.assertGreater(ncc, 0.90)

    def test_cli_flags_validation_cleanup_and_exif_orientation(self):
        parser = finder.build_parser()
        ns = parser.parse_args(
            [
                "board.jpg",
                "ref.png",
                "--mode",
                "auto",
                "--screen",
                "12",
                "--any-angle",
                "--compress",
                "zstd",
                "--offline",
            ]
        )
        self.assertEqual(ns.mode, "auto")
        self.assertEqual(ns.screen, 12)
        self.assertTrue(ns.any_angle)
        self.assertEqual(ns.compress, "zstd")
        self.assertTrue(ns.offline)

        with self.assertRaises(ValueError):
            finder.validate_options(
                "pure", 4, False, offline=False, any_angle=True
            )
        with self.assertRaises(ValueError):
            finder.validate_options(
                "hybrid", 4, False, offline=True, compress="lz4"
            )

        # Verify finder.find() deterministically closes the Jev client even on error.
        board = np.zeros((64, 64, 3), np.uint8)
        cv.circle(board, (32, 32), 14, (255, 255, 255), 3)
        with patch.object(finder.Jev, "close") as close_mock:
            with (
                patch.object(finder.Jev, "ask", side_effect=RuntimeError("boom")),
                self.assertRaisesRegex(RuntimeError, "boom"),
            ):
                finder.find(board, board, "mock-key", compress="gzip")
            close_mock.assert_called_once()

        # Synthetic EXIF orientation=6 JPEG decodes upright + CLI offline smoke run.
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            jpg_path = td_path / "exif6.jpg"
            pil_im = PILImage.new("RGB", (60, 30), (0, 0, 0))
            for x in range(10, 20):
                for y in range(5, 15):
                    pil_im.putpixel((x, y), (255, 255, 255))
            exif = PILImage.Exif()
            exif[274] = 6
            pil_im.save(jpg_path, format="JPEG", exif=exif)
            self.assertEqual(finder.read_image(jpg_path).shape, (60, 30, 3))

            ref_path = td_path / "ref.png"
            board_path = td_path / "board.png"
            out_dir = td_path / "out"
            glyph = self._asymmetric_glyph()
            synth_board = np.zeros((160, 240, 3), np.uint8)
            synth_board[48:112, 140:204] = cv.cvtColor(glyph, cv.COLOR_GRAY2BGR)
            cv.circle(synth_board, (50, 80), 20, (255, 255, 255), 5)
            cv.imwrite(str(board_path), synth_board)
            cv.imwrite(str(ref_path), cv.cvtColor(glyph, cv.COLOR_GRAY2BGR))

            with patch("builtins.print"):
                finder.main(
                    [
                        str(board_path),
                        str(ref_path),
                        "--offline",
                        "--any-angle",
                        "--out",
                        str(out_dir),
                    ]
                )
            self.assertTrue((out_dir / "result.json").is_file())
            result = json.loads((out_dir / "result.json").read_text(encoding="utf-8"))
            self.assertEqual(result["status"], "proposal")


if __name__ == "__main__":
    unittest.main()
