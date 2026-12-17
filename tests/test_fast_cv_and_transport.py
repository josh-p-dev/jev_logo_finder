"""Offline tests for fast_cv retrieval, arbitrary-angle matching, and Jev wire transport."""

from __future__ import annotations

import gzip
import http.server
import json
import logging
import os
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

from jev_finder import fast_cv, finder, jev, ranking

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

        # Verify exact Top-4 box parity against brute-force full-resolution CCL ranking.
        _, full_mask = fast_cv.foreground(board)
        st = fast_cv._component_stats(full_mask)
        keep = (st[:, cv.CC_STAT_WIDTH] >= 3) & (st[:, cv.CC_STAT_HEIGHT] >= 3)
        all_boxes = [tuple(int(v) for v in b) for b in st[keep, :4]]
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

    def test_four_phase_1px_shift_dense_survival(self):
        """Dense >=600k board survives all four 1-px shifts without phase-dependent recall loss."""
        ref = np.zeros((48, 36), np.uint8)
        cv.rectangle(ref, (4, 4), (31, 43), 255, 3)
        cv.line(ref, (4, 22), (24, 22), 255, 3)
        cv.line(ref, (18, 22), (18, 36), 255, 3)
        decoy = cv.line(ref.copy(), (18, 36), (26, 36), 255, 3)

        # Tile 12 x 16 = 192 crowded glyphs on a 768x864 (>= 600k px) board.
        cell = np.zeros((64, 54), np.uint8)
        cell[8:56, 9:45] = decoy
        base = np.tile(cell, (12, 16))
        # Place a slightly skewed true target in the interior (cell row 5, col 7).
        tr = cv.getRotationMatrix2D((18.0, 24.0), 3.0, 1.0)
        target_glyph = cv.warpAffine(ref, tr, (36, 48))
        base[5 * 64 + 8 : 5 * 64 + 56, 7 * 54 + 9 : 7 * 54 + 45] = target_glyph
        tx, ty, tw, th = cv.boundingRect(target_glyph)
        base_expected = (7 * 54 + 9 + tx, 5 * 64 + 8 + ty, tw, th)

        for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
            with self.subTest(shift=(dx, dy)):
                shifted = np.zeros_like(base)
                h, w = base.shape
                shifted[: h - dy, : w - dx] = base[dy:, dx:]
                expected = (base_expected[0] - dx, base_expected[1] - dy, tw, th)
                _, _, cands, count = fast_cv.shortlist(shifted, ref, limit=12)
                self.assertEqual(count, 192)
                self.assertGreater(fast_cv._iou(cands[0][1], expected), 0.90)

    def test_thin_1px_stroke_survives_large_board_path(self):
        """1-px odd-aligned and low-contrast strokes on >=600k px boards are never erased by CCL."""
        odd_frame = np.zeros((32, 32), np.uint8)
        odd_frame[1, 1:31] = 255
        odd_frame[30, 1:31] = 255
        odd_frame[1:31, 1] = 255
        odd_frame[1:31, 30] = 255
        gx, gy, gw, gh = cv.boundingRect(odd_frame)
        ref = np.full((40, 40, 3), 255, np.uint8)
        ref[4:36, 4:36][odd_frame > 0] = (0, 0, 0)

        for contrast, with_distractors in ((255, False), (255, True), (140, True)):
            with self.subTest(contrast=contrast, distractors=with_distractors):
                board = np.full((700, 1000, 3), 255, np.uint8)
                ink_val = 255 - contrast
                board[100:132, 100:132][odd_frame > 0] = (ink_val, ink_val, ink_val)
                if with_distractors:
                    for x0 in range(260, 860, 100):
                        cv.rectangle(board, (x0, 220), (x0 + 32, 252), (0, 0, 0), -1)
                expected = (100 + gx, 100 + gy, gw, gh)
                _, _, cands, _ = fast_cv.shortlist(board, ref, limit=4)
                self.assertGreaterEqual(len(cands), 1)
                self.assertEqual(fast_cv._iou(cands[0][1], expected), 1.0)

    def test_one_and_two_pixel_gap_grids_stay_unmerged_on_large_board(self):
        """Tightly packed 1-px and 2-px gaps across both phases stay 36/36 unmerged on >=600k boards."""
        sz = 20
        ref_t = np.zeros((sz, sz, 3), np.uint8)
        ref_t[0:4, :] = 255
        ref_t[:, 8:12] = 255
        decoy = np.zeros((sz, sz, 3), np.uint8)
        decoy[0:4, :] = 255
        decoy[-4:, :] = 255
        decoy[:, 0:4] = 255
        decoy[:, -4:] = 255

        for gap in (1, 2):
            for offset in (0, 1):
                with self.subTest(gap=gap, offset=offset):
                    board = np.zeros((700, 1000, 3), np.uint8)
                    step = sz + gap
                    expected = None
                    for r in range(6):
                        for c in range(6):
                            x0 = 100 + offset + c * step
                            y0 = 100 + offset + r * step
                            if r == 3 and c == 4:
                                board[y0 : y0 + sz, x0 : x0 + sz] = ref_t
                                expected = (x0, y0, sz, sz)
                            else:
                                board[y0 : y0 + sz, x0 : x0 + sz] = decoy
                    _, _, cands, count = fast_cv.shortlist(board, ref_t, limit=4)
                    self.assertEqual(count, 36)
                    self.assertEqual(fast_cv._iou(cands[0][1], expected), 1.0)

    def test_touching_stroke_preserves_exact_dense_window(self):
        """A touching clutter rectangle must not overwrite a higher-scoring exact dense window."""
        ref_color = np.zeros((40, 40, 3), np.uint8)
        ref_color[0:8, 0:40] = (0, 0, 255)
        ref_color[0:40, 16:24] = (0, 0, 255)

        board_color = np.zeros((320, 400, 3), np.uint8)
        board_color[100:108, 100:140] = (0, 0, 255)
        board_color[100:140, 116:124] = (0, 0, 255)
        board_color[100:108, 140:152] = (0, 255, 0)

        board_mono = np.zeros((320, 400, 3), np.uint8)
        board_mono[100:108, 100:140] = (255, 255, 255)
        board_mono[100:140, 116:124] = (255, 255, 255)
        board_mono[100:108, 140:152] = (255, 255, 255)
        ref_mono = np.zeros((40, 40, 3), np.uint8)
        ref_mono[0:8, 0:40] = (255, 255, 255)
        ref_mono[0:40, 16:24] = (255, 255, 255)

        # Red T with a 1-px green stroke touching its stem inside the 40x40 bbox:
        # clean color-separated window (distance 0) must not be overwritten by a
        # high-correlation (~0.996) layer-0 contour (distance 16 px > 4).
        board_stem = np.zeros((320, 400, 3), np.uint8)
        board_stem[100:108, 100:140] = (0, 0, 255)
        board_stem[100:140, 116:124] = (0, 0, 255)
        board_stem[128:129, 124:136] = (0, 255, 0)
        board_stem[20:60, 20:60] = (0, 255, 0)

        for label, brd, rf in (
            ("two_color", board_color, ref_color),
            ("two_color_1px_stem", board_stem, ref_color),
            ("monochrome", board_mono, ref_mono),
        ):
            with self.subTest(case=label):
                ink, ref_c, cands, _ = fast_cv.shortlist(brd, rf, limit=12)
                layers, items = fast_cv.proposals(brd, ink, ref_c, cands, 12)
                self.assertEqual(items[0]["box_xywh"], (100, 100, 40, 40))
                self.assertEqual(items[0]["source"], "window")
                self.assertGreater(items[0]["correlation"], 0.99)
                patch_top = fast_cv.patches_for(layers, [items[0]])[0]
                dist = ranking._stroke_distances(ref_c, [patch_top], fast_cv.fit)[0]
                self.assertEqual(dist, 0.0)

    def test_crowded_alignment_protects_55_glyph_board_below_rerank_cap(self):
        """Crowded Stage-2 alignment activates even when total_boxes <= 64 (e.g. 55 glyphs)."""
        ref = np.zeros((80, 80), np.uint8)
        cv.rectangle(ref, (14, 8), (64, 70), 255, 6)
        cv.line(ref, (14, 36), (48, 36), 255, 6)
        cv.line(ref, (38, 36), (38, 57), 255, 6)
        decoy = cv.line(ref.copy(), (38, 57), (46, 57), 255, 6)
        board = np.tile(decoy, (10, 11))
        board[400:, :] = 0  # 55 glyphs (5 rows x 11 cols) on 800x880 (>= 600k px)

        for angle in (2, 5):
            tr = cv.getRotationMatrix2D((40.0, 40.0), angle, 1.0)
            target = cv.warpAffine(ref, tr, (80, 80))
            board[240:320, 560:640] = target
            x, y, w, h = cv.boundingRect(target)
            expected = (560 + x, 240 + y, w, h)
            for limit in (4, 12):
                with self.subTest(angle=angle, limit=limit):
                    _, _, cands, count = fast_cv.shortlist(board, ref, limit=limit)
                    self.assertEqual(count, 55)
                    self.assertGreater(fast_cv._iou(cands[0][1], expected), 0.95)

    def test_crowded_prescreen_handles_65_glyph_equality_and_272_glyph_board(self):
        """Crowded prescreen handles close == rerank_k (65 glyphs) and >256 ties (272 glyphs)."""
        ref = np.zeros((80, 80), np.uint8)
        cv.rectangle(ref, (14, 8), (64, 70), 255, 6)
        cv.line(ref, (14, 36), (48, 36), 255, 6)
        cv.line(ref, (38, 36), (38, 57), 255, 6)
        decoy = cv.line(ref.copy(), (38, 57), (46, 57), 255, 6)

        # Repro A: 65 glyphs (64 identical decoys == rerank_k=64 + 1 target at 5 deg).
        board65 = np.tile(decoy, (10, 11))
        board65[480:, :] = 0
        board65[400:480, 800:] = 0
        tr5 = cv.getRotationMatrix2D((40.0, 40.0), 5.0, 1.0)
        target5 = cv.warpAffine(ref, tr5, (80, 80))
        board65[240:320, 560:640] = target5
        x5, y5, w5, h5 = cv.boundingRect(target5)
        exp65 = (560 + x5, 240 + y5, w5, h5)
        for limit in (4, 12):
            with self.subTest(case="65_glyphs_5deg", limit=limit):
                _, _, cands, count = fast_cv.shortlist(board65, ref, limit=limit)
                self.assertEqual(count, 65)
                self.assertGreater(fast_cv._iou(cands[0][1], exp65), 0.95)

        # Repro B: 272 crowded glyphs (16 x 17) at 2 deg exceeds the old 256 cap.
        cell50 = cv.resize(decoy, (50, 50), interpolation=cv.INTER_AREA)
        ref50 = cv.resize(ref, (50, 50), interpolation=cv.INTER_AREA)
        board272 = np.tile(cell50, (16, 17))
        tr2 = cv.getRotationMatrix2D((25.0, 25.0), 2.0, 1.0)
        target2 = cv.warpAffine(ref50, tr2, (50, 50))
        board272[350:400, 400:450] = target2
        x2, y2, w2, h2 = cv.boundingRect(target2)
        exp272 = (400 + x2, 350 + y2, w2, h2)
        for limit in (4, 12):
            with self.subTest(case="272_glyphs_2deg", limit=limit):
                _, _, cands, count = fast_cv.shortlist(board272, ref50, limit=limit)
                self.assertEqual(count, 272)
                self.assertGreater(fast_cv._iou(cands[0][1], exp272), 0.95)

    def test_prescreen_template_symmetry_matches_exact_small_binary_x(self):
        """Integral prescreen applies identical continuous-area mapping to templates and candidates."""
        x4 = np.zeros((4, 4), np.uint8)
        for k in range(4):
            x4[k, k] = 255
            x4[k, 3 - k] = 255
        x8 = cv.resize(x4, (8, 8), interpolation=cv.INTER_LINEAR)

        board = np.zeros((700, 1000), np.uint8)
        board[100:104, 100:104] = x4
        # Add 120 bilinearly enlarged 8x8 copies so total_boxes > rerank_k=64 triggers prescreen.
        placed = 0
        for r in range(6):
            for c in range(20):
                y0 = 200 + r * 30
                x0 = 40 + c * 40
                board[y0 : y0 + 8, x0 : x0 + 8] = x8
                placed += 1
        self.assertEqual(placed, 120)

        st = fast_cv._component_stats((board > 0).astype(np.uint8) * 255)
        keep = (st[:, cv.CC_STAT_WIDTH] >= 3) & (st[:, cv.CC_STAT_HEIGHT] >= 3)
        boxes = st[keep, :4]
        scores = fast_cv._score_area_prescreen(board, boxes, [x4])
        exact_idx = [
            i for i, b in enumerate(boxes.tolist()) if tuple(b) == (100, 100, 4, 4)
        ]
        self.assertEqual(len(exact_idx), 1)
        exact_sc = float(scores[exact_idx[0]])
        other_max = float(np.max(np.delete(scores, exact_idx[0])))
        self.assertAlmostEqual(exact_sc, 1.0, places=5)
        self.assertGreater(exact_sc, other_max)

    def test_small_board_crowded_ecc_is_bounded(self):
        """Dense <600k small boards cap Stage-2 ECC warps instead of aligning thousands of glyphs."""
        glyph = np.zeros((6, 6), np.uint8)
        glyph[1:5, 1:5] = 255
        board = np.tile(glyph, (96, 96))  # 576x576 < 600k px, 9,216 components
        ecc_calls = {"n": 0}
        orig_ecc = cv.findTransformECC

        def _counting_ecc(*args, **kwargs):
            ecc_calls["n"] += 1
            return orig_ecc(*args, **kwargs)

        with patch.object(cv, "findTransformECC", side_effect=_counting_ecc):
            _, _, cands, count = fast_cv.shortlist(board, glyph, limit=4)
        self.assertEqual(count, 9216)
        self.assertEqual(len(cands), 4)
        self.assertLessEqual(ecc_calls["n"], 512)

    def test_cached_auto_matches_uncached_otsu_sizing_on_dim_distractors(self):
        """AutoProposalCache matches uncached Otsu window sizing even with dim distractors."""
        board = np.zeros((700, 1000, 3), np.uint8)
        ref = np.zeros((64, 58, 3), np.uint8)
        ref[8:56, 8:20] = (255, 255, 255)
        ref[8:56, 38:50] = (255, 255, 255)
        board[100:164, 100:158] = ref
        # Many dim 8x8 distractors (intensity 80) sit between fg_thresh (~40) and Otsu (80).
        for x0 in range(20, 960, 20):
            board[60:68, x0 : x0 + 8] = (80, 80, 80)
        expected = (108, 108, 42, 48)

        def _fake_ask(_state, questions, _images):
            return {"answers": {k: {"noul": 0.9 if k == "0" else 0.05} for k in questions}}

        cache = finder.AutoProposalCache()
        with patch.object(finder.Jev, "ask", side_effect=_fake_ask):
            uncached = finder.find(board, ref, "mock-key", mode="auto", proposal_cache=None)
            cached_cold = finder.find(board, ref, "mock-key", mode="auto", proposal_cache=cache)
            cached_warm = finder.find(board, ref, "mock-key", mode="auto", proposal_cache=cache)
            # Evict and recompute.
            other = np.zeros((64, 64, 3), np.uint8)
            cv.circle(other, (32, 32), 14, (255, 255, 255), -1)
            cache.get(other, ref)
            cached_evicted = finder.find(board, ref, "mock-key", mode="auto", proposal_cache=cache)

        for label, res in (
            ("uncached", uncached),
            ("cached_cold", cached_cold),
            ("cached_warm", cached_warm),
            ("cached_evicted", cached_evicted),
        ):
            with self.subTest(run=label):
                self.assertEqual(res["status"], "found")
                self.assertEqual(res["box_xywh"], expected)
                self.assertEqual(res["candidates"], uncached["candidates"])

    def test_enclosed_target_inside_frame_never_deleted(self):
        """Full-res CCL keeps enclosed targets inside enclosing frames while sizing excludes frames."""
        board = np.zeros((700, 1000, 3), np.uint8)
        cv.rectangle(board, (470, 370), (560, 460), (255, 255, 255), 2)
        ref = np.zeros((20, 20, 3), np.uint8)
        ref[0:4, :] = (255, 255, 255)
        ref[:, 8:12] = (255, 255, 255)
        board[405:425, 505:525] = ref

        sizes_out: list[int] = []
        _, _, cands, count = fast_cv.shortlist(board, ref, limit=4, _sizes_out=sizes_out)
        self.assertEqual(count, 2)
        self.assertEqual(fast_cv._iou(cands[0][1], (505, 405, 20, 20)), 1.0)
        self.assertEqual(sizes_out, [20])

    def test_crowded_recovery_works_under_any_angle_and_quarter_turns(self):
        """Crowded shortlist expansion and ECC alignment protect --any-angle (0/5 deg) and --quarter-turns."""
        ref = np.zeros((80, 80), np.uint8)
        cv.rectangle(ref, (14, 8), (64, 70), 255, 6)
        cv.line(ref, (14, 36), (48, 36), 255, 6)
        cv.line(ref, (38, 36), (38, 57), 255, 6)
        decoy = cv.line(ref.copy(), (38, 57), (46, 57), 255, 6)

        for mode, angle in (("any_angle", 0.0), ("any_angle", 5.0), ("quarter_turns", 93.0)):
            with self.subTest(mode=mode, angle=angle):
                board = np.tile(decoy, (10, 11))
                # Slightly stretch target on 0 deg so rigid NCC ranks decoys ahead without ECC.
                if angle == 0.0:
                    rx, ry, rw, rh = cv.boundingRect(ref)
                    target = np.zeros((80, 80), np.uint8)
                    stretched = cv.resize(
                        ref[ry : ry + rh, rx : rx + rw],
                        (rw - 4, rh + 2),
                        interpolation=cv.INTER_LINEAR,
                    )
                    sh, sw = stretched.shape
                    ox, oy = (80 - sw) // 2, (80 - sh) // 2
                    target[oy : oy + sh, ox : ox + sw] = stretched
                else:
                    tr = cv.getRotationMatrix2D((40.0, 40.0), angle, 1.0)
                    target = cv.warpAffine(ref, tr, (80, 80))
                board[240:320, 560:640] = target
                x, y, w, h = cv.boundingRect(target)
                expected = (560 + x, 240 + y, w, h)
                kwargs = {"any_angle": True} if mode == "any_angle" else {"quarter_turns": True}
                _, _, cands, count = fast_cv.shortlist(board, ref, limit=12, **kwargs)
                self.assertEqual(count, 110)
                self.assertGreater(fast_cv._iou(cands[0][1], expected), 0.90)

    def test_stacked_blur_is_permutation_invariant(self):
        """Isolated per-tile borders prevent vertical bleed across stacked GaussianBlur tiles."""
        t_patch = np.zeros((40, 40), np.uint8)
        t_patch[0:8, :] = 255
        t_patch[:, 16:24] = 255
        damaged = t_patch.copy()
        damaged[0:8, 0:6] = 0
        other = np.zeros((40, 40), np.uint8)
        cv.circle(other, (20, 20), 16, 255, 4)

        for any_angle in (False, True):
            with self.subTest(any_angle=any_angle):
                s_four = fast_cv.correlations(
                    [t_patch, t_patch, t_patch, t_patch], t_patch, any_angle=any_angle
                ).max(axis=1)
                self.assertEqual(float(np.ptp(s_four)), 0.0)

                s_a = fast_cv.correlations(
                    [t_patch, damaged, other, t_patch], t_patch, any_angle=any_angle
                ).max(axis=1)
                s_b = fast_cv.correlations(
                    [other, t_patch, damaged, t_patch], t_patch, any_angle=any_angle
                ).max(axis=1)
                self.assertEqual(float(s_a[0]), float(s_a[3]))
                self.assertEqual(float(s_a[0]), float(s_b[1]))
                self.assertEqual(float(s_a[0]), float(s_b[3]))
                self.assertEqual(float(s_a[1]), float(s_b[2]))
                self.assertGreater(float(s_a[0]), float(s_a[1]))

    def test_ink_layers_handles_bgra_and_gates_monochrome_jpeg_and_noise(self):
        """ink_layers safely strips BGRA alpha and suppresses spurious JPEG/noise PCA planes."""
        multi = np.zeros((96, 128, 3), np.uint8)
        multi[16:40, 16:52] = (240, 30, 20)
        multi[48:80, 64:112] = (20, 230, 50)
        bgra = np.dstack([multi, np.full((96, 128), 200, np.uint8)])

        planes_bgr = list(fast_cv.ink_layers(multi))
        planes_bgra = list(fast_cv.ink_layers(bgra))
        self.assertGreaterEqual(len(planes_bgr), 2)
        self.assertEqual(len(planes_bgra), len(planes_bgr))
        for pb, pa in zip(planes_bgr, planes_bgra, strict=True):
            np.testing.assert_array_equal(pb, pa)

        # Single-ink (magenta) board with JPEG Q50 4:2:0 ringing or RGB noise sigma=30
        # must yield 0 spurious PCA planes instead of exploding downstream window search.
        mono_ink = np.full((400, 400, 3), (2, 0, 2), np.uint8)
        for gy in range(20, 380, 40):
            for gx in range(20, 380, 40):
                cv.rectangle(mono_ink, (gx, gy), (gx + 22, gy + 28), (108, 0, 243), 3)

        ok, enc = cv.imencode(".jpg", mono_ink, [cv.IMWRITE_JPEG_QUALITY, 50])
        self.assertTrue(ok)
        mono_q50 = cv.imdecode(enc, cv.IMREAD_COLOR)
        self.assertEqual(list(fast_cv.ink_layers(mono_q50)), [])

        rng = np.random.default_rng(123)
        mono_noisy = np.clip(
            mono_ink.astype(np.int16) + rng.normal(0, 30, mono_ink.shape).astype(np.int16),
            0,
            255,
        ).astype(np.uint8)
        self.assertEqual(list(fast_cv.ink_layers(mono_noisy)), [])

        # Diagonal '/' colored lines on a green square must be separated symmetrically
        # across small (72x72), medium dense (300x300), and large block-sampled (800x800)
        # canvases under original, horizontal/vertical flips, and 90-deg rotation.
        ref_diag = np.zeros((32, 32, 3), np.uint8)
        for k in (0, 6, 12):
            cv.line(ref_diag, (1 + k, 17), (17 + k, 1), (255, 0, 0), 1)

        for side in (72, 300, 800):
            diag_board = np.zeros((side, side, 3), np.uint8)
            if side == 800:
                diag_board[20:100, 20:100] = (0, 255, 0)
                for k in (0, 6, 12):
                    cv.line(diag_board, (25 + k, 41), (41 + k, 25), (255, 0, 0), 1)
            else:
                diag_board[5:41, 5:41] = (0, 255, 0)
                for k in (0, 6, 12):
                    cv.line(diag_board, (5 + k, 21), (21 + k, 5), (255, 0, 0), 1)

            orientations = (
                ("orig", diag_board, ref_diag),
                ("hflip", np.ascontiguousarray(diag_board[:, ::-1]), np.ascontiguousarray(ref_diag[:, ::-1])),
                ("vflip", np.ascontiguousarray(diag_board[::-1, :]), np.ascontiguousarray(ref_diag[::-1, :])),
                ("rot90", np.ascontiguousarray(np.rot90(diag_board, 1)), np.ascontiguousarray(np.rot90(ref_diag, 1))),
            )
            for orient_name, obrd, orf in orientations:
                with self.subTest(side=side, orientation=orient_name):
                    planes = list(fast_cv.ink_layers(obrd))
                    self.assertEqual(len(planes), 2)
                    if side <= 300:
                        ink_o, ref_co, cands_o, _ = fast_cv.shortlist(obrd, orf, limit=12)
                        layers_o, items_o = fast_cv.proposals(obrd, ink_o, ref_co, cands_o, 12)
                        dists_o = ranking._stroke_distances(
                            ref_co, fast_cv.patches_for(layers_o, items_o), fast_cv.fit
                        )
                        self.assertEqual(min(dists_o), 0.0)

    def test_explicit_sizes_reuse_consistent_fullres_sizing_and_thin_board_guard(self):
        """Explicit sizes skip duplicate CCL, eviction stays bit-identical, and 1x410000 never crashes."""
        board = np.zeros((700, 1000, 3), np.uint8)
        glyph = self._asymmetric_glyph()
        board[200:264, 300:364] = cv.cvtColor(glyph, cv.COLOR_GRAY2BGR)
        for x0 in range(450, 900, 100):
            cv.circle(board, (x0, 232), 20, (255, 255, 255), 4)
        ref = cv.cvtColor(glyph, cv.COLOR_GRAY2BGR)

        # Explicit sizes from _shortlist_with_sizes and AutoProposalCache skip duplicate CCL.
        ink, ref_c, cands, _, sizes = fast_cv._shortlist_with_sizes(board, ref, limit=12)
        with patch.object(
            fast_cv, "_glyph_sizes", side_effect=AssertionError("unexpected duplicate CCL")
        ):
            _, items_explicit = fast_cv.proposals(board, ink, ref_c, cands, 12, sizes=sizes)
            hits_explicit = fast_cv.windows(ink, ref_c, sizes=sizes, limit=4)
        self.assertGreaterEqual(len(items_explicit), 1)
        self.assertGreaterEqual(len(hits_explicit), 1)

        # Cold, warm, and post-eviction AutoProposalCache scans yield bit-identical candidates.
        cache = finder.AutoProposalCache()
        scan_cold = cache.get(board, ref)
        with patch.object(
            fast_cv, "_glyph_sizes", side_effect=AssertionError("unexpected duplicate CCL")
        ):
            win_cold, reused_cold = scan_cold.primary_windows()
        self.assertFalse(reused_cold)
        win_warm, reused_warm = cache.get(board, ref).primary_windows()
        self.assertTrue(reused_warm)
        self.assertEqual(win_cold, win_warm)
        # Evict by caching a different board, then recompute original board.
        other = np.zeros((64, 64, 3), np.uint8)
        cv.rectangle(other, (10, 10), (30, 30), (255, 255, 255), -1)
        cache.get(other, ref)
        win_evicted, reused_evicted = cache.get(board, ref).primary_windows()
        self.assertFalse(reused_evicted)
        self.assertEqual(win_cold, win_evicted)

        # Unseen ink with sizes=None retains consistent full-res sizing and backward compatibility.
        hits_none = fast_cv.windows(ink, ref_c, sizes=None, limit=4)
        self.assertEqual(hits_explicit, hits_none)

        # 1x410000 degenerate thin board with quarter_turns=True must never crash cv.resize.
        thin = np.zeros((1, 410_000, 3), np.uint8)
        thin[:, 100:200] = (255, 255, 255)
        ink_thin, ref_thin, cands_thin, _ = fast_cv.shortlist(thin, ref, limit=12, quarter_turns=True)
        _, items_thin = fast_cv.proposals(thin, ink_thin, ref_thin, cands_thin, 12, quarter_turns=True)
        self.assertEqual(items_thin, [])

    def test_auto_proposal_cache_single_flight_view_alias_and_hash_race(self):
        """Per-key single-flight avoids blocking, resists .view() mutations, and prevents stale hash-race eviction."""
        cache = finder.AutoProposalCache()
        board_a = np.zeros((64, 64, 3), np.uint8)
        cv.rectangle(board_a, (10, 10), (30, 30), (255, 255, 255), -1)
        board_b = np.zeros((64, 64, 3), np.uint8)
        cv.circle(board_b, (32, 32), 12, (255, 255, 255), -1)
        ref = board_b.copy()

        a_entered = threading.Event()
        release_a = threading.Event()
        orig_sl = finder.shortlist
        calls = {"a": 0, "b": 0}
        calls_lock = threading.Lock()

        def _gated_shortlist(brd, rf, **kw):
            is_a = np.array_equal(brd, board_a)
            with calls_lock:
                calls["a" if is_a else "b"] += 1
            if is_a:
                a_entered.set()
                self.assertTrue(release_a.wait(timeout=5.0))
            return orig_sl(brd, rf, **kw)

        with patch.object(finder, "shortlist", side_effect=_gated_shortlist):
            out_a1: dict = {}
            out_a2: dict = {}
            t_a1 = threading.Thread(
                target=lambda: out_a1.setdefault("scan", cache.get(board_a, ref))
            )
            t_a1.start()
            self.assertTrue(a_entered.wait(timeout=2.0))

            # Second caller for Board A joins the same in-flight scan (single-flight).
            t_a2 = threading.Thread(
                target=lambda: out_a2.setdefault("scan", cache.get(board_a, ref))
            )
            t_a2.start()

            # Board B completes immediately without waiting on blocked Board A.
            scan_b = cache.get(board_b, ref)
            self.assertIsNotNone(scan_b)

            release_a.set()
            t_a1.join(timeout=5.0)
            t_a2.join(timeout=5.0)

            self.assertIs(out_a1["scan"], out_a2["scan"])
            self.assertEqual(calls["a"], 1)
            self.assertEqual(calls["b"], 1)
            # Late completion of older Board A must not evict newer Board B.
            self.assertIs(cache.get(board_b, ref), scan_b)

        # Repro A: mutating a writeable .view() alias after marking board read-only must
        # NEVER hit stale coordinates.
        alias_cache = finder.AutoProposalCache()
        aliased_board = np.zeros((64, 64, 3), np.uint8)
        aliased_board[5:21, 5:21] = (255, 255, 255)
        sq_ref = np.zeros((24, 24, 3), np.uint8)
        sq_ref[4:20, 4:20] = (255, 255, 255)
        alias = aliased_board.view()
        aliased_board.flags.writeable = False

        first_scan = alias_cache.get(aliased_board, sq_ref)
        self.assertEqual(first_scan.contours[2][0][1], (5, 5, 16, 16))
        # Mutate underlying bytes via live writeable alias while aliased_board stays read-only.
        alias[:] = 0
        alias[36:52, 40:56] = (255, 255, 255)
        second_scan = alias_cache.get(aliased_board, sq_ref)
        self.assertIsNot(second_scan, first_scan)
        self.assertEqual(second_scan.contours[2][0][1], (40, 36, 16, 16))

        # Repro B: an older request stalled during content hashing must NOT evict
        # a newer request that started and completed while the older call was hashing.
        race_cache = finder.AutoProposalCache()
        hash_entered = threading.Event()
        release_hash = threading.Event()
        orig_digest = finder._content_digest

        def _gated_digest(img):
            if img is board_a:
                hash_entered.set()
                self.assertTrue(release_hash.wait(timeout=5.0))
            return orig_digest(img)

        with patch.object(finder, "_content_digest", side_effect=_gated_digest):
            t_old = threading.Thread(target=lambda: race_cache.get(board_a, ref))
            t_old.start()
            self.assertTrue(hash_entered.wait(timeout=2.0))

            newer_b = race_cache.get(board_b, ref)
            release_hash.set()
            t_old.join(timeout=5.0)
            self.assertIs(race_cache.get(board_b, ref), newer_b)

        # CLI main() configures OpenCV threads to min(8, cpu_count or 4).
        with (
            patch.object(finder.cv, "setNumThreads") as set_threads,
            patch.object(finder, "read_image", side_effect=SystemExit(0)),
            self.assertRaises(SystemExit),
        ):
            finder.main(["board.png", "ref.png", "--offline"])
        set_threads.assert_called_once_with(min(8, os.cpu_count() or 4))


if __name__ == "__main__":
    unittest.main()
