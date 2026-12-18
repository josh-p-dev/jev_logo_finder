"""Hardened multipart client for TypeSafe AI's Jev 1.16 (LTSafe) vision primitives.

Backward-compatible drop-in upgrade preserving ``Jev``, ``Image``, ``encode``,
``multipart``, ``validate_answers``, ``probability``, ``MODEL``, ``ENDPOINT``,
and ``MAX_BODY``, while adding:
  - Thread-local ``requests.Session`` sharing one tuned ``HTTPAdapter``
    connection pool (eliminating per-request TCP/TLS handshake churn across
    parallel waves) and explicit ``close()`` / context-manager lifecycle,
  - Optional ``Content-Encoding: zstd`` / ``gzip`` compression honoring the
    8 MiB zstd window limit and 32 MiB compressed+decompressed caps (with
    graceful fallback when optional ``zstandard`` is not installed),
  - Binary still-PNG / baseline-JPEG verification (rejecting APNG ``acTL``,
    progressive JPEG ``SOF2``, MIME mismatches, truncated files, and
    out-of-bounds dimensions),
  - Exact JSON-value AST asset reference counting and nesting depth <= 64,
  - Full ``score`` primitive validation in ``validate_answers()``,
  - Numeric + RFC 7231 HTTP-date ``Retry-After`` parsing with finite cap,
  - Rich wire & token telemetry (``detailed_metrics()``) preserving the exact
    4-key default ``metrics()`` contract,
  - Optional lazy ``TypeSafeSDKAdapter`` and ``make_client()`` factory.
"""

from __future__ import annotations

import contextlib
import gzip
import json
import math
import re
import struct
import threading
import time
import weakref
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from threading import Lock
from typing import Any

import cv2 as cv
import requests
from requests.adapters import HTTPAdapter

try:
    import zstandard as _zstd

    ZSTD_AVAILABLE = True
except ImportError:  # pragma: no cover - optional dependency
    _zstd = None
    ZSTD_AVAILABLE = False

MODEL = "jev-1.16.0"
ENDPOINT = "https://api.typesafe.ai/v1/systemone"
MAX_BODY = 32 * 1024 * 1024

MIN_SIDE = 280
MAX_SIDE = 1568
MIN_PIXELS = MIN_SIDE * MIN_SIDE  # 78,400
MAX_PIXELS = MAX_SIDE * MAX_SIDE  # 2,458,624
MAX_NESTING_DEPTH = 64
MAX_KEY_BYTES = 1024
MAX_TOTAL_KEY_BYTES = 65_536
MAX_CHOICE_OPTIONS = 255
MAX_SCORE_LEVELS = 10
MIN_ZSTD_WINDOW_LOG = 10
MAX_ZSTD_WINDOW_LOG = 23  # 2^23 = 8 MiB server cap
PRICE_PER_1M_INPUT_TOKENS_PROMO = 0.021  # Jev 1.16 launch promo (50% off through 2026-12-31 UTC)
PRICE_PER_1M_INPUT_TOKENS_STANDARD = 0.042  # Standard Jev System One input-token price
PRICE_PER_1M_INPUT_TOKENS = PRICE_PER_1M_INPUT_TOKENS_PROMO
DEFAULT_TIMEOUT = (4.0, 15.0)
MAX_RETRY_DELAY = 10.0

_PNG_SIG = b"\x89PNG\r\n\x1a\n"
_JPEG_SOF_BASELINE = frozenset({0xC0, 0xC1})
_JPEG_SOF_REJECT = frozenset(
    {0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}
)
_VALID_COMPRESS_MODES = frozenset({"none", "auto", "zstd", "gzip"})
_UTC = timezone(timedelta(0))
PROMO_END_UTC = datetime(2027, 1, 1, tzinfo=_UTC)


class SearchCancelledError(Exception):
    """Raised cooperatively when a search's cancel_event is set before or between Jev calls."""


def price_per_1m_input_tokens(
    *, model: str | None = None, as_of: datetime | None = None
) -> float:
    """Return USD per 1M input tokens for `model`, respecting Jev 1.16's 2026 promo window."""
    eff_model = MODEL if model is None else str(model)
    if not eff_model.startswith("jev-1.16"):
        return PRICE_PER_1M_INPUT_TOKENS_STANDARD
    now = datetime.now(_UTC) if as_of is None else as_of
    if now.tzinfo is None:
        now = now.replace(tzinfo=_UTC)
    if now < PROMO_END_UTC:
        return PRICE_PER_1M_INPUT_TOKENS_PROMO
    return PRICE_PER_1M_INPUT_TOKENS_STANDARD


def estimate_cost_usd(
    input_tokens: int | None,
    *,
    model: str | None = None,
    as_of: datetime | None = None,
) -> float | None:
    """Estimate USD cost for `input_tokens` (output tokens are free on System One)."""
    if input_tokens is None:
        return None
    rate = price_per_1m_input_tokens(model=model, as_of=as_of)
    return round(float(input_tokens) * rate / 1_000_000.0, 10)


def score_mad_confidence(
    probabilities: Sequence[float] | Mapping[str, Any],
) -> float:
    """Official Jev `score` MAD confidence: max(0, 1 - sum p_i |i - mode| / MAD_unif).

    Breaks exact modal ties conservatively (maximum MAD / minimum confidence across
    tied modes) so confidence is symmetric under level reversal.
    """
    if isinstance(probabilities, Mapping):
        prob_map = probabilities.get("probabilities", probabilities)
        if not isinstance(prob_map, Mapping) or not prob_map:
            raise ValueError("Score answer missing 'probabilities' mapping")
        ordered = [float(prob_map[str(i)]) for i in range(len(prob_map))]
    else:
        ordered = [float(v) for v in probabilities]
    n = len(ordered)
    if n < 2:
        raise ValueError("Score probability distribution requires at least 2 levels")
    if any(not math.isfinite(p) or p < 0.0 for p in ordered):
        raise ValueError(f"Invalid score probabilities: {ordered!r}")
    total = sum(ordered)
    if total <= 0.0:
        raise ValueError("Score probabilities must sum to a positive value")
    probs = [p / total for p in ordered]
    center = (n - 1) / 2.0
    mad_unif = sum(abs(i - center) for i in range(n)) / n
    max_p = max(probs)
    tied_modes = [
        i for i, p in enumerate(probs) if math.isclose(p, max_p, rel_tol=0.0, abs_tol=1e-12)
    ]
    worst_mad = max(
        sum(probs[i] * abs(i - mode) for i in range(n)) for mode in tied_modes
    )
    return max(0.0, 1.0 - worst_mad / mad_unif)


def choice_probabilities(
    choice_ans: Mapping[str, Any], options: Sequence[str]
) -> dict[str, float]:
    """Extract calibrated option probabilities, inverting Jev's choice.confidence formula if needed.

    Jev defines choice confidence as ``(K * p_max - 1) / (K - 1)``, so when only
    ``choice`` and ``confidence`` are present, ``p_max = (1 + (K - 1) * conf) / K``.
    """
    opts = tuple(options)
    if len(opts) < 2:
        raise ValueError("Choice requires at least 2 options")
    probs = choice_ans.get("probabilities")
    if isinstance(probs, Mapping) and all(k in probs for k in opts):
        raw = {k: max(0.0, float(probs[k])) for k in opts}
        total = sum(raw.values())
        if total > 0.0:
            return {k: v / total for k, v in raw.items()}
    chosen = choice_ans.get("choice")
    conf = choice_ans.get("confidence")
    conf_val = max(0.0, min(1.0, float(conf))) if conf is not None else 0.0
    k = len(opts)
    if chosen not in opts:
        return {opt: 1.0 / k for opt in opts}
    p_max = (1.0 + (k - 1) * conf_val) / k
    p_other = max(0.0, 1.0 - p_max) / (k - 1)
    return {opt: (p_max if opt == chosen else p_other) for opt in opts}


@dataclass(frozen=True)
class Image:
    data: bytes
    mime: str


def _parse_png_still(data: bytes) -> tuple[int, int]:
    pos = 8
    n = len(data)
    width = height = None
    seen_iend = False
    while pos + 8 <= n:
        length, chunk_type = struct.unpack(">I4s", data[pos : pos + 8])
        data_start = pos + 8
        data_end = data_start + length
        if data_end + 4 > n:
            raise ValueError("Truncated PNG chunk")
        if chunk_type == b"IHDR":
            if length != 13:
                raise ValueError("Malformed PNG IHDR chunk")
            width, height = struct.unpack(">II", data[data_start : data_start + 8])
        elif chunk_type == b"acTL":
            raise ValueError("Animated PNG (APNG) is rejected by Jev 1.14")
        elif chunk_type == b"IEND":
            if length != 0:
                raise ValueError("Malformed PNG IEND chunk")
            seen_iend = True
            break
        pos = data_end + 4
    if width is None or height is None:
        raise ValueError("PNG missing IHDR chunk")
    if not seen_iend:
        raise ValueError("Truncated PNG missing IEND chunk")
    return width, height


def _parse_jpeg_baseline(data: bytes) -> tuple[int, int]:
    pos = 2
    n = len(data)
    width = height = None
    while pos < n:
        while pos < n and data[pos] != 0xFF:
            pos += 1
        while pos < n and data[pos] == 0xFF:
            pos += 1
        if pos >= n:
            break
        marker = data[pos]
        pos += 1
        if marker == 0x00:
            raise ValueError("Malformed JPEG marker")
        if marker in (0xD8, 0xD9) or (0xD0 <= marker <= 0xD7) or marker == 0x01:
            if marker == 0xD9:
                break
            continue
        if pos + 2 > n:
            raise ValueError("Truncated JPEG segment")
        seg_len = struct.unpack(">H", data[pos : pos + 2])[0]
        if seg_len < 2 or pos + seg_len > n:
            raise ValueError("Malformed JPEG segment length")
        if marker in _JPEG_SOF_REJECT:
            raise ValueError(
                f"Non-baseline JPEG marker 0xFF{marker:02X} (progressive/lossless) rejected"
            )
        if marker in _JPEG_SOF_BASELINE:
            if seg_len < 8:
                raise ValueError("Truncated JPEG SOF segment")
            if data[pos + 2] != 8:
                raise ValueError(
                    f"Unsupported {data[pos + 2]}-bit JPEG sample precision; expected 8-bit baseline"
                )
            height, width = struct.unpack(">HH", data[pos + 3 : pos + 7])
            break
        if marker == 0xDA:
            break
        pos += seg_len
    if width is None or height is None:
        raise ValueError("JPEG missing baseline SOF0/SOF1 header")
    if b"\xff\xd9" not in data[-16:]:
        raise ValueError("Truncated JPEG missing EOI marker")
    return width, height


def validate_image_bytes(
    raw: bytes, *, max_bytes: int | None = None
) -> tuple[str, int, int]:
    """Validate still PNG or baseline JPEG binary bytes and Jev 1.14 pixel/size bounds."""
    if not isinstance(raw, (bytes, bytearray)) or len(raw) < 24:
        raise ValueError("Image bytes missing or too short")
    data = bytes(raw)
    cap = (MAX_BODY // 2) if max_bytes is None else int(max_bytes)
    if len(data) > cap:
        raise ValueError(
            f"Image size {len(data)} exceeds per-image limit ({cap} bytes)"
        )

    if data.startswith(_PNG_SIG):
        width, height = _parse_png_still(data)
        mime = "image/png"
    elif data.startswith(b"\xff\xd8"):
        width, height = _parse_jpeg_baseline(data)
        mime = "image/jpeg"
    else:
        raise ValueError(
            "Unsupported image format: expected still PNG or baseline JPEG"
        )

    if min(width, height) < MIN_SIDE or max(width, height) > MAX_SIDE:
        raise ValueError(
            f"Image dimensions {width}x{height} outside {MIN_SIDE} through {MAX_SIDE} px"
        )
    area = width * height
    if not (MIN_PIXELS <= area <= MAX_PIXELS):
        raise ValueError(
            f"Image pixel area {area} outside {MIN_PIXELS} through {MAX_PIXELS} px"
        )
    return mime, width, height


def encode(
    pixels, *, jpeg: bool = False, quality: int = 90, png_level: int = 1
) -> Image:
    """Encode a 2D/3D uint8 array as still PNG or explicit baseline JPEG inside Jev bounds."""
    if type(quality) is not int or not (1 <= quality <= 100):
        raise ValueError("JPEG quality must be an integer in 1..100")
    if type(png_level) is not int or not (0 <= png_level <= 9):
        raise ValueError("PNG compression level must be an integer in 0..9")
    h, w = pixels.shape[:2]
    if min(w, h) < MIN_SIDE or max(w, h) > MAX_SIDE:
        raise ValueError("Each image side must be 280 through 1568 px")
    if not (MIN_PIXELS <= w * h <= MAX_PIXELS):
        raise ValueError("Image area must be 78,400 through 2,458,624 pixels")
    if jpeg:
        ok, data = cv.imencode(
            ".jpg",
            pixels,
            [
                cv.IMWRITE_JPEG_QUALITY,
                quality,
                cv.IMWRITE_JPEG_PROGRESSIVE,
                0,
            ],
        )
    else:
        ok, data = cv.imencode(
            ".png", pixels, [cv.IMWRITE_PNG_COMPRESSION, png_level]
        )
    if not ok or data.nbytes > MAX_BODY // 2:
        raise ValueError("Cannot encode an image within the 16 MiB limit")
    return Image(data.tobytes(), "image/jpeg" if jpeg else "image/png")


def check_nesting_depth(obj: Any, depth: int = 0) -> None:
    """Enforce Jev's <= 64 container nesting depth limit on state/instructions/criteria."""
    if isinstance(obj, Mapping):
        next_depth = depth + 1
        if next_depth > MAX_NESTING_DEPTH:
            raise ValueError(f"JSON nesting depth exceeds {MAX_NESTING_DEPTH}")
        for v in obj.values():
            check_nesting_depth(v, next_depth)
    elif isinstance(obj, (list, tuple)):
        next_depth = depth + 1
        if next_depth > MAX_NESTING_DEPTH:
            raise ValueError(f"JSON nesting depth exceeds {MAX_NESTING_DEPTH}")
        for item in obj:
            check_nesting_depth(item, next_depth)


def count_asset_references(
    state: Any,
    questions: Mapping[str, Any],
    asset_keys: Sequence[str],
) -> dict[str, int]:
    """Count exact asset placeholder occurrences in JSON string values (never object keys)."""
    counts = dict.fromkeys(asset_keys, 0)
    if not asset_keys:
        return counts
    key_set = set(asset_keys)
    pattern = re.compile(
        "|".join(re.escape(k) for k in sorted(asset_keys, key=len, reverse=True))
    )

    def scan(node: Any) -> None:
        if isinstance(node, str):
            if node in key_set:
                counts[node] += 1
            else:
                for match in pattern.finditer(node):
                    counts[match.group(0)] += 1
        elif isinstance(node, Mapping):
            # Per Jev spec: object keys are never substituted, only values.
            for v in node.values():
                scan(v)
        elif isinstance(node, (list, tuple)):
            for item in node:
                scan(item)

    scan(state)
    for q in questions.values():
        if isinstance(q, Mapping):
            scan(q.get("instructions"))
            scan(q.get("criteria"))
    return counts


def _validate_question_specs(questions: Mapping[str, Any]) -> None:
    if not isinstance(questions, Mapping) or not questions:
        raise ValueError("Request 'questions' must be a non-empty mapping")
    for qid, q in questions.items():
        if not isinstance(qid, str) or not qid:
            raise ValueError("Question ID must be a non-empty string")
        if not isinstance(q, Mapping):
            raise TypeError(f"Question {qid!r} must be a mapping")
        kind = q.get("type")
        if kind == "noul":
            crit = q.get("criteria")
            if crit is not None and (
                not isinstance(crit, Mapping) or (set(crit.keys()) - {"true", "false"})
            ):
                raise ValueError(f"Invalid noul criteria on question {qid!r}")
        elif kind == "choice":
            crit = q.get("criteria")
            if not isinstance(crit, Mapping) or not (
                1 <= len(crit) <= MAX_CHOICE_OPTIONS
            ):
                raise ValueError(
                    f"Choice criteria on question {qid!r} must have 1..{MAX_CHOICE_OPTIONS} options"
                )
            for opt_key in crit:
                if not isinstance(opt_key, str) or not opt_key:
                    raise ValueError(
                        f"Invalid choice option key on question {qid!r}"
                    )
        elif kind == "score":
            crit = q.get("criteria")
            if (
                not isinstance(crit, Sequence)
                or isinstance(crit, (str, bytes))
                or not (1 <= len(crit) <= MAX_SCORE_LEVELS)
            ):
                raise ValueError(
                    f"Score criteria on question {qid!r} must have 1..{MAX_SCORE_LEVELS} levels"
                )
        elif kind == "box":
            if q.get("criteria") is not None:
                raise ValueError(f"Box question {qid!r} must not define criteria")
        else:
            raise ValueError(f"Unsupported Jev question type {kind!r}")


def _prepare_multipart(
    state: Any,
    questions: Mapping[str, Any],
    images: Mapping[str, Image],
    *,
    model: str | None = None,
) -> tuple[list[tuple[str, tuple[str | None, bytes, str]]], dict[str, int]]:
    if not isinstance(images, Mapping):
        raise TypeError("images must be a mapping of reference key -> Image")
    eff_model = MODEL if model is None else model
    keys = list(images.keys())
    _validate_question_specs(questions)

    total_key_bytes = 0
    for name in keys:
        if not isinstance(name, str) or not name.strip() or name == "request":
            raise ValueError("Empty or reserved multipart image name")
        if name.strip() != name or any(c.isspace() for c in name):
            raise ValueError(f"Invalid Jev image reference key: {name!r}")
        kb = len(name.encode("utf-8"))
        if kb > MAX_KEY_BYTES:
            raise ValueError(
                f"Asset reference key exceeds {MAX_KEY_BYTES} UTF-8 bytes"
            )
        total_key_bytes += kb
    if total_key_bytes > MAX_TOTAL_KEY_BYTES:
        raise ValueError("Combined asset reference keys exceed 65,536 UTF-8 bytes")

    if any(a in b for a in keys for b in keys if a != b):
        raise ValueError("Overlapping image references")

    # Per Jev API spec: enforce <= 64 nested levels on state, instructions, and criteria individually.
    check_nesting_depth(state)
    for q in questions.values():
        if isinstance(q, Mapping):
            check_nesting_depth(q.get("instructions"))
            check_nesting_depth(q.get("criteria"))

    assets = {name: {"type": "image", "part": name} for name in keys}
    body = {
        "model": eff_model,
        "state": state,
        "questions": questions,
        "assets": assets,
    }
    payload = json.dumps(body, allow_nan=False, separators=(",", ":")).encode("utf-8")

    ref_counts = count_asset_references(state, questions, keys)
    parts: list[tuple[str, tuple[str | None, bytes, str]]] = [
        ("request", (None, payload, "application/json"))
    ]
    raw_images_bytes = 0
    expanded = len(payload)
    for name, image in images.items():
        if not isinstance(image, Image):
            raise TypeError(f"Asset {name!r} must be an Image instance")
        detected_mime, _, _ = validate_image_bytes(image.data)
        declared_mime = "image/jpeg" if image.mime == "image/jpg" else image.mime
        if declared_mime != detected_mime:
            raise ValueError(
                f"Image MIME {image.mime!r} does not match binary format {detected_mime!r}"
            )
        uses = ref_counts[name]
        if uses < 1:
            raise ValueError("Unused Jev image")
        raw_images_bytes += len(image.data)
        expanded += uses * len(image.data)
        ext = "jpg" if detected_mime == "image/jpeg" else "png"
        parts.append((name, (f"{name}.{ext}", image.data, detected_mime)))

    if raw_images_bytes > MAX_BODY:
        raise ValueError("Combined image payload exceeds 32 MiB")
    if expanded > MAX_BODY:
        raise ValueError("Expanded request exceeds 32 MiB")

    info = {
        "payload_bytes": len(payload),
        "raw_images_bytes": raw_images_bytes,
        "expanded_bytes": expanded,
    }
    return parts, info


def multipart(state, questions, images, *, model: str | None = None):
    """Build validated multipart/form-data parts with ``request`` JSON strictly first."""
    parts, _ = _prepare_multipart(state, questions, images, model=model)
    return parts


def _validate_zstd_window_log(window_log: Any) -> int:
    if type(window_log) is not int or window_log < MIN_ZSTD_WINDOW_LOG:
        raise ValueError(
            f"Invalid zstd window_log: expected int in {MIN_ZSTD_WINDOW_LOG}..{MAX_ZSTD_WINDOW_LOG}"
        )
    if window_log > MAX_ZSTD_WINDOW_LOG:
        raise ValueError(
            f"zstd window_log={window_log} exceeds Jev 8 MiB cap (window_log <= {MAX_ZSTD_WINDOW_LOG})"
        )
    return window_log


def compress_zstd(
    raw: bytes, *, level: int = 3, window_log: int = MAX_ZSTD_WINDOW_LOG
) -> bytes:
    """Compress bytes with zstd while strictly enforcing Jev's <= 8 MiB window cap."""
    wl = _validate_zstd_window_log(window_log)
    if type(level) is not int:
        raise ValueError("Invalid zstd compression level")
    if not ZSTD_AVAILABLE or _zstd is None:
        raise RuntimeError("zstandard package is not installed")
    params = _zstd.ZstdCompressionParameters.from_level(level, window_log=wl)
    return _zstd.ZstdCompressor(compression_params=params).compress(raw)


def compress_body(
    raw_body: bytes,
    mode: str = "none",
    *,
    zstd_level: int = 1,
    gzip_level: int = 1,
    zstd_window_log: int = MAX_ZSTD_WINDOW_LOG,
    auto_min_ratio: float = 0.95,
    auto_min_savings_bytes: int = 512,
) -> tuple[bytes, str | None]:
    """Optionally compress an HTTP request body per Jev 1.14 ``Content-Encoding`` rules.

    Enforces ``MAX_BODY`` (32 MiB) on BOTH decompressed and compressed payloads,
    enforces ``zstd`` window <= 8 MiB, and falls back gracefully if ``zstandard``
    is not installed.
    """
    if mode not in _VALID_COMPRESS_MODES:
        raise ValueError(
            f"Unsupported compression mode {mode!r}; expected one of {sorted(_VALID_COMPRESS_MODES)}"
        )
    if len(raw_body) > MAX_BODY:
        raise ValueError("Multipart body exceeds 32 MiB")
    if mode == "none":
        return raw_body, None

    wl = _validate_zstd_window_log(zstd_window_log)
    if type(gzip_level) is not int or not (0 <= gzip_level <= 9):
        raise ValueError("gzip_level must be an integer in 0..9")

    encoding: str
    if mode == "zstd":
        if ZSTD_AVAILABLE:
            compressed = compress_zstd(raw_body, level=zstd_level, window_log=wl)
            encoding = "zstd"
        else:
            # Graceful fallback when optional zstandard is not installed.
            compressed = gzip.compress(raw_body, compresslevel=gzip_level)
            encoding = "gzip"
    elif mode == "gzip":
        compressed = gzip.compress(raw_body, compresslevel=gzip_level)
        encoding = "gzip"
    else:  # mode == "auto"
        if ZSTD_AVAILABLE:
            compressed = compress_zstd(raw_body, level=zstd_level, window_log=wl)
            encoding = "zstd"
        else:
            compressed = gzip.compress(raw_body, compresslevel=gzip_level)
            encoding = "gzip"
        # Skip compression on incompressible entropy-coded JPEG/PNG multipart bodies.
        saved = len(raw_body) - len(compressed)
        if saved < auto_min_savings_bytes or len(compressed) > len(raw_body) * auto_min_ratio:
            return raw_body, None

    if len(compressed) > MAX_BODY:
        raise ValueError("Compressed body exceeds 32 MiB")
    return compressed, encoding


def parse_retry_after(
    header_value: str | None,
    attempt: int,
    *,
    max_delay: float = MAX_RETRY_DELAY,
    now: float | None = None,
) -> float | None:
    """Parse numeric or RFC 7231 HTTP-date ``Retry-After`` header with finite safety cap.

    Returns a non-negative delay in seconds (<= max_delay), or None if the server
    requested an invalid or excessive delay so the caller stops retrying cleanly.
    """
    fallback = 0.5 * (2**attempt)
    raw = (header_value or "").strip()
    if not raw:
        return fallback if math.isfinite(fallback) and fallback <= max_delay else None

    # 1. Numeric delay (ASCII-only; explicit rejection of negative / NaN / Inf).
    delay: float | None = None
    if raw.isascii():
        try:
            delay = float(raw)
        except ValueError:
            delay = None

    if delay is not None:
        if not math.isfinite(delay) or delay < 0.0 or delay > max_delay:
            return None
        return delay

    # 2. RFC 7231 HTTP-date (e.g. "Wed, 21 Oct 2026 07:28:00 GMT").
    try:
        dt = parsedate_to_datetime(raw)
        if dt is not None:
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=_UTC)
            ref_ts = time.time() if now is None else float(now)
            delta = dt.timestamp() - ref_ts
            if not math.isfinite(delta) or delta > max_delay:
                return None
            return max(0.0, delta)
    except (TypeError, ValueError, OverflowError):
        pass

    # Unrecognized non-numeric, non-date header: fall back to capped exponential backoff.
    return fallback if math.isfinite(fallback) and fallback <= max_delay else None


def probability(value) -> float:
    if type(value) not in (float, int) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("Invalid probability in Jev response")
    return float(value)


def validate_answers(answers, questions) -> None:
    """Validate all four Jev 1.14 answer primitives: ``noul``, ``choice``, ``score``, ``box``."""
    for name, question in questions.items():
        answer = answers[name]
        kind = question["type"]
        if answer.get("type", kind) != kind:
            raise ValueError("Unexpected Jev answer type")
        if kind == "noul":
            probability(answer["noul"])
        elif kind == "choice":
            if answer["choice"] not in question["criteria"]:
                raise ValueError("Unknown Jev choice")
            if answer.get("confidence") is not None:
                probability(answer["confidence"])
            probs = answer.get("probabilities")
            if probs is not None:
                if not isinstance(probs, Mapping):
                    raise ValueError("Invalid choice probabilities in Jev response")
                for opt, p in probs.items():
                    if opt not in question["criteria"]:
                        raise ValueError("Unknown Jev choice probability key")
                    probability(p)
        elif kind == "score":
            val = answer["score"]
            if type(val) not in (float, int) or not math.isfinite(val):
                raise ValueError("Invalid score value in Jev response")
            criteria = question.get("criteria")
            if criteria is None:
                max_level = MAX_SCORE_LEVELS - 1
            elif (
                isinstance(criteria, Sequence)
                and not isinstance(criteria, (str, bytes))
                and 1 <= len(criteria) <= MAX_SCORE_LEVELS
            ):
                max_level = len(criteria) - 1
            else:
                raise ValueError("Invalid score criteria in Jev question")
            if not (0.0 <= float(val) <= float(max_level)):
                raise ValueError("Out-of-range score in Jev response")
            if answer.get("confidence") is not None:
                probability(answer["confidence"])
            probs = answer.get("probabilities")
            if probs is not None:
                if not isinstance(probs, Mapping):
                    raise ValueError("Invalid score probabilities in Jev response")
                valid_keys = {str(i) for i in range(max_level + 1)} | set(
                    range(max_level + 1)
                )
                for lvl, p in probs.items():
                    if isinstance(lvl, bool) or lvl not in valid_keys:
                        raise ValueError("Unknown Jev score probability level")
                    probability(p)
        elif kind == "box":
            x, y, r, b = [
                probability(answer["box"][edge])
                for edge in ("left", "top", "right", "bottom")
            ]
            if r < x or b < y:
                raise ValueError("Inverted or empty Jev box")
            if answer.get("confidence") is not None:
                probability(answer["confidence"])
        else:
            raise ValueError(f"Unsupported Jev question type {kind!r}")


def _validate_timeout(timeout: Any) -> tuple[float, float]:
    """Validate explicit finite positive (connect, read) timeout 2-tuple."""
    if not isinstance(timeout, tuple) or len(timeout) != 2:
        raise ValueError(
            "timeout must be a 2-tuple of finite positive (connect, read) seconds"
        )
    connect_t, read_t = timeout
    if (
        type(connect_t) not in (int, float)
        or type(read_t) not in (int, float)
        or not math.isfinite(connect_t)
        or not math.isfinite(read_t)
        or connect_t <= 0
        or read_t <= 0
    ):
        raise ValueError("timeout values must be finite positive numbers")
    return (float(connect_t), float(read_t))


def _validate_api_key(key: str) -> None:
    if (
        not isinstance(key, str)
        or not key
        or not key.isascii()
        or not key.isprintable()
        or len(key.split()) != 1
    ):
        raise ValueError("Expected a single TypeSafe API key")


def _extract_usage(data: Mapping[str, Any]) -> tuple[int | None, int | None]:
    raw_usage = data.get("usage")
    if raw_usage is None:
        return None, None
    if not isinstance(raw_usage, Mapping):
        raise TypeError("Invalid Jev usage")
    in_tok = raw_usage.get("input_tokens")
    if in_tok is not None and (type(in_tok) is not int or in_tok < 0):
        raise ValueError("Invalid Jev usage")
    out_tok = raw_usage.get("output_tokens")
    if out_tok is not None and (type(out_tok) is not int or out_tok < 0):
        raise ValueError("Invalid Jev usage")
    return in_tok, out_tok


class Jev:
    """Thread-safe pooled multipart Jev 1.14 client. Metrics cover every attempt."""

    def __init__(
        self,
        key: str,
        *,
        endpoint: str | None = None,
        model: str | None = None,
        compress: str = "none",
        pool_connections: int = 32,
        pool_maxsize: int = 32,
        timeout: tuple[float, float] = DEFAULT_TIMEOUT,
        max_retries: int = 2,
        long_context: bool = False,
        zstd_level: int = 1,
        gzip_level: int = 1,
        zstd_window_log: int = MAX_ZSTD_WINDOW_LOG,
        cancel_event: threading.Event | None = None,
    ) -> None:
        _validate_api_key(key)
        if compress not in _VALID_COMPRESS_MODES:
            raise ValueError(f"Unsupported compression mode {compress!r}")
        if type(pool_connections) is not int or pool_connections < 1:
            raise ValueError("pool_connections must be a positive integer")
        if type(pool_maxsize) is not int or pool_maxsize < 1:
            raise ValueError("pool_maxsize must be a positive integer")
        if type(max_retries) is not int or max_retries < 0:
            raise ValueError("max_retries must be a non-negative integer")
        if type(zstd_level) is not int:
            raise ValueError("zstd_level must be an integer")
        if type(gzip_level) is not int or not (0 <= gzip_level <= 9):
            raise ValueError("gzip_level must be an integer in 0..9")
        validated_wl = _validate_zstd_window_log(zstd_window_log)
        validated_timeout = _validate_timeout(timeout)

        self._key = key
        self._endpoint = endpoint
        self._model = model
        self._compress = compress
        self._pool_connections = pool_connections
        self._pool_maxsize = pool_maxsize
        self._timeout = validated_timeout
        self._max_retries = max_retries
        self._long_context = bool(long_context)
        self._zstd_level = zstd_level
        self._gzip_level = gzip_level
        self._zstd_window_log = validated_wl
        self._cancel_event = cancel_event

        self._lock = Lock()
        self._closed = False
        self._local = threading.local()
        # Share ONE thread-safe urllib3 pool (HTTPAdapter) across thread-local Sessions so
        # keep-alive sockets survive fresh ThreadPoolExecutor waves with zero pool evictions.
        self._adapter = HTTPAdapter(
            pool_connections=self._pool_connections,
            pool_maxsize=self._pool_maxsize,
        )
        self._sessions: weakref.WeakSet[requests.Session] = weakref.WeakSet()

        self.requests = 0
        self.upload_bytes = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.retries = 0
        self.expanded_bytes_max = 0
        self.wire_violations = 0
        self.transport = "multipart"
        self._cost_usd = 0.0
        self._missing_usage = False
        self._missing_output_usage = False

    def _session(self) -> requests.Session:
        with self._lock:
            if self._closed:
                raise RuntimeError("Jev client is closed")
            local = self._local
            sess = getattr(local, "session", None)
            if sess is None:
                sess = requests.Session()
                sess.mount("https://", self._adapter)
                sess.mount("http://", self._adapter)
                local.session = sess
                self._sessions.add(sess)
            return sess

    def close(self) -> None:
        """Close the shared connection pool and release thread-local HTTP sessions."""
        with self._lock:
            self._closed = True
            self._local = threading.local()
            self._sessions.clear()
        with contextlib.suppress(OSError, requests.RequestException):
            self._adapter.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    @property
    def cost_usd_est(self) -> float | None:
        with self._lock:
            if self._missing_usage:
                return None
            return round(self._cost_usd, 10)

    @property
    def base64_equiv_bytes(self) -> int:
        with self._lock:
            up = self.upload_bytes
        return 4 * math.ceil(up / 3) if up > 0 else 0

    @property
    def bytes_saved_vs_base64(self) -> int:
        with self._lock:
            up = self.upload_bytes
        b64_eq = 4 * math.ceil(up / 3) if up > 0 else 0
        return b64_eq - up

    def metrics(self, *, detailed: bool = False) -> dict[str, Any]:
        """Return request telemetry.

        ``detailed=False`` (default) preserves the exact 4-key contract
        (``requests``, ``retries``, ``upload_bytes``, ``input_tokens``).
        ``detailed=True`` adds ``output_tokens``, ``cost_usd_est``,
        ``base64_equiv_bytes``, ``bytes_saved_vs_base64``,
        ``expanded_bytes_max``, ``transport``, ``compression``, and
        ``wire_violations``.
        """
        with self._lock:
            base: dict[str, Any] = {
                "requests": self.requests,
                "retries": self.retries,
                "upload_bytes": self.upload_bytes,
                "input_tokens": None if self._missing_usage else self.input_tokens,
            }
            if not detailed:
                return base
            up = self.upload_bytes
            b64_eq = 4 * math.ceil(up / 3) if up > 0 else 0
            base.update(
                output_tokens=(
                    None if self._missing_output_usage else self.output_tokens
                ),
                cost_usd_est=(
                    None if self._missing_usage else round(self._cost_usd, 10)
                ),
                base64_equiv_bytes=b64_eq,
                bytes_saved_vs_base64=b64_eq - up,
                expanded_bytes_max=self.expanded_bytes_max,
                transport=self.transport,
                compression=self._compress,
                wire_violations=self.wire_violations,
            )
            return base

    def detailed_metrics(self) -> dict[str, Any]:
        """Return full wire + token + cost telemetry dictionary."""
        return self.metrics(detailed=True)

    def _check_cancelled(self) -> None:
        if self._cancel_event is not None and self._cancel_event.is_set():
            raise SearchCancelledError("Search cancelled")

    def ask(
        self,
        state: Any,
        questions: Mapping[str, Any],
        images: Mapping[str, Image],
        *,
        model: str | None = None,
        long_context: bool | None = None,
    ) -> dict[str, Any]:
        self._check_cancelled()
        eff_model = model or self._model or MODEL
        eff_endpoint = ENDPOINT if self._endpoint is None else self._endpoint
        eff_long = self._long_context if long_context is None else bool(long_context)
        try:
            parts, info = _prepare_multipart(state, questions, images, model=eff_model)
        except (TypeError, ValueError):
            with self._lock:
                self.wire_violations += 1
            raise

        headers: dict[str, str] = {
            "Authorization": f"Bearer {self._key}",
            "TypeSafe-Danger-Zone-Images": "true",
        }
        if eff_long:
            headers["TypeSafe-Danger-Zone-Long-Context"] = "true"

        request = requests.Request(
            "POST", eff_endpoint, headers=headers, files=parts
        ).prepare()
        raw_body = (
            request.body
            if isinstance(request.body, bytes)
            else (request.body or "").encode("utf-8")
        )
        try:
            wire_body, encoding = compress_body(
                raw_body,
                self._compress,
                zstd_level=self._zstd_level,
                gzip_level=self._gzip_level,
                zstd_window_log=self._zstd_window_log,
            )
        except ValueError:
            with self._lock:
                self.wire_violations += 1
            raise

        if encoding is not None:
            request.body = wire_body
            request.headers["Content-Encoding"] = encoding
            request.headers["Content-Length"] = str(len(wire_body))

        wire_len = len(wire_body)
        if wire_len > MAX_BODY:
            with self._lock:
                self.wire_violations += 1
            raise ValueError("Multipart body exceeds 32 MiB")

        session = self._session()
        resp = None
        total_attempts = self._max_retries + 1
        for attempt in range(total_attempts):
            self._check_cancelled()
            with self._lock:
                self._check_cancelled()
            self._check_cancelled()
            try:
                resp = session.send(request, allow_redirects=False, timeout=self._timeout)
            finally:
                with self._lock:
                    self.requests += 1
                    self.upload_bytes += wire_len
                    self.retries += int(attempt > 0)
                    self.expanded_bytes_max = max(
                        self.expanded_bytes_max, info["expanded_bytes"]
                    )
            if resp.status_code not in (429, 529) or attempt == total_attempts - 1:
                break
            delay = parse_retry_after(
                resp.headers.get("Retry-After"), attempt, max_delay=MAX_RETRY_DELAY
            )
            resp.close()
            if delay is None:
                break
            if self._cancel_event is not None:
                if self._cancel_event.wait(delay):
                    raise SearchCancelledError("Search cancelled")
            else:
                time.sleep(delay)
            self._check_cancelled()

        if resp is None:
            raise RuntimeError("No HTTP response received")
        try:
            if resp.status_code != 200:
                raise requests.HTTPError(f"Jev returned HTTP {resp.status_code}")

            try:
                data = resp.json()
                validate_answers(data["answers"], questions)
                in_tok, out_tok = _extract_usage(data)
            except (KeyError, TypeError, AttributeError, requests.JSONDecodeError):
                raise ValueError("Malformed Jev response") from None
        finally:
            resp.close()

        with self._lock:
            self._missing_usage |= in_tok is None
            if in_tok is not None:
                self.input_tokens += in_tok
                rate = price_per_1m_input_tokens(model=eff_model)
                self._cost_usd += float(in_tok) * rate / 1_000_000.0
            if out_tok is None:
                self._missing_output_usage = True
            else:
                self.output_tokens += out_tok
        return data


class TypeSafeSDKAdapter:
    """Optional thin adapter exposing the ``Jev`` interface over ``typesafe-sdk``.

    Keeps ``typesafe-sdk`` strictly optional (zero impact on ``requirements.txt``):
    install ``pip install "typesafe-sdk[zstd]>=0.7.5"`` only if you want to switch
    backends via ``make_client(key, backend="sdk")``.
    """

    def __init__(
        self,
        key: str,
        *,
        model: str | None = None,
        timeout: float | tuple[float, float] = DEFAULT_TIMEOUT,
        max_retries: int = 2,
        cancel_event: threading.Event | None = None,
    ) -> None:
        _validate_api_key(key)
        if isinstance(timeout, tuple):
            _, sdk_timeout = _validate_timeout(timeout)
        elif (
            type(timeout) in (int, float) and math.isfinite(timeout) and timeout > 0
        ):
            sdk_timeout = float(timeout)
        else:
            raise ValueError(
                "timeout must be a finite positive number or (connect, read) 2-tuple"
            )
        if type(max_retries) is not int or max_retries < 0:
            raise ValueError("max_retries must be a non-negative integer")
        try:
            from typesafe_sdk import Image as SDKImage  # type: ignore[import-not-found]
            from typesafe_sdk import RetryPolicy, TypeSafeClient
        except ImportError as exc:
            raise ImportError(
                "Optional 'typesafe-sdk' is not installed. Use default Jev() client or install 'typesafe-sdk[zstd]>=0.7.5'."
            ) from exc

        self._sdk_image_cls = SDKImage
        self._model = model
        self._cancel_event = cancel_event
        eff_model = MODEL if model is None else model
        self._client = TypeSafeClient(
            api_key=key,
            model=eff_model,
            headers={"TypeSafe-Danger-Zone-Images": "true"},
            retry=RetryPolicy(max_retries=max_retries),
            timeout=sdk_timeout,
        )
        self._lock = Lock()
        self._closed = False
        self.requests = 0
        self.retries = 0
        self.upload_bytes = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.expanded_bytes_max = 0
        self.wire_violations = 0
        self.transport = "multipart"
        self._cost_usd = 0.0
        self._missing_usage = False
        self._missing_output_usage = False

    def ask(
        self,
        state: Any,
        questions: Mapping[str, Any],
        images: Mapping[str, Image],
        *,
        model: str | None = None,
    ) -> dict[str, Any]:
        if self._cancel_event is not None and self._cancel_event.is_set():
            raise SearchCancelledError("Search cancelled")
        with self._lock:
            if self._cancel_event is not None and self._cancel_event.is_set():
                raise SearchCancelledError("Search cancelled")
            if self._closed:
                raise RuntimeError("TypeSafeSDKAdapter client is closed")
        eff_model = model or self._model or MODEL
        try:
            _, info = _prepare_multipart(state, questions, images, model=eff_model)
        except (TypeError, ValueError):
            with self._lock:
                self.wire_violations += 1
            raise
        sdk_assets = {k: self._sdk_image_cls(img.data) for k, img in images.items()}
        if self._cancel_event is not None and self._cancel_event.is_set():
            raise SearchCancelledError("Search cancelled")
        res = self._client.system_one(
            state=state,
            questions=dict(questions),
            assets=sdk_assets,
            model=eff_model,
        )
        data = res.model_dump() if hasattr(res, "model_dump") else dict(res)
        validate_answers(data["answers"], questions)
        in_tok, out_tok = _extract_usage(data)
        wire_est = info["payload_bytes"] + info["raw_images_bytes"]
        with self._lock:
            self.requests += 1
            self.upload_bytes += wire_est
            self.expanded_bytes_max = max(
                self.expanded_bytes_max, info["expanded_bytes"]
            )
            self._missing_usage |= in_tok is None
            if in_tok is not None:
                self.input_tokens += in_tok
                rate = price_per_1m_input_tokens(model=eff_model)
                self._cost_usd += float(in_tok) * rate / 1_000_000.0
            if out_tok is None:
                self._missing_output_usage = True
            else:
                self.output_tokens += out_tok
        return data

    def metrics(self, *, detailed: bool = False) -> dict[str, Any]:
        with self._lock:
            base: dict[str, Any] = {
                "requests": self.requests,
                "retries": self.retries,
                "upload_bytes": self.upload_bytes,
                "input_tokens": None if self._missing_usage else self.input_tokens,
            }
            if not detailed:
                return base
            b64_eq = (
                4 * math.ceil(self.upload_bytes / 3) if self.upload_bytes > 0 else 0
            )
            base.update(
                output_tokens=(
                    None if self._missing_output_usage else self.output_tokens
                ),
                cost_usd_est=(
                    None if self._missing_usage else round(self._cost_usd, 10)
                ),
                base64_equiv_bytes=b64_eq,
                bytes_saved_vs_base64=b64_eq - self.upload_bytes,
                expanded_bytes_max=self.expanded_bytes_max,
                transport=self.transport,
                compression="sdk",
                wire_violations=self.wire_violations,
            )
            return base

    def detailed_metrics(self) -> dict[str, Any]:
        return self.metrics(detailed=True)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._client.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def make_client(key: str, *, backend: str = "requests", **kwargs: Any) -> Any:
    """Factory returning the pooled ``Jev`` client or optional ``TypeSafeSDKAdapter``."""
    if backend == "requests":
        return Jev(key, **kwargs)
    if backend == "sdk":
        return TypeSafeSDKAdapter(key, **kwargs)
    raise ValueError(
        f"Unsupported backend {backend!r}; expected 'requests' or 'sdk'"
    )
