"""Shared image decoding for search and replay."""

import io
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image, ImageOps

_ALPHA_SUFFIXES = frozenset({".png", ".webp", ".tif", ".tiff", ".gif"})
_ALPHA_SIGNATURES = (
    b"\x89PNG\r\n\x1a\n",
    b"GIF87a",
    b"GIF89a",
    b"II*\x00",
    b"MM\x00*",
    b"II+\x00",
    b"MM\x00+",
)


def _has_alpha_signature(raw: bytes) -> bool:
    return raw.startswith(_ALPHA_SIGNATURES) or (
        len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP"
    )


def decode_image_bytes(raw: bytes, *, suffix: str = "") -> np.ndarray:
    """Decode raw image bytes to upright 8-bit BGR with contrasting alpha matting."""
    if not raw:
        raise ValueError("Can't decode empty image bytes")
    ext = suffix.lower()
    # Route alpha-capable formats (PNG/WebP/TIFF/GIF by signature or suffix)
    # through PIL; keep OpenCV's upright 8-bit decode for JPEG/Netpbm/etc.
    if not _has_alpha_signature(raw) and ext not in _ALPHA_SUFFIXES:
        image = cv.imdecode(np.frombuffer(raw, np.uint8), cv.IMREAD_COLOR)
        if image is not None:
            return image
    try:
        return read_pil_bgr(io.BytesIO(raw))
    except Image.UnidentifiedImageError as exc:
        raise ValueError("Can't decode image bytes") from exc


def read_image(path):
    src = Path(path)
    raw = src.read_bytes()
    try:
        return decode_image_bytes(raw, suffix=src.suffix)
    except ValueError as exc:
        raise ValueError(f"Can't read {path}") from exc


def read_pil_bgr(path_or_stream):
    """Decode upright BGR pixels, compositing transparency on a contrasting matte."""
    # OpenCV's unchanged mode preserves alpha but skips EXIF orientation.
    with Image.open(path_or_stream) as source:
        source_has_trns = "transparency" in source.info
        upright = ImageOps.exif_transpose(source)
        if upright.mode.startswith("I;16") or upright.mode == "I":
            gray = np.clip(np.asarray(upright) >> 8, 0, 255).astype(np.uint8)
            return cv.cvtColor(gray, cv.COLOR_GRAY2BGR)
        has_trns = source_has_trns or ("transparency" in upright.info)
        if not has_trns:
            if upright.mode == "RGB":
                return cv.cvtColor(np.asarray(upright), cv.COLOR_RGB2BGR)
            if upright.mode == "L":
                return cv.cvtColor(np.asarray(upright), cv.COLOR_GRAY2BGR)
            if upright.mode == "P" and "A" not in (
                upright.palette.mode if upright.palette is not None else ""
            ):
                return cv.cvtColor(
                    np.asarray(upright.convert("RGB")), cv.COLOR_RGB2BGR
                )
        rgba = np.asarray(upright.convert("RGBA"))
    color, alpha = cv.cvtColor(rgba, cv.COLOR_RGBA2BGR), rgba[:, :, 3]
    if alpha.min() == 255:
        return color
    # Choose the more contrasting matte. Transparent pixel colors are arbitrary.
    gray = cv.cvtColor(color, cv.COLOR_BGR2GRAY)
    weight = alpha.astype(np.uint16)
    dark = (weight * gray).sum() < 128 * weight.sum()
    matte = 255 if dark else 0
    opacity = weight[:, :, None]
    return ((color * opacity + matte * (255 - opacity) + 127) // 255).astype(np.uint8)
