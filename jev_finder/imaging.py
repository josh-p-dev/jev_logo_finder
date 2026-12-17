"""Shared image decoding for search and replay."""

from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image, ImageOps


def read_image(path):
    # Keep OpenCV's upright, 8-bit color decode for JPEGs. PNG logos can
    # encode the entire silhouette in alpha, even when the RGB plane is flat.
    if Path(path).suffix.lower() != ".png":
        image = cv.imread(str(path), cv.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Can't read {path}")
        return image
    return read_pil_bgr(path)


def read_pil_bgr(path_or_stream):
    """Decode upright BGR pixels, compositing transparency on a contrasting matte."""
    # OpenCV's unchanged mode preserves alpha but skips EXIF orientation.
    with Image.open(path_or_stream) as source:
        upright = ImageOps.exif_transpose(source)
        if upright.mode.startswith("I;16"):
            gray = (np.asarray(upright) >> 8).astype(np.uint8)
            return cv.cvtColor(gray, cv.COLOR_GRAY2BGR)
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
