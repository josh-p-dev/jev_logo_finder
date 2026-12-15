"""Shared image decoding for search and replay."""

from pathlib import Path

import cv2 as cv
import numpy as np


def read_image(path):
    # Keep OpenCV's upright, 8-bit color decode for JPEGs. PNG logos can
    # encode the entire silhouette in alpha, even when the RGB plane is flat.
    png = Path(path).suffix.lower() == ".png"
    image = cv.imread(str(path), cv.IMREAD_UNCHANGED if png else cv.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Can't read {path}")
    if image.dtype == np.uint16:
        image = (image >> 8).astype(np.uint8)
    if image.ndim == 2:
        return cv.cvtColor(image, cv.COLOR_GRAY2BGR)
    if image.shape[2] == 3:
        return image
    color, alpha = image[:, :, :3], image[:, :, 3]
    if alpha.min() == 255:
        return color.copy()
    # Choose the more contrasting matte. Transparent pixel colors are arbitrary.
    gray = cv.cvtColor(color, cv.COLOR_BGR2GRAY)
    weight = alpha.astype(np.uint16)
    dark = (weight * gray).sum() < 128 * weight.sum()
    matte = 255 if dark else 0
    opacity = weight[:, :, None]
    return ((color * opacity + matte * (255 - opacity) + 127) // 255).astype(np.uint8)
