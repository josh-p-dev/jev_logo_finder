"""Dense retrieval for touching or disconnected icons."""

from concurrent.futures import ThreadPoolExecutor

import cv2 as cv
import numpy as np


def ink_layers(image):
    """Separate mixed inks by whitening color differences and projecting out
    each dominant direction. Skip single-color boards entirely."""
    sample = (
        cv.resize(image, (72, 72), interpolation=cv.INTER_NEAREST)
        .reshape(-1, 3)
        .astype(np.float32)
    )
    background = np.median(sample, axis=0)
    sample -= background
    values, vectors = np.linalg.eigh(sample.T @ sample)
    keep = values > 0.01 * values[-1]
    if keep.sum() < 2:
        return
    whiten = vectors[:, keep] / np.sqrt(values[keep])
    residual = sample @ whiten
    for _ in range(residual.shape[1]):
        direction = residual[np.argmax(np.linalg.norm(residual, axis=1))]
        length = np.linalg.norm(direction)
        if length < 1e-6:
            return
        direction = direction / length
        weights = whiten @ direction
        gain = 255 / max(1e-6, (sample @ weights).max())
        transform = np.r_[weights, -background @ weights][None, :] * gain
        yield cv.transform(image, transform)
        residual -= (residual @ direction)[:, None] * direction


def glyph_sizes(mask):
    """Measure foreground components, skipping holes and enclosing frames."""
    contours, tree = cv.findContours(mask, cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE)
    if tree is None:
        return []
    # The tree visits parents first. Each level alternates ink and background.
    # A hole alone leaves its glyph intact. An island inside a hole makes
    # the enclosing foreground contour a container for scale estimation.
    parents = tree[0, :, 3].tolist()
    foreground, frames = [], set()
    for parent in parents:
        foreground.append(parent == -1 or not foreground[parent])
        if parent != -1 and foreground[-1]:
            frames.add(parents[parent])
    sizes = []
    for i, contour in enumerate(contours):
        if foreground[i] and i not in frames:
            _, _, w, h = cv.boundingRect(contour)
            if min(w, h) >= 3:
                sizes.append(max(w, h))
    return sizes


def windows(ink, ref, sizes=None, limit=4, workers=4):
    """Search light-on-dark 8-bit board ink for an upright, tightly cropped glyph.

    Pass existing contour longest sides in sizes to skip scale estimation.
    The output is a ranked list of (NCC score, (left, top, width, height)).
    """
    H, W = ink.shape
    if min(H, W, *ref.shape) < 3 or not np.ptp(ref) or limit < 1:
        return []
    if sizes is None:
        _, mask = cv.threshold(ink, 0, 255, cv.THRESH_OTSU)
        sizes = glyph_sizes(mask)
    typical = np.median(sizes) if len(sizes) else min(H, W) ** 0.5
    step = max(1, min(int(np.ceil(typical / 10)), min(H, W) // 4))
    shape = np.array(ref.shape[::-1]) / max(ref.shape)

    def template(size):
        wh = tuple(max(1, round(v * size)) for v in shape)
        return cv.resize(ref, wh, interpolation=cv.INTER_AREA)

    def scaled(d):
        return cv.resize(ink, None, fx=1 / d, fy=1 / d, interpolation=cv.INTER_AREA)

    board = scaled(step)
    fine_step = max(1, step // 2)
    fine = scaled(fine_step) if step > 1 else board

    def scan(n):
        small = n < 6
        source, stride = (fine, fine_step) if small else (board, step)
        tpl = template(n * step / stride)
        h, w = tpl.shape
        if (
            min(h, w) < 3
            or h > source.shape[0]
            or w > source.shape[1]
            or not np.ptp(tpl)
        ):
            return []
        heat = cv.matchTemplate(source, tpl, cv.TM_CCOEFF_NORMED)
        hits = []
        for _ in range(limit):
            _, score, _, (x, y) = cv.minMaxLoc(heat)
            if score <= 0:
                break
            hits.append((n, x * stride, y * stride))
            heat[
                max(0, y - h // 2) : y + h // 2 + 1, max(0, x - w // 2) : x + w // 2 + 1
            ] = 0
        return hits

    # Search the whole board coarsely, then only small neighborhoods at full resolution.
    with ThreadPoolExecutor(workers) as pool:
        peaks = [p for group in pool.map(scan, range(4, 25)) for p in group]
    templates, refined = {}, []
    for n, x, y in peaks:
        x0, y0 = max(0, x - step), max(0, y - step)
        best = 0
        for size in range(n * step - step // 2, n * step + step // 2 + 1):
            if size not in templates:
                templates[size] = template(size)
            tpl = templates[size]
            h, w = tpl.shape
            if min(w, h) < 3 or not np.ptp(tpl):
                continue
            patch = ink[y0 : y + h + step, x0 : x + w + step]
            if patch.shape[0] < h or patch.shape[1] < w:
                continue
            _, score, _, (u, v) = cv.minMaxLoc(
                cv.matchTemplate(patch, tpl, cv.TM_CCOEFF_NORMED)
            )
            if score > best:
                best, box = score, (x0 + u, y0 + v, w, h)
        if best:
            refined.append((best, box))
    chosen = []
    for score, (x, y, w, h) in sorted(refined, reverse=True):
        if all(
            abs(x + w / 2 - a - c / 2) > max(w, c) / 3
            or abs(y + h / 2 - b - d / 2) > max(h, d) / 3
            for _, (a, b, c, d) in chosen
        ):
            chosen.append((score, (x, y, w, h)))
        if len(chosen) == limit:
            break
    return chosen
