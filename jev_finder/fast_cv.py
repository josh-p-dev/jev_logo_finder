"""High-throughput deterministic local CV frontend for the TypeSafe Jev logo finder.

Drop-in accelerated equivalents of ``finder.py`` and ``windows.py`` local CV
stages (``foreground``, ``crop``, ``fit``, ``correlations``, ``shortlist``,
``tile``, ``make_tiles``, ``proposals``, ``ink_layers``, ``windows``), plus
principled arbitrary-angle rotation invariance (``any_angle=True`` /
``rotation_mode="any"``) with continuous angle estimation and canonical
de-rotation prior to Jev adjudication.

Dependencies: standard library, ``numpy``, and ``cv2`` only (matches
``requirements.txt``). Zero hardcoded colors, coordinates, scales, or fixture
assumptions.
"""

from __future__ import annotations

import atexit
import math
import threading
from concurrent.futures import ThreadPoolExecutor

import cv2 as cv
import numpy as np

from jev_finder import jev_fast

_ARANGE256 = np.arange(256, dtype=np.int16)
_BINS256 = np.arange(256, dtype=np.float64)
_LARGE_PIXELS = 600_000
_PARALLEL_FG_PIXELS = 200_000
_INTEGRAL_MAX_PIXELS = 45_000_000
_PRESCREEN_GRID = 8
_ECC_MAX_CORNER_SHIFT = 4.0
_CROWDED_TIE_BAND = 2.0 / 36.0
_STAGE2_CROWDED_BAND = 0.12

# Shared worker pool for GIL-free OpenCV C++ ops (split/LUT/max/threshold,
# integral || CCL overlap, multi-scale matchTemplate).
_POOL: ThreadPoolExecutor | None = None
_POOL_LOCK = threading.Lock()


def _get_pool() -> ThreadPoolExecutor:
    global _POOL
    pool = _POOL
    if pool is None:
        with _POOL_LOCK:
            if _POOL is None:
                _POOL = ThreadPoolExecutor(max_workers=4)
                atexit.register(_POOL.shutdown, wait=False)
            pool = _POOL
    return pool


def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    x, y, w, h = a
    u, v, s, t = b
    overlap = max(0, min(x + w, u + s) - max(x, u)) * max(
        0, min(y + h, v + t) - max(y, v)
    )
    denom = w * h + s * t - overlap
    return overlap / denom if denom > 0 else 0.0


def nms_xywh(
    boxes: list[tuple[float, float, float, float]] | np.ndarray,
    scores: list[float] | np.ndarray,
    *,
    iou_threshold: float = 0.5,
    max_keep: int = 0,
) -> list[int]:
    """Score-sorted greedy IoU non-maximum suppression over `(x, y, w, h)` boxes.

    Uses the native Rust kernel when `jev_fast` is available, with an exact
    pure-Python fallback otherwise.
    """
    n = len(scores)
    if n == 0:
        return []
    if jev_fast.available():
        kept = jev_fast.nms_xywh(
            boxes,
            scores,
            iou_threshold=iou_threshold,
            max_keep=max_keep,
        )
        if kept is not None:
            return [int(i) for i in kept.tolist()]

    scores_f = [float(s) for s in scores]
    boxes_t = [
        (float(b[0]), float(b[1]), max(0.0, float(b[2])), max(0.0, float(b[3])))
        for b in boxes
    ]
    order = sorted(
        range(n),
        key=lambda i: (math.isnan(scores_f[i]), -scores_f[i] if not math.isnan(scores_f[i]) else 0.0, i),
    )
    cap = n if max_keep <= 0 else min(n, int(max_keep))
    kept_idx: list[int] = []
    kept_boxes: list[tuple[float, float, float, float, float]] = []
    for idx in order:
        x0, y0, w, h = boxes_t[idx]
        x1, y1 = x0 + w, y0 + h
        area = w * h
        suppressed = False
        for kx0, ky0, kx1, ky1, karea in kept_boxes:
            if x0 >= kx1 or kx0 >= x1 or y0 >= ky1 or ky0 >= y1:
                continue
            inter = (min(x1, kx1) - max(x0, kx0)) * (min(y1, ky1) - max(y0, ky0))
            denom = area + karea - inter
            if denom > 0.0 and (inter / denom) > iou_threshold:
                suppressed = True
                break
        if not suppressed:
            kept_idx.append(idx)
            kept_boxes.append((x0, y0, x1, y1, area))
            if len(kept_idx) >= cap:
                break
    return kept_idx


def ink_layers_bgr(
    image: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract `(chroma, dark_ink, bright_ink)` uint8 maps from a BGR24 image.

    Uses the single-pass native Rust kernel when `jev_fast` is available, with an
    exact pure-NumPy fallback otherwise.
    """
    arr = np.ascontiguousarray(image, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
        raise ValueError(f"Expected non-empty (H, W, 3) BGR uint8 image, got {arr.shape}")
    if jev_fast.available():
        rust_out = jev_fast.ink_layers_bgr(arr)
        if rust_out is not None:
            return rust_out
    cmax = arr.max(axis=2)
    cmin = arr.min(axis=2)
    chroma = (cmax - cmin).astype(np.uint8)
    b = arr[:, :, 0].astype(np.uint32)
    g = arr[:, :, 1].astype(np.uint32)
    r = arr[:, :, 2].astype(np.uint32)
    bright_ink = ((29 * b + 150 * g + 77 * r + 128) >> 8).astype(np.uint8)
    dark_ink = (255 - bright_ink).astype(np.uint8)
    return chroma, dark_ink, bright_ink


def _otsu_noise_from_ink(ink_sub: np.ndarray) -> tuple[int, float, float]:
    """Compute exact Otsu threshold, background noise mean, and fg fraction from one 256-bin histogram."""
    hist = cv.calcHist([ink_sub], [0], None, [256], [0, 256]).ravel().astype(np.float64)
    total = float(hist.sum())
    if total <= 0.0:
        return 0, 0.0, 0.0
    w0 = np.cumsum(hist)
    w1 = total - w0
    m0 = np.cumsum(hist * _BINS256)
    total_m = m0[-1]
    denom = w0 * w1
    valid = denom > 0.0
    if not np.any(valid):
        return 0, float(total_m / total), 0.0
    num = total_m * w0 - total * m0
    between = np.where(valid, (num * num) / np.where(valid, denom, 1.0), -1.0)
    cut = int(np.argmax(between))
    bg_cnt = w0[cut]
    noise = float(m0[cut] / bg_cnt) if bg_cnt > 0.0 else 0.0
    fg_frac = (total - bg_cnt) / total
    return cut, noise, fg_frac


def _local_background_foreground(
    image: np.ndarray,
    *,
    want_half: bool = False,
    skip_full_mask: bool = False,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None, int]:
    """Smooth local background subtraction for heavy bokeh or multi-stop gradient boards."""
    h, w = image.shape[:2]
    sw = max(32, w >> 2)
    sh = max(32, h >> 2)
    small = cv.resize(image, (sw, sh), interpolation=cv.INTER_AREA)
    k = max(5, min(15, ((min(sh, sw) // 14) | 1)))
    bg_small = cv.medianBlur(small, k)
    bg_map = cv.resize(bg_small, (w, h), interpolation=cv.INTER_LINEAR)
    diff = cv.absdiff(image, bg_map)
    if image.ndim == 2:
        ink_raw = diff
    else:
        b, g, r = cv.split(diff)
        cv.max(b, g, dst=b)
        cv.max(b, r, dst=b)
        ink_raw = b

    sub_ink = (
        cv.resize(ink_raw, (128, 128), interpolation=cv.INTER_NEAREST)
        if min(h, w) >= 128
        else ink_raw
    )
    cut, noise, _ = _otsu_noise_from_ink(sub_ink)
    noise_i = int(noise)
    ink = cv.subtract(ink_raw, noise_i) if noise_i > 0 else ink_raw
    thresh = max(0, round((noise + cut) / 2) - noise_i)

    mask = (
        None
        if skip_full_mask
        else cv.threshold(ink, thresh, 255, cv.THRESH_BINARY)[1]
    )
    ink2x = None
    mask2x = None
    if want_half:
        h2, w2 = h >> 1, w >> 1
        ink2x = np.ascontiguousarray(ink[: h2 * 2 : 2, : w2 * 2 : 2])
        _, mask2x = cv.threshold(ink2x, thresh, 255, cv.THRESH_BINARY)
    return ink, mask, ink2x, mask2x, thresh


def _foreground_internal(
    image: np.ndarray,
    *,
    allow_local_bg: bool = True,
    want_half: bool = False,
    skip_full_mask: bool = False,
    use_pool: bool = True,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None, int]:
    """Core fast foreground separator with fused LUT noise subtraction and optional 2x views."""
    h, w = image.shape[:2]
    is_gray = image.ndim == 2

    if is_gray:
        if min(h, w) >= 128:
            sub = cv.resize(image, (128, 128), interpolation=cv.INTER_NEAREST)
            sample_g = sub[::2, ::2].ravel()
        else:
            sub = image
            sample_g = cv.resize(
                image, (64, 64), interpolation=cv.INTER_NEAREST
            ).ravel()
        bg_g = int(np.bincount(sample_g, minlength=256).argmax())

        def est_g(val: int) -> tuple[int, float, float]:
            lut = np.abs(_ARANGE256 - val).astype(np.uint8)
            return _otsu_noise_from_ink(cv.LUT(sub, lut))

        cut, noise, fg_frac = est_g(bg_g)
        if fg_frac > 0.5:
            bg_g = round(float(np.median(sample_g)))
            cut, noise, fg_frac = est_g(bg_g)

        if allow_local_bg and min(h, w) >= 128 and noise >= 18.0:
            bg_px = sample_g[np.abs(sample_g.astype(np.int16) - bg_g) <= cut]
            if bg_px.size >= 64:
                q25, q75 = np.percentile(bg_px, [25, 75])
                if float(q75 - q25) > 28.0:
                    return _local_background_foreground(
                        image, want_half=want_half, skip_full_mask=skip_full_mask
                    )

        noise_i = int(noise)
        lut = np.clip(np.abs(_ARANGE256 - bg_g) - noise_i, 0, 255).astype(np.uint8)
        thresh = max(0, round((noise + cut) / 2) - noise_i)
        ink = cv.LUT(image, lut)
        mask = (
            None
            if skip_full_mask
            else cv.threshold(ink, thresh, 255, cv.THRESH_BINARY)[1]
        )
        ink2x = None
        mask2x = None
        if want_half:
            h2, w2 = h >> 1, w >> 1
            ink2x = np.ascontiguousarray(ink[: h2 * 2 : 2, : w2 * 2 : 2])
            _, mask2x = cv.threshold(ink2x, thresh, 255, cv.THRESH_BINARY)
        return ink, mask, ink2x, mask2x, thresh

    # 3-channel BGR path: single 128x128 resample serves BOTH 64x64 mode and Otsu/noise stats.
    if min(h, w) >= 128:
        sub = cv.resize(image, (128, 128), interpolation=cv.INTER_NEAREST)
        sample = sub[::2, ::2].reshape(-1, 3)
    else:
        sub = image
        sample = cv.resize(image, (64, 64), interpolation=cv.INTER_NEAREST).reshape(
            -1, 3
        )

    bg = (
        int(np.bincount(sample[:, 0], minlength=256).argmax()),
        int(np.bincount(sample[:, 1], minlength=256).argmax()),
        int(np.bincount(sample[:, 2], minlength=256).argmax()),
    )
    sb, sg, sr = cv.split(sub)

    def est_bgr(bg_bgr: tuple[int, int, int]) -> tuple[int, float, float]:
        lb0 = np.abs(_ARANGE256 - bg_bgr[0]).astype(np.uint8)
        lg0 = np.abs(_ARANGE256 - bg_bgr[1]).astype(np.uint8)
        lr0 = np.abs(_ARANGE256 - bg_bgr[2]).astype(np.uint8)
        si = cv.max(cv.max(cv.LUT(sb, lb0), cv.LUT(sg, lg0)), cv.LUT(sr, lr0))
        return _otsu_noise_from_ink(si)

    cut, noise, fg_frac = est_bgr(bg)
    if fg_frac > 0.5:
        med = np.median(sample, axis=0)
        bg = (
            round(float(med[0])),
            round(float(med[1])),
            round(float(med[2])),
        )
        cut, noise, fg_frac = est_bgr(bg)

    # Detect heavy smooth bokeh / multi-stop gradient strictly on background pixels
    # (never falsely triggered by dense icons on a flat background).
    if allow_local_bg and min(h, w) >= 128 and noise >= 18.0:
        s_diff = np.abs(
            sample.astype(np.int16) - np.array(bg, dtype=np.int16)
        ).max(axis=1)
        bg_px = sample[s_diff <= cut]
        if bg_px.size >= 192:
            q25, q75 = np.percentile(bg_px, [25, 75], axis=0)
            if float(np.max(q75 - q25)) > 28.0:
                return _local_background_foreground(
                    image, want_half=want_half, skip_full_mask=skip_full_mask
                )

    noise_i = int(noise)
    # Exact identity: max(max(0, a-k), max(0, b-k), max(0, c-k)) == max(0, max(a,b,c)-k).
    lb = np.clip(np.abs(_ARANGE256 - bg[0]) - noise_i, 0, 255).astype(np.uint8)
    lg = np.clip(np.abs(_ARANGE256 - bg[1]) - noise_i, 0, 255).astype(np.uint8)
    lr = np.clip(np.abs(_ARANGE256 - bg[2]) - noise_i, 0, 255).astype(np.uint8)
    thresh = max(0, round((noise + cut) / 2) - noise_i)

    if not use_pool or h < 8 or h * w < _PARALLEL_FG_PIXELS:
        b, g, r = cv.split(image)
        cv.LUT(b, lb, dst=b)
        cv.LUT(g, lg, dst=g)
        cv.LUT(r, lr, dst=r)
        cv.max(b, g, dst=b)
        cv.max(b, r, dst=b)
        mask = (
            None
            if skip_full_mask
            else cv.threshold(b, thresh, 255, cv.THRESH_BINARY)[1]
        )
        ink2x = None
        mask2x = None
        if want_half:
            h2, w2 = h >> 1, w >> 1
            ink2x = np.ascontiguousarray(b[: h2 * 2 : 2, : w2 * 2 : 2])
            _, mask2x = cv.threshold(ink2x, thresh, 255, cv.THRESH_BINARY)
        return b, mask, ink2x, mask2x, thresh

    # Parallel 4-strip C++ execution (GIL released by OpenCV).
    ink = np.empty((h, w), dtype=np.uint8)
    mask = None if skip_full_mask else np.empty((h, w), dtype=np.uint8)
    h2, w2 = h >> 1, w >> 1
    ink2x = np.empty((h2, w2), dtype=np.uint8) if want_half else None
    mask2x = np.empty((h2, w2), dtype=np.uint8) if want_half else None
    cuts = [(h2 * i // 4) * 2 for i in range(4)] + [h]

    def _strip(idx: int) -> None:
        y0, y1 = cuts[idx], cuts[idx + 1]
        if y1 <= y0:
            return
        b, g, r = cv.split(image[y0:y1])
        cv.LUT(b, lb, dst=b)
        cv.LUT(g, lg, dst=g)
        cv.LUT(r, lr, dst=r)
        cv.max(b, g, dst=b)
        cv.max(b, r, dst=ink[y0:y1])
        if mask is not None:
            cv.threshold(ink[y0:y1], thresh, 255, cv.THRESH_BINARY, dst=mask[y0:y1])
        if ink2x is not None and mask2x is not None:
            r0 = y0 >> 1
            r1 = min(h2, y1 >> 1)
            if r1 > r0:
                ink2x[r0:r1] = ink[y0 : y0 + (r1 - r0) * 2 : 2, : w2 * 2 : 2]
                cv.threshold(
                    ink2x[r0:r1], thresh, 255, cv.THRESH_BINARY, dst=mask2x[r0:r1]
                )

    list(_get_pool().map(_strip, range(4)))
    return ink, mask, ink2x, mask2x, thresh


def foreground(
    image: np.ndarray, *, allow_local_bg: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate the background and return polarity-invariant ``(ink, mask)``.

    Drop-in accelerated replacement for ``finder.foreground(image)``.
    """
    ink, mask, _, _, _ = _foreground_internal(
        image, allow_local_bg=allow_local_bg, want_half=False, skip_full_mask=False
    )
    if mask is None:
        raise RuntimeError("Foreground mask missing")
    return ink, mask


def crop(image: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x, y, w, h = box
    return image[y : y + h, x : x + w]


def fit(patch: np.ndarray, side: int, margin: int) -> np.ndarray:
    """Preserve the aspect ratio of every glyph inside a square canvas."""
    h, w = patch.shape[:2]
    scale = (side - 2 * margin) / max(h, w)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    x, y = (side - nw) >> 1, (side - nh) >> 1
    canvas = np.zeros((side, side), np.uint8)
    method = cv.INTER_AREA if scale < 1 else cv.INTER_LINEAR
    cv.resize(
        patch, (nw, nh), dst=canvas[y : y + nh, x : x + nw], interpolation=method
    )
    return canvas


def rotate_tight(
    patch: np.ndarray, angle_deg: float, *, thresh_frac: float = 0.12
) -> np.ndarray:
    """Rotate a light-on-dark uint8 glyph CCW by ``angle_deg`` and tightly crop ink."""
    a = float(angle_deg) % 360.0
    if abs(a) < 1e-6 or abs(a - 360.0) < 1e-6:
        return patch
    if abs(a - 90.0) < 1e-6:
        return np.rot90(patch, 1)
    if abs(a - 180.0) < 1e-6:
        return np.rot90(patch, 2)
    if abs(a - 270.0) < 1e-6:
        return np.rot90(patch, 3)

    h, w = patch.shape[:2]
    diag = math.ceil(math.hypot(h, w)) + 4
    pad = np.zeros((diag, diag), dtype=np.uint8)
    ox, oy = (diag - w) >> 1, (diag - h) >> 1
    pad[oy : oy + h, ox : ox + w] = patch
    rot_mat = cv.getRotationMatrix2D((diag * 0.5, diag * 0.5), a, 1.0)
    rot = cv.warpAffine(
        pad, rot_mat, (diag, diag), flags=cv.INTER_LINEAR, borderValue=0
    )
    peak = int(rot.max())
    if peak <= 0:
        return patch
    thr = max(1, int(peak * thresh_frac))
    bx, by, bw, bh = cv.boundingRect((rot >= thr).astype(np.uint8))
    if bw < 1 or bh < 1:
        return rot
    return rot[by : by + bh, bx : bx + bw]


def canonicalize_patch(
    patch: np.ndarray,
    angle_deg: float | None = None,
    *,
    turns_ccw: int = 0,
) -> np.ndarray:
    """De-rotate a detected candidate crop back to canonical upright orientation."""
    a = (
        float(angle_deg) if angle_deg is not None else 90.0 * int(turns_ccw)
    ) % 360.0
    if abs(a) < 1e-3 or abs(a - 360.0) < 1e-3:
        return patch
    return rotate_tight(patch, -a)


def _fit_blur_norm_rows(
    patches: list[np.ndarray], side: int = 24, margin: int = 1
) -> np.ndarray:
    """Batch-fit, smooth, and zero-mean unit-normalize descriptors into a contiguous float32 matrix."""
    n = len(patches)
    if n == 0:
        return np.empty((0, side * side), dtype=np.float32)
    # Extra zero separator row per tile + BORDER_CONSTANT isolates every candidate's
    # 3x3 GaussianBlur completely (zero neighbor bleed and identical edge handling
    # across slot positions and chunk boundaries).
    stride = side + 1
    buf = np.zeros((n, stride, side), dtype=np.uint8)
    inner = float(side - 2 * margin)
    resize = cv.resize
    inter_area = cv.INTER_AREA
    inter_linear = cv.INTER_LINEAR
    for i, p in enumerate(patches):
        h, w = p.shape[:2]
        m = max(h, w)
        scale = inner / m
        nw = max(1, round(w * scale))
        nh = max(1, round(h * scale))
        x = (side - nw) >> 1
        y = (side - nh) >> 1
        resize(
            p,
            (nw, nh),
            dst=buf[i, y : y + nh, x : x + nw],
            interpolation=inter_area if scale < 1.0 else inter_linear,
        )
    blurred = np.empty((n, side, side), dtype=np.uint8)
    chunk = max(1, 30000 // stride)
    for s0 in range(0, n, chunk):
        s1 = min(n, s0 + chunk)
        k = s1 - s0
        blurred[s0:s1] = (
            cv.GaussianBlur(
                buf[s0:s1].reshape(k * stride, side),
                (3, 3),
                0,
                borderType=cv.BORDER_CONSTANT,
            )
            .reshape(k, stride, side)[:, :side, :]
        )
    rows = blurred.reshape(n, side * side).astype(np.float32)
    rows -= rows.mean(axis=1, keepdims=True)
    norms = np.sqrt(np.einsum("ij,ij->i", rows, rows))
    rows /= np.maximum(norms, 1.0)[:, None]
    return rows


def _fit_blur_norm_rows_subpixel(
    patches: list[np.ndarray], side: int = 24, margin: int = 1
) -> np.ndarray:
    """Subpixel-centered aspect-preserving fit + batched GaussianBlur + L2 norm.

    Eliminates the integer ``round(w*scale)`` / ``(side-nw)//2`` half-pixel center
    quantization jump across arbitrary continuous rotations.
    """
    n = len(patches)
    if n == 0:
        return np.empty((0, side * side), dtype=np.float32)
    stride = side + 1
    buf = np.zeros((n, stride, side), dtype=np.uint8)
    inner = float(side - 2 * margin)
    dst_c = (side - 1) * 0.5
    warp = cv.warpAffine
    resize = cv.resize
    inter_area = cv.INTER_AREA
    inter_linear = cv.INTER_LINEAR
    for i, p in enumerate(patches):
        h, w = p.shape[:2]
        m = max(h, w)
        s = inner / m
        if s < 0.5:
            p = resize(
                p,
                (max(1, round(w * s * 2.0)), max(1, round(h * s * 2.0))),
                interpolation=inter_area,
            )
            h, w = p.shape[:2]
            s = inner / max(h, w)
        cx = (w - 1) * 0.5
        cy = (h - 1) * 0.5
        mat = np.array(
            [[s, 0.0, dst_c - s * cx], [0.0, s, dst_c - s * cy]], dtype=np.float32
        )
        warp(
            p,
            mat,
            (side, side),
            dst=buf[i, :side],
            flags=inter_linear,
            borderMode=cv.BORDER_CONSTANT,
            borderValue=0,
        )
    blurred = np.empty((n, side, side), dtype=np.uint8)
    chunk = max(1, 30000 // stride)
    for s0 in range(0, n, chunk):
        s1 = min(n, s0 + chunk)
        k = s1 - s0
        blurred[s0:s1] = (
            cv.GaussianBlur(
                buf[s0:s1].reshape(k * stride, side),
                (3, 3),
                0,
                borderType=cv.BORDER_CONSTANT,
            )
            .reshape(k, stride, side)[:, :side, :]
        )
    rows = blurred.reshape(n, side * side).astype(np.float32)
    rows -= rows.mean(axis=1, keepdims=True)
    norms = np.sqrt(np.einsum("ij,ij->i", rows, rows))
    rows /= np.maximum(norms, 1.0)[:, None]
    return rows


def _prep_ref_for_rotation(ref: np.ndarray, max_side: int = 48) -> np.ndarray:
    """Downscale large references once before generating multi-angle rotated templates."""
    h, w = ref.shape[:2]
    m = max(h, w)
    if m <= max_side:
        return ref
    scale = max_side / m
    return cv.resize(
        ref,
        (max(1, round(w * scale)), max(1, round(h * scale))),
        interpolation=cv.INTER_AREA,
    )


def _rotated_templates(
    ref: np.ndarray,
    *,
    quarter_turns: bool = False,
    any_angle: bool = False,
    n_angles: int = 72,
) -> tuple[list[np.ndarray], np.ndarray]:
    if any_angle:
        ref_s = _prep_ref_for_rotation(ref, max_side=48)
        angles = np.linspace(0.0, 360.0, n_angles, endpoint=False, dtype=np.float32)
        return [rotate_tight(ref_s, float(a)) for a in angles], angles
    if quarter_turns:
        angles = np.array([0.0, 90.0, 180.0, 270.0], dtype=np.float32)
        return [np.rot90(ref, k) for k in range(4)], angles
    return [ref], np.array([0.0], dtype=np.float32)


def correlations(
    patches: list[np.ndarray],
    ref: np.ndarray,
    quarter_turns: bool = False,
    *,
    any_angle: bool = False,
    n_angles: int = 72,
    precomputed_templates: list[np.ndarray] | None = None,
) -> np.ndarray:
    """Compare all patches against upright, 4 quarter-turn, or ``n_angles`` rotated templates in one BLAS GEMM."""
    if not patches:
        k = n_angles if any_angle else (4 if quarter_turns else 1)
        return np.empty((0, k), dtype=np.float32)
    if precomputed_templates is not None:
        templates = precomputed_templates
    else:
        templates, _ = _rotated_templates(
            ref, quarter_turns=quarter_turns, any_angle=any_angle, n_angles=n_angles
        )
    row_fn = _fit_blur_norm_rows_subpixel if any_angle else _fit_blur_norm_rows
    all_rows = row_fn(patches + templates, side=24, margin=1)
    n = len(patches)
    return all_rows[:n] @ all_rows[n:].T


def match_any_angle(
    patches: list[np.ndarray],
    ref: np.ndarray,
    *,
    n_angles: int = 72,
    refine_top: int = 12,
    precomputed_templates: list[np.ndarray] | None = None,
    precomputed_tpl_rows: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Subpixel-centered multi-angle tight-bbox template bank + parabolic peak rescore.

    Default ``n_angles=72`` (5-deg spacing) bounds half-bin offset to <= 2.5 deg
    across all continuous angles in ``[0, 360)``. Circular parabolic peak
    interpolation estimates the continuous angle, followed by a single-template
    peak rescore on the top finalists.

    Returns ``(best_scores, best_angles_deg)`` in CCW degrees ``[0, 360)``.
    """
    n = len(patches)
    if n == 0:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)
    ref_s = _prep_ref_for_rotation(ref, max_side=48)
    step = 360.0 / n_angles

    if precomputed_tpl_rows is not None:
        cand_rows = _fit_blur_norm_rows_subpixel(patches, side=24, margin=1)
        tpl_rows = precomputed_tpl_rows
    else:
        if precomputed_templates is not None:
            tpl_patches = precomputed_templates
        else:
            angles = np.linspace(
                0.0, 360.0, n_angles, endpoint=False, dtype=np.float32
            )
            tpl_patches = [rotate_tight(ref_s, float(a)) for a in angles]
        all_rows = _fit_blur_norm_rows_subpixel(
            patches + tpl_patches, side=24, margin=1
        )
        cand_rows = all_rows[:n]
        tpl_rows = all_rows[n:]

    sim = cand_rows @ tpl_rows.T  # (N, n_angles) BLAS SGEMM
    idx_n = np.arange(n)
    best_k = sim.argmax(axis=1)
    best_sc = sim[idx_n, best_k].astype(np.float32, copy=True)

    # Circular parabolic sub-bin interpolation (~0.25-0.35 deg median error).
    km1 = (best_k - 1) % n_angles
    kp1 = (best_k + 1) % n_angles
    y0 = sim[idx_n, km1]
    y1 = best_sc
    y2 = sim[idx_n, kp1]
    denom = y0 - 2.0 * y1 + y2
    valid = np.abs(denom) > 1e-6
    delta = np.where(valid, 0.5 * (y0 - y2) / np.where(valid, denom, 1.0), 0.0)
    delta = np.clip(delta, -0.5, 0.5)
    est_angles = (((best_k + delta) * step) % 360.0).astype(np.float32)

    # Single-template continuous peak rescore on Top-refine_top finalists
    # (eliminates off-grid half-bin NCC dip at ~0.5 ms total cost).
    if refine_top and n > 0:
        m = min(int(refine_top), n)
        top_idx = np.argpartition(-best_sc, m - 1)[:m] if n > m else np.arange(n)
        peak_tpls = [rotate_tight(ref_s, float(est_angles[i])) for i in top_idx]
        peak_rows = _fit_blur_norm_rows_subpixel(peak_tpls, side=24, margin=1)
        peak_sc = np.einsum("ij,ij->i", cand_rows[top_idx], peak_rows)
        best_sc[top_idx] = np.maximum(best_sc[top_idx], peak_sc)

    return best_sc, est_angles


def _polar_fft_descriptors(
    patches: list[np.ndarray], n_rings: int = 12, n_angles: int = 32
) -> tuple[np.ndarray, np.ndarray]:
    """Centroid + radius-of-gyration normalized polar resampling and angular rFFT."""
    n = len(patches)
    radii = np.linspace(0.20, 2.20, n_rings, dtype=np.float32)
    thetas = np.linspace(0.0, 2.0 * np.pi, n_angles, endpoint=False, dtype=np.float32)
    rx = radii[:, None] * np.cos(thetas)[None, :]
    ry = radii[:, None] * np.sin(thetas)[None, :]
    polars = np.empty((n, n_rings, n_angles), dtype=np.float32)
    for i, p in enumerate(patches):
        pf = p.astype(np.float32)
        h, w = pf.shape[:2]
        total = float(pf.sum())
        if total <= 1e-6:
            polars[i] = 0.0
            continue
        ys = np.arange(h, dtype=np.float32)
        xs = np.arange(w, dtype=np.float32)
        row_s = pf.sum(axis=1)
        col_s = pf.sum(axis=0)
        cy = float((ys * row_s).sum() / total)
        cx = float((xs * col_s).sum() / total)
        var = (
            float((((ys - cy) ** 2) * row_s).sum() + (((xs - cx) ** 2) * col_s).sum())
            / total
        )
        rg = max(1.0, math.sqrt(max(var, 1e-3)))
        polars[i] = cv.remap(
            pf,
            (cx + rx * rg).astype(np.float32),
            (cy + ry * rg).astype(np.float32),
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_CONSTANT,
            borderValue=0,
        )
    spec = np.fft.rfft(polars, axis=2)
    mag = np.abs(spec).reshape(n, -1).astype(np.float32)
    mag -= mag.mean(axis=1, keepdims=True)
    norms = np.sqrt(np.einsum("ij,ij->i", mag, mag))
    mag /= np.maximum(norms, 1e-6)[:, None]
    return mag, spec


def match_any_angle_polar_fft(
    patches: list[np.ndarray],
    ref: np.ndarray,
    *,
    shortlist_m: int = 24,
    n_rings: int = 12,
    n_angles: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Polar-FFT magnitude-invariant pre-filter + phase-correlation angle recovery."""
    n = len(patches)
    if n == 0:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)
    ref_s = _prep_ref_for_rotation(ref, max_side=48)
    mag, spec = _polar_fft_descriptors(
        patches + [ref_s], n_rings=n_rings, n_angles=n_angles
    )
    coarse_sc = (mag[:n] @ mag[n:].T).ravel()
    m = min(int(shortlist_m), n)
    top_idx = np.argpartition(-coarse_sc, m - 1)[:m] if n > m else np.arange(n)

    spec_ref = spec[n]
    xcorr = np.fft.irfft(
        (spec[top_idx] * np.conj(spec_ref)[None, :, :]).sum(axis=1),
        n=n_angles,
        axis=1,
    )
    peak_bins = xcorr.argmax(axis=1)
    step = 360.0 / n_angles

    final_sc = (coarse_sc * 0.5).astype(np.float32)
    final_ang = np.zeros(n, dtype=np.float32)
    cand_rows = _fit_blur_norm_rows(
        [patches[int(i)] for i in top_idx], side=24, margin=1
    )

    probe_counts: list[int] = []
    all_probe_angles: list[float] = []
    all_probe_tpls: list[np.ndarray] = []
    for pos in range(len(top_idx)):
        b = int(peak_bins[pos])
        a_ccw = ((-b) * step) % 360.0
        a_alt = (b * step) % 360.0
        probes = [
            (a_ccw + d) % 360.0 for d in (-step, -step * 0.5, 0.0, step * 0.5, step)
        ]
        if abs((a_alt - a_ccw + 180.0) % 360.0 - 180.0) > step:
            probes += [(a_alt + d) % 360.0 for d in (-step * 0.5, 0.0, step * 0.5)]
        probe_counts.append(len(probes))
        for a in probes:
            all_probe_angles.append(a)
            all_probe_tpls.append(rotate_tight(ref_s, a))

    tpl_rows = _fit_blur_norm_rows(all_probe_tpls, side=24, margin=1)
    cursor = 0
    for pos, idx in enumerate(top_idx):
        cnt = probe_counts[pos]
        sc_p = cand_rows[pos] @ tpl_rows[cursor : cursor + cnt].T
        j = int(sc_p.argmax())
        final_sc[int(idx)] = float(sc_p[j])
        final_ang[int(idx)] = float(all_probe_angles[cursor + j])
        cursor += cnt

    return final_sc, final_ang


def _integral_area_rows(
    integral_img: np.ndarray,
    boxes: np.ndarray,
    grid: int,
    *,
    edges: np.ndarray | None = None,
) -> np.ndarray:
    """Compute exact continuous bilinear true-area normalized descriptors from a summed-area table."""
    h1, w1 = integral_img.shape
    s_flat = integral_img.ravel()
    if edges is None:
        edges = np.arange(grid + 1, dtype=np.float64)[None, :]

    bx = boxes[:, 0].astype(np.float64)
    by = boxes[:, 1].astype(np.float64)
    bw = boxes[:, 2].astype(np.float64)
    bh = boxes[:, 3].astype(np.float64)
    m = np.maximum(bw, bh)
    nw = np.maximum(1, np.rint(bw * (grid / m)).astype(np.int32))
    nh = np.maximum(1, np.rint(bh * (grid / m)).astype(np.int32))
    ox = (grid - nw) >> 1
    oy = (grid - nh) >> 1

    fx = np.clip((edges - ox[:, None]) / nw[:, None], 0.0, 1.0)
    fy = np.clip((edges - oy[:, None]) / nh[:, None], 0.0, 1.0)
    ux = bx[:, None] + fx * bw[:, None]
    uy = by[:, None] + fy * bh[:, None]
    x0 = np.floor(ux).astype(np.int32)
    y0 = np.floor(uy).astype(np.int32)
    ax_e = (ux - x0)[:, None, :]
    ay_e = (uy - y0)[:, :, None]
    x1 = np.minimum(x0 + 1, w1 - 1)
    y1 = np.minimum(y0 + 1, h1 - 1)

    y0w = y0[:, :, None] * w1
    y1w = y1[:, :, None] * w1
    x0e = x0[:, None, :]
    x1e = x1[:, None, :]

    t0 = s_flat[y0w + x0e].astype(np.float64, copy=True)
    t0 += ax_e * (s_flat[y0w + x1e] - t0)
    t1 = s_flat[y1w + x0e].astype(np.float64, copy=True)
    t1 += ax_e * (s_flat[y1w + x1e] - t1)
    t0 += ay_e * (t1 - t0)

    dy_f = t0[:, 1:, :] - t0[:, :-1, :]
    sums = dy_f[:, :, 1:] - dy_f[:, :, :-1]
    area = (uy[:, 1:] - uy[:, :-1])[:, :, None] * (ux[:, 1:] - ux[:, :-1])[:, None, :]
    valid = area > 1e-9
    means = np.where(valid, sums / np.where(valid, area, 1.0), 0.0).astype(np.float32)

    rows = means.reshape(len(boxes), grid * grid)
    rows -= rows.mean(axis=1, keepdims=True)
    norms = np.sqrt(np.einsum("ij,ij->i", rows, rows))
    rows /= np.maximum(norms, 1.0)[:, None]
    return rows


def _normalized_area_templates(
    templates: list[np.ndarray], grid: int
) -> np.ndarray:
    tpl_mat = np.empty((len(templates), grid * grid), dtype=np.float32)
    for k, tp in enumerate(templates):
        tpl_mat[k] = fit(tp, grid, 0).ravel()
    tpl_mat -= tpl_mat.mean(axis=1, keepdims=True)
    tpl_norms = np.sqrt(np.einsum("ij,ij->i", tpl_mat, tpl_mat))
    tpl_mat /= np.maximum(tpl_norms, 1.0)[:, None]
    return np.ascontiguousarray(tpl_mat.T)


def _normalized_area_templates_integral(
    templates: list[np.ndarray], grid: int, edges: np.ndarray
) -> np.ndarray:
    """Build exact continuous-area template vectors using the same integral operator as candidates."""
    tpl_mat = np.empty((len(templates), grid * grid), dtype=np.float32)
    for k, tp in enumerate(templates):
        th, tw = tp.shape[:2]
        sdepth = cv.CV_32S if (tp.size * 255) < 2_000_000_000 else cv.CV_64F
        t_int = cv.integral(tp, sdepth=sdepth)
        tpl_mat[k] = _integral_area_rows(
            t_int, np.array([[0, 0, tw, th]], dtype=np.int32), grid, edges=edges
        )[0]
    return np.ascontiguousarray(tpl_mat.T)


def _score_area_prescreen_integral(
    integral_img: np.ndarray,
    boxes: np.ndarray,
    templates: list[np.ndarray],
    *,
    grid: int = _PRESCREEN_GRID,
    chunk_size: int = 4096,
) -> np.ndarray:
    """Exact continuous bilinear true-area coarse NCC prescreen over a full-res integral image.

    Because the indefinite integral of a piecewise-constant pixel grid is piecewise-bilinear,
    evaluating ``integral_img`` bilinearly at exact fractional cell boundaries produces the
    exact continuous area average (100% phase-invariant across 1-px shifts) in vectorized
    NumPy chunks, symmetrically applied to both candidates and templates.
    """
    n = len(boxes)
    if n == 0 or not templates:
        return np.empty(0, dtype=np.float32)

    edges = np.arange(grid + 1, dtype=np.float64)[None, :]
    tpl_t = _normalized_area_templates_integral(templates, grid, edges)
    out = np.empty(n, dtype=np.float32)

    def _run_chunk(bounds: tuple[int, int]) -> None:
        a, b = bounds
        rows = _integral_area_rows(integral_img, boxes[a:b], grid, edges=edges)
        out[a:b] = (rows @ tpl_t).max(axis=1)

    chunks = [(i, min(n, i + chunk_size)) for i in range(0, n, chunk_size)]
    if len(chunks) > 1:
        list(_get_pool().map(_run_chunk, chunks))
    else:
        _run_chunk(chunks[0])
    return out


def _score_area_prescreen(
    ink: np.ndarray,
    boxes: np.ndarray,
    templates: list[np.ndarray],
    *,
    grid: int = _PRESCREEN_GRID,
) -> np.ndarray:
    """Phase-invariant symmetric true-area coarse NCC prescreen on full-res boxes."""
    n = len(boxes)
    if n == 0 or not templates:
        return np.empty(0, dtype=np.float32)

    if ink.size <= _INTEGRAL_MAX_PIXELS:
        sdepth = cv.CV_32S if (ink.size * 255) < 2_000_000_000 else cv.CV_64F
        integral_img = cv.integral(ink, sdepth=sdepth)
        return _score_area_prescreen_integral(
            integral_img, boxes, templates, grid=grid
        )

    buf = np.zeros((n, grid, grid), dtype=np.uint8)
    bw = boxes[:, 2]
    bh = boxes[:, 3]
    m = np.maximum(bw, bh).astype(np.float64)
    scale = grid / m
    nws = np.maximum(1, np.rint(bw * scale).astype(np.int32)).tolist()
    nhs = np.maximum(1, np.rint(bh * scale).astype(np.int32)).tolist()
    oxs = ((grid - np.array(nws, dtype=np.int32)) >> 1).tolist()
    oys = ((grid - np.array(nhs, dtype=np.int32)) >> 1).tolist()
    xs = boxes[:, 0].tolist()
    ys = boxes[:, 1].tolist()
    ws = bw.tolist()
    hs = bh.tolist()

    def _fill_chunk(bounds: tuple[int, int]) -> None:
        a, b = bounds
        resize = cv.resize
        inter_area = cv.INTER_AREA
        inter_linear = cv.INTER_LINEAR
        for i in range(a, b):
            x, y, w, h = xs[i], ys[i], ws[i], hs[i]
            nw, nh = nws[i], nhs[i]
            ox, oy = oxs[i], oys[i]
            buf[i, oy : oy + nh, ox : ox + nw] = resize(
                ink[y : y + h, x : x + w],
                (nw, nh),
                interpolation=inter_area if (w > grid or h > grid) else inter_linear,
            )

    if n >= 1024:
        chunks = [(n * k // 4, n * (k + 1) // 4) for k in range(4)]
        list(_get_pool().map(_fill_chunk, chunks))
    else:
        _fill_chunk((0, n))

    rows = buf.reshape(n, grid * grid).astype(np.float32)
    rows -= rows.mean(axis=1, keepdims=True)
    norms = np.sqrt(np.einsum("ij,ij->i", rows, rows))
    rows /= np.maximum(norms, 1.0)[:, None]

    tpl_t = _normalized_area_templates(templates, grid)
    return (rows @ tpl_t).max(axis=1)


def _aligned_correlations(
    ref: np.ndarray,
    patches: list[np.ndarray],
    scores: np.ndarray,
    *,
    templates: list[np.ndarray] | None = None,
    best_k: np.ndarray | None = None,
    max_candidates: int | None = None,
) -> np.ndarray:
    """Resolve close matches by allowing small bounded registration errors."""
    n = len(patches)
    if n == 0:
        return scores.copy()
    if max_candidates is not None and n > max_candidates:
        indices = [int(i) for i in np.argpartition(-scores, max_candidates - 1)[:max_candidates]]
    else:
        indices = list(range(n))

    side = 24
    if templates is not None and best_k is not None:
        targets = [fit(tp, side, 1) for tp in templates]
    else:
        targets = [fit(ref, side, 1)]
    corners = np.float32([[0, 0], [0, side - 1], [side - 1, 0], [side - 1, side - 1]])
    criteria = (cv.TERM_CRITERIA_COUNT | cv.TERM_CRITERIA_EPS, 10, 1e-4)
    result = scores.copy()

    def align(i: int) -> None:
        tgt = targets[int(best_k[i])] if (best_k is not None and len(targets) > 1) else targets[0]
        try:
            score, warp = cv.findTransformECC(
                tgt,
                fit(patches[i], side, 1),
                np.eye(2, 3, dtype=np.float32),
                cv.MOTION_AFFINE,
                criteria,
                None,
                3,
            )
        except cv.error as exc:
            if exc.code != cv.Error.StsNoConv:
                raise
            return
        # Limit each corner's motion independently of the prescreen grid. The source
        # box and the pixels Jev sees always stay in the original coordinates.
        shifted = cv.transform(corners[None], warp)[0]
        if (
            np.max(np.abs(shifted - corners)) <= _ECC_MAX_CORNER_SHIFT
            and np.isfinite(score)
            and score > scores[i]
        ):
            result[i] = min(score, 1.0)

    # Each ECC fit operates on its own warp and writes a distinct score.
    if len(indices) >= 32:
        list(_get_pool().map(align, indices))
    else:
        for i in indices:
            align(i)
    return result


def _aligned_correlations_angles(
    ref: np.ndarray,
    patches: list[np.ndarray],
    scores: np.ndarray,
    angles: np.ndarray,
    *,
    max_candidates: int | None = None,
) -> np.ndarray:
    """Resolve close arbitrary-angle matches by aligning each candidate to its estimated angle."""
    n = len(patches)
    if n == 0:
        return scores.copy()
    if max_candidates is not None and n > max_candidates:
        indices = [int(i) for i in np.argpartition(-scores, max_candidates - 1)[:max_candidates]]
    else:
        indices = list(range(n))

    side = 24
    ref_s = _prep_ref_for_rotation(ref, max_side=48)
    corners = np.float32([[0, 0], [0, side - 1], [side - 1, 0], [side - 1, side - 1]])
    criteria = (cv.TERM_CRITERIA_COUNT | cv.TERM_CRITERIA_EPS, 10, 1e-4)
    result = scores.copy()
    rot_cache: dict[int, np.ndarray] = {}
    targets: dict[int, np.ndarray] = {}
    for i in indices:
        # Quantize template cache to 0.5 deg to share rotated targets across near-ties.
        key = round(float(angles[i]) * 2.0) % 720
        tgt = rot_cache.get(key)
        if tgt is None:
            tgt = fit(rotate_tight(ref_s, key * 0.5), side, 1)
            rot_cache[key] = tgt
        targets[i] = tgt

    def align(i: int) -> None:
        try:
            score, warp = cv.findTransformECC(
                targets[i],
                fit(patches[i], side, 1),
                np.eye(2, 3, dtype=np.float32),
                cv.MOTION_AFFINE,
                criteria,
                None,
                3,
            )
        except cv.error as exc:
            if exc.code != cv.Error.StsNoConv:
                raise
            return
        shifted = cv.transform(corners[None], warp)[0]
        if (
            np.max(np.abs(shifted - corners)) <= _ECC_MAX_CORNER_SHIFT
            and np.isfinite(score)
            and score > scores[i]
        ):
            result[i] = min(score, 1.0)

    if len(indices) >= 32:
        list(_get_pool().map(align, indices))
    else:
        for i in indices:
            align(i)
    return result


def _component_stats(mask: np.ndarray) -> np.ndarray:
    """Foreground bounding boxes and areas. Even temporary labels can exceed 16 bits."""
    if hasattr(cv, "connectedComponentsWithStatsWithAlgorithm") and hasattr(cv, "CCL_BBDT"):
        stats = cv.connectedComponentsWithStatsWithAlgorithm(mask, 8, cv.CV_32S, cv.CCL_BBDT)[2]
    else:
        stats = cv.connectedComponentsWithStats(mask, connectivity=8, ltype=cv.CV_32S)[2]
    return stats[1:]


def _may_have_frames(shape: tuple[int, int], stats: np.ndarray) -> bool:
    """Conservatively detect possible foreground islands inside enclosing frames."""
    if len(stats) == 0:
        return False
    x, y, w, h = stats[:, :4].T
    large = (w >= 5) & (h >= 5)
    if not large.any():
        return False
    # An enclosed component needs both a frame pixel and a separating
    # background pixel on each side. Its box center must therefore lie in
    # the frame box inset by two pixels. Include even single-pixel islands.
    cx = x + (w >> 1)
    cy = y + (h >> 1)
    left, top = x[large] + 2, y[large] + 2
    right, bottom = (x + w)[large] - 2, (y + h)[large] - 2
    if shape[0] * shape[1] >= 4_000_000:
        sh = (shape[0] >> 2) + 1
        sw = (shape[1] >> 2) + 1
        coarse = np.zeros(sh * sw, np.uint8)
        flat = (cy >> 2) * sw + (cx >> 2)
        uniq, cnts = np.unique(flat, return_counts=True)
        coarse[uniq] = np.minimum(cnts, 255).astype(np.uint8)
        counts = cv.integral(coarse.reshape(sh, sw))
        cl = left >> 2
        ct = top >> 2
        cr = ((right - 1) >> 2) + 1
        cb = ((bottom - 1) >> 2) + 1
        inside = counts[cb, cr] - counts[ct, cr] - counts[cb, cl] + counts[ct, cl]
        flagged = np.flatnonzero(inside > 1)
        if flagged.size == 0:
            return False
        if flagged.size > 256:
            return True
        for k in flagged:
            hit = np.count_nonzero(
                (cx >= left[k]) & (cx < right[k]) & (cy >= top[k]) & (cy < bottom[k])
            )
            if hit > 1:
                return True
        return False
    centers = np.zeros(shape, np.uint8)
    centers[cy, cx] = 1
    counts = cv.integral(centers)
    if counts[-1, -1] != len(stats):  # coincident centers
        return True
    inside = counts[bottom, right] - counts[top, right] - counts[bottom, left] + counts[top, left]
    return bool((inside > 1).any())


def _glyph_sizes_from_stats(
    mask: np.ndarray, stats: np.ndarray, *, min_side: int = 3, scale: int = 1
) -> list[int] | None:
    """Fast frame-free glyph size extraction from already-computed CCL stats."""
    if not _may_have_frames(mask.shape, stats):
        w, h = stats[:, 2:4].T
        keep = (w >= min_side) & (h >= min_side)
        return (np.maximum(w[keep], h[keep]) * scale).tolist()
    return None


def _glyph_sizes(mask: np.ndarray, *, min_side: int = 3, scale: int = 1) -> list[int]:
    """Measure foreground components, skipping holes and enclosing frames."""
    if mask.size >= _LARGE_PIXELS:
        stats = _component_stats(mask)
        fast_sizes = _glyph_sizes_from_stats(mask, stats, min_side=min_side, scale=scale)
        if fast_sizes is not None:
            return fast_sizes

    contours, tree = cv.findContours(mask, cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE)
    if tree is None:
        return []
    parents = tree[0, :, 3].tolist()
    fg_flags: list[bool] = []
    frames: set[int] = set()
    for parent in parents:
        fg_flags.append(parent == -1 or not fg_flags[parent])
        if parent != -1 and fg_flags[-1]:
            frames.add(parents[parent])
    sizes: list[int] = []
    for i, contour in enumerate(contours):
        if fg_flags[i] and i not in frames:
            _, _, bw, bh = cv.boundingRect(contour)
            if min(bw, bh) >= min_side:
                sizes.append(max(bw, bh) * scale)
    return sizes


def _resolve_rotation_mode(
    quarter_turns: bool, any_angle: bool, rotation_mode: str | None
) -> tuple[bool, bool]:
    if rotation_mode is None:
        return bool(quarter_turns), bool(any_angle)
    mode = rotation_mode.lower()
    if mode in ("none", "upright", "0"):
        return False, False
    if mode in ("quarter", "quarter_turns", "90"):
        return True, False
    if mode in ("any", "any_angle", "360"):
        return False, True
    raise ValueError(f"Unsupported rotation_mode: {rotation_mode!r}")


def _is_stage2_crowded(scores: np.ndarray, limit: int) -> bool:
    """Detect a crowded near-tie cluster directly in Stage-2 descriptor scores."""
    if len(scores) <= limit:
        return False
    cutoff = max(0.5, float(scores.max()) - _STAGE2_CROWDED_BAND)
    return int(np.count_nonzero(scores >= cutoff)) > limit


def _otsu_equivalent_sizes(
    ink: np.ndarray,
    mask: np.ndarray,
    stats: np.ndarray,
    *,
    eager_fallback: bool,
) -> list[int] | None:
    """Return exact Otsu-equivalent glyph sizes, reusing ``stats`` iff Otsu matches ``mask``."""
    if min(ink.shape[:2]) < 3:
        return []
    _, otsu_mask = cv.threshold(ink, 0, 255, cv.THRESH_OTSU)
    if np.array_equal(mask, otsu_mask):
        sizes = _glyph_sizes_from_stats(mask, stats, min_side=3, scale=1)
        return sizes if sizes is not None else _glyph_sizes(mask, min_side=3, scale=1)
    if not eager_fallback:
        return None
    return _glyph_sizes(otsu_mask, min_side=3, scale=1)


def _shortlist_with_sizes(
    board: np.ndarray,
    reference: np.ndarray,
    limit: int = 4,
    *,
    quarter_turns: bool = False,
    any_angle: bool = False,
    rotation_mode: str | None = None,
    return_angles: bool = False,
    n_angles: int = 72,
    allow_local_bg: bool = True,
    compute_sizes: bool = True,
    eager_sizes_fallback: bool = True,
):
    """Internal shortlist returning ``(ink, ref_c, out, total_boxes, sizes)``."""
    qt, aa = _resolve_rotation_mode(quarter_turns, any_angle, rotation_mode)
    h, w = board.shape[:2]
    large = (h * w) >= _LARGE_PIXELS
    ecc_cap = max(512, limit * 16)
    sizes: list[int] | None = None

    if large:
        pool = _get_pool()
        # Disable nested pool use inside fut_ref so concurrent large-reference calls cannot deadlock.
        fut_ref = pool.submit(
            _foreground_internal, reference, allow_local_bg=False, use_pool=False
        )
        ink, mask, _, _, _ = _foreground_internal(
            board,
            allow_local_bg=allow_local_bg,
            want_half=False,
            skip_full_mask=False,
        )
        if mask is None:
            raise RuntimeError("Full-resolution foreground mask missing")

        # Overlap full-res integral construction with full-res 32-bit CCL for <= 8K boards
        # so continuous bilinear area prescreening runs in vectorized NumPy without stalling.
        fut_integral = None
        if ink.size <= _INTEGRAL_MAX_PIXELS:
            sdepth = cv.CV_32S if (ink.size * 255) < 2_000_000_000 else cv.CV_64F
            fut_integral = pool.submit(cv.integral, ink, sdepth=sdepth)

        # Full-resolution 32-bit CCL preserves thin strokes, 1-px/2-px gaps, and enclosed
        # interior targets without ever discarding non-external components.
        st = _component_stats(mask)
        keep = (st[:, cv.CC_STAT_WIDTH] >= 3) & (st[:, cv.CC_STAT_HEIGHT] >= 3)
        boxes = st[keep, :4]

        # Extract Otsu-equivalent frame-free glyph sizes only when requested, reusing
        # ``st`` iff the Otsu mask is pixel-identical to ``mask``.
        if compute_sizes:
            sizes = _otsu_equivalent_sizes(
                ink, mask, st, eager_fallback=eager_sizes_fallback
            )

        ref_ink, ref_mask, _, _, _ = fut_ref.result()
        if ref_mask is None:
            raise RuntimeError("Reference foreground mask missing")
        ref_c = crop(ref_ink, cv.boundingRect(ref_mask))
        if not ref_c.size:
            raise ValueError("Blank reference")

        integral_img = fut_integral.result() if fut_integral is not None else None

        total_boxes = len(boxes)
        if total_boxes == 0:
            return ink, ref_c, [], 0, sizes

        # Build rotated reference templates ONCE for both Stage 1 and Stage 2.
        templates, _ = _rotated_templates(
            ref_c, quarter_turns=qt, any_angle=aa, n_angles=n_angles
        )
        rerank_k = max(64, limit * 4)
        crowded = False
        if total_boxes > rerank_k:
            # Stage 1 symmetric true-area prescreen uses at most 36 angles (every 10 deg) for speed.
            stage1_tpls = (
                templates[::2] if (aa and len(templates) >= 72) else templates
            )
            if integral_img is not None:
                coarse = _score_area_prescreen_integral(
                    integral_img, boxes, stage1_tpls, grid=_PRESCREEN_GRID
                )
            else:
                coarse = _score_area_prescreen(
                    ink, boxes, stage1_tpls, grid=_PRESCREEN_GRID
                )
            # Expand shortlist and enable bounded alignment on crowded dense boards
            # across all rotation modes (upright, quarter-turns, and any-angle).
            cutoff = max(0.5, float(coarse.max()) - _CROWDED_TIE_BAND)
            close = int(np.count_nonzero(coarse >= cutoff))
            if close >= rerank_k:
                crowded = True
                rerank_k = min(total_boxes, max(rerank_k * 4, min(close, 512)))
            if total_boxes > rerank_k:
                top_idx = np.argpartition(-coarse, rerank_k - 1)[:rerank_k]
                uniq_boxes = [tuple(int(v) for v in boxes[i]) for i in top_idx]
            else:
                uniq_boxes = [tuple(int(v) for v in b) for b in boxes]
        else:
            uniq_boxes = [tuple(int(v) for v in b) for b in boxes]

        if not uniq_boxes:
            return ink, ref_c, [], total_boxes, sizes

        row_fn = _fit_blur_norm_rows_subpixel if aa else _fit_blur_norm_rows
        tpl_rows = row_fn(templates, side=24, margin=1)
        patches = [crop(ink, b) for b in uniq_boxes]
        if aa:
            scores, angles = match_any_angle(
                patches,
                ref_c,
                n_angles=n_angles,
                refine_top=min(len(patches), max(limit, 8)),
                precomputed_tpl_rows=tpl_rows,
            )
            if crowded or _is_stage2_crowded(scores, limit):
                scores = _aligned_correlations_angles(
                    ref_c, patches, scores, angles, max_candidates=ecc_cap
                )
        else:
            cand_rows = _fit_blur_norm_rows(patches, side=24, margin=1)
            sim = cand_rows @ tpl_rows.T
            best_k = sim.argmax(axis=1)
            scores = sim[np.arange(len(patches)), best_k]
            if crowded or _is_stage2_crowded(scores, limit):
                scores = _aligned_correlations(
                    ref_c,
                    patches,
                    scores,
                    templates=templates if qt else None,
                    best_k=best_k if qt else None,
                    max_candidates=ecc_cap,
                )
            angles = (
                best_k.astype(np.float32) * 90.0
                if qt
                else np.zeros(len(patches), dtype=np.float32)
            )
    else:
        ink, mask, _, _, _ = _foreground_internal(
            board, allow_local_bg=allow_local_bg, want_half=False, skip_full_mask=False
        )
        ref_ink, ref_mask, _, _, _ = _foreground_internal(
            reference, allow_local_bg=False, want_half=False, skip_full_mask=False
        )
        if mask is None or ref_mask is None:
            raise RuntimeError("Foreground mask missing")
        ref_c = crop(ref_ink, cv.boundingRect(ref_mask))
        if not ref_c.size:
            raise ValueError("Blank reference")
        st = _component_stats(mask)
        keep = (st[:, cv.CC_STAT_WIDTH] >= 3) & (st[:, cv.CC_STAT_HEIGHT] >= 3)
        boxes = st[keep, :4]
        uniq_boxes = [tuple(int(v) for v in b) for b in boxes]
        if compute_sizes:
            sizes = _otsu_equivalent_sizes(
                ink, mask, st, eager_fallback=eager_sizes_fallback
            )
        total_boxes = len(uniq_boxes)
        if total_boxes == 0:
            return ink, ref_c, [], 0, sizes

        patches = [crop(ink, b) for b in uniq_boxes]
        if aa:
            scores, angles = match_any_angle(
                patches,
                ref_c,
                n_angles=n_angles,
                refine_top=min(len(patches), max(limit, 12)),
            )
            if _is_stage2_crowded(scores, limit):
                scores = _aligned_correlations_angles(
                    ref_c, patches, scores, angles, max_candidates=ecc_cap
                )
        else:
            templates, _ = _rotated_templates(
                ref_c, quarter_turns=qt, any_angle=False, n_angles=n_angles
            )
            sim = correlations(
                patches, ref_c, quarter_turns=qt, precomputed_templates=templates
            )
            best_k = sim.argmax(axis=1)
            scores = sim[np.arange(len(patches)), best_k]
            if _is_stage2_crowded(scores, limit):
                scores = _aligned_correlations(
                    ref_c,
                    patches,
                    scores,
                    templates=templates if qt else None,
                    best_k=best_k if qt else None,
                    max_candidates=ecc_cap,
                )
            angles = (
                best_k.astype(np.float32) * 90.0
                if qt
                else np.zeros(len(patches), dtype=np.float32)
            )

    best = np.argsort(-scores, kind="stable")[:limit]
    if return_angles:
        out = [(float(scores[i]), uniq_boxes[i], float(angles[i])) for i in best]
    else:
        out = [(float(scores[i]), uniq_boxes[i]) for i in best]
    return ink, ref_c, out, total_boxes, sizes


def shortlist(
    board: np.ndarray,
    reference: np.ndarray,
    limit: int = 4,
    *,
    quarter_turns: bool = False,
    any_angle: bool = False,
    rotation_mode: str | None = None,
    return_angles: bool = False,
    n_angles: int = 72,
    allow_local_bg: bool = True,
    _sizes_out: list[int] | None = None,
):
    """Rank segmented foreground glyphs on ``board`` against ``reference``.

    100% API-compatible with ``finder.shortlist`` when ``return_angles=False``
    (returns ``(ink, ref, [(score, box), ...], count)``). When
    ``return_angles=True``, candidate tuples are ``(score, box, angle_deg)``.
    """
    want_sizes = _sizes_out is not None
    ink, ref_c, out, total_boxes, sizes = _shortlist_with_sizes(
        board,
        reference,
        limit=limit,
        quarter_turns=quarter_turns,
        any_angle=any_angle,
        rotation_mode=rotation_mode,
        return_angles=return_angles,
        n_angles=n_angles,
        allow_local_bg=allow_local_bg,
        compute_sizes=want_sizes,
        eager_sizes_fallback=False,
    )
    if _sizes_out is not None and sizes is not None:
        _sizes_out[:] = sizes
    return ink, ref_c, out, total_boxes


def tile(patch: np.ndarray) -> np.ndarray:
    return cv.normalize(fit(patch, 280, 28), None, 255, 0, cv.NORM_INF)


def patches_for(layers: list[np.ndarray], items: list[dict]) -> list[np.ndarray]:
    """Use the same canonical orientation for model inputs and stroke checks."""
    out: list[np.ndarray] = []
    for c in items:
        patch = crop(layers[c.get("layer", 0)], c["box_xywh"])
        angle = c.get("angle_deg")
        if angle is not None:
            patch = canonicalize_patch(patch, float(angle))
        elif c.get("turns_ccw", 0):
            patch = np.rot90(patch, -int(c["turns_ccw"]))
        out.append(patch)
    return out


def make_tiles(layers: list[np.ndarray], items: list[dict]) -> list[np.ndarray]:
    return [tile(patch) for patch in patches_for(layers, items)]


def _sym_block_starts(dim: int, bsize: int, count: int) -> list[int]:
    """Return flip-symmetric block start offsets covering ``[0, dim - bsize]``."""
    if dim <= bsize:
        return [0]
    span = dim - bsize
    if count <= 1:
        return [span // 2]
    half = count // 2
    left = [int(math.floor(span * i / (count - 1))) for i in range(half)]
    right = [span - v for v in reversed(left)]
    if count & 1:
        return left + [span // 2] + right
    return left + right


def _pair_corr(a: np.ndarray, b: np.ndarray) -> float:
    da = a - a.mean()
    db = b - b.mean()
    den = math.sqrt(float(np.dot(da, da)) * float(np.dot(db, db)))
    return float(np.dot(da, db) / den) if den > 1e-9 else 0.0


def _axis_spatial_coherence(
    bgr: np.ndarray,
    axis: np.ndarray,
    lag: int,
    *,
    peak_yx: tuple[int, int] | None = None,
) -> float:
    """Measure max 8-connected directional spatial autocorrelation at pixel offset ``lag``.

    Evaluates all pixels densely for ``h * w <= 500_000``, and evaluates a symmetric grid
    of contiguous ``48x48`` blocks plus a peak-centered ``64x64`` block for larger images
    so thin 1-px diagonal strokes are never skipped by strided sampling.
    """
    h, w = bgr.shape[:2]
    if max(h, w) <= lag:
        return 1.0

    if h * w <= 500_000:
        p = (bgr.reshape(-1, 3).astype(np.float32) @ axis).reshape(h, w)
        best = -1.0
        if w > lag:
            best = max(best, _pair_corr(p[:, :-lag].ravel(), p[:, lag:].ravel()))
        if h > lag:
            best = max(best, _pair_corr(p[:-lag, :].ravel(), p[lag:, :].ravel()))
        if h > lag and w > lag:
            best = max(best, _pair_corr(p[:-lag, :-lag].ravel(), p[lag:, lag:].ravel()))
            best = max(best, _pair_corr(p[:-lag, lag:].ravel(), p[lag:, :-lag].ravel()))
        return best

    bh = min(h, 48)
    bw = min(w, 48)
    blocks = [
        bgr[y : y + bh, x : x + bw]
        for y in _sym_block_starts(h, bh, 4)
        for x in _sym_block_starts(w, bw, 4)
    ]
    if peak_yx is not None:
        py, px = peak_yx
        pbh = min(h, 64)
        pbw = min(w, 64)
        y0 = max(0, min(h - pbh, py - pbh // 2))
        x0 = max(0, min(w - pbw, px - pbw // 2))
        blocks.append(bgr[y0 : y0 + pbh, x0 : x0 + pbw])

    ha: list[np.ndarray] = []
    hb: list[np.ndarray] = []
    va: list[np.ndarray] = []
    vb: list[np.ndarray] = []
    d1a: list[np.ndarray] = []
    d1b: list[np.ndarray] = []
    d2a: list[np.ndarray] = []
    d2b: list[np.ndarray] = []
    for blk in blocks:
        kh, kw = blk.shape[:2]
        p = (blk.reshape(-1, 3).astype(np.float32) @ axis).reshape(kh, kw)
        if kw > lag:
            ha.append(p[:, :-lag].ravel())
            hb.append(p[:, lag:].ravel())
        if kh > lag:
            va.append(p[:-lag, :].ravel())
            vb.append(p[lag:, :].ravel())
        if kh > lag and kw > lag:
            d1a.append(p[:-lag, :-lag].ravel())
            d1b.append(p[lag:, lag:].ravel())
            d2a.append(p[:-lag, lag:].ravel())
            d2b.append(p[lag:, :-lag].ravel())

    best = -1.0
    if ha:
        best = max(best, _pair_corr(np.concatenate(ha), np.concatenate(hb)))
    if va:
        best = max(best, _pair_corr(np.concatenate(va), np.concatenate(vb)))
    if d1a:
        best = max(best, _pair_corr(np.concatenate(d1a), np.concatenate(d1b)))
        best = max(best, _pair_corr(np.concatenate(d2a), np.concatenate(d2b)))
    return best


def ink_layers(image: np.ndarray):
    """Separate mixed inks by whitening color differences; skip single-color boards."""
    if image.ndim != 3 or image.shape[2] < 3:
        return
    bgr = image[:, :, :3] if image.shape[2] > 3 else image
    h, w = bgr.shape[:2]
    if h <= 0 or w <= 0:
        return
    sample = (
        cv.resize(bgr, (72, 72), interpolation=cv.INTER_NEAREST)
        .reshape(-1, 3)
        .astype(np.float32)
    )
    background = np.median(sample, axis=0)
    sample -= background
    values, vectors = np.linalg.eigh(sample.T @ sample)
    vmax = float(values[-1])
    if vmax <= 1e-12:
        return
    keep = values > 0.01 * vmax
    if keep.sum() < 2:
        return
    # Gate out spatially incoherent noise and JPEG 4:2:0 2x2 chroma-edge ringing
    # on monochrome/single-ink boards while preserving genuine multi-color inks.
    for j in range(len(values) - 1):
        if not keep[j]:
            continue
        axis = vectors[:, j]
        peak_yx = None
        if h * w > 500_000:
            peak_idx = int(np.argmax(np.abs(sample @ axis)))
            peak_yx = (
                int(((peak_idx // 72) + 0.5) * h / 72.0),
                int(((peak_idx % 72) + 0.5) * w / 72.0),
            )
        c1 = _axis_spatial_coherence(bgr, axis, 1, peak_yx=peak_yx)
        if c1 < 0.35:
            keep[j] = False
            continue
        c2 = _axis_spatial_coherence(bgr, axis, 2, peak_yx=peak_yx)
        if c2 < 0.40 and float(values[j]) <= 0.15 * vmax:
            keep[j] = False
    if keep.sum() < 2:
        return
    whiten = vectors[:, keep] / np.sqrt(values[keep])
    residual = sample @ whiten
    use_strips = h >= 8 and (h * w) >= _PARALLEL_FG_PIXELS
    cuts = np.linspace(0, h, 5, dtype=int) if use_strips else None

    transforms: list[np.ndarray] = []
    for _ in range(residual.shape[1]):
        direction = residual[int(np.argmax(np.linalg.norm(residual, axis=1)))]
        length = float(np.linalg.norm(direction))
        if length < 1e-6:
            break
        direction = direction / length
        weights = whiten @ direction
        gain = 255.0 / max(1e-6, float((sample @ weights).max()))
        transforms.append((np.r_[weights, -background @ weights] * gain).astype(np.float32))
        residual -= (residual @ direction)[:, None] * direction

    if not transforms:
        return

    if jev_fast.available():
        bgr_c = np.ascontiguousarray(bgr) if not bgr.flags.c_contiguous else bgr
        planes = jev_fast.project_bgr_planes(bgr_c, np.stack(transforms, axis=0))
        if planes is not None:
            yield from planes
            return

    for row in transforms:
        transform = row[None, :]
        if use_strips and cuts is not None:
            plane = np.empty((h, w), dtype=np.uint8)

            def _proj(idx: int, mat=transform, out=plane) -> None:
                y0, y1 = int(cuts[idx]), int(cuts[idx + 1])
                if y1 <= y0:
                    return
                out[y0:y1] = cv.transform(bgr[y0:y1], mat)

            list(_get_pool().map(_proj, range(4)))
            yield plane
        else:
            yield cv.transform(bgr, transform)


def _compute_plane_sizes(plane: np.ndarray) -> list[int]:
    """Compute consistent full-resolution foreground glyph sizes for a single ink plane."""
    h_img, w_img = plane.shape[:2]
    if min(h_img, w_img) < 3:
        return []
    _, mask = cv.threshold(plane, 0, 255, cv.THRESH_OTSU)
    return _glyph_sizes(mask, min_side=3, scale=1)


def windows(
    ink: np.ndarray,
    ref: np.ndarray,
    sizes=None,
    limit: int = 4,
    workers: int = 4,
) -> list[tuple[float, tuple[int, int, int, int]]]:
    """Dense multi-scale template retrieval for touching or disconnected icons."""
    h_img, w_img = ink.shape[:2]
    if min(h_img, w_img, *ref.shape[:2]) < 3 or not np.ptp(ref) or limit < 1:
        return []
    if sizes is None:
        sizes = _compute_plane_sizes(ink)

    typical = float(np.median(sizes)) if len(sizes) else min(h_img, w_img) ** 0.5
    step = max(1, min(math.ceil(typical / 10.0), min(h_img, w_img) // 4))
    shape = np.array(ref.shape[1::-1], dtype=np.float64) / max(ref.shape[:2])

    def template(size: float) -> np.ndarray:
        wh = tuple(max(1, round(v * size)) for v in shape)
        return cv.resize(ref, wh, interpolation=cv.INTER_AREA)

    def scaled(d: int) -> np.ndarray:
        return cv.resize(ink, None, fx=1.0 / d, fy=1.0 / d, interpolation=cv.INTER_AREA)

    board = scaled(step)
    fine_step = max(1, step // 2)
    fine = scaled(fine_step) if step > 1 else board

    def scan(n: int):
        small = n < 6
        source, stride = (fine, fine_step) if small else (board, step)
        tpl = template(n * step / stride)
        th, tw = tpl.shape
        if (
            min(th, tw) < 3
            or th > source.shape[0]
            or tw > source.shape[1]
            or not np.ptp(tpl)
        ):
            return []
        heat = cv.matchTemplate(source, tpl, cv.TM_CCOEFF_NORMED)
        hits = []
        for _ in range(limit):
            _, score, _, (x, y) = cv.minMaxLoc(heat)
            if score <= 0:
                break
            hits.append((float(score), n, x * stride, y * stride))
            heat[
                max(0, y - th // 2) : y + th // 2 + 1,
                max(0, x - tw // 2) : x + tw // 2 + 1,
            ] = 0
        return hits

    if workers == 4:
        peaks = [p for group in _get_pool().map(scan, range(4, 25)) for p in group]
    else:
        with ThreadPoolExecutor(max(1, workers)) as pool:
            peaks = [p for group in pool.map(scan, range(4, 25)) for p in group]

    if not peaks:
        return []

    # Prune weak/same-scale-duplicate coarse peaks before full-res refinement while
    # preserving adjacent scales n and n+1 whose refinement intervals differ.
    peaks.sort(key=lambda t: t[0], reverse=True)
    best_coarse = peaks[0][0]
    min_keep = max(limit * 4, 24)
    max_keep = max(limit * 8, 48)
    selected_peaks = []
    for sc, n, x, y in peaks:
        if len(selected_peaks) >= min_keep and sc < 0.45 * best_coarse:
            break
        rad = max(4, (n * step) // 3)
        if any(
            n == pn and abs(x - px) < rad and abs(y - py) < rad
            for _, pn, px, py in selected_peaks
        ):
            continue
        selected_peaks.append((sc, n, x, y))
        if len(selected_peaks) >= max_keep:
            break

    templates: dict[int, np.ndarray] = {}
    refined = []
    for _, n, x, y in selected_peaks:
        x0, y0 = max(0, x - step), max(0, y - step)
        best = 0.0
        box = None
        for size in range(n * step - step // 2, n * step + step // 2 + 1):
            if size not in templates:
                templates[size] = template(size)
            tpl = templates[size]
            th, tw = tpl.shape
            if min(tw, th) < 3 or not np.ptp(tpl):
                continue
            patch = ink[y0 : y + th + step, x0 : x + tw + step]
            if patch.shape[0] < th or patch.shape[1] < tw:
                continue
            _, score, _, (u, v) = cv.minMaxLoc(
                cv.matchTemplate(patch, tpl, cv.TM_CCOEFF_NORMED)
            )
            if score > best:
                best, box = float(score), (x0 + u, y0 + v, tw, th)
        if best > 0.0 and box is not None:
            refined.append((best, box))

    chosen: list[tuple[float, tuple[int, int, int, int]]] = []
    for score, (x, y, bw, bh) in sorted(refined, reverse=True):
        if all(
            abs(x + bw / 2 - a - c / 2) > max(bw, c) / 3
            or abs(y + bh / 2 - b - d / 2) > max(bh, d) / 3
            for _, (a, b, c, d) in chosen
        ):
            chosen.append((score, (x, y, bw, bh)))
        if len(chosen) == limit:
            break
    return chosen


def proposals(
    board: np.ndarray,
    ink: np.ndarray,
    ref: np.ndarray,
    candidates: list,
    limit: int,
    quarter_turns: bool = False,
    *,
    any_angle: bool = False,
    rotation_mode: str | None = None,
    n_angles: int = 72,
    primary_windows=None,
    sizes=None,
):
    """Merge contour proposals with spatially distinct dense window matches."""
    qt, aa = _resolve_rotation_mode(quarter_turns, any_angle, rotation_mode)
    norm_cands: list[tuple[float, tuple[int, int, int, int], float | None]] = []
    for entry in candidates:
        if len(entry) == 3:
            norm_cands.append((float(entry[0]), entry[1], float(entry[2])))
        else:
            norm_cands.append((float(entry[0]), entry[1], None))

    def _run_windows(
        plane: np.ndarray, tpl: np.ndarray, *, plane_sizes, win_limit: int
    ) -> list[tuple[float, tuple[int, int, int, int]]]:
        if plane_sizes is not None:
            return windows(plane, tpl, sizes=plane_sizes, limit=win_limit)
        return windows(plane, tpl, limit=win_limit)

    items: list[dict] = []
    if limit > 4:
        dense = []
        layers = [ink, *ink_layers(board)]
        if aa:
            ref_s = _prep_ref_for_rotation(ref, max_side=64)
            win_angles = [30.0 * k for k in range(12)]
            for channel, plane in enumerate(layers):
                if min(plane.shape[:2]) < 3:
                    continue
                plane_sizes = (
                    sizes
                    if (channel == 0 and sizes is not None)
                    else (_compute_plane_sizes(plane) if plane.size >= 400_000 else None)
                )
                for ang in win_angles:
                    tpl_rot = rotate_tight(ref_s, ang)
                    for sc, box in _run_windows(
                        plane,
                        tpl_rot,
                        plane_sizes=plane_sizes,
                        win_limit=max(2, limit // 3),
                    ):
                        dense.append(
                            (sc, box, round(ang / 90.0) % 4, ang, channel)
                        )
        else:
            for channel, plane in enumerate(layers):
                if min(plane.shape[:2]) < 3:
                    continue
                plane_sizes = (
                    sizes
                    if (channel == 0 and sizes is not None)
                    else (_compute_plane_sizes(plane) if (qt and plane.size >= 400_000) else None)
                )
                for k in range(4 if qt else 1):
                    hits = primary_windows if channel == 0 and k == 0 else None
                    if hits is None:
                        hits = _run_windows(
                            plane,
                            np.rot90(ref, k),
                            plane_sizes=plane_sizes,
                            win_limit=limit // 2,
                        )
                    for sc, box in hits:
                        dense.append((sc, box, k, float(k * 90), channel))
        dense.sort(reverse=True)
        max_win = limit // 2
        if dense and max_win > 0:
            kept_idx = nms_xywh(
                [entry[1] for entry in dense],
                [entry[0] for entry in dense],
                iou_threshold=0.5,
                max_keep=max_win,
            )
            for di in kept_idx:
                sc, box, k, ang, channel = dense[di]
                item = {
                    "correlation": sc,
                    "box_xywh": box,
                    "source": "window",
                    "turns_ccw": k,
                    "layer": channel,
                }
                if aa:
                    item["angle_deg"] = ang
                items.append(item)
    else:
        layers = [ink]

    if norm_cands and items and _iou(norm_cands[0][1], items[0]["box_xywh"]) > 0.5:
        sc0, box0, ang0 = norm_cands[0]
        win0 = items[0]
        win_box = win0["box_xywh"]
        win_layer = int(win0.get("layer", 0))
        # Promote an overlapping contour onto items[0] only when the winning dense
        # window came from the same primary ink layer (never clobbering a clean
        # color-separated layer) and either matches the exact window box or equals/beats
        # the window apples-to-apples without tolerance-slack degradation.
        promote = False
        if win_layer == 0:
            if box0 == win_box:
                promote = True
            else:
                cnt_patch = crop(ink, box0)
                win_patch = crop(layers[0], win_box)
                if aa:
                    pair_sc, _ = match_any_angle(
                        [cnt_patch, win_patch], ref, n_angles=n_angles, refine_top=2
                    )
                else:
                    pair_sc = correlations(
                        [cnt_patch, win_patch], ref, quarter_turns=qt
                    ).max(axis=1)
                cnt_eval, win_eval = float(pair_sc[0]), float(pair_sc[1])
                promote = (cnt_eval >= win_eval - 1e-4) and (
                    max(sc0, cnt_eval) >= float(win0["correlation"]) - 1e-4
                )
        if promote:
            updated = {
                "source": "contour",
                "correlation": sc0,
                "box_xywh": box0,
                "also_top_contour": True,
                "window_xywh": win_box,
                "turns_ccw": win0["turns_ccw"],
                "layer": 0,
            }
            if aa:
                eff_ang = ang0 if ang0 is not None else win0.get("angle_deg", 0.0)
                updated["angle_deg"] = eff_ang
                updated["turns_ccw"] = round(eff_ang / 90.0) % 4
            items[0] = updated

    cand_angles: list[float] = [0.0] * len(norm_cands)
    cand_turns: list[int] = [0] * len(norm_cands)
    if norm_cands:
        if aa:
            if all(a is not None for _, _, a in norm_cands):
                cand_angles = [float(a) for _, _, a in norm_cands]
            else:
                _, est = match_any_angle(
                    [crop(ink, b) for _, b, _ in norm_cands],
                    ref,
                    n_angles=n_angles,
                    refine_top=len(norm_cands),
                )
                cand_angles = [float(a) for a in est]
            cand_turns = [round(a / 90.0) % 4 for a in cand_angles]
        elif qt:
            turns_arr = correlations(
                [crop(ink, b) for _, b, _ in norm_cands], ref, quarter_turns=True
            ).argmax(axis=1)
            cand_turns = turns_arr.tolist()
            cand_angles = [float(k * 90) for k in cand_turns]

    for (sc, box, _), k, ang in zip(
        norm_cands, cand_turns, cand_angles, strict=True
    ):
        if len(items) >= limit:
            break
        if limit > 4 and any(_iou(c["box_xywh"], box) > 0.5 for c in items):
            continue
        item = {
            "correlation": sc,
            "box_xywh": box,
            "source": "contour",
            "turns_ccw": k,
            "layer": 0,
        }
        if aa:
            item["angle_deg"] = ang
        items.append(item)
    return layers, items
