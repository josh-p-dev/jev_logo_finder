"""Computed glitch art, '07 scene OS chrome, and modern CV HUD primitives (NumPy + Pillow).

Cohesive aesthetic — "'07 scene × glitched × modern CV":
  - Real NumPy luminance-threshold pixel-sorting + horizontal RGB channel-split tears
  - Fine 1px ordered 8x8 Bayer halftone dither & subtle micro-dot grid
  - Crisp 4px '07 scene checkerboard strips & diagonal /// stripe OS titlebars
  - Soft feathered drop shadows under cascading '07 hot-pink/black/white OS windows
  - Clean heavy grotesque display typography (Segoe UI Black / Arial Black) with
    surgical 2px cyan/hot-pink RGB chromatic edge split + iridescent accent bar
  - Minimalist modern Computer Vision tracking HUD (hairline boxes + dashed vector tethers)
  - Sleek translucent audio micro-bar with crisp rainbow micro-EQ
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

from jev_finder import jev_fast

# ---------------------------------------------------------------------------
# Palette (Stark Obsidian, Pure White, Surgical Hot-Pink, Electric Cyan, Acid Lime)
# ---------------------------------------------------------------------------
OBSIDIAN = (6, 6, 10)
OBSIDIAN_PANEL = (10, 11, 18)
SLATE_DARK = (16, 18, 28)
PURE_WHITE = (255, 255, 255)
SILVER_ICE = (232, 238, 248)
SILVER_MID = (166, 178, 198)
SILVER_MUTED = (110, 122, 144)
HOT_PINK = (255, 30, 138)
HOT_PINK_DEEP = (176, 14, 96)
ELECTRIC_CYAN = (0, 240, 255)
ACID_LIME = (204, 255, 0)
VIOLET_GLITCH = (156, 77, 255)

# 4x4 Bayer ordered dithering threshold matrix.
_BAYER_4X4 = (
    np.array(
        [
            [0, 8, 2, 10],
            [12, 4, 14, 6],
            [3, 11, 1, 9],
            [15, 7, 13, 5],
        ],
        dtype=np.float32,
    )
    / 16.0
)

# 8x8 Bayer ordered dithering threshold matrix normalized to [0, 1).
_BAYER_8X8 = (
    np.array(
        [
            [0, 32, 8, 40, 2, 34, 10, 42],
            [48, 16, 56, 24, 50, 18, 58, 26],
            [12, 44, 4, 36, 14, 46, 6, 38],
            [60, 28, 52, 20, 62, 30, 54, 22],
            [3, 35, 11, 43, 1, 33, 9, 41],
            [51, 19, 59, 27, 49, 17, 57, 25],
            [15, 47, 7, 39, 13, 45, 5, 37],
            [63, 31, 55, 23, 61, 29, 53, 21],
        ],
        dtype=np.float32,
    )
    / 64.0
)


# ---------------------------------------------------------------------------
# Easing & Spring Kinematics (Cubic-Bezier [0.16, 1, 0.3, 1] Expo-Out)
# ---------------------------------------------------------------------------
def clamp01(t: float) -> float:
    return 0.0 if t <= 0.0 else (1.0 if t >= 1.0 else float(t))


def cubic_bezier_y(t: float, x1: float = 0.16, y1: float = 1.0, x2: float = 0.3, y2: float = 1.0) -> float:
    """Evaluate exact cubic-bezier(x1, y1, x2, y2) easing at normalized time t."""
    t = clamp01(t)
    if t in (0.0, 1.0):
        return t
    u = t
    for _ in range(6):
        inv = 1.0 - u
        bx = 3.0 * inv * inv * u * x1 + 3.0 * inv * u * u * x2 + u * u * u
        dbx = 3.0 * inv * inv * x1 + 6.0 * inv * u * (x2 - x1) + 3.0 * u * u * (1.0 - x2)
        if abs(dbx) < 1e-6:
            break
        u = clamp01(u - (bx - t) / dbx)
    inv = 1.0 - u
    return 3.0 * inv * inv * u * y1 + 3.0 * inv * u * u * y2 + u * u * u


def ease_expo_out(t: float) -> float:
    """Signature expo-out curve [0.16, 1, 0.3, 1]."""
    return cubic_bezier_y(t, 0.16, 1.0, 0.3, 1.0)


def spring_step(
    value: float,
    velocity: float,
    target: float,
    dt: float,
    *,
    stiffness: float = 220.0,
    damping: float = 28.0,
) -> tuple[float, float]:
    """Critically damped spring integrator for smooth interactive motion."""
    accel = stiffness * (target - value) - damping * velocity
    velocity = velocity + accel * dt
    value = value + velocity * dt
    return value, velocity


# ---------------------------------------------------------------------------
# Unified Cohesive Typography System (Heavy Grotesque + Clean Mono ONLY)
# ---------------------------------------------------------------------------
_FONT_CANDIDATES: dict[str, list[str]] = {
    "grotesque_black": [
        r"C:\Windows\Fonts\ariblk.ttf",
        r"C:\Windows\Fonts\seguibl.ttf",
        r"C:\Windows\Fonts\segoeuib.ttf",
        "/System/Library/Fonts/Supplemental/Arial Black.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ],
    "grotesque_bold": [
        r"C:\Windows\Fonts\segoeuib.ttf",
        r"C:\Windows\Fonts\bahnschrift.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ],
    "grotesque_light": [
        r"C:\Windows\Fonts\segoeuisl.ttf",
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\bahnschrift.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ],
    "mono": [
        r"C:\Windows\Fonts\CascadiaMono.ttf",
        r"C:\Windows\Fonts\consola.ttf",
        "/System/Library/Fonts/Menlo.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    ],
    "mono_bold": [
        r"C:\Windows\Fonts\consolab.ttf",
        r"C:\Windows\Fonts\CascadiaMono.ttf",
        r"C:\Windows\Fonts\courbd.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    ],
}


@lru_cache(maxsize=256)
def load_font(role: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a crisp TrueType font by cohesive role with cross-platform fallback."""
    candidates = _FONT_CANDIDATES.get(role, _FONT_CANDIDATES["grotesque_bold"])
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=max(6, size))
            except OSError:
                continue
    return ImageFont.load_default()


def draw_tracked_text(
    draw: ImageDraw.ImageDraw,
    xy: tuple[float, float],
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    fill: tuple[int, ...],
    tracking: float = 0.0,
) -> float:
    """Render text with exact letter tracking; returns total drawn width."""
    x, y = float(xy[0]), float(xy[1])
    if abs(tracking) < 1.2:
        draw.text((x, y), text, font=font, fill=fill)
        return float(draw.textlength(text, font=font))
    start_x = x
    for idx, ch in enumerate(text):
        draw.text((x, y), ch, font=font, fill=fill)
        x += draw.textlength(ch, font=font) + (tracking if idx < len(text) - 1 else 0.0)
    return x - start_x


_DUMMY_DRAW = ImageDraw.Draw(Image.new("RGBA", (1, 1)))


def measure_tracked_text(
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    tracking: float = 0.0,
) -> tuple[float, float]:
    """Measure tracked text bounding width and height."""
    if not text:
        return 0.0, 0.0
    bbox = _DUMMY_DRAW.textbbox((0, 0), text, font=font)
    h = float(bbox[3] - bbox[1])
    if abs(tracking) < 1.2:
        return float(bbox[2] - bbox[0]), h
    w = sum(_DUMMY_DRAW.textlength(ch, font=font) for ch in text) + tracking * max(0, len(text) - 1)
    return float(w), h


@lru_cache(maxsize=64)
def _render_rgb_split_sprite(
    text: str,
    size: int,
    tracking_q: int,
    prefix: str,
    prefix_color: tuple[int, int, int],
    shift_px: int,
) -> Image.Image | None:
    tracking = tracking_q / 100.0
    ss = 2
    font = load_font("grotesque_black", size * ss)
    full = prefix + text
    pw, ph = measure_tracked_text(full, font, tracking=tracking * ss)
    pad = 16 * ss
    lw = max(16, math.ceil(pw) + pad * 2)
    lh = max(16, math.ceil(ph * 1.45) + pad * 2)

    layer = Image.new("RGBA", (lw, lh), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    sh = shift_px * ss

    # 1. Left hot-pink chromatic split ghost
    draw_tracked_text(draw, (pad - sh, pad + 1), full, font, fill=(*HOT_PINK, 210), tracking=tracking * ss)
    # 2. Right electric-cyan chromatic split ghost
    draw_tracked_text(draw, (pad + sh, pad - 1), full, font, fill=(*ELECTRIC_CYAN, 210), tracking=tracking * ss)
    # 3. Crisp primary strokes on top (hot-pink '*' prefix + pure stark white main wordmark)
    cx = float(pad)
    if prefix:
        w_pre = draw_tracked_text(draw, (cx, pad), prefix, font, fill=(*prefix_color, 255), tracking=tracking * ss)
        cx += w_pre + tracking * ss
    draw_tracked_text(draw, (cx, pad), text, font, fill=(*PURE_WHITE, 255), tracking=tracking * ss)

    bbox = layer.getbbox()
    if bbox is None:
        return None
    cropped = layer.crop(bbox)
    return cropped.resize((max(1, cropped.width // ss), max(1, cropped.height // ss)), Image.Resampling.LANCZOS)


def draw_rgb_split_display(
    canvas: Image.Image,
    xy: tuple[float, float],
    text: str,
    *,
    size: int = 64,
    tracking: float = -1.6,
    prefix: str = "",
    prefix_color: tuple[int, int, int] = HOT_PINK,
    shift_px: int = 2,
) -> tuple[int, int, int, int]:
    """Render razor-sharp heavy grotesque type with surgical 2px cyan/hot-pink RGB edge split.

    Matches the exact iconic typography of hero-banner-dark.png (`*typesafe logo finder`).
    Returns the rendered bounding box ``(x0, y0, x1, y1)``.
    """
    down = _render_rgb_split_sprite(text, size, round(tracking * 100), prefix, prefix_color, shift_px)
    if down is None:
        return (int(xy[0]), int(xy[1]), int(xy[0]), int(xy[1]))
    dx, dy = round(xy[0]), round(xy[1])
    canvas.alpha_composite(down, (dx, dy))
    return (dx, dy, dx + down.width, dy + down.height)


# ---------------------------------------------------------------------------
# Real Computed Glitch Art (Luminance Pixel-Sorting + RGB Tears + 1px Bayer Halftone)
# ---------------------------------------------------------------------------
def bayer_tile(height: int, width: int) -> np.ndarray:
    """Tile the 8x8 Bayer matrix across (height, width)."""
    ry = (height + 7) // 8
    rx = (width + 7) // 8
    return np.tile(_BAYER_8X8, (ry, rx))[:height, :width]


def bayer_dither_rgb(
    rgb: np.ndarray,
    *,
    levels: int = 4,
    strength: float = 1.0,
) -> np.ndarray:
    """Apply ordered 4x4 Bayer halftone quantization to an `(H, W, 3)` uint8 RGB array.

    Uses the native Rust LUT kernel when `jev_fast` is available, with an exact
    pure-NumPy fallback otherwise.
    """
    arr = np.ascontiguousarray(rgb, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
        raise ValueError(f"Expected non-empty (H, W, 3) RGB uint8 array, got {arr.shape}")
    if jev_fast.available():
        rust_out = jev_fast.bayer_dither_rgb(arr, levels=levels, strength=strength)
        if rust_out is not None:
            return rust_out

    h, w = arr.shape[:2]
    lv = max(2, min(256, int(levels)))
    max_idx = np.float32(lv - 1)
    step = np.float32(255.0) / max_idx
    inv_step = max_idx / np.float32(255.0)
    str_c = np.float32(min(4.0, max(0.0, float(strength))) if math.isfinite(strength) else 1.0)
    amp = step * str_c

    b4 = ((_BAYER_4X4 * np.float32(16.0) + np.float32(0.5)) / np.float32(16.0) - np.float32(0.5)) * amp
    tile = np.tile(b4, ((h + 3) // 4, (w + 3) // 4))[:h, :w, None]
    shifted = np.clip(arr.astype(np.float32) + tile, np.float32(0.0), np.float32(255.0))
    q = np.floor(shifted * inv_step + np.float32(0.5))
    return np.clip(np.floor(q * step + np.float32(0.5)), np.float32(0.0), np.float32(255.0)).astype(np.uint8)


def pixel_sort_glitch_rgb(
    rgb: np.ndarray,
    *,
    phase: float = 0.0,
    strength: float = 1.0,
    seed: int = 2007,
) -> np.ndarray:
    """Apply vertical luminance column pixel-sort + 4x4 Bayer wave + RGB chromatic tears.

    Uses the native Rust single-pass kernel when `jev_fast` is available, with an
    exact pure-NumPy fallback otherwise.
    """
    arr = np.ascontiguousarray(rgb, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
        raise ValueError(f"Expected non-empty (H, W, 3) RGB uint8 array, got {arr.shape}")
    if jev_fast.available():
        rust_out = jev_fast.pixel_sort_glitch_rgb(
            arr,
            phase=phase,
            strength=strength,
            seed=seed,
        )
        if rust_out is not None:
            return rust_out

    h, w = arr.shape[:2]
    str_c = min(4.0, max(0.0, float(strength))) if math.isfinite(strength) else 1.0
    phase_c = float(phase) if math.isfinite(phase) else 0.0

    # 1. Integer BT.601 luminance 4-band vertical column stable sort.
    luma8 = (
        (
            77 * arr[:, :, 0].astype(np.uint32)
            + 150 * arr[:, :, 1].astype(np.uint32)
            + 29 * arr[:, :, 2].astype(np.uint32)
            + 128
        )
        >> 8
    ).astype(np.uint8)
    sorted_arr = arr.copy()
    band_spans = (
        (0, h // 2, False),
        (h // 4, (h * 3) // 4, True),
        (h // 2, h, False),
        (h // 6, (h * 5) // 6, True),
    )
    all_cols = np.arange(w)
    for idx_b, (y0, y1, reverse) in enumerate(band_spans):
        if y1 - y0 < 4:
            continue
        sel_cols = all_cols[(all_cols & 3) == idx_b]
        if sel_cols.size == 0:
            continue
        order = np.argsort(luma8[y0:y1, sel_cols], axis=0, kind="stable")
        if reverse:
            order = order[::-1]
        sorted_arr[y0:y1, sel_cols] = arr[y0 + order, sel_cols[None, :]]

    # 2. Separable 2D wave + 4x4 Bayer halftone blend with vertical y_roll.
    xs = np.arange(w, dtype=np.uint32)
    h_u = (xs * np.uint32(2_654_435_761) + np.uint32((int(seed) & 0xFFFFFFFF) * 2_246_822_519 & 0xFFFFFFFF))
    h_u = h_u ^ (h_u >> np.uint32(16))
    h_u = h_u * np.uint32(0x7FEB352D)
    h_u = h_u ^ (h_u >> np.uint32(15))
    col_phase = (h_u & np.uint32(0xFFFF)).astype(np.float32) * np.float32(2.0 * math.pi / 65_536.0)

    nx_1d = np.arange(w, dtype=np.float32) / np.float32(max(1, w - 1)) if w > 1 else np.zeros(1, dtype=np.float32)
    ny_1d = np.arange(h, dtype=np.float32) / np.float32(max(1, h - 1)) if h > 1 else np.zeros(1, dtype=np.float32)
    row_w = (np.float32(0.5) + np.float32(0.28) * np.sin(ny_1d * np.float32(5.2) - np.float32(phase_c * 1.85)))[:, None]
    col_w = (np.float32(0.22) * np.sin(nx_1d * np.float32(7.0) + np.float32(phase_c * 1.15) + col_phase))[None, :]
    edge_1d = np.clip(
        (
            np.float32(0.85) * np.exp(-(((nx_1d - np.float32(0.07)) / np.float32(0.14)) ** 2))
            + np.float32(0.88) * np.exp(-(((nx_1d - np.float32(0.93)) / np.float32(0.14)) ** 2))
            + np.float32(0.34)
        )
        * np.float32(str_c),
        np.float32(0.22),
        np.float32(1.15),
    )
    bayer4_thr = np.tile(_BAYER_4X4 * np.float32(0.82), ((h + 3) // 4, (w + 3) // 4))[:h, :w]
    use_sort = ((row_w + col_w) * edge_1d[None, :]) > bayer4_thr

    y_roll = int(math.floor(phase_c * 24.0 + 0.5) if phase_c >= 0 else math.ceil(phase_c * 24.0 - 0.5)) % max(1, h)
    if y_roll == 0:
        out = np.where(use_sort[..., None], sorted_arr, arr)
    else:
        out = arr.copy()
        m_top = use_sort[:y_roll]
        out[:y_roll][m_top] = sorted_arr[h - y_roll :][m_top]
        m_bot = use_sort[y_roll:]
        out[y_roll:][m_bot] = sorted_arr[: h - y_roll][m_bot]

    # 3. Rolling horizontal RGB chromatic tear pulses.
    if w >= 2 and h >= 4:
        cyan_half = np.array([ELECTRIC_CYAN[0] // 2, ELECTRIC_CYAN[1] // 2, ELECTRIC_CYAN[2] // 2], dtype=np.uint8)
        pink_half = np.array([HOT_PINK[0] // 2, HOT_PINK[1] // 2, HOT_PINK[2] // 2], dtype=np.uint8)
        span_h = max(1, h - 8)
        for idx in range(6):
            burst = abs(math.sin(phase_c * (2.6 + idx * 0.57) + idx * 1.9))
            if burst < 0.35:
                continue
            ty = min(h - 1, int((idx * 53.0 + phase_c * (24.0 + idx * 7.0)) % span_h) + 2)
            th = min(1 + (idx % 3), h - ty)
            shift_f = (burst - 0.35) * 16.0 * (1.0 if idx % 2 == 0 else -1.0) * str_c
            shift = int(math.floor(shift_f + 0.5) if shift_f >= 0 else math.ceil(shift_f - 0.5))
            if shift != 0:
                band = out[ty : ty + th].copy()
                out[ty : ty + th, :, 0] = np.roll(band[:, :, 0], -shift, axis=1)
                out[ty : ty + th, :, 2] = np.roll(band[:, :, 2], shift, axis=1)
            if burst > 0.78:
                half_col = cyan_half if (idx % 2 == 0) else pink_half
                out[ty, :, :] = np.minimum(255, (out[ty, :, :] >> 1).astype(np.uint16) + half_col).astype(np.uint8)
    return out


def apply_bayer_dissolve(
    top: Image.Image,
    bottom: Image.Image,
    alpha_field: np.ndarray,
) -> Image.Image:
    """Composite `top` over `bottom` using a crisp 1px ordered 8x8 Bayer halftone mask."""
    a = np.asarray(top if top.mode == "RGBA" else top.convert("RGBA"), dtype=np.uint8)
    b = np.asarray(bottom if bottom.mode == "RGBA" else bottom.convert("RGBA"), dtype=np.uint8)
    h, w = a.shape[:2]
    keep = (alpha_field > bayer_tile(h, w))[..., None]
    return Image.fromarray(np.where(keep, a, b), mode="RGBA")


def build_glitched_puzzle_art(
    source_image: Image.Image,
    width: int = 1280,
    height: int = 720,
    *,
    phase: float = 0.0,
    seed: int = 2007,
    desaturate: float = 1.0,
    brightness: float = 0.88,
    glitch_strength: float = 1.0,
) -> Image.Image:
    """Transform a real source image into genuine NumPy computed glitch art.

    Applies:
      1. Real luminance-threshold vertical pixel-sorting drips (1px resolution)
      2. Crisp horizontal RGB channel-split glitch tears (cyan/hot-pink offset)
      3. Subtle iridescent holographic interference on sorted bright streaks
      4. Ordered 8x8 Bayer 1px halftone vignette into deep #06060A obsidian
    """
    rng = np.random.default_rng(seed)
    src = source_image.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
    if desaturate < 0.999:
        src = ImageEnhance.Color(src).enhance(desaturate)
    if abs(brightness - 1.0) > 1e-3:
        src = ImageEnhance.Brightness(src).enhance(brightness)

    arr = np.asarray(src, dtype=np.uint8).copy()
    luma = (0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]).astype(np.float32)

    # 1. Real luminance-threshold vertical 1px pixel-sorting streaks!
    # Sort vertical spans along artistic bands (outer flanks + expressive diagonal drips)
    xs_norm = np.linspace(0.0, 1.0, width, dtype=np.float32)
    band_prob = np.clip(
        (
            0.78 * np.exp(-((xs_norm - 0.07) / 0.11) ** 2)
            + 0.82 * np.exp(-((xs_norm - 0.93) / 0.11) ** 2)
            + 0.34 * np.exp(-((xs_norm - 0.32) / 0.12) ** 2)
            + 0.34 * np.exp(-((xs_norm - 0.68) / 0.12) ** 2)
        )
        * glitch_strength,
        0.04,
        0.92,
    )
    sort_cols = np.where(rng.random(width) < band_prob)[0]
    for c in sort_cols:
        col_luma = luma[:, c]
        # Find bright threshold spans to sort organically (true threshold pixel-sorting!)
        lo_thr = float(rng.uniform(22.0, 48.0))
        hi_thr = float(rng.uniform(195.0, 248.0))
        active = (col_luma >= lo_thr) & (col_luma <= hi_thr)
        # Pick 1-2 contiguous streaks per selected column
        y_start = int(rng.integers(0, max(1, height - 90)))
        span = int(rng.integers(48, min(height - y_start, int(height * 0.44))))
        y_end = y_start + span
        if active[y_start:y_end].sum() > 14:
            seg = arr[y_start:y_end, c]
            seg_luma = col_luma[y_start:y_end]
            order = np.argsort(seg_luma)
            if rng.random() < 0.38:
                order = order[::-1]
            sorted_seg = seg[order].astype(np.float32)
            # Subtle holographic cyan/chartreuse/pink chromatic shimmer on sorted tail
            u = np.linspace(0.0, 1.0, span, dtype=np.float32)
            shimmer_w = (u**1.6) * (0.28 * glitch_strength)
            tint = np.empty_like(sorted_seg)
            tint[:, 0] = 140.0 + 115.0 * np.sin(u * 5.0 + phase + c * 0.02)
            tint[:, 1] = 120.0 + 130.0 * np.sin(u * 5.0 + 2.1 + phase)
            tint[:, 2] = 160.0 + 95.0 * np.sin(u * 5.0 + 4.0 + phase)
            blended = sorted_seg * (1.0 - shimmer_w[:, None]) + tint * shimmer_w[:, None]
            arr[y_start:y_end, c] = np.clip(blended, 0, 255).astype(np.uint8)

    # 2. Surgical horizontal RGB channel-split glitch tears (razor 2..10px horizontal slices!)
    n_tears = round(22 * glitch_strength)
    for _ in range(n_tears):
        ty = int(rng.integers(8, height - 16))
        th = int(rng.integers(2, 11))
        shift_r = int(rng.integers(-18, 19))
        shift_b = int(rng.integers(-18, 19))
        if shift_r == 0 and shift_b == 0:
            shift_r, shift_b = -8, 8
        band = arr[ty : ty + th].copy()
        arr[ty : ty + th, :, 0] = np.roll(band[:, :, 0], shift_r, axis=1)
        arr[ty : ty + th, :, 2] = np.roll(band[:, :, 2], shift_b, axis=1)
        # Occasional crisp 1px cyan/pink tear hairline
        if rng.random() < 0.45:
            col = ELECTRIC_CYAN if rng.random() < 0.5 else HOT_PINK
            tx0 = int(rng.integers(0, width // 2))
            tx1 = min(width, tx0 + int(rng.integers(90, 420)))
            arr[ty, tx0:tx1] = (
                arr[ty, tx0:tx1].astype(np.float32) * 0.45 + np.array(col, dtype=np.float32) * 0.55
            ).astype(np.uint8)

    # 3. Subtle global 2px optical RGB chromatic offset on bright highlights only
    luma_post = (0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]) / 255.0
    hi_mask = np.clip((luma_post - 0.25) * 1.5, 0.0, 1.0) * (0.42 * glitch_strength)
    r_shift = np.roll(arr[:, :, 0].astype(np.float32), -2, axis=1)
    b_shift = np.roll(arr[:, :, 2].astype(np.float32), 2, axis=1)
    out = arr.astype(np.float32)
    out[:, :, 0] = out[:, :, 0] * (1.0 - hi_mask) + np.maximum(out[:, :, 0], r_shift) * hi_mask
    out[:, :, 2] = out[:, :, 2] * (1.0 - hi_mask) + np.maximum(out[:, :, 2], b_shift) * hi_mask

    # 4. Crisp 1px ordered 8x8 Bayer halftone vignette melting gently toward obsidian
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    nx = (xx / max(1, width - 1)) * 2.0 - 1.0
    ny = (yy / max(1, height - 1)) * 2.0 - 1.0
    dist = np.sqrt(nx * nx * 0.85 + ny * ny * 1.05)
    # Keep rich glitched art visible everywhere while framing edges smoothly
    keep_prob = np.clip(1.22 - dist * 0.48, 0.34, 1.0)
    bayer = bayer_tile(height, width)
    dither_keep = (keep_prob > bayer * 0.65).astype(np.float32)
    vig_w = (0.52 + 0.48 * dither_keep) * np.clip(1.12 - dist * 0.30, 0.42, 1.0)
    obs = np.array(OBSIDIAN, dtype=np.float32)[None, None, :]
    final = obs * (1.0 - vig_w[..., None]) + out * vig_w[..., None]

    rgba = np.dstack([np.clip(final, 0, 255).astype(np.uint8), np.full((height, width), 255, dtype=np.uint8)])
    return Image.fromarray(rgba, mode="RGBA")


class LiveGlitchBackdrop:
    """Ultra-fast vectorized real-time procedural pixel-sort & RGB-tear shader.

    Computes vertical luminance pixel-sorting via vectorized NumPy `argsort(..., axis=0)`
    at compact shader resolution (~10 ms init — zero 400 ms spikes!) and renders
    living continuous pixel-sort waves + horizontal RGB glitch tears in < 3 ms/frame.
    """

    def __init__(
        self,
        source_image: Image.Image,
        width: int,
        height: int,
        *,
        seed: int = 2007,
        desaturate: float = 1.0,
        brightness: float = 0.86,
        glitch_strength: float = 1.05,
    ) -> None:
        self.width = width
        self.height = height
        glitch_strength = (
            max(0.0, min(4.0, float(glitch_strength)))
            if math.isfinite(glitch_strength)
            else 0.0
        )
        self.glitch_strength = glitch_strength
        self.seed = seed

        # Compact internal shader buffer (half-res when >= 640px wide) keeps init < 12 ms & render < 3 ms!
        sw = width // 2 if width >= 640 else width
        sh = height // 2 if height >= 360 else height
        self._sw = sw
        self._sh = sh

        rgb_src = source_image if source_image.mode == "RGB" else source_image.convert("RGB")
        src = rgb_src.resize((sw, sh), Image.Resampling.BILINEAR)
        if desaturate < 0.999:
            src = ImageEnhance.Color(src).enhance(desaturate)
        if abs(brightness - 1.0) > 1e-3:
            src = ImageEnhance.Brightness(src).enhance(brightness)

        base = np.asarray(src, dtype=np.uint8)
        rng = np.random.default_rng(seed)
        luma = (0.299 * base[:, :, 0] + 0.587 * base[:, :, 1] + 0.114 * base[:, :, 2]).astype(np.float32)

        # Vectorized column pixel-sorting across 4 vertical bands (4 C-speed argsorts instead of 1,280 loops!)
        sorted_arr = base.copy()
        cols = np.arange(sw)[None, :]
        band_spans = (
            (0, sh // 2, False),
            (sh // 4, (sh * 3) // 4, True),
            (sh // 2, sh, False),
            (sh // 6, (sh * 5) // 6, True),
        )
        for idx_b, (y0, y1, reverse) in enumerate(band_spans):
            if y1 - y0 < 8:
                continue
            col_mask = (np.arange(sw) % 4) == idx_b
            sel_cols = np.flatnonzero(col_mask)
            if sel_cols.size == 0:
                continue
            order = np.argsort(luma[y0:y1, sel_cols], axis=0)
            if reverse:
                order = order[::-1]
            sorted_arr[y0:y1, sel_cols] = base[y0 + order, sel_cols[None, :]]
        del cols

        # Pre-bake radial vignette + subtle holographic iridescence once at init!
        ny_1d = np.linspace(0.0, 1.0, sh, dtype=np.float32)
        nx_1d = np.linspace(0.0, 1.0, sw, dtype=np.float32)
        cx_n = (nx_1d * 2.0 - 1.0)[None, :]
        cy_n = (ny_1d * 2.0 - 1.0)[:, None]
        dist = np.sqrt(cx_n * cx_n * 0.85 + cy_n * cy_n * 1.05)
        vig = np.clip(1.12 - dist * 0.30, 0.42, 1.0).astype(np.float32)[..., None]
        obs = np.array(OBSIDIAN, dtype=np.float32)[None, None, :]

        irid = np.empty((sh, 1, 3), dtype=np.float32)
        irid[:, 0, 0] = 140.0 + 115.0 * np.sin(ny_1d * 6.0)
        irid[:, 0, 1] = 125.0 + 125.0 * np.sin(ny_1d * 6.0 + 2.1)
        irid[:, 0, 2] = 165.0 + 90.0 * np.sin(ny_1d * 6.0 + 4.1)
        shimmer_w = min(0.32, 0.22 * glitch_strength)
        sorted_f = sorted_arr.astype(np.float32) * (1.0 - shimmer_w) + irid * shimmer_w

        self.base_rgb = np.clip(base.astype(np.float32) * vig + obs * (1.0 - vig), 0, 255).astype(np.uint8)
        self.sorted_rgb = np.clip(sorted_f * vig + obs * (1.0 - vig), 0, 255).astype(np.uint8)

        self.ny_1d = ny_1d
        self.nx_1d = nx_1d
        self.edge_1d = np.clip(
            (
                0.85 * np.exp(-((nx_1d - 0.07) / 0.14) ** 2)
                + 0.88 * np.exp(-((nx_1d - 0.93) / 0.14) ** 2)
                + 0.34
            )
            * glitch_strength,
            0.22,
            1.15,
        ).astype(np.float32)
        self.col_phase_1d = rng.uniform(0.0, 2.0 * math.pi, size=(sw,)).astype(np.float32)
        self.bayer_thr = (bayer_tile(sh, sw) * 0.82).astype(np.float32)
        self._cyan_half = np.array([ELECTRIC_CYAN[0] // 2, ELECTRIC_CYAN[1] // 2, ELECTRIC_CYAN[2] // 2], dtype=np.uint8)
        self._pink_half = np.array([HOT_PINK[0] // 2, HOT_PINK[1] // 2, HOT_PINK[2] // 2], dtype=np.uint8)
        self._rgba_buf: np.ndarray | None = None

    def render(self, phase: float) -> Image.Image:
        """Render one living procedural glitch frame at continuous time `phase` (seconds)."""
        if not math.isfinite(phase):
            phase = 0.0
        strength = (
            max(0.0, min(4.0, float(self.glitch_strength)))
            if math.isfinite(self.glitch_strength)
            else 0.0
        )
        sw, sh = self._sw, self._sh
        if jev_fast.available():
            if self._rgba_buf is None:
                self._rgba_buf = np.empty((self.height, self.width, 4), dtype=np.uint8)
            rgba = jev_fast.live_glitch_frame_rgba(
                self.base_rgb,
                self.sorted_rgb,
                self.edge_1d,
                self.col_phase_1d,
                out_width=self.width,
                out_height=self.height,
                phase=phase,
                glitch_strength=strength,
                out_buf=self._rgba_buf,
            )
            if rgba is not None:
                img = Image.fromarray(rgba, mode="RGBA")
                draw_checkerboard_strip(img, (0, 0, 8, self.height), cell=4, alpha=165)
                draw_checkerboard_strip(img, (self.width - 8, 0, self.width, self.height), cell=4, alpha=165)
                draw_iridescent_glitch_edge_bars(img, margin=12, top=14, bottom=self.height - 14, seed=self.seed + int(phase * 6.0))
                return img

        # 1. Continuous separable 2D pixel-sort melt wave + ordered 8x8 Bayer halftone mask
        row_w = (0.5 + 0.28 * np.sin(self.ny_1d * 5.2 - phase * 1.85))[:, None]
        col_w = (0.22 * np.sin(self.nx_1d * 7.0 + phase * 1.15 + self.col_phase_1d))[None, :]
        melt = (row_w + col_w) * self.edge_1d[None, :]
        use_sort = melt > self.bayer_thr

        y_roll = round(phase * 24.0) % max(1, sh)
        if y_roll == 0:
            arr = np.where(use_sort[..., None], self.sorted_rgb, self.base_rgb)
        else:
            arr = self.base_rgb.copy()
            m_top = use_sort[:y_roll]
            arr[:y_roll][m_top] = self.sorted_rgb[sh - y_roll :][m_top]
            m_bot = use_sort[y_roll:]
            arr[y_roll:][m_bot] = self.sorted_rgb[: sh - y_roll][m_bot]

        # 2. Continuous live rolling horizontal RGB glitch tear pulses!
        if sw >= 2 and sh >= 4:
            for idx in range(6):
                burst = abs(math.sin(phase * (2.6 + idx * 0.57) + idx * 1.9))
                if burst < 0.35:
                    continue
                ty = min(sh - 1, int(((idx * 53 + phase * (24.0 + idx * 7.0)) % max(1, sh - 8)) + 2))
                th = min(sh - ty, 1 + (idx % 3))
                shift = round((burst - 0.35) * 16.0 * (1 if idx % 2 == 0 else -1) * strength)
                if shift != 0:
                    band = arr[ty : ty + th]
                    arr[ty : ty + th, :, 0] = np.roll(band[:, :, 0], -shift, axis=1)
                    arr[ty : ty + th, :, 2] = np.roll(band[:, :, 2], shift, axis=1)
                if burst > 0.78:
                    half_col = self._cyan_half if (idx % 2 == 0) else self._pink_half
                    arr[ty, :, :] = (arr[ty, :, :] >> 1) + half_col

        small = Image.fromarray(arr, mode="RGB")
        if (sw, sh) != (self.width, self.height):
            img = small.resize((self.width, self.height), Image.Resampling.NEAREST).convert("RGBA")
        else:
            img = small.convert("RGBA")
        draw_checkerboard_strip(img, (0, 0, 8, self.height), cell=4, alpha=165)
        draw_checkerboard_strip(img, (self.width - 8, 0, self.width, self.height), cell=4, alpha=165)
        draw_iridescent_glitch_edge_bars(img, margin=12, top=14, bottom=self.height - 14, seed=self.seed + int(phase * 6.0))
        return img


def render_glitch_wipe_transition(
    frame_a: Image.Image,
    frame_b: Image.Image,
    t: float,
) -> Image.Image:
    """Transition smoothly between two frames via a diagonal 1px Bayer + RGB pixel-sort wipe."""
    t = clamp01(t)
    if t <= 0.001:
        return frame_a
    if t >= 0.999:
        return frame_b
    e = ease_expo_out(t)
    a = np.asarray(frame_a.convert("RGB"), dtype=np.uint8)
    b = np.asarray(frame_b.convert("RGB"), dtype=np.uint8)
    h, w = a.shape[:2]

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    diag = (xx / max(1, w) * 0.72 + yy / max(1, h) * 0.28)
    bayer = bayer_tile(h, w)
    # Soft 18%-wide diagonal dithered wipe curtain
    field = np.clip((e * 1.24 - diag) / 0.24, 0.0, 1.0)
    use_b = field > bayer
    out = np.where(use_b[..., None], b, a)

    # Crisp iridescent RGB chromatic tear strictly along the active wipe frontier!
    frontier = (field > 0.18) & (field < 0.82)
    if np.any(frontier):
        shift = max(2, round((1.0 - abs(e - 0.5) * 2.0) * 14.0))
        r_tear = np.roll(out[:, :, 0], -shift, axis=1)
        b_tear = np.roll(out[:, :, 2], shift, axis=1)
        out[:, :, 0] = np.where(frontier, np.maximum(out[:, :, 0], r_tear), out[:, :, 0])
        out[:, :, 2] = np.where(frontier, np.maximum(out[:, :, 2], b_tear), out[:, :, 2])
    return Image.fromarray(out, mode="RGB")


@lru_cache(maxsize=32)
def _make_checkerboard_sprite(
    w: int,
    h: int,
    cell: int,
    light: tuple[int, int, int],
    dark: tuple[int, int, int],
    alpha: int,
) -> Image.Image:
    yy, xx = np.mgrid[0:h, 0:w]
    parity = ((xx // cell) + (yy // cell)) % 2 == 0
    patch = np.empty((h, w, 4), dtype=np.uint8)
    patch[parity, :3] = light
    patch[~parity, :3] = dark
    patch[:, :, 3] = alpha
    return Image.fromarray(patch, mode="RGBA")


def draw_checkerboard_strip(
    canvas: Image.Image,
    box: tuple[int, int, int, int],
    *,
    cell: int = 4,
    light: tuple[int, int, int] = PURE_WHITE,
    dark: tuple[int, int, int] = OBSIDIAN,
    alpha: int = 215,
) -> None:
    """Draw a razor-crisp '07 scene micro checkerboard accent strip (4px cells)."""
    x0, y0, x1, y1 = (int(v) for v in box)
    x0 = max(0, min(canvas.width, x0))
    y0 = max(0, min(canvas.height, y0))
    x1 = max(x0, min(canvas.width, x1))
    y1 = max(y0, min(canvas.height, y1))
    w, h = x1 - x0, y1 - y0
    if w <= 0 or h <= 0:
        return
    sprite = _make_checkerboard_sprite(w, h, cell, light, dark, alpha)
    canvas.alpha_composite(sprite, (x0, y0))


def draw_iridescent_glitch_edge_bars(
    canvas: Image.Image,
    *,
    margin: int = 8,
    top: int = 18,
    bottom: int | None = None,
    seed: int = 707,
) -> None:
    """Draw crisp 2-3px vertical holographic glitch bars along outer left/right edges.

    Echoes the iconic vertical edge glitch strips in hero-banner-dark.png.
    """
    rng = np.random.default_rng(seed)
    h = canvas.height if bottom is None else bottom
    palette = [HOT_PINK, ELECTRIC_CYAN, ACID_LIME, VIOLET_GLITCH, PURE_WHITE]
    d = ImageDraw.Draw(canvas)
    for base_x in (margin, canvas.width - margin - 6):
        for offset in (0, 3, 6):
            y = top
            while y < h - 14:
                seg_h = int(rng.integers(14, 78))
                if rng.random() < 0.68:
                    col = palette[int(rng.integers(0, len(palette)))]
                    d.rectangle((base_x + offset, y, base_x + offset + 1, min(h, y + seg_h)), fill=(*col, 255))
                y += seg_h + int(rng.integers(6, 26))


@lru_cache(maxsize=32)
def _make_diagonal_stripes_sprite(
    w: int,
    h: int,
    color: tuple[int, int, int],
    alpha: int,
    period: int,
    width_px: int,
) -> Image.Image:
    yy, xx = np.mgrid[0:h, 0:w]
    mask = ((xx + yy) % period) < width_px
    patch = np.zeros((h, w, 4), dtype=np.uint8)
    patch[mask, :3] = color
    patch[mask, 3] = alpha
    return Image.fromarray(patch, mode="RGBA")


def overlay_diagonal_stripes(
    canvas: Image.Image,
    box: tuple[int, int, int, int],
    *,
    color: tuple[int, int, int] = (255, 30, 138),
    alpha: int = 48,
    period: int = 8,
    width_px: int = 2,
) -> None:
    """Overlay crisp 45-degree '07 scene /// stripes cleanly via RGBA alpha_composite."""
    x0, y0, x1, y1 = (int(v) for v in box)
    x0 = max(0, min(canvas.width, x0))
    y0 = max(0, min(canvas.height, y0))
    x1 = max(x0, min(canvas.width, x1))
    y1 = max(y0, min(canvas.height, y1))
    w, h = x1 - x0, y1 - y0
    if w <= 0 or h <= 0:
        return
    canvas.alpha_composite(_make_diagonal_stripes_sprite(w, h, color, alpha, period, width_px), (x0, y0))


@lru_cache(maxsize=32)
def _make_dot_grid_sprite(
    w: int,
    h: int,
    spacing: int,
    color: tuple[int, int, int],
    alpha: int,
) -> Image.Image:
    patch = np.zeros((h, w, 4), dtype=np.uint8)
    patch[spacing // 2 :: spacing, spacing // 2 :: spacing, :3] = color
    patch[spacing // 2 :: spacing, spacing // 2 :: spacing, 3] = alpha
    return Image.fromarray(patch, mode="RGBA")


def overlay_micro_dot_grid(
    canvas: Image.Image,
    box: tuple[int, int, int, int],
    *,
    spacing: int = 16,
    color: tuple[int, int, int] = ELECTRIC_CYAN,
    alpha: int = 28,
) -> None:
    """Overlay a whisper-fine 1px architectural dot grid inside a dark panel."""
    x0, y0, x1, y1 = (int(v) for v in box)
    x0 = max(0, min(canvas.width, x0))
    y0 = max(0, min(canvas.height, y0))
    x1 = max(x0, min(canvas.width, x1))
    y1 = max(y0, min(canvas.height, y1))
    w, h = x1 - x0, y1 - y0
    if w <= 2 or h <= 2:
        return
    canvas.alpha_composite(_make_dot_grid_sprite(w, h, spacing, color, alpha), (x0, y0))


@lru_cache(maxsize=64)
def _make_iridescent_rule_sprite(w: int, h: int) -> Image.Image:
    u = np.linspace(0.0, 1.0, w, dtype=np.float32)
    r = np.interp(u, [0.0, 0.35, 0.68, 1.0], [255.0, 255.0, 204.0, 0.0])
    g = np.interp(u, [0.0, 0.35, 0.68, 1.0], [30.0, 165.0, 255.0, 240.0])
    b = np.interp(u, [0.0, 0.35, 0.68, 1.0], [138.0, 60.0, 40.0, 255.0])
    bar = np.zeros((h, w, 4), dtype=np.uint8)
    bar[:, :, 0] = r[None, :].astype(np.uint8)
    bar[:, :, 1] = g[None, :].astype(np.uint8)
    bar[:, :, 2] = b[None, :].astype(np.uint8)
    bar[:, :, 3] = 255
    return Image.fromarray(bar, mode="RGBA")


def draw_iridescent_rule(
    canvas: Image.Image,
    x0: int,
    y0: int,
    x1: int,
    *,
    height: int = 2,
) -> None:
    """Draw a sleek horizontal iridescent gradient hairline (pink -> lime -> cyan)."""
    w = max(2, x1 - x0)
    h = max(1, height)
    canvas.paste(_make_iridescent_rule_sprite(w, h), (x0, y0))


@lru_cache(maxsize=64)
def _make_star_glint_sprite(
    radius_q: int,
    color: tuple[int, int, int],
    tint: tuple[int, int, int],
    alpha: int,
) -> tuple[Image.Image, int]:
    radius = max(2.0, radius_q / 2.0)
    r = max(4, math.ceil(radius * 1.6))
    size = r * 2 + 1
    ss = 2
    layer = Image.new("RGBA", (size * ss, size * ss), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    c = r * ss
    rad = radius * ss
    inner = rad * 0.20
    pts = [
        (c, c - rad),
        (c + inner, c - inner),
        (c + rad, c),
        (c + inner, c + inner),
        (c, c + rad),
        (c - inner, c + inner),
        (c - rad, c),
        (c - inner, c - inner),
    ]
    halo_r = rad * 0.42
    draw.ellipse((c - halo_r, c - halo_r, c + halo_r, c + halo_r), fill=(*tint, int(alpha * 0.32)))
    draw.polygon(pts, fill=(*color, alpha))
    return layer.resize((size, size), Image.Resampling.LANCZOS), r


def draw_star_glint(
    canvas: Image.Image,
    cx: float,
    cy: float,
    radius: float = 11.0,
    *,
    color: tuple[int, int, int] = PURE_WHITE,
    tint: tuple[int, int, int] = ELECTRIC_CYAN,
    alpha: int = 245,
) -> None:
    """Draw a crisp 4-point '07 scene pixel-clean sparkle glint (✦)."""
    down, r = _make_star_glint_sprite(round(radius * 2.0), color, tint, alpha)
    canvas.alpha_composite(down, (round(cx - r), round(cy - r)))


# ---------------------------------------------------------------------------
# Iconic Square TypeSafe Tile & Mark Helpers
# ---------------------------------------------------------------------------
@lru_cache(maxsize=16)
def load_typesafe_square_tile(logo_path: str, size: int) -> Image.Image:
    """Load the iconic hot-pink square TypeSafe logo tile with crisp white frame."""
    p = Path(logo_path)
    out = Image.new("RGBA", (size, size), (*HOT_PINK, 255))
    if p.exists():
        raw = Image.open(p).convert("RGBA").resize((size - 4, size - 4), Image.Resampling.LANCZOS)
        out.alpha_composite(raw, (2, 2))
    d = ImageDraw.Draw(out)
    d.rectangle((0, 0, size - 1, size - 1), outline=(*PURE_WHITE, 255), width=2)
    return out


@lru_cache(maxsize=16)
def extract_typesafe_mark(
    logo_path: str,
    size: int,
    *,
    fg_color: tuple[int, int, int] = HOT_PINK,
) -> Image.Image:
    """Extract the crisp vector TypeSafe isometric hexagon mark on transparent RGBA."""
    p = Path(logo_path)
    if not p.exists():
        im = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        m = max(2, size // 6)
        d.polygon(
            [(size // 2, m), (size - m, size // 3), (size - m, 2 * size // 3), (size // 2, size - m), (m, 2 * size // 3), (m, size // 3)],
            outline=(*fg_color, 255),
            width=max(2, size // 12),
        )
        return im

    raw = Image.open(p).convert("RGB")
    arr = np.asarray(raw, dtype=np.float32)
    luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    alpha = np.clip((122.0 - luma) / 72.0, 0.0, 1.0)
    ys, xs = np.where(alpha > 0.15)
    if len(xs) > 0:
        pad = 2
        x0, x1 = max(0, int(xs.min()) - pad), min(arr.shape[1], int(xs.max()) + pad + 1)
        y0, y1 = max(0, int(ys.min()) - pad), min(arr.shape[0], int(ys.max()) + pad + 1)
        alpha = alpha[y0:y1, x0:x1]

    rgba = np.zeros((alpha.shape[0], alpha.shape[1], 4), dtype=np.uint8)
    rgba[:, :, :3] = fg_color
    rgba[:, :, 3] = (alpha * 255.0).astype(np.uint8)
    tight = Image.fromarray(rgba, mode="RGBA")
    scale = (size * 0.90) / max(tight.width, tight.height, 1)
    nw = max(1, round(tight.width * scale))
    nh = max(1, round(tight.height * scale))
    resized = tight.resize((nw, nh), Image.Resampling.LANCZOS)
    out = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    out.alpha_composite(resized, ((size - nw) // 2, (size - nh) // 2))
    return out


# ---------------------------------------------------------------------------
# Cascading '07 Scene OS Windows (Feathered Shadows + /// Stripes + [_][□][×])
# ---------------------------------------------------------------------------
@lru_cache(maxsize=48)
def _make_feathered_shadow_sprite(w: int, h: int, radius_q: int, alpha: int) -> tuple[Image.Image, int]:
    """Build & cache a true feathered drop shadow using fast 1/4-scale Gaussian blur."""
    radius = max(1.0, radius_q / 2.0)
    pad = math.ceil(radius * 2.4) + 4
    full_w = w + pad * 2
    full_h = h + pad * 2
    sw = max(8, full_w // 4)
    sh = max(8, full_h // 4)
    small = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
    sd = ImageDraw.Draw(small)
    px = max(1, round(pad * sw / full_w))
    py = max(1, round(pad * sh / full_h))
    sd.rectangle((px, py, max(px + 1, sw - px), max(py + 1, sh - py)), fill=(0, 0, 0, alpha))
    small = small.filter(ImageFilter.GaussianBlur(radius=max(1.0, radius / 4.0)))
    return small.resize((full_w, full_h), Image.Resampling.BILINEAR), pad


def _draw_feathered_shadow(
    canvas: Image.Image,
    box: tuple[int, int, int, int],
    *,
    dx: int = 0,
    dy: int = 12,
    radius: float = 20.0,
    alpha: int = 185,
) -> None:
    """Draw a fast multi-tier soft outer drop shadow (zero full-window alpha_composite)."""
    x0, y0, x1, y1 = (int(v) for v in box)
    if x1 <= x0 or y1 <= y0:
        return
    dr = ImageDraw.Draw(canvas, "RGBA")
    r_outer = max(6, round(radius * 0.95))
    r_mid = max(4, round(radius * 0.55))
    r_inner = max(2, round(radius * 0.25))
    # Draw ONLY outer perimeter layers (bottom + left/right wings) so 90% covered center costs 0!
    layers = (
        (r_outer, max(16, int(alpha * 0.16))),
        (r_mid, max(24, int(alpha * 0.26))),
        (r_inner, max(36, int(alpha * 0.38))),
    )
    for pad, la in layers:
        col = (0, 0, 0, la)
        sx0 = max(0, x0 + dx - pad)
        sy0 = max(0, y0 + dy - pad // 2)
        sx1 = min(canvas.width - 1, x1 + dx + pad)
        sy1 = min(canvas.height - 1, y1 + dy + pad)
        # Bottom shadow band below y1
        if sy1 > y1 and sx1 > sx0:
            dr.rectangle((sx0, max(sy0, y1), sx1, sy1), fill=col)
        # Left & right side wings flanking the window
        wy0 = max(0, sy0)
        wy1 = min(canvas.height - 1, y1)
        if x0 > sx0 and wy1 > wy0:
            dr.rectangle((sx0, wy0, x0, wy1), fill=col)
        if sx1 > x1 and wy1 > wy0:
            dr.rectangle((x1, wy0, sx1, wy1), fill=col)


def _draw_os_buttons(
    canvas: Image.Image,
    right_x: int,
    top_y: int,
    bar_h: int,
) -> None:
    """Draw razor-clean '07 OS [_] [□] [×] buttons with iconic hot-pink [×] button."""
    btn = max(14, bar_h - 8)
    gap = 4
    y0 = top_y + (bar_h - btn) // 2
    y1 = y0 + btn
    d = ImageDraw.Draw(canvas)

    for idx, kind in enumerate(("x", "max", "min")):
        bx1 = right_x - 6 - idx * (btn + gap)
        bx0 = bx1 - btn
        if kind == "x":
            d.rectangle((bx0, y0, bx1, y1), fill=(*HOT_PINK, 255), outline=(*PURE_WHITE, 235), width=1)
            m = 4
            d.line((bx0 + m, y0 + m, bx1 - m, y1 - m), fill=(*PURE_WHITE, 255), width=2)
            d.line((bx0 + m, y1 - m, bx1 - m, y0 + m), fill=(*PURE_WHITE, 255), width=2)
        else:
            d.rectangle((bx0, y0, bx1, y1), fill=(12, 14, 22, 255), outline=(196, 208, 226, 200), width=1)
            m = 4
            if kind == "min":
                d.line((bx0 + m, y1 - m, bx1 - m, y1 - m), fill=(*PURE_WHITE, 255), width=2)
            else:
                d.rectangle((bx0 + m, y0 + m, bx1 - m, y1 - m), outline=(*PURE_WHITE, 255), width=1)
                d.line((bx0 + m, y0 + m + 1, bx1 - m, y0 + m + 1), fill=(*PURE_WHITE, 255), width=1)


@lru_cache(maxsize=32)
def _make_titlebar_grad(tb_w: int, tb_h: int, titlebar_accent: str) -> Image.Image:
    grad = np.zeros((tb_h, tb_w, 4), dtype=np.uint8)
    tx = np.linspace(0.0, 1.0, tb_w, dtype=np.float32)[None, :]
    if titlebar_accent == "hot_pink":
        grad[:, :, 0] = (255.0 - 95.0 * tx).astype(np.uint8)
        grad[:, :, 1] = (30.0 - 10.0 * tx).astype(np.uint8)
        grad[:, :, 2] = (138.0 - 38.0 * tx).astype(np.uint8)
        grad[:, :, 3] = 252
        stripe_col, stripe_a = (0, 0, 0), 54
    else:
        grad[:, :, 0] = (54.0 - 26.0 * tx).astype(np.uint8)
        grad[:, :, 1] = (14.0 + 6.0 * tx).astype(np.uint8)
        grad[:, :, 2] = (38.0 + 6.0 * tx).astype(np.uint8)
        grad[:, :, 3] = 252
        stripe_col, stripe_a = HOT_PINK, 42
    bar = Image.fromarray(grad, mode="RGBA")
    bar.alpha_composite(_make_diagonal_stripes_sprite(tb_w, tb_h, stripe_col, stripe_a, 8, 2), (0, 0))
    return bar


@lru_cache(maxsize=32)
def _make_solid_tint(w: int, h: int, alpha: int) -> Image.Image:
    return Image.new("RGBA", (w, h), (*OBSIDIAN, alpha))


def draw_scene07_window(
    canvas: Image.Image,
    box: tuple[int, int, int, int],
    title: str,
    *,
    cascade_ghosts: int = 2,
    cascade_dx: int = 16,
    cascade_dy: int = -14,
    bar_h: int = 30,
    titlebar_accent: str = "scene_dark",  # "scene_dark" | "hot_pink"
    checker_edge: bool = True,
    right_tag: str = "",
    body_alpha: int = 240,
    shadow_radius: float = 22.0,
) -> tuple[int, int, int, int]:
    """Draw ONE iconic cascading '07 scene OS window matching hero-banner-dark.png.

    Features real feathered drop shadows, crisp ghost window cascade, dark/hot-pink
    diagonal /// titlebar stripes, 1px holographic bottom accent, optional 4px
    checkerboard trim, and collision-proof title + right_tag layout.
    """
    x0, y0, x1, y1 = (int(v) for v in box)

    # 1. Trailing offset cascading ghost windows
    ghost_borders = [
        (HOT_PINK, (28, 12, 26, 232)),
        (ELECTRIC_CYAN, (12, 22, 30, 224)),
        (PURE_WHITE, (20, 22, 32, 218)),
    ]
    for g in range(cascade_ghosts, 0, -1):
        gx0 = x0 + g * cascade_dx
        gy0 = y0 + g * cascade_dy
        gx1 = x1 + g * cascade_dx
        gy1 = y1 + g * cascade_dy
        _draw_feathered_shadow(canvas, (gx0, gy0, gx1, gy1), dx=0, dy=10, radius=14.0, alpha=110)
        bcol, tb_col = ghost_borders[(g - 1) % len(ghost_borders)]
        cx0, cy0 = max(0, gx0), max(0, gy0)
        cx1, cy1 = min(canvas.width, gx1), min(canvas.height, gy1)
        if cx1 > cx0 and cy1 > cy0:
            gd = ImageDraw.Draw(canvas)
            gd.rectangle((cx0, cy0, cx1 - 1, cy1 - 1), fill=(8, 9, 15, 240))
            gd.rectangle((cx0, cy0, cx1 - 1, min(cy1 - 1, gy0 + bar_h)), fill=tb_col)
            gd.rectangle((cx0, cy0, cx1 - 1, cy1 - 1), outline=(*bcol, 195), width=1)
            bx = gx1 - 20
            if bx > cx0 and bx + 14 < cx1 and gy0 + 20 < cy1:
                gd.rectangle((bx, gy0 + 6, bx + 14, gy0 + 20), fill=(*HOT_PINK, 230), outline=(255, 255, 255, 200), width=1)

    # 2. Deep tactile feathered drop shadow behind active foreground window
    _draw_feathered_shadow(canvas, (x0, y0, x1, y1), dx=0, dy=14, radius=shadow_radius, alpha=195)

    # 3. Translucent frosted obsidian interior body (fast RGBA rectangle — zero 1000x430 alloc!)
    bw = max(2, x1 - x0)
    cx0, cy0 = max(0, x0), max(0, y0)
    cx1, cy1 = min(canvas.width, x1), min(canvas.height, y1)
    if cx1 > cx0 and cy1 > cy0:
        dr = ImageDraw.Draw(canvas, "RGBA")
        dr.rectangle((cx0, cy0, cx1 - 1, cy1 - 1), fill=(*OBSIDIAN, min(255, body_alpha)))

    # 4. Cached Titlebar gradient + crisp diagonal /// stripes
    tb_w = max(1, bw - 2)
    tb_h = max(1, bar_h - 1)
    bar_img = _make_titlebar_grad(tb_w, tb_h, titlebar_accent)
    tx0, ty0 = x0 + 1, y0 + 1
    if tx0 < canvas.width and ty0 < canvas.height and tx0 + tb_w > 0 and ty0 + tb_h > 0:
        sx0 = max(0, -tx0)
        sy0 = max(0, -ty0)
        sx1 = min(tb_w, canvas.width - tx0)
        sy1 = min(tb_h, canvas.height - ty0)
        if (sx0, sy0, sx1, sy1) != (0, 0, tb_w, tb_h):
            canvas.paste(bar_img.crop((sx0, sy0, sx1, sy1)), (max(0, tx0), max(0, ty0)))
        else:
            canvas.paste(bar_img, (tx0, ty0))

    # Signature 1px holographic gradient rule right beneath titlebar!
    draw_iridescent_rule(canvas, max(0, x0 + 1), y0 + bar_h, min(canvas.width, x1 - 1), height=2)

    # Optional razor-crisp 4px '07 scene checkerboard accent on left inner rail
    if checker_edge:
        draw_checkerboard_strip(canvas, (x0 + 1, y0 + bar_h + 2, x0 + 9, y1 - 1), cell=4, alpha=165)

    # Outer 1.5px pure-white/ice-silver frame
    d = ImageDraw.Draw(canvas)
    d.rectangle((x0, y0, x1, y1), outline=(*SILVER_ICE, 230), width=1)
    d.line((x0 + 1, y0 + 1, x1 - 1, y0 + 1), fill=(*PURE_WHITE, 255), width=1)

    # Crisp square hot-pink icon dot on titlebar left
    ic_y = y0 + (bar_h - 12) // 2
    d.rectangle((x0 + 10, ic_y, x0 + 22, ic_y + 12), fill=(*OBSIDIAN, 255), outline=(*PURE_WHITE, 235), width=1)
    d.rectangle((x0 + 13, ic_y + 3, x0 + 19, ic_y + 9), fill=(*HOT_PINK, 255))

    # Collision-proof title + right_tag
    btn_reserve = (max(14, bar_h - 8) + 4) * 3 + 18
    rfont = load_font("mono", 10)
    rw = 0.0
    if right_tag:
        rw, _ = measure_tracked_text(right_tag, rfont, tracking=0.4)
    tx_start = x0 + 30
    max_tw = max(48.0, (x1 - btn_reserve - (rw + 18 if right_tag else 8)) - tx_start)
    tfont = load_font("mono_bold", 12)
    disp = title
    tw_cur, _ = measure_tracked_text(disp, tfont, tracking=0.6)
    while tw_cur > max_tw and len(disp) > 6:
        disp = disp[:-2] + "…"
        tw_cur, _ = measure_tracked_text(disp, tfont, tracking=0.6)
    draw_tracked_text(d, (tx_start, y0 + (bar_h - 13) // 2), disp, tfont, fill=(*PURE_WHITE, 255), tracking=0.6)
    if right_tag and (x1 - btn_reserve - rw) > (tx_start + tw_cur + 10):
        draw_tracked_text(d, (x1 - btn_reserve - rw, y0 + (bar_h - 11) // 2), right_tag, rfont, fill=(*SILVER_ICE, 220), tracking=0.4)

    _draw_os_buttons(canvas, x1 - 1, y0 + 1, bar_h - 1)
    left_pad = 10 if checker_edge else 1
    return (x0 + left_pad, y0 + bar_h + 2, x1 - 1, y1 - 1)


# ---------------------------------------------------------------------------
# Sleek Translucent Audio Micro-Bar (Matches hero-banner.svg EQ aesthetic!)
# ---------------------------------------------------------------------------
def draw_audio_micro_bar(
    canvas: Image.Image,
    box: tuple[int, int, int, int],
    *,
    track_title: str = "RiveR - Solo",
    elapsed_s: float = 74.0,
    duration_s: float = 208.0,
    muted: bool = False,
    phase: float = 0.0,
    spectrum: Sequence[float] | None = None,
) -> None:
    """Draw a sleek, razor-clean translucent audio micro-bar with rainbow micro-EQ."""
    x0, y0, x1, y1 = (int(v) for v in box)
    w, h = max(40, x1 - x0), max(28, y1 - y0)

    # Frosted dark pill backing (direct RGBA draw — zero temp allocation!)
    dr = ImageDraw.Draw(canvas, "RGBA")
    dr.rectangle((x0, y0, x1 - 1, y1 - 1), fill=(7, 8, 14, 232), outline=(*SILVER_MUTED, 140), width=1)
    dr.line((x0 + 1, y0 + 1, x1 - 2, y0 + 1), fill=(255, 255, 255, 55), width=1)

    d = ImageDraw.Draw(canvas)
    em, es = divmod(max(0, int(elapsed_s)), 60)
    time_str = f"{em:02d}:{es:02d}"

    # Left glowing status dot + LED clock
    cy = (y0 + y1) // 2
    dot_col = SILVER_MUTED if muted else ACID_LIME
    d.ellipse((x0 + 10, cy - 3, x0 + 16, cy + 3), fill=(*dot_col, 255))
    clk_font = load_font("mono_bold", 15 if h >= 44 else 13)
    draw_tracked_text(d, (x0 + 23, cy - (9 if h >= 44 else 7)), time_str, clk_font, fill=(*dot_col, 255), tracking=0.8)

    # Track title + compact scrubber rail
    tx = x0 + 86
    t_font = load_font("mono_bold", 11)
    if h >= 64:
        draw_tracked_text(d, (tx, y0 + 14), f"{'MUTED · ' if muted else ''}{track_title}", t_font, fill=(*PURE_WHITE, 250), tracking=0.35)
        draw_tracked_text(d, (tx, y0 + 32), "128 kbps · 44.1 kHz · STEREO", load_font("mono", 10), fill=(*ELECTRIC_CYAN, 200), tracking=0.3)
        sc_y = y0 + 54
    else:
        draw_tracked_text(d, (tx, y0 + (8 if h >= 44 else 5)), f"{'MUTED · ' if muted else ''}{track_title}", t_font, fill=(*PURE_WHITE, 250), tracking=0.35)
        sc_y = y0 + (28 if h >= 44 else 22)

    # Crisp micro scrubber bar under track title
    sc_w = min(175, max(56, w - 290))
    d.rectangle((tx, sc_y, tx + sc_w, sc_y + 4), fill=(32, 36, 48, 255))
    prog = clamp01(elapsed_s / max(1.0, duration_s))
    kx = tx + round(prog * max(1, sc_w - 14))
    d.rectangle((tx, sc_y, kx + 4, sc_y + 4), fill=(*HOT_PINK, 255))
    d.rectangle((kx, sc_y - 2, kx + 14, sc_y + 6), fill=(*HOT_PINK, 255), outline=(*PURE_WHITE, 220), width=1)

    # Crisp rainbow micro-EQ bars (directly echoes hero-banner-dark.png!)
    eq_n = 11
    eq_bar_w = 4
    eq_gap = 3
    eq_total_w = eq_n * (eq_bar_w + eq_gap) - eq_gap
    mute_w = 62
    eq_x0 = x1 - mute_w - eq_total_w - 18
    eq_h_max = max(14, h - 14)
    eq_base_y = y1 - 7
    if eq_x0 > tx + sc_w + 14:
        for i in range(eq_n):
            u = i / max(1, eq_n - 1)
            if spectrum is not None and len(spectrum) > 0:
                val = float(spectrum[min(len(spectrum) - 1, int(u * len(spectrum)))])
            else:
                val = 0.35 + 0.55 * abs(math.sin(u * 5.2 + phase * 3.1) * math.cos(u * 2.7 - phase * 1.7))
            val = 0.12 if muted else clamp01(val)
            bh = max(3, round(val * eq_h_max))
            bx = eq_x0 + i * (eq_bar_w + eq_gap)
            if muted:
                d.rectangle((bx, eq_base_y - bh, bx + eq_bar_w - 1, eq_base_y), fill=(*SILVER_MUTED, 255))
            else:
                s1 = min(bh, round(eq_h_max * 0.45))
                s2 = min(bh, round(eq_h_max * 0.78))
                d.rectangle((bx, eq_base_y - s1, bx + eq_bar_w - 1, eq_base_y), fill=(*ELECTRIC_CYAN, 255))
                if bh > s1:
                    d.rectangle((bx, eq_base_y - s2, bx + eq_bar_w - 1, eq_base_y - s1), fill=(*ACID_LIME, 255))
                if bh > s2:
                    d.rectangle((bx, eq_base_y - bh, bx + eq_bar_w - 1, eq_base_y - s2), fill=(*HOT_PINK, 255))

    # Right crisp [M] MUTE button pill
    mx0 = x1 - mute_w - 8
    my0 = cy - 10
    m_border = SILVER_MUTED if muted else HOT_PINK
    d.rectangle((mx0, my0, x1 - 8, cy + 10), fill=(16, 18, 28, 255), outline=(*m_border, 220), width=1)
    mlab = "[M] OFF" if muted else "[M] ON"
    mf = load_font("mono_bold", 10)
    mw, _ = measure_tracked_text(mlab, mf, tracking=0.3)
    draw_tracked_text(d, (mx0 + (mute_w - mw) / 2.0, cy - 6), mlab, mf, fill=(*(SILVER_MUTED if muted else PURE_WHITE), 255), tracking=0.3)


# ---------------------------------------------------------------------------
# Minimalist Modern Computer Vision Tracking HUD Primitives
# ---------------------------------------------------------------------------
def draw_dashed_line(
    draw: ImageDraw.ImageDraw,
    p0: tuple[float, float],
    p1: tuple[float, float],
    *,
    fill: tuple[int, int, int, int] = (0, 240, 255, 190),
    dash: float = 6.0,
    gap: float = 5.0,
    width: int = 1,
) -> None:
    """Draw a crisp dashed CV node-connection vector tether."""
    x0, y0 = p0
    x1, y1 = p1
    dist = math.hypot(x1 - x0, y1 - y0)
    if dist < 1e-3:
        return
    ux, uy = (x1 - x0) / dist, (y1 - y0) / dist
    pos = 0.0
    step = dash + gap
    while pos < dist:
        end = min(dist, pos + dash)
        draw.line((x0 + ux * pos, y0 + uy * pos, x0 + ux * end, y0 + uy * end), fill=fill, width=width)
        pos += step


def draw_cv_bracket_box(
    canvas: Image.Image,
    box: tuple[float, float, float, float],
    *,
    color: tuple[int, int, int] = PURE_WHITE,
    corner_len: int = 12,
    thickness: int = 2,
    rgb_split: bool = False,
    label_top: str = "",
    label_bottom: str = "",
    clip_rect: tuple[int, int, int, int] | None = None,
) -> None:
    """Draw a clean, minimalist modern CV corner-bracket box with optional 2px RGB split."""
    x0, y0, x1, y1 = (round(v) for v in box)
    cx0, cy0, cx1, cy1 = clip_rect if clip_rect is not None else (0, 0, canvas.width, canvas.height)
    cl = max(4, min(corner_len, (x1 - x0) // 2, (y1 - y0) // 2))
    pad = 4
    ox0 = max(cx0, x0 - pad)
    oy0 = max(cy0, y0 - pad)
    ox1 = min(cx1, x1 + pad + 1)
    oy1 = min(cy1, y1 + pad + 1)
    if ox1 > ox0 and oy1 > oy0:

        def _draw_brackets(dr: ImageDraw.ImageDraw, ox: int, oy: int, col: tuple[int, int, int, int], w: int) -> None:
            a0, b0, a1, b1 = x0 - ox0 + ox, y0 - oy0 + oy, x1 - ox0 + ox, y1 - oy0 + oy
            dr.line((a0, b0, a0 + cl, b0), fill=col, width=w)
            dr.line((a0, b0, a0, b0 + cl), fill=col, width=w)
            dr.line((a1 - cl, b0, a1, b0), fill=col, width=w)
            dr.line((a1, b0, a1, b0 + cl), fill=col, width=w)
            dr.line((a0, b1, a0 + cl, b1), fill=col, width=w)
            dr.line((a0, b1 - cl, a0, b1), fill=col, width=w)
            dr.line((a1 - cl, b1, a1, b1), fill=col, width=w)
            dr.line((a1, b1 - cl, a1, b1), fill=col, width=w)

        overlay = Image.new("RGBA", (ox1 - ox0, oy1 - oy0), (0, 0, 0, 0))
        od = ImageDraw.Draw(overlay)
        if rgb_split:
            _draw_brackets(od, -2, 0, (*HOT_PINK, 215), thickness)
            _draw_brackets(od, 2, 0, (*ELECTRIC_CYAN, 215), thickness)
        od.rectangle((x0 - ox0, y0 - oy0, x1 - ox0, y1 - oy0), outline=(*color, 105), width=1)
        _draw_brackets(od, 0, 0, (*color, 255), thickness)
        canvas.alpha_composite(overlay, (ox0, oy0))

    d = ImageDraw.Draw(canvas)
    f = load_font("mono_bold", 10)
    if label_top:
        tw, th = measure_tracked_text(label_top, f, tracking=0.4)
        bw_l = int(tw + 12)
        bh_l = int(th) + 6
        px0 = max(cx0 + 4, min(cx1 - bw_l - 4, x0))
        py0 = y0 - bh_l - 2
        if py0 < cy0 + 4:
            # Flip inside/below top edge cleanly so label never overlaps top header!
            py0 = min(cy1 - bh_l - 4, max(cy0 + 4, y1 + 4 if not label_bottom else y0 + 4))
        px1, py1 = px0 + bw_l, py0 + bh_l
        d.rectangle((px0, py0, px1, py1), fill=(6, 7, 12, 240), outline=(*color, 230), width=1)
        draw_tracked_text(d, (px0 + 6, py0 + 2), label_top, f, fill=(*color, 255), tracking=0.4)
    if label_bottom:
        tw, th = measure_tracked_text(label_bottom, f, tracking=0.4)
        bw_l = int(tw + 12)
        bh_l = int(th) + 6
        px0 = max(cx0 + 4, min(cx1 - bw_l - 4, x0))
        py0 = min(cy1 - bh_l - 4, max(cy0 + 4, y1 + 4))
        px1, py1 = px0 + bw_l, py0 + bh_l
        d.rectangle((px0, py0, px1, py1), fill=(6, 7, 12, 240), outline=(*color, 185), width=1)
        draw_tracked_text(d, (px0 + 6, py0 + 2), label_bottom, f, fill=(*PURE_WHITE, 248), tracking=0.4)


def draw_pill(
    canvas: Image.Image,
    xy: tuple[int, int],
    text: str,
    *,
    accent: tuple[int, int, int] = HOT_PINK,
    filled: bool = False,
    font_size: int = 10,
    pad_x: int = 10,
    pad_y: int = 5,
) -> tuple[int, int, int, int]:
    """Draw a clean high-contrast floating mode/status pill (100% WCAG legible)."""
    font = load_font("mono_bold", font_size)
    tw, th = measure_tracked_text(text, font, tracking=0.5)
    w = math.ceil(tw + pad_x * 2)
    h = math.ceil(th + pad_y * 2)
    x0, y0 = int(xy[0]), int(xy[1])
    x1, y1 = x0 + w, y0 + h

    dr = ImageDraw.Draw(canvas, "RGBA")
    if filled:
        luma = 0.299 * accent[0] + 0.587 * accent[1] + 0.114 * accent[2]
        fg = OBSIDIAN if luma > 135 else PURE_WHITE
        dr.rectangle((x0, y0, x1 - 1, y1 - 1), fill=(*accent, 250), outline=(*PURE_WHITE, 210), width=1)
    else:
        fg = SILVER_ICE
        dr.rectangle((x0, y0, x1 - 1, y1 - 1), fill=(8, 9, 15, 228), outline=(*accent, 185), width=1)
    draw_tracked_text(dr, (x0 + pad_x, y0 + pad_y - 1), text, font, fill=(*fg, 255), tracking=0.5)
    return (x0, y0, x1, y1)


def draw_probability_bar(
    canvas: Image.Image,
    x0: int,
    y0: int,
    width: int,
    value: float,
    *,
    threshold: float | None = 0.50,
    active: bool = False,
    vetoed: bool = False,
    height: int = 6,
) -> None:
    """Draw a high-contrast dark-backed probability bar with crisp gradient fill."""
    d = ImageDraw.Draw(canvas)
    v = clamp01(value)
    d.rectangle((x0, y0, x0 + width, y0 + height), fill=(24, 28, 42, 255))
    fill_w = max(2, round(width * v)) if v > 0.0 else 0
    if fill_w > 0:
        if active:
            # Hot-pink -> electric-cyan gradient bar on dark slate
            u = np.linspace(0.0, 1.0, fill_w, dtype=np.float32)
            bar = np.zeros((height, fill_w, 4), dtype=np.uint8)
            bar[:, :, 0] = (255.0 * (1.0 - u)).astype(np.uint8)
            bar[:, :, 1] = (30.0 + 210.0 * u).astype(np.uint8)
            bar[:, :, 2] = (138.0 + 117.0 * u).astype(np.uint8)
            bar[:, :, 3] = 255
            canvas.alpha_composite(Image.fromarray(bar, mode="RGBA"), (x0, y0))
            d = ImageDraw.Draw(canvas)
            d.line((x0 + fill_w, y0 - 1, x0 + fill_w, y0 + height + 1), fill=(*PURE_WHITE, 255), width=1)
        elif vetoed:
            d.rectangle((x0, y0, x0 + fill_w, y0 + height), fill=(*HOT_PINK, 255))
        else:
            d.rectangle((x0, y0, x0 + fill_w, y0 + height), fill=(116, 128, 152, 255))
    if threshold is not None:
        tx = x0 + round(width * clamp01(threshold))
        d.line((tx, y0 - 3, tx, y0 + height + 3), fill=(*HOT_PINK, 235), width=1)
