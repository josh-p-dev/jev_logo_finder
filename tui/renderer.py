"""Native HD terminal pixel renderers: Kitty Graphics, Sixel (Windows Terminal), & Braille.

Never renders chunky 80s half-block arcade stripes. Prioritizes native true-pixel
graphics inside modern terminals:
  1. Kitty Graphics Protocol (Kitty, Ghostty, WezTerm) — lossless chunked PNG/RGB.
  2. Sixel Graphics Protocol (Windows Terminal, xterm, foot, mlterm, WezTerm) —
     vectorized NumPy/Pillow palette-quantized RLE Sixel stream.
  3. Ultra-fine Unicode Braille (2x4 subpixels per cell, 24-bit TrueColor ANSI) +
     crisp Swiss typographic status line fallback when pixel protocols are unavailable.
"""

from __future__ import annotations

import base64
import io
import os
import shutil
import sys
from dataclasses import dataclass
from typing import Literal

import numpy as np
from PIL import Image

RendererKind = Literal["auto", "sixel", "kitty", "braille", "web"]
ResolvedRenderer = Literal["sixel", "kitty", "braille", "web"]

# Synchronized Output (DEC private mode 2026) eliminates terminal frame tearing.
SYNC_START = "\x1b[?2026h"
SYNC_END = "\x1b[?2026l"
ALT_SCREEN_ON = "\x1b[?1049h\x1b[?25l\x1b[2J\x1b[H"
ALT_SCREEN_OFF = "\x1b[?25h\x1b[?1049l"
CURSOR_HOME = "\x1b[H"
KITTY_CLEAR = "\x1b_Ga=d,d=A,q=2;\x1b\\"

# Unicode Braille 2x4 dot bit weights:
#   (col 0, row 0)=0x01  (col 1, row 0)=0x08
#   (col 0, row 1)=0x02  (col 1, row 1)=0x10
#   (col 0, row 2)=0x04  (col 1, row 2)=0x20
#   (col 0, row 3)=0x40  (col 1, row 3)=0x80
_BRAILLE_WEIGHTS = np.array(
    [
        [0x01, 0x08],
        [0x02, 0x10],
        [0x04, 0x20],
        [0x40, 0x80],
    ],
    dtype=np.uint8,
)


@dataclass(frozen=True)
class TerminalGeometry:
    """Estimated terminal cell and pixel dimensions."""

    cols: int
    rows: int
    pixel_width: int
    pixel_height: int


def get_terminal_geometry(
    *,
    cell_width_px: int = 9,
    cell_height_px: int = 18,
    max_pixel_width: int = 1280,
    max_pixel_height: int = 720,
) -> TerminalGeometry:
    """Return current terminal dimensions in characters and estimated pixels."""
    size = shutil.get_terminal_size(fallback=(140, 42))
    cols = max(40, size.columns)
    rows = max(16, size.lines)
    # Reserve 1 bottom row so Sixel/Kitty never triggers unintended terminal scrolling.
    usable_rows = max(12, rows - 1)
    pw = min(max_pixel_width, max(320, cols * cell_width_px))
    ph = min(max_pixel_height, max(180, usable_rows * cell_height_px))
    # Maintain clean 16:9 aspect ratio inside terminal bounds.
    if pw / ph > 16.0 / 9.0:
        pw = round(ph * 16.0 / 9.0)
    else:
        ph = round(pw * 9.0 / 16.0)
    # Round height to multiple of 6 for crisp Sixel band alignment.
    ph = max(180, (ph // 6) * 6)
    pw = max(320, (pw // 2) * 2)
    return TerminalGeometry(cols=cols, rows=rows, pixel_width=pw, pixel_height=ph)


def detect_renderer(
    requested: RendererKind = "auto",
    *,
    env: dict[str, str] | None = None,
) -> ResolvedRenderer:
    """Detect the highest-fidelity native terminal graphics protocol cleanly."""
    if requested in ("sixel", "kitty", "braille", "web"):
        return requested

    e = env if env is not None else dict(os.environ)
    term = e.get("TERM", "").lower()
    term_prog = e.get("TERM_PROGRAM", "").lower()

    # 1. Kitty Graphics Protocol (Kitty, Ghostty, WezTerm, Konsole 22+)
    if (
        e.get("KITTY_WINDOW_ID")
        or "kitty" in term
        or "ghostty" in term
        or term_prog in ("ghostty", "wezterm", "kitty")
    ):
        return "kitty"

    # 2. Sixel Graphics Protocol (Windows Terminal 1.22+, xterm, foot, mlterm, mintty)
    if (
        e.get("WT_SESSION")
        or "sixel" in term
        or "mlterm" in term
        or "foot" in term
        or term_prog in ("mintty", "iterm.app", "blackbox")
    ):
        return "sixel"

    # 3. Ultra-fine Unicode Braille + Swiss typography fallback
    return "braille"


def enable_windows_vt_mode() -> bool:
    """Enable Virtual Terminal ANSI processing on Windows Console/ConPTY safely."""
    if os.name != "nt":
        return True
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        handle = kernel32.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
        mode = ctypes.c_uint32()
        if not kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            return False
        enable_vt = 0x0004
        return bool(kernel32.SetConsoleMode(handle, mode.value | enable_vt))
    except (AttributeError, OSError, ValueError, TypeError):
        return False


def _fit_target_size(
    image: Image.Image,
    max_width: int,
    max_height: int,
    *,
    align_h: int = 1,
) -> Image.Image:
    """Resize `image` cleanly inside `(max_width, max_height)` preserving aspect ratio."""
    iw, ih = image.size
    scale = min(max_width / max(1, iw), max_height / max(1, ih), 1.0)
    nw = max(2, round(iw * scale))
    nh = max(align_h, round(ih * scale))
    if align_h > 1:
        nh = max(align_h, (nh // align_h) * align_h)
    if (nw, nh) == (iw, ih):
        return image.convert("RGB")
    return image.convert("RGB").resize((nw, nh), Image.Resampling.LANCZOS)


# ---------------------------------------------------------------------------
# 1. Kitty Graphics Protocol Encoder (Chunked PNG over \x1b_G...\x1b\\)
# ---------------------------------------------------------------------------
def encode_kitty(
    image: Image.Image,
    *,
    max_width: int = 1280,
    max_height: int = 720,
    image_id: int = 1,
    chunk_size: int = 4096,
    use_png: bool = True,
) -> str:
    """Encode an HD PIL image into a flicker-free Kitty Graphics Protocol sequence."""
    rgb = _fit_target_size(image, max_width, max_height)
    if use_png:
        buf = io.BytesIO()
        rgb.save(buf, format="PNG", compress_level=1)
        raw = buf.getvalue()
        header = f"a=T,f=100,i={image_id},q=2,C=1"
    else:
        raw = rgb.tobytes()
        header = f"a=T,f=24,s={rgb.width},v={rgb.height},i={image_id},q=2,C=1"

    b64 = base64.b64encode(raw).decode("ascii")
    parts: list[str] = [SYNC_START, CURSOR_HOME]
    total = len(b64)
    offset = 0
    first = True
    while offset < total:
        chunk = b64[offset : offset + chunk_size]
        offset += chunk_size
        more = 1 if offset < total else 0
        if first:
            parts.append(f"\x1b_G{header},m={more};{chunk}\x1b\\")
            first = False
        else:
            parts.append(f"\x1b_Gm={more};{chunk}\x1b\\")
    parts.append(SYNC_END)
    return "".join(parts)


# ---------------------------------------------------------------------------
# 2. Vectorized NumPy + Pillow Sixel Graphics Protocol Encoder (Windows Terminal!)
# ---------------------------------------------------------------------------
def _rle_sixel_row(codes: np.ndarray) -> str:
    """Fast run-length encode a 1D uint8 array of sixel chars (`63..126`) into Sixel RLE."""
    # Trim trailing empty sixels ('?', code 63) for massive bandwidth savings.
    nz = np.flatnonzero(codes != 63)
    if nz.size == 0:
        return ""
    trimmed = codes[: int(nz[-1]) + 1]
    n = trimmed.size
    if n == 0:
        return ""
    # Find run boundaries vectorized in NumPy
    changes = np.empty(n, dtype=bool)
    changes[0] = True
    changes[1:] = trimmed[1:] != trimmed[:-1]
    starts = np.flatnonzero(changes)
    lengths = np.diff(np.append(starts, n))
    vals = trimmed[starts]

    out: list[str] = []
    append = out.append
    for v, count in zip(vals.tolist(), lengths.tolist()):
        ch = chr(v)
        if count >= 4:
            append(f"!{count}{ch}")
        elif count == 3:
            append(ch * 3)
        elif count == 2:
            append(ch * 2)
        else:
            append(ch)
    return "".join(out)


def encode_sixel(
    image: Image.Image,
    *,
    max_width: int = 1024,
    max_height: int = 576,
    colors: int = 160,
    dither: bool = False,
) -> str:
    """Encode an HD PIL image into a compact, RLE-compressed Sixel sequence.

    Works natively in Windows Terminal, xterm, foot, mlterm, and WezTerm.
    """
    n_colors = max(8, min(256, colors))
    rgb = _fit_target_size(image, max_width, max_height, align_h=6)
    w, h = rgb.size
    # Pad height to multiple of 6 if needed
    pad_h = (6 - (h % 6)) % 6
    if pad_h:
        padded = Image.new("RGB", (w, h + pad_h), (5, 6, 10))
        padded.paste(rgb, (0, 0))
        rgb = padded
        h = rgb.height

    quant = rgb.quantize(
        colors=n_colors,
        method=Image.Quantize.FASTOCTREE,
        dither=Image.Dither.FLOYDSTEINBERG if dither else Image.Dither.NONE,
    )
    pal_raw = quant.getpalette() or []
    idx_arr = np.asarray(quant, dtype=np.uint8)
    used_colors = np.unique(idx_arr)

    parts: list[str] = [
        SYNC_START,
        CURSOR_HOME,
        f'\x1bP0;1;0q"1;1;{w};{h}',
    ]
    # Emit Sixel palette registers (#idx;2;r_pct;g_pct;b_pct) only for active colors.
    for ci in used_colors.tolist():
        base = ci * 3
        r = round(pal_raw[base] * 100 / 255) if base + 2 < len(pal_raw) else 0
        g = round(pal_raw[base + 1] * 100 / 255) if base + 2 < len(pal_raw) else 0
        b = round(pal_raw[base + 2] * 100 / 255) if base + 2 < len(pal_raw) else 0
        parts.append(f"#{ci};2;{r};{g};{b}")

    bit_weights = np.array([1, 2, 4, 8, 16, 32], dtype=np.uint8)[:, None]
    n_bands = h // 6
    for band_idx in range(n_bands):
        band = idx_arr[band_idx * 6 : (band_idx + 1) * 6, :]
        band_colors = np.unique(band)
        first_in_band = True
        for ci in band_colors.tolist():
            bits = np.sum((band == ci).astype(np.uint8) * bit_weights, axis=0)
            row_rle = _rle_sixel_row(bits + 63)
            if not row_rle:
                continue
            if not first_in_band:
                parts.append("$")
            parts.append(f"#{ci}{row_rle}")
            first_in_band = False
        if band_idx < n_bands - 1:
            parts.append("-")

    parts.append("\x1b\\")
    parts.append(SYNC_END)
    return "".join(parts)


# ---------------------------------------------------------------------------
# 3. Ultra-Fine Unicode Braille (2x4 Subpixels/Cell) + Swiss Typographic Fallback
# ---------------------------------------------------------------------------
def encode_braille(
    image: Image.Image,
    *,
    cols: int = 132,
    rows: int = 38,
    header_line: str = "",
    footer_line: str = "",
) -> str:
    """Render an HD frame via crisp 2x4 subpixel Unicode Braille + 24-bit TrueColor ANSI.

    Avoids chunky 80s half-block pixel bars entirely: gives 2x4 = 8 subpixels per cell
    over a deep obsidian #05060A canvas with razor-clean typographic header/footer rails.
    """
    cols = max(32, cols)
    rows = max(12, rows)
    reserved = (1 if header_line else 0) + (1 if footer_line else 0)
    braille_rows = max(8, rows - reserved)

    pw = cols * 2
    ph = braille_rows * 4
    rgb = image.convert("RGB").resize((pw, ph), Image.Resampling.LANCZOS)
    arr = np.asarray(rgb, dtype=np.float32)

    # Reshape into (braille_rows, 4, cols, 2, 3) -> (braille_rows, cols, 4, 2, 3)
    cells = arr.reshape(braille_rows, 4, cols, 2, 3).transpose(0, 2, 1, 3, 4)
    luma = 0.299 * cells[..., 0] + 0.587 * cells[..., 1] + 0.114 * cells[..., 2]

    # Per-cell adaptive contrast threshold so edges & typography stay razor sharp
    cell_min = luma.min(axis=(2, 3), keepdims=True)
    cell_max = luma.max(axis=(2, 3), keepdims=True)
    span = cell_max - cell_min
    thresh = np.where(span > 16.0, cell_min + span * 0.46, 26.0)
    on_mask = luma >= thresh

    # Braille character codepoints (U+2800 + dot bitmask)
    bits = np.sum(on_mask.astype(np.uint8) * _BRAILLE_WEIGHTS[None, None, :, :], axis=(2, 3))
    chars = bits.astype(np.int32) + 0x2800

    # Compute mean RGB of active subpixels for crisp 24-bit foreground tint
    on_f = on_mask[..., None].astype(np.float32)
    on_cnt = np.maximum(1.0, on_f.sum(axis=(2, 3)))
    fg_rgb = np.clip((cells * on_f).sum(axis=(2, 3)) / on_cnt, 0, 255).astype(np.uint8)

    lines: list[str] = [SYNC_START, CURSOR_HOME]
    if header_line:
        clean_h = header_line[:cols].ljust(cols)
        lines.append(f"\x1b[48;2;5;6;10m\x1b[38;2;255;30;138m{clean_h}\x1b[0m\r\n")

    bg_esc = "\x1b[48;2;5;6;10m"
    for r in range(braille_rows):
        row_parts: list[str] = [bg_esc]
        prev_fg: tuple[int, int, int] | None = None
        row_chars = chars[r].tolist()
        row_fgs = fg_rgb[r].tolist()
        for c in range(cols):
            fg = (row_fgs[c][0], row_fgs[c][1], row_fgs[c][2])
            if fg != prev_fg:
                row_parts.append(f"\x1b[38;2;{fg[0]};{fg[1]};{fg[2]}m")
                prev_fg = fg
            row_parts.append(chr(row_chars[c]))
        row_parts.append("\x1b[0m")
        if r < braille_rows - 1 or footer_line:
            row_parts.append("\r\n")
        lines.append("".join(row_parts))

    if footer_line:
        clean_f = footer_line[:cols].ljust(cols)
        lines.append(f"\x1b[48;2;8;10;16m\x1b[38;2;125;249;255m{clean_f}\x1b[0m")
    lines.append(SYNC_END)
    return "".join(lines)


# ---------------------------------------------------------------------------
# Unified Display Surface Controller
# ---------------------------------------------------------------------------
class TerminalDisplay:
    """Manages alternate screen lifecycle and renders HD frames via the resolved protocol."""

    def __init__(
        self,
        renderer: RendererKind = "auto",
        *,
        stream=None,
        sixel_colors: int = 160,
    ) -> None:
        self.resolved: ResolvedRenderer = detect_renderer(renderer)
        self.stream = stream if stream is not None else sys.stdout
        self.sixel_colors = sixel_colors
        self._active = False

    @property
    def badge(self) -> str:
        if self.resolved == "kitty":
            return "NATIVE HD · KITTY"
        if self.resolved == "sixel":
            return "NATIVE HD · SIXEL"
        if self.resolved == "web":
            return "NATIVE HD · WEB CANVAS"
        return "SUBPIXEL · BRAILLE 2x4"

    def enter(self) -> None:
        if self._active:
            return
        enable_windows_vt_mode()
        if self.resolved != "web":
            self.stream.write(ALT_SCREEN_ON)
            self.stream.flush()
        self._active = True

    def exit(self) -> None:
        if not self._active:
            return
        try:
            if self.resolved == "kitty":
                self.stream.write(KITTY_CLEAR)
            if self.resolved != "web":
                self.stream.write(ALT_SCREEN_OFF)
                self.stream.flush()
        finally:
            self._active = False

    def encode_frame(
        self,
        image: Image.Image,
        *,
        header_line: str = "",
        footer_line: str = "",
        geometry: TerminalGeometry | None = None,
    ) -> str:
        geom = geometry or get_terminal_geometry()
        if self.resolved == "kitty":
            return encode_kitty(image, max_width=geom.pixel_width, max_height=geom.pixel_height)
        if self.resolved == "sixel":
            return encode_sixel(
                image,
                max_width=min(1024, geom.pixel_width),
                max_height=min(576, geom.pixel_height),
                colors=self.sixel_colors,
            )
        return encode_braille(
            image,
            cols=geom.cols,
            rows=geom.rows,
            header_line=header_line,
            footer_line=footer_line,
        )

    def present(
        self,
        image: Image.Image,
        *,
        header_line: str = "",
        footer_line: str = "",
        geometry: TerminalGeometry | None = None,
    ) -> str:
        """Encode and write one HD frame directly to the terminal stream."""
        payload = self.encode_frame(
            image,
            header_line=header_line,
            footer_line=footer_line,
            geometry=geometry,
        )
        if self.resolved != "web":
            self.stream.write(payload)
            self.stream.flush()
        return payload

    def __enter__(self) -> TerminalDisplay:  # noqa: PYI034
        self.enter()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.exit()
