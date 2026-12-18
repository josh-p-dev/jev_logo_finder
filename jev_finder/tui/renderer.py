"""Native HD terminal pixel renderers + Auto Browser Canvas + Crisp Real-Text ANSI Console.

Never rasterizes UI typography into unreadable Braille dot mush in auto mode!
Resolution priority for `--renderer auto`:
  1. Kitty Graphics Protocol (Kitty, Ghostty, WezTerm) — lossless chunked PNG.
  2. Sixel Graphics Protocol (confirmed via DA1 `;4` probe or native Sixel TERM) —
     vectorized NumPy/Pillow palette-quantized RLE Sixel.
  3. Auto HD Browser Canvas + Real-Text ANSI Control Console (`web`) — opens the
     60 fps interactive 1280x720 Canvas app in the browser while rendering a 100%
     crisp, human-readable real-text ANSI control console in the terminal.
"""

from __future__ import annotations

import base64
import contextlib
import io
import os
import shutil
import sys
import time
from dataclasses import dataclass
from typing import Literal

import numpy as np
from PIL import Image

from jev_finder import jev_fast

RendererKind = Literal["auto", "sixel", "kitty", "braille", "web", "console"]
ResolvedRenderer = Literal["sixel", "kitty", "braille", "web", "console"]

# Synchronized Output (DEC private mode 2026) eliminates terminal frame tearing.
SYNC_START = "\x1b[?2026h"
SYNC_END = "\x1b[?2026l"
ALT_SCREEN_ON = "\x1b[?1049h\x1b[?25l\x1b[2J\x1b[H"
ALT_SCREEN_OFF = "\x1b[?25h\x1b[?1049l"
CURSOR_HOME = "\x1b[H"
CLEAR_SCREEN = "\x1b[2J\x1b[H"
KITTY_CLEAR = "\x1b_Ga=d,d=A,q=2;\x1b\\"

# ANSI 24-bit TrueColor palette tokens for crisp Real-Text ANSI Control Console
_RESET = "\x1b[0m"
_BOLD = "\x1b[1m"
_BG_OBS = "\x1b[48;2;6;6;10m"
_FG_WHITE = "\x1b[38;2;255;255;255m"
_FG_SILVER = "\x1b[38;2;226;232;244m"
_FG_MUTED = "\x1b[38;2;130;142;166m"
_FG_PINK = "\x1b[38;2;255;30;138m"
_FG_CYAN = "\x1b[38;2;0;240;255m"
_FG_LIME = "\x1b[38;2;204;255;0m"

# Unicode Braille 2x4 dot bit weights (used ONLY when `--renderer braille` is explicitly passed)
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
    size = shutil.get_terminal_size(fallback=(120, 36))
    cols = max(40, size.columns)
    rows = max(16, size.lines)
    usable_rows = max(12, rows - 1)
    pw = min(max_pixel_width, max(320, cols * cell_width_px))
    ph = min(max_pixel_height, max(180, usable_rows * cell_height_px))
    if pw / ph > 16.0 / 9.0:
        pw = round(ph * 16.0 / 9.0)
    else:
        ph = round(pw * 9.0 / 16.0)
    ph = max(180, (ph // 6) * 6)
    pw = max(320, (pw // 2) * 2)
    return TerminalGeometry(cols=cols, rows=rows, pixel_width=pw, pixel_height=ph)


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
    except (AttributeError, ImportError, OSError):
        return False


def probe_sixel_da1(*, timeout_s: float = 0.06) -> bool:
    """Probe active interactive TTY via DEC Primary Device Attributes (`ESC[c`) for `;4` Sixel.

    Returns True ONLY if the terminal explicitly advertises Sixel capability (`;4`)
    within `timeout_s`. Never hangs or throws on redirected/non-TTY streams.
    """
    if not (sys.stdin and sys.stdout and sys.stdin.isatty() and sys.stdout.isatty()):
        return False
    enable_windows_vt_mode()
    response = ""
    if os.name == "nt":
        try:
            import msvcrt

            while msvcrt.kbhit():
                msvcrt.getwch()
            sys.stdout.write("\x1b[c")
            sys.stdout.flush()
            deadline = time.monotonic() + timeout_s
            chars: list[str] = []
            while time.monotonic() < deadline:
                if msvcrt.kbhit():
                    ch = msvcrt.getwch()
                    chars.append(ch)
                    if ch == "c":
                        break
                else:
                    time.sleep(0.004)
            response = "".join(chars)
        except (ImportError, OSError):
            return False
    else:
        old_state = None
        try:
            import select
            import termios
            import tty

            fd = sys.stdin.fileno()
            old_state = termios.tcgetattr(fd)
            tty.setraw(fd)
            sys.stdout.write("\x1b[c")
            sys.stdout.flush()
            deadline = time.monotonic() + timeout_s
            chunks: list[str] = []
            while time.monotonic() < deadline:
                rem = max(0.0, deadline - time.monotonic())
                ready, _, _ = select.select([fd], [], [], rem)
                if not ready:
                    break
                ch = os.read(fd, 64).decode("ascii", errors="ignore")
                chunks.append(ch)
                if "c" in ch:
                    break
            response = "".join(chunks)
        except (ImportError, OSError, ValueError):
            return False
        finally:
            if old_state is not None:
                with contextlib.suppress(ImportError, OSError, ValueError):
                    import termios

                    termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, old_state)

    # Standard DEC DA1 response looks like "\x1b[?61;4;6;7;...c" where `;4` means Sixel!
    if "?" not in response or "c" not in response:
        return False
    body = response.split("?", 1)[1].split("c", 1)[0]
    attrs = [tok.strip() for tok in body.split(";") if tok.strip()]
    return "4" in attrs[1:] or attrs == ["4"]


def detect_renderer(
    requested: RendererKind = "auto",
    *,
    env: dict[str, str] | None = None,
    probe_tty: bool = False,
) -> ResolvedRenderer:
    """Resolve the crispest display mode cleanly — NEVER unreadable Braille or tiny Sixel in auto mode.

    In `auto` mode:
      - Default universal HD path on all terminals (Windows Terminal, PowerShell,
        macOS Terminal, Linux terminals, `uvx`): `web` (auto-opens the interactive
        60 fps browser app with clickable controls, `[L] LIVE`, `[G]` match grid,
        and audio, alongside a crisp real-text ANSI control console in the terminal).
      - Opt-in terminal pixel graphics via `JEV_TERMINAL_GRAPHICS=1` (or explicit
        `--renderer kitty` / `--renderer sixel`).
    """
    if requested in ("sixel", "kitty", "braille", "web", "console"):
        return requested

    e = env if env is not None else dict(os.environ)
    if e.get("JEV_TERMINAL_GRAPHICS") == "1":
        term = e.get("TERM", "").lower()
        term_prog = e.get("TERM_PROGRAM", "").lower()

        # 1. Kitty Graphics Protocol (Kitty, Ghostty, WezTerm)
        if (
            e.get("KITTY_WINDOW_ID")
            or "kitty" in term
            or "ghostty" in term
            or term_prog in ("ghostty", "wezterm", "kitty")
        ):
            return "kitty"

        # 2. Native Sixel terminals (never probe Windows Terminal — HiDPI Sixel tears over ConPTY)
        if not e.get("WT_SESSION"):
            if (
                "sixel" in term
                or "mlterm" in term
                or "foot" in term
                or term_prog in ("mintty", "blackbox")
            ):
                return "sixel"
            if probe_tty and probe_sixel_da1():
                return "sixel"

    # Default universal HD path: Interactive Browser App + Crisp Real-Text ANSI Control Console
    return "web"


def _fit_target_size(
    image: Image.Image,
    max_width: int,
    max_height: int,
    *,
    align_h: int = 1,
    fast: bool = False,
) -> Image.Image:
    """Resize `image` cleanly inside `(max_width, max_height)` preserving aspect ratio."""
    iw, ih = image.size
    scale = min(max_width / max(1, iw), max_height / max(1, ih), 1.0)
    nw = max(2, round(iw * scale))
    nh = max(align_h, round(ih * scale))
    if align_h > 1:
        nh = max(align_h, (nh // align_h) * align_h)
    rgb = image if image.mode == "RGB" else image.convert("RGB")
    if (nw, nh) == (iw, ih):
        return rgb
    resample = Image.Resampling.NEAREST if fast else Image.Resampling.BILINEAR
    return rgb.resize((nw, nh), resample)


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
# 2. Vectorized NumPy + C-Speed RLE Sixel Graphics Protocol Encoder (>= 30 FPS)
# ---------------------------------------------------------------------------
def _compress_sixel_blanks(raw: str) -> str:
    """Pure C-speed Sixel RLE for empty `?` runs (zero regex / zero Python callbacks)."""
    return (
        raw.replace("?" * 64, "!64?")
        .replace("?" * 16, "!16?")
        .replace("?" * 4, "!4?")
    )


def _rle_sixel_row(codes: np.ndarray) -> str:
    """Fast run-length encode a 1D uint8 array of sixel chars (`63..126`) into Sixel RLE."""
    raw = codes.tobytes().decode("ascii").rstrip("?")
    if not raw:
        return ""
    return _compress_sixel_blanks(raw)


def encode_sixel(
    image: Image.Image,
    *,
    max_width: int = 384,
    max_height: int = 216,
    colors: int = 22,
    dither: bool = False,
) -> str:
    """Encode an HD PIL image into a compact, vectorized RLE-compressed Sixel sequence."""
    n_colors = max(8, min(256, colors))
    rgb = _fit_target_size(image, max_width, max_height, align_h=6, fast=True)
    if jev_fast.available():
        rust_out = jev_fast.encode_sixel_rgb(
            np.asarray(rgb, dtype=np.uint8),
            colors=n_colors,
            dither=dither,
        )
        if rust_out is not None:
            return rust_out
    w, h = rgb.size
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
    counts = np.bincount(idx_arr.ravel(), minlength=n_colors)
    used_colors = np.flatnonzero(counts)

    parts: list[str] = [
        SYNC_START,
        CURSOR_HOME,
        f'\x1bP0;1;0q"1;1;{w};{h}',
    ]
    for ci in used_colors.tolist():
        base = ci * 3
        r = round(pal_raw[base] * 100 / 255) if base + 2 < len(pal_raw) else 0
        g = round(pal_raw[base + 1] * 100 / 255) if base + 2 < len(pal_raw) else 0
        b = round(pal_raw[base + 2] * 100 / 255) if base + 2 < len(pal_raw) else 0
        parts.append(f"#{ci};2;{r};{g};{b}")

    n_bands = h // 6
    bands = idx_arr.reshape(n_bands, 6, w)
    r0 = bands[:, 0]
    r1 = bands[:, 1]
    r2 = bands[:, 2]
    r3 = bands[:, 3]
    r4 = bands[:, 4]
    r5 = bands[:, 5]

    band_buckets: list[list[str]] = [[] for _ in range(n_bands)]
    compress = _compress_sixel_blanks
    for ci in used_colors.tolist():
        bits_all = (
            (r0 == ci).view(np.uint8)
            | ((r1 == ci).view(np.uint8) << 1)
            | ((r2 == ci).view(np.uint8) << 2)
            | ((r3 == ci).view(np.uint8) << 3)
            | ((r4 == ci).view(np.uint8) << 4)
            | ((r5 == ci).view(np.uint8) << 5)
        )
        active = np.flatnonzero(bits_all.any(axis=1))
        if active.size == 0:
            continue
        block = (bits_all[active] + 63).tobytes().decode("ascii")
        rows = [block[pos * w : (pos + 1) * w].rstrip("?") for pos in range(active.size)]
        comp_rows = compress("\n".join(rows)).split("\n")
        prefix = f"#{ci}"
        for b_idx, crow in zip(active.tolist(), comp_rows, strict=True):
            if crow:
                band_buckets[b_idx].append(prefix + crow)

    parts.append("-".join("$".join(bucket) for bucket in band_buckets))
    parts.append("\x1b\\")
    parts.append(SYNC_END)
    return "".join(parts)


# ---------------------------------------------------------------------------
# 3. Crisp Real-Text ANSI Control Console (100% Readable — ZERO Braille Mush!)
# ---------------------------------------------------------------------------
def render_text_console(
    *,
    scene_title: str,
    step_label: str,
    step_caption: str,
    status_badge: str,
    box_text: str,
    metrics_line: str,
    candidates_lines: list[str],
    audio_line: str,
    model_label: str = "",
    web_url: str = "",
    paused: bool = False,
    cols: int = 100,
) -> str:
    """Render a 100% readable, razor-sharp real-text ANSI control console in the terminal.

    Pairs seamlessly with the auto-launched 60 fps Browser HD Canvas so the terminal
    never turns into unreadable Braille dots.
    """
    w = max(62, min(116, cols - 2))
    inner = w - 4

    def _fit(s: str, width: int = inner) -> str:
        return s[: width - 1] + "…" if len(s) > width else s.ljust(width)

    hr = "─" * (w - 2)
    top = f"{_BG_OBS}{_FG_PINK}┌{hr}┐{_RESET}"
    mid = f"{_BG_OBS}{_FG_MUTED}├{hr}┤{_RESET}"
    bot = f"{_BG_OBS}{_FG_PINK}└{hr}┘{_RESET}"

    def _row(text: str, color: str = _FG_SILVER, bold: bool = False) -> str:
        sty = _BOLD if bold else ""
        return f"{_BG_OBS}{_FG_PINK}│{_RESET}{_BG_OBS} {sty}{color}{_fit(text)}{_RESET}{_BG_OBS} {_FG_PINK}│{_RESET}"

    canvas_line = (
        f"HD CANVAS LIVE  ::  {web_url}  (60 fps interactive app open in browser)"
        if web_url
        else "CONSOLE MODE    ::  Press [B] anytime to open 1280x720 HD Browser Canvas"
    )
    play_state = "PAUSED ([SPACE] resume)" if paused else "PLAYING ([SPACE] pause · [<-/->] step)"

    model_txt = model_label.strip().upper() if model_label else ""
    banner_line = (
        f"*typesafe logo finder  //  {model_txt}  ·  {status_badge}"
        if model_txt
        else f"*typesafe logo finder  //  {status_badge}"
    )

    lines: list[str] = [
        SYNC_START,
        CLEAR_SCREEN,
        top,
        _row(banner_line, _FG_WHITE, bold=True),
        _row(canvas_line, _FG_CYAN, bold=True),
        mid,
        _row(f"ACTIVE VIEW  ::  {scene_title}    [{play_state}]", _FG_LIME, bold=True),
        _row(f"{step_label}", _FG_PINK, bold=True),
        _row(step_caption, _FG_WHITE),
        mid,
        _row(f"TARGET BOX   ::  {box_text}", _FG_CYAN),
        _row(f"TELEMETRY    ::  {metrics_line}", _FG_LIME),
    ]
    if candidates_lines:
        lines.append(mid)
        lines.append(_row("SHORTLIST SCORES (REAL VERIFIED RECEIPTS)", _FG_MUTED, bold=True))
        for cl in candidates_lines[:4]:
            lines.append(_row(cl, _FG_SILVER))
    lines.extend(
        [
            mid,
            _row(f"AUDIO        ::  {audio_line}", _FG_CYAN),
            mid,
            _row("[1] AUTO   [2] RANK   [3] VETO   [4] ERASE   [5] EXAM   [0] TITLE", _FG_WHITE, bold=True),
            _row("[SPACE] PLAY/PAUSE   [<-/->] STEP   [TAB] ZOOM   [L] LIVE ANY-IMAGE   [B] BROWSER   [M] MUTE   [Q] QUIT", _FG_MUTED),
            bot,
            SYNC_END,
        ]
    )
    return "\r\n".join(lines)


# ---------------------------------------------------------------------------
# 4. Explicit-Only Unicode Braille Encoder (`--renderer braille` ONLY)
# ---------------------------------------------------------------------------
def encode_braille(
    image: Image.Image,
    *,
    cols: int = 132,
    rows: int = 38,
    header_line: str = "",
    footer_line: str = "",
) -> str:
    """Explicit opt-in 2x4 subpixel Unicode Braille + 24-bit ANSI renderer."""
    cols = max(32, cols)
    rows = max(12, rows)
    reserved = (1 if header_line else 0) + (1 if footer_line else 0)
    braille_rows = max(8, rows - reserved)

    pw = cols * 2
    ph = braille_rows * 4
    rgb = image.convert("RGB").resize((pw, ph), Image.Resampling.LANCZOS)
    arr = np.asarray(rgb, dtype=np.float32)

    cells = arr.reshape(braille_rows, 4, cols, 2, 3).transpose(0, 2, 1, 3, 4)
    luma = 0.299 * cells[..., 0] + 0.587 * cells[..., 1] + 0.114 * cells[..., 2]

    cell_min = luma.min(axis=(2, 3), keepdims=True)
    cell_max = luma.max(axis=(2, 3), keepdims=True)
    span = cell_max - cell_min
    thresh = np.where(span > 16.0, cell_min + span * 0.46, 26.0)
    on_mask = luma >= thresh

    bits = np.sum(on_mask.astype(np.uint8) * _BRAILLE_WEIGHTS[None, None, :, :], axis=(2, 3))
    chars = bits.astype(np.int32) + 0x2800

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
    """Manages alternate screen lifecycle and renders HD pixels or Real-Text ANSI Console."""

    def __init__(
        self,
        renderer: RendererKind = "auto",
        *,
        stream=None,
        sixel_colors: int = 64,
        probe_tty: bool = True,
    ) -> None:
        self.resolved: ResolvedRenderer = detect_renderer(renderer, probe_tty=probe_tty)
        self.stream = stream if stream is not None else sys.stdout
        self.sixel_colors = sixel_colors
        self._active = False
        self._last_console_text = ""

    @property
    def uses_pixel_protocol(self) -> bool:
        return self.resolved in ("kitty", "sixel", "braille")

    @property
    def badge(self) -> str:
        if self.resolved == "kitty":
            base = "NATIVE HD · KITTY"
        elif self.resolved == "sixel":
            base = "NATIVE HD · SIXEL"
        elif self.resolved == "web":
            base = "HD CANVAS · BROWSER + CONSOLE"
        elif self.resolved == "console":
            base = "ANSI CONTROL CONSOLE"
        else:
            base = "SUBPIXEL · BRAILLE 2x4"
        return f"{base} · RUST" if jev_fast.available() else base

    def enter(self) -> None:
        if self._active:
            return
        if not getattr(self.stream, "isatty", lambda: False)():
            return
        enable_windows_vt_mode()
        self.stream.write(ALT_SCREEN_ON)
        self.stream.flush()
        self._active = True

    def exit(self) -> None:
        if not self._active:
            return
        try:
            if self.resolved == "kitty":
                self.stream.write(KITTY_CLEAR)
            self.stream.write(ALT_SCREEN_OFF)
            self.stream.flush()
        finally:
            self._active = False
            self._last_console_text = ""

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
                max_width=min(960, geom.pixel_width),
                max_height=min(540, geom.pixel_height),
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
        """Encode and write one pixel-protocol frame directly to the terminal stream."""
        payload = self.encode_frame(
            image,
            header_line=header_line,
            footer_line=footer_line,
            geometry=geometry,
        )
        self.stream.write(payload)
        self.stream.flush()
        return payload

    def present_console(self, console_ansi: str) -> None:
        """Write crisp real-text ANSI console output only when its content changes."""
        if console_ansi == self._last_console_text:
            return
        self._last_console_text = console_ansi
        self.stream.write(console_ansi)
        self.stream.flush()

    def __enter__(self) -> TerminalDisplay:  # noqa: PYI034
        self.enter()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.exit()
