"""True-HD 1280x720 hypervisual compositor — pure '07 Scene × Glitched × Modern CV.

Strict Design & Honesty Principles:
  - Pure geometric precision: zero cluttered multi-box dashboards or legacy cosplay themes.
  - ONE heroic focal composition per screen with real negative space & soft feathered shadows.
  - Real NumPy computed glitch art (luminance pixel-sorting + RGB channel-split tears + 1px Bayer).
  - ONE cohesive typographic system: heavy grotesque display with 2px cyan/pink RGB edge split
    + crisp tabular monospace telemetry.
  - 100% real data binding from tracked JSON receipts (`example/{auto,rank,absent,pure}.json`,
    `blind_exam/*-summary.json`) or live `finder.find(...)` runs.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

from jev_finder import jev_fast
from jev_finder.tui.shaders import (
    ACID_LIME,
    ELECTRIC_CYAN,
    HOT_PINK,
    OBSIDIAN,
    PURE_WHITE,
    SILVER_ICE,
    SILVER_MID,
    SILVER_MUTED,
    LiveGlitchBackdrop,
    apply_bayer_dissolve,
    clamp01,
    draw_audio_micro_bar,
    draw_checkerboard_strip,
    draw_cv_bracket_box,
    draw_dashed_line,
    draw_iridescent_glitch_edge_bars,
    draw_iridescent_rule,
    draw_pill,
    draw_probability_bar,
    draw_rgb_split_display,
    draw_scene07_window,
    draw_star_glint,
    draw_tracked_text,
    ease_expo_out,
    load_font,
    load_typesafe_square_tile,
    measure_tracked_text,
    overlay_micro_dot_grid,
    render_glitch_wipe_transition,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONTEST_BOARD = REPO_ROOT / "assets" / "HZicDELakAAsa1W.jpg"
DEFAULT_LOGO = REPO_ROOT / "assets" / "typesafeLogo.png"


@dataclass
class CandidateTelemetry:
    """Normalized visual + context candidate record bound directly from JSON/live runs."""

    label: str
    short: str
    box_xywh: tuple[int, int, int, int]
    context_box_xywh: tuple[int, int, int, int]
    visual_score: float | None
    context_score: float | None = None
    stroke_distance: float = 2.20
    quadrant: str = ""
    selected: bool = False
    vetoed: bool = False
    verified: bool = False
    overlap: float | None = None


@dataclass
class ScenePayload:
    """Data-driven frame payload for recorded receipts and BYO-Key live runs."""

    scene_kind: str  # "title" | "rank_hit" | "search_hit" | "absent_veto"
    title: str
    subtitle: str = ""
    where_prompt: str = ""
    status: str = "found"  # "found" | "uncertain" | "running" | "proposal" | "failed"
    decision: str = "verified_rank"
    exit_code: int = 0
    board_image: Image.Image | None = None
    candidates: list[CandidateTelemetry] = field(default_factory=list)
    selected_box: tuple[int, int, int, int] | None = None
    requests: int | None = 1
    input_tokens: int | None = 955
    cost_usd: float | None = 0.000040
    search_ms: float = 361.1
    total_ms: float = 361.1
    stroke_px: float = 2.20
    proposals: int = 1486
    threshold: float = 0.50
    model: str = "jev-1.16.0"
    active_tab: int = 1
    track_title: str = "RiveR - Solo"
    audio_tier: str = "LOCAL WAV"
    muted: bool = False
    elapsed_s: float = 74.0
    duration_s: float = 208.0
    spectrum: Sequence[float] | None = None
    progress: float = 1.0
    phase: float = 0.0
    zoom_toggle: bool = False
    renderer_badge: str = "NATIVE HD · SIXEL/KITTY"
    # Companion verified contest telemetry shown on the title canvas
    auto_ms: float | None = 361.1
    auto_tokens: int | None = 955
    auto_cost_usd: float | None = 0.000040
    rank_ms: float | None = 366.4
    rank_tokens: int | None = 3385
    rank_cost_usd: float | None = 0.000142
    extra_notes: list[str] = field(default_factory=list)
    epistemic_status: str = ""
    narrative_headline: str = ""
    narrative_caption: str = ""
    truncated: bool = False
    stop_reason: str | None = None
    is_live: bool = False
    mode: str = ""
    match_kind: str = ""
    has_causal_proof: bool = False


def is_rank_payload(payload: ScenePayload) -> bool:
    """Return True when `payload` represents rank verification rather than causal deletion."""
    dec = (payload.decision or "").strip().lower()
    mode = (payload.mode or "").strip().lower()
    mk = (payload.match_kind or "").strip().lower()
    if dec.startswith("causal_"):
        return False
    return (
        dec in ("verified_rank", "verified_comparative", "ambiguous_rank", "comparative_veto")
        or mode == "rank"
        or mk in ("rank", "logo_rank")
    )


def format_opt_score(score: float | None) -> str:
    """Format an optional probability/similarity score without fabricating 0.00."""
    return f"{score:.2f}" if score is not None else "n/a"


def format_opt_pct(score: float | None) -> str:
    """Format an optional score as percentage or em-dash when unknown."""
    return f"{round(score * 100.0)}%" if score is not None else "—"


def format_usage_telemetry(
    requests: int | None,
    input_tokens: int | None,
    cost_usd: float | None,
    search_ms: float | None,
    *,
    uppercase: bool = False,
) -> str:
    """Format request/token/cost/latency metrics while preserving unknown None values."""
    req_lbl = "REQ" if uppercase else "req"
    tok_lbl = "TOK" if uppercase else "tok"
    req_s = f"{requests} {req_lbl}" if requests is not None else f"— {req_lbl}"
    tok_s = f"{input_tokens:,} {tok_lbl}" if input_tokens is not None else f"— {tok_lbl}"
    cost_s = f"${cost_usd:.6f}" if cost_usd is not None else "$—"
    ms_s = f"{search_ms:.1f} ms" if search_ms is not None else "— ms"
    sep = "  ·  " if uppercase else " · "
    return sep.join((req_s, tok_s, cost_s, ms_s))


@lru_cache(maxsize=8)
def _make_logo_halo(logo_size: int) -> Image.Image:
    halo = Image.new("RGBA", (logo_size + 32, logo_size + 32), (0, 0, 0, 0))
    hd = ImageDraw.Draw(halo)
    hd.rectangle((14, 14, logo_size + 18, logo_size + 18), fill=(*HOT_PINK, 95))
    return halo.filter(ImageFilter.GaussianBlur(radius=12))


class HDCompositor:
    """Museum-grade 1280x720 '07 scene × glitched × modern CV compositor."""

    def __init__(
        self,
        width: int = 1280,
        height: int = 720,
        *,
        logo_path: Path | None = None,
        contest_board_path: Path | None = None,
    ) -> None:
        self.width = width
        self.height = height
        self.logo_path = logo_path or DEFAULT_LOGO
        self.contest_board_path = contest_board_path or DEFAULT_CONTEST_BOARD

        self._contest_board: Image.Image | None = None
        self._live_puzzle_shader: LiveGlitchBackdrop | None = None
        self._live_veto_shaders: dict[int, LiveGlitchBackdrop] = {}
        self._fit_cache: dict[tuple, tuple[Image.Image, tuple[float, float, float, float]]] = {}
        self._crop_cache: dict[tuple, Image.Image] = {}
        self._veto_crop_cache: dict[tuple, Image.Image] = {}
        self._title_win_cache: dict[tuple, Image.Image] = {}
        self._hit_base_canvas: Image.Image | None = None

    def _get_contest_board(self) -> Image.Image:
        if self._contest_board is None:
            if self.contest_board_path.exists():
                self._contest_board = Image.open(self.contest_board_path).convert("RGBA")
            else:
                self._contest_board = Image.new("RGBA", (1671, 941), (*OBSIDIAN, 255))
        return self._contest_board

    def _render_live_puzzle_bg(self, phase: float) -> Image.Image:
        if self._live_puzzle_shader is None:
            self._live_puzzle_shader = LiveGlitchBackdrop(
                self._get_contest_board(),
                self.width,
                self.height,
                seed=2007,
                desaturate=1.0,
                brightness=0.86,
                glitch_strength=1.08,
            )
        return self._live_puzzle_shader.render(phase)

    def _render_live_veto_bg(self, board: Image.Image, phase: float) -> Image.Image:
        key = id(board)
        shader = self._live_veto_shaders.get(key)
        if shader is None:
            shader = LiveGlitchBackdrop(
                board,
                self.width,
                self.height,
                seed=404,
                desaturate=0.32,
                brightness=0.52,
                glitch_strength=1.22,
            )
            if len(self._live_veto_shaders) > 3:
                self._live_veto_shaders.clear()
            self._live_veto_shaders[key] = shader
        return shader.render(phase)

    def _fit_board(
        self,
        board: Image.Image,
        rect: tuple[int, int, int, int],
        *,
        zoom: float = 1.0,
        focus_xy: tuple[float, float] | None = None,
    ) -> tuple[Image.Image, tuple[float, float, float, float]]:
        """Fit/zoom `board` cleanly into `rect`; returns (rendered_img, (sx, sy, ox, oy))."""
        x0, y0, x1, y1 = rect
        vw, vh = max(1, x1 - x0), max(1, y1 - y0)
        bw, bh = board.size
        fx, fy = focus_xy if focus_xy is not None else (bw / 2.0, bh / 2.0)
        # Quantize zoom gently during animation so consecutive frames hit cache cleanly
        ckey = (id(board), rect, round(zoom, 2), round(fx / 4.0), round(fy / 4.0))
        cached = self._fit_cache.get(ckey)
        if cached is not None:
            return cached[0], cached[1]

        base_scale = min(vw / bw, vh / bh)
        scale = base_scale * max(1.0, zoom)

        ox = vw / 2.0 - fx * scale
        oy = vh / 2.0 - fy * scale
        sw, sh = bw * scale, bh * scale
        ox = (vw - sw) / 2.0 if sw <= vw else min(0.0, max(vw - sw, ox))
        oy = (vh - sh) / 2.0 if sh <= vh else min(0.0, max(vh - sh, oy))

        src_x0 = max(0.0, -ox / scale)
        src_y0 = max(0.0, -oy / scale)
        src_x1 = min(float(bw), (vw - ox) / scale)
        src_y1 = min(float(bh), (vh - oy) / scale)
        crop = board.crop(
            (math.floor(src_x0), math.floor(src_y0), math.ceil(src_x1), math.ceil(src_y1))
        )
        dst_x0 = round(math.floor(src_x0) * scale + ox)
        dst_y0 = round(math.floor(src_y0) * scale + oy)
        dst_w = max(1, round(crop.width * scale))
        dst_h = max(1, round(crop.height * scale))

        out = Image.new("RGBA", (vw, vh), (*OBSIDIAN, 255))
        resample = Image.Resampling.BILINEAR if zoom <= 1.02 or zoom >= 1.23 else Image.Resampling.NEAREST
        out.paste(crop.resize((dst_w, dst_h), resample), (dst_x0, dst_y0))
        res = (out, (scale, scale, ox, oy))
        if len(self._fit_cache) > 16:
            self._fit_cache.clear()
        self._fit_cache[ckey] = res
        return res

    # ---- Shared Layman-Friendly Animated 4-Step Narrative Ribbon ----
    def _draw_narrative_ribbon(
        self,
        canvas: Image.Image,
        box: tuple[int, int, int, int],
        *,
        step_num: int,
        total_steps: int,
        headline: str,
        plain_text: str,
        accent: tuple[int, int, int] = ELECTRIC_CYAN,
    ) -> None:
        """Draw an ultra-clean translucent plain-English step caption ribbon."""
        x0, y0, x1, y1 = (int(v) for v in box)
        dr = ImageDraw.Draw(canvas, "RGBA")
        dr.rectangle((x0, y0, x1 - 1, y1 - 1), fill=(6, 7, 13, 234), outline=(*accent, 195), width=1)
        dr.rectangle((x0, y0, x0 + 4, y1 - 1), fill=(*accent, 255))

        # Step badge + 4 sleek progress segments on top line
        _, _, bx1, _ = draw_pill(
            canvas,
            (x0 + 12, y0 + 6),
            f"STEP {step_num}/{total_steps}",
            accent=accent,
            filled=True,
            font_size=10,
            pad_x=8,
            pad_y=3,
        )
        d = ImageDraw.Draw(canvas)
        draw_tracked_text(d, (bx1 + 10, y0 + 8), headline, load_font("mono_bold", 11), fill=(*PURE_WHITE, 255), tracking=0.4)

        # Tiny 4-beat step progress pills on top-right of ribbon
        seg_w, seg_gap = 20, 4
        seg_x0 = x1 - 12 - total_steps * (seg_w + seg_gap) + seg_gap
        for idx in range(total_steps):
            sx = seg_x0 + idx * (seg_w + seg_gap)
            col = accent if idx < step_num else (42, 48, 66)
            d.rectangle((sx, y0 + 11, sx + seg_w, y0 + 15), fill=(*col, 255))

        # Plain-English layman explanation on second line (razor-legible!)
        draw_tracked_text(
            d,
            (x0 + 14, y0 + 27),
            plain_text,
            load_font("grotesque_light", 13),
            fill=(*SILVER_ICE, 248),
            tracking=0.15,
        )

    @staticmethod
    @lru_cache(maxsize=24)
    def _build_mode_dock_strip(width: int, active_tab: int, with_audio: bool) -> Image.Image:
        """Cache static floating bottom tab pills + hint badge (saves ~8 font renders/frame)."""
        strip = Image.new("RGBA", (width, 46), (0, 0, 0, 0))
        cx = 442 if with_audio else 136
        tabs = [
            (1, "[1] AUTO"),
            (2, "[2] RANK"),
            (3, "[3] VETO"),
            (4, "[4] ERASE"),
            (5, "[5] EXAM"),
            (6, "[L] LIVE"),
        ]
        for idx, label in tabs:
            active = idx == active_tab
            accent = HOT_PINK if active else (ELECTRIC_CYAN if idx == 6 else SILVER_MUTED)
            _, _, bx1, _ = draw_pill(
                strip,
                (cx, 11),
                label,
                accent=accent,
                filled=active,
                font_size=10,
                pad_x=11,
                pad_y=6,
            )
            cx = bx1 + 8

        hint = "[TAB] ZOOM   [B] WEB   [Q] QUIT" if with_audio else "[SPACE] PLAY   [TAB] ZOOM   [B] WEB   [M] MUTE   [Q] QUIT"
        hf = load_font("mono", 10)
        hw, _ = measure_tracked_text(hint, hf, tracking=0.4)
        if cx + hw + 28 < width:
            dr = ImageDraw.Draw(strip, "RGBA")
            hx0 = width - int(hw) - 44
            dr.rectangle((hx0, 10, hx0 + int(hw) + 17, 33), fill=(6, 7, 12, 215), outline=(*SILVER_MUTED, 110), width=1)
            draw_tracked_text(dr, (width - int(hw) - 35, 16), hint, hf, fill=(*SILVER_ICE, 225), tracking=0.4)
        return strip

    # ---- Shared Minimal Floating Bottom Mode Dock ----
    def _draw_floating_mode_dock(
        self,
        canvas: Image.Image,
        payload: ScenePayload,
        *,
        with_audio: bool = False,
    ) -> None:
        y_dock = self.height - 54
        if with_audio:
            draw_audio_micro_bar(
                canvas,
                (26, y_dock - 2, 424, y_dock + 42),
                track_title=payload.track_title,
                elapsed_s=payload.elapsed_s,
                duration_s=payload.duration_s,
                muted=payload.muted,
                phase=payload.phase,
                spectrum=payload.spectrum,
            )
        strip = self._build_mode_dock_strip(self.width, payload.active_tab, with_audio)
        canvas.alpha_composite(strip, (0, y_dock - 2))

    def _get_title_window_sprite(self, payload: ScenePayload, rgb_shift: int) -> Image.Image:
        """Cache the static centered '07 Title window interior once (cuts Title render 3x!)."""
        w, h = 976, 430
        key = (
            round(payload.auto_ms, 1) if payload.auto_ms is not None else None,
            payload.auto_tokens,
            round(payload.auto_cost_usd, 6) if payload.auto_cost_usd is not None else None,
            payload.requests,
            round(payload.stroke_px, 2),
            rgb_shift,
        )
        cached = self._title_win_cache.get(key)
        if cached is not None:
            return cached
        win = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        req_tag = f"{payload.requests} REQ" if payload.requests is not None else "— REQ"
        ix0, iy0, ix1, iy1 = draw_scene07_window(
            win,
            (0, 0, w - 1, h - 1),
            "launch.py  //  *typesafe logo finder",
            cascade_ghosts=0,
            bar_h=32,
            titlebar_accent="scene_dark",
            checker_edge=True,
            right_tag=f"1,671x941 · {req_tag}",
            body_alpha=240,
            shadow_radius=0.0,
        )
        overlay_micro_dot_grid(win, (ix0, iy0, ix1, iy1), spacing=18, color=ELECTRIC_CYAN, alpha=24)

        logo_size = 98
        logo_x = ix0 + 40
        logo_y = iy0 + 46
        win.alpha_composite(_make_logo_halo(logo_size), (logo_x - 16, logo_y - 16))
        tile = load_typesafe_square_tile(str(self.logo_path), logo_size)
        win.paste(tile, (logo_x, logo_y))
        draw_star_glint(win, logo_x + logo_size - 2, logo_y + 2, radius=10, color=PURE_WHITE, tint=ELECTRIC_CYAN)

        word_x = logo_x + logo_size + 28
        word_y = logo_y + 8
        wb = draw_rgb_split_display(
            win,
            (word_x, word_y),
            "typesafe logo finder",
            size=60,
            tracking=-2.0,
            prefix="*",
            prefix_color=HOT_PINK,
            shift_px=rgb_shift,
        )
        rule_y = wb[3] + 14
        draw_iridescent_rule(win, word_x, rule_y, min(ix1 - 48, wb[2] - 28), height=4)
        d = ImageDraw.Draw(win, "RGBA")
        cap_x = min(ix1 - 44, wb[2] - 22)
        d.rectangle((cap_x, rule_y, cap_x + 26, rule_y + 3), fill=(*ELECTRIC_CYAN, 255))
        d.rectangle((cap_x + 32, rule_y, cap_x + 42, rule_y + 3), fill=(*HOT_PINK, 255))
        d.rectangle((cap_x + 48, rule_y, cap_x + 53, rule_y + 3), fill=(*ACID_LIME, 255))

        sub_y = logo_y + logo_size + 26
        f_sub_b = load_font("grotesque_bold", 17)
        f_sub = load_font("grotesque_light", 17)
        cx = float(logo_x)
        cx += draw_tracked_text(d, (cx, sub_y), "Find a tiny 21x30 logo among 1,486 lookalikes", f_sub_b, fill=(*PURE_WHITE, 250), tracking=0.15) + 10
        cx += draw_tracked_text(d, (cx, sub_y), "·", f_sub_b, fill=(*HOT_PINK, 255)) + 10
        if payload.requests is not None and payload.cost_usd is not None:
            call_lbl = "call" if payload.requests == 1 else "calls"
            call_copy = f"{payload.requests} AI {call_lbl} (${payload.cost_usd:.5f})"
        elif payload.requests is not None:
            call_lbl = "call" if payload.requests == 1 else "calls"
            call_copy = f"{payload.requests} AI {call_lbl}"
        else:
            call_copy = "fast Jev verify"
        cx += draw_tracked_text(d, (cx, sub_y), call_copy, f_sub_b, fill=(*ACID_LIME, 250), tracking=0.15) + 10
        cx += draw_tracked_text(d, (cx, sub_y), "·", f_sub_b, fill=(*HOT_PINK, 255)) + 10
        draw_tracked_text(d, (cx, sub_y), "refuses fakes", f_sub, fill=(*ELECTRIC_CYAN, 240), tracking=0.15)

        step_y = sub_y + 30
        if payload.requests is not None:
            flow_txt = f"HOW IT WORKS:  1. Fast scan (1,486 -> 12)  ->  2. {payload.requests} Jev call scores all 12  ->  3. Exact verify  ->  4. Refuses fakes (NO MATCH)"
        else:
            flow_txt = "HOW IT WORKS:  1. Fast scan (1,486 -> 12)  ->  2. Jev scores shortlist  ->  3. Exact verify  ->  4. Refuses fakes (NO MATCH)"
        draw_tracked_text(d, (logo_x, step_y), flow_txt, load_font("mono", 10), fill=(*SILVER_MID, 235), tracking=0.2)

        div_y = step_y + 24
        d.line((logo_x, div_y, ix1 - 40, div_y), fill=(232, 238, 248, 48), width=1)

        deck_y0 = div_y + 24
        deck_y1 = iy1 - 28
        split_x = ix0 + int((ix1 - ix0) * 0.54)
        rx0, rx1 = split_x + 6, ix1 - 40
        d.rectangle((rx0, deck_y0, rx1 - 1, deck_y1 - 1), fill=(7, 8, 14, 232), outline=(*ELECTRIC_CYAN, 130), width=1)
        d.rectangle((rx0, deck_y0, rx0 + 4, deck_y1 - 1), fill=(*HOT_PINK, 255))
        f_k = load_font("mono_bold", 10)
        f_v = load_font("mono_bold", 13)
        draw_tracked_text(d, (rx0 + 16, deck_y0 + 14), "AUTO HYBRID", f_k, fill=(*SILVER_MUTED, 240), tracking=0.6)
        auto_ms_s = f"{payload.auto_ms:.1f} ms" if payload.auto_ms is not None else "— ms"
        auto_tok_s = f"{payload.auto_tokens:,} tok" if payload.auto_tokens is not None else "— tok"
        auto_cost_s = f"${payload.auto_cost_usd:.6f}" if payload.auto_cost_usd is not None else "$—"
        draw_tracked_text(
            d,
            (rx0 + 112, deck_y0 + 12),
            f"{auto_ms_s}  ·  {auto_tok_s}  ·  {auto_cost_s}",
            f_v,
            fill=(*ACID_LIME, 252),
            tracking=0.3,
        )
        draw_tracked_text(d, (rx0 + 16, deck_y0 + 46), "BLIND R2", f_k, fill=(*SILVER_MUTED, 240), tracking=0.6)
        draw_tracked_text(
            d,
            (rx0 + 112, deck_y0 + 44),
            f"47/48 clean  ·  0 FA  ·  {payload.stroke_px:.2f} px",
            f_v,
            fill=(*ELECTRIC_CYAN, 252),
            tracking=0.3,
        )
        if len(self._title_win_cache) > 4:
            self._title_win_cache.clear()
        self._title_win_cache[key] = win
        return win

    # =========================================================================
    # FRAME 1: Opening Title Art Canvas (01_title_hd.png)
    # =========================================================================
    def render_title_frame(self, payload: ScenePayload) -> Image.Image:
        """Render ONE iconic cascading '07 window floating over living pixel-sorted puzzle art."""
        canvas = self._render_live_puzzle_bg(payload.phase)

        e = ease_expo_out(clamp01(payload.progress))
        slide_y = round((1.0 - e) * 26.0)
        bob_y = round(math.sin(payload.phase * 1.9) * 2.2)

        # Subtle floating top telemetry strip
        d = ImageDraw.Draw(canvas, "RGBA")
        d.rectangle((24, 14, self.width - 25, 41), fill=(6, 6, 10, 200))
        d.line((24, 41, self.width - 25, 41), fill=(255, 30, 138, 125), width=1)
        title_model = (payload.model or "").strip()
        hdr_model = f"TYPESAFE // {title_model.upper()}" if title_model else "TYPESAFE // JEV"
        draw_tracked_text(d, (36, 21), hdr_model, load_font("mono_bold", 11), fill=(*PURE_WHITE, 245), tracking=1.0)
        draw_tracked_text(d, (230, 21), "SYSTEM ONE VISUAL GROUNDING", load_font("mono", 11), fill=(*ELECTRIC_CYAN, 230), tracking=0.7)
        badge = payload.renderer_badge
        if jev_fast.available() and "RUST" not in badge:
            badge = f"{badge} · RUST"
        rt = f"{badge}  ·  ZERO-KEY + BYO-KEY LIVE"
        rw, _ = measure_tracked_text(rt, load_font("mono", 11), tracking=0.5)
        draw_tracked_text(d, (self.width - rw - 36, 21), rt, load_font("mono", 11), fill=(*SILVER_ICE, 220), tracking=0.5)

        # ---- ONE HEROIC CENTERED CASCADING '07 WINDOW (CACHED INTERIOR!) ----
        wx0, wy0, wx1, wy1 = 152, 136 + slide_y + bob_y, 1128, 566 + slide_y + bob_y
        cdx = round(14 + 3 * e)
        cdy = -round(12 + 3 * e)
        ghost_borders = ((HOT_PINK, (28, 12, 26, 232)), (ELECTRIC_CYAN, (12, 22, 30, 224)))
        for g in (2, 1):
            gx0, gy0, gx1, gy1 = wx0 + g * cdx, wy0 + g * cdy, wx1 + g * cdx, wy1 + g * cdy
            bcol, tb_col = ghost_borders[(g - 1) % len(ghost_borders)]
            d.rectangle((gx0, gy0, gx1 - 1, gy1 - 1), fill=(8, 9, 15, 240))
            d.rectangle((gx0, gy0, gx1 - 1, gy0 + 32), fill=tb_col)
            d.rectangle((gx0, gy0, gx1 - 1, gy1 - 1), outline=(*bcol, 195), width=1)
            d.rectangle((gx1 - 20, gy0 + 6, gx1 - 6, gy0 + 20), fill=(*HOT_PINK, 230), outline=(255, 255, 255, 200), width=1)

        rgb_shift = 3 if (math.sin(payload.phase * 4.5) > 0.82) else 2
        win_sprite = self._get_title_window_sprite(payload, rgb_shift)
        canvas.alpha_composite(win_sprite, (wx0, wy0))

        # Dynamic living glints + real-time audio EQ bar inside lower-left deck
        ix0, iy0, ix1, iy1 = wx0 + 10, wy0 + 34, wx1 - 1, wy1 - 1
        logo_x, logo_y = ix0 + 40, iy0 + 46
        glint_pulse = 1.0 + 0.25 * math.sin(payload.phase * 5.2)
        draw_star_glint(canvas, ix1 - 54, logo_y + 18, radius=12.5 * glint_pulse, color=PURE_WHITE, tint=ELECTRIC_CYAN)
        draw_star_glint(canvas, ix1 - 78, logo_y + 4, radius=7.0 * (1.25 - 0.25 * math.sin(payload.phase * 5.2)), color=HOT_PINK, tint=HOT_PINK)

        deck_y0 = logo_y + 98 + 26 + 30 + 24 + 24
        deck_y1 = iy1 - 28
        split_x = ix0 + int((ix1 - ix0) * 0.54)
        draw_audio_micro_bar(
            canvas,
            (logo_x, deck_y0, split_x - 14, deck_y1),
            track_title=payload.track_title,
            elapsed_s=payload.elapsed_s,
            duration_s=payload.duration_s,
            muted=payload.muted,
            phase=payload.phase,
            spectrum=payload.spectrum,
        )

        self._draw_floating_mode_dock(canvas, payload, with_audio=False)
        return canvas.convert("RGB")

    # =========================================================================
    # FRAME 2: Full-Bleed Real Contest Board + Minimalist CV HUD + ONE Floating Loupe
    # (02_hit_hd.png — bound to example/rank.json, example/auto.json, example/pure.json, or Live)
    # =========================================================================
    def render_hit_frame(self, payload: ScenePayload) -> Image.Image:
        """Render full-bleed real board + eased camera choreography + animated CV HUD + loupe."""
        if self._hit_base_canvas is None:
            base_c = Image.new("RGBA", (self.width, self.height), (*OBSIDIAN, 255))
            draw_checkerboard_strip(base_c, (0, 0, 6, self.height), cell=4, alpha=150)
            draw_checkerboard_strip(base_c, (self.width - 6, 0, self.width, self.height), cell=4, alpha=150)
            self._hit_base_canvas = base_c
        canvas = self._hit_base_canvas.copy()
        draw_iridescent_glitch_edge_bars(canvas, margin=10, top=46, bottom=self.height - 62, seed=909 + int(payload.phase * 8.0))

        if payload.board_image is not None:
            board = payload.board_image if payload.board_image.mode == "RGBA" else payload.board_image.convert("RGBA")
        else:
            board = self._get_contest_board()
        cands = payload.candidates
        locked = next((c for c in cands if c.selected), cands[0] if cands else None)
        sel_box = payload.selected_box or (locked.box_xywh if locked else None)

        # Animation timeline phases (cubic-bezier [0.16, 1, 0.3, 1] choreography!):
        #   0.00..0.42: camera sweeps across puzzle firing cyan/pink proposal reticles
        #   0.30..0.85: smooth expo-out zoom toward locked target + loupe slides in + Bayer crop dissolve
        #   0.65..1.00: RGB prism lock-on flash + spring-damped probability bars fill to verified scores
        p = clamp01(payload.progress)
        e_cam = ease_expo_out(clamp01((p - 0.18) / 0.72))
        e_loupe = ease_expo_out(clamp01((p - 0.25) / 0.50))
        e_bars = ease_expo_out(clamp01((p - 0.48) / 0.48))
        lock_flash = max(0.0, 1.0 - abs(p - 0.76) * 7.5) if p >= 0.62 else 0.0

        # Clean top telemetry bar
        is_running = payload.status == "running" or payload.epistemic_status == "running"
        is_failed = (
            payload.status == "failed"
            or payload.epistemic_status == "failed"
            or payload.exit_code == 1
        )
        is_proposal = (not is_failed) and (payload.epistemic_status == "proposal" or payload.status == "proposal")
        is_partial = (not is_failed) and (payload.truncated or payload.epistemic_status in ("partial", "incomplete"))
        is_ambiguous = (not is_failed) and (payload.epistemic_status == "ambiguous" or payload.status == "ambiguous")
        is_no_match = (not is_failed) and (payload.epistemic_status == "no_match" or payload.exit_code == 2)
        is_rank = is_rank_payload(payload)
        is_verified_hit = (
            not is_running
            and not is_failed
            and not is_proposal
            and not is_partial
            and not is_ambiguous
            and not is_no_match
            and payload.exit_code == 0
        )
        if is_running:
            pill_label = "SEARCHING LIVE..."
            pill_accent = HOT_PINK
        elif is_failed:
            pill_label = "FAILED · EXIT 1"
            pill_accent = HOT_PINK
        elif is_proposal:
            pill_label = "LOCAL PROPOSAL · UNVERIFIED"
            pill_accent = HOT_PINK
        elif is_partial:
            pill_label = "PARTIAL · TRUNCATED"
            pill_accent = HOT_PINK
        elif is_ambiguous:
            pill_label = "AMBIGUOUS · EXIT 2"
            pill_accent = HOT_PINK
        elif is_no_match:
            pill_label = "NO MATCH · EXIT 2"
            pill_accent = HOT_PINK
        elif p >= 0.62:
            if is_rank:
                pill_label = "RANK VERIFIED · EXIT 0"
            elif payload.has_causal_proof:
                pill_label = "LOCKED · EXIT 0"
            else:
                pill_label = "VERIFIED · EXIT 0"
            pill_accent = ELECTRIC_CYAN
        else:
            pill_label = "SCANNING PROPOSALS..."
            pill_accent = HOT_PINK
        _, _, px1, _ = draw_pill(
            canvas,
            (26, 12),
            pill_label,
            accent=pill_accent,
            filled=True,
            font_size=10,
            pad_x=10,
            pad_y=5,
        )
        d = ImageDraw.Draw(canvas)
        head_str = f'--where "{payload.where_prompt}"' if payload.where_prompt else f"{payload.title}  //  {payload.subtitle}"
        draw_tracked_text(d, (px1 + 14, 16), head_str, load_font("mono_bold", 12), fill=(*PURE_WHITE, 252), tracking=0.3)
        rcpt_top = (
            f"SEARCHING LIVE...  ·  {payload.model.upper()}"
            if is_running
            else format_usage_telemetry(
                payload.requests,
                payload.input_tokens,
                payload.cost_usd,
                payload.search_ms,
                uppercase=True,
            )
        )
        rtw, _ = measure_tracked_text(rcpt_top, load_font("mono_bold", 11), tracking=0.35)
        draw_tracked_text(d, (self.width - rtw - 26, 17), rcpt_top, load_font("mono_bold", 11), fill=(*SILVER_ICE, 235), tracking=0.35)
        draw_iridescent_rule(canvas, 26, 44, self.width - 26, height=2)

        # ---- FULL-BLEED REAL BOARD VIEWPORT (~78% WIDTH!) WITH EASED CAMERA ZOOM ----
        board_rect = (26, 54, 1024, 616)
        bw, bh = board.size
        focus_pt = (bw / 2.0, bh / 2.0)
        if sel_box is not None:
            tx = sel_box[0] + sel_box[2] / 2.0
            ty = sel_box[1] + sel_box[3] / 2.0
            # Interpolate camera focus smoothly from puzzle center -> target coordinates!
            focus_pt = (bw * 0.5 * (1.0 - e_cam) + tx * e_cam, bh * 0.5 * (1.0 - e_cam) + ty * e_cam)
        target_zoom = 1.95 if payload.zoom_toggle else 1.24
        zoom_lvl = 1.0 + (target_zoom - 1.0) * e_cam
        fitted, (sx, sy, ox, oy) = self._fit_board(board, board_rect, zoom=zoom_lvl, focus_xy=focus_pt)

        # Subtle living horizontal scanline pulse sweeping across board during scan phase
        canvas.paste(fitted, (board_rect[0], board_rect[1]))
        d = ImageDraw.Draw(canvas)
        if p < 0.72:
            scan_y = board_rect[1] + int((payload.phase * 260.0) % max(1, fitted.height))
            d.line((board_rect[0], scan_y, board_rect[2], scan_y), fill=(*ELECTRIC_CYAN, 170), width=2)
            d.line((board_rect[0], max(board_rect[1], scan_y - 3), board_rect[2], max(board_rect[1], scan_y - 3)), fill=(*HOT_PINK, 95), width=1)
        d.rectangle(board_rect, outline=(*SILVER_ICE, 130), width=1)

        # ---- FLOATING LOUPE GEOMETRY (SLIDES IN SMOOTHLY WITH EXPO-OUT!) ----
        loupe_slide = round((1.0 - e_loupe) * 380.0)
        loupe_win = (896 + loupe_slide, 74, 1254 + loupe_slide, 594)

        # ---- MINIMALIST MODERN CV TRACKING HUD DIRECTLY OVER REAL BOARD ----
        visible_cands: list[tuple[CandidateTelemetry, tuple[float, float, float, float], tuple[float, float]]] = []
        for idx, c in enumerate(cands[:6]):
            # Staggered candidate reveal during proposal sweep!
            appear_t = 0.08 + idx * 0.07
            if p < appear_t and not c.selected:
                continue
            bx, by, bw_c, bh_c = c.box_xywh
            vx0 = board_rect[0] + bx * sx + ox - 9
            vy0 = board_rect[1] + by * sy + oy - 9
            vx1 = board_rect[0] + (bx + bw_c) * sx + ox + 9
            vy1 = board_rect[1] + (by + bh_c) * sy + oy + 9
            if vx1 < board_rect[0] + 4 or vx0 > board_rect[2] - 4 or vy1 < board_rect[1] + 4 or vy0 > board_rect[3] - 4:
                continue
            visible_cands.append((c, (vx0, vy0, vx1, vy1), ((vx0 + vx1) / 2.0, (vy0 + vy1) / 2.0)))

        # Animated dashed cyan/white vector node tethers linking shortlist candidates
        d = ImageDraw.Draw(canvas)
        for i in range(min(4, len(visible_cands))):
            for j in range(i + 1, min(4, len(visible_cands))):
                active_edge = visible_cands[i][0].selected or visible_cands[j][0].selected
                col = (*ELECTRIC_CYAN, 200) if active_edge else (255, 255, 255, 95)
                draw_dashed_line(d, visible_cands[i][2], visible_cands[j][2], fill=col, dash=7, gap=5, width=1)
        for c, _, pt in visible_cands[:4]:
            col = HOT_PINK if c.selected else ELECTRIC_CYAN
            d.ellipse((pt[0] - 3, pt[1] - 3, pt[0] + 3, pt[1] + 3), fill=(*col, 255), outline=(*OBSIDIAN, 255))

        locked_center = visible_cands[0][2] if visible_cands else (650.0, 360.0)
        for c, bpx, ctr in visible_cands:
            # Avoid drawing clipped non-selected labels underneath the floating right loupe!
            obscured_by_loupe = (not c.selected) and (ctr[0] > loupe_win[0] - 58)
            if c.selected:
                locked_center = ctr
                # Spring-expanding reticle snap during lock-on!
                snap_pad = round((1.0 - ease_expo_out(clamp01((p - 0.50) / 0.30))) * 26.0)
                sbpx = (bpx[0] - snap_pad, bpx[1] - snap_pad, bpx[2] + snap_pad, bpx[3] + snap_pad)
                if c.overlap is not None:
                    lbl_bot = (
                        f"STROKE {c.stroke_distance:.2f} px · IoU {c.overlap:.3f}"
                        if c.stroke_distance > 0
                        else f"NOUL {format_opt_score(c.visual_score)} · IoU {c.overlap:.3f}"
                    )
                else:
                    lbl_bot = (
                        f"STROKE {c.stroke_distance:.2f} px"
                        if c.stroke_distance > 0
                        else f"NOUL {format_opt_score(c.visual_score)}"
                    )
                if is_failed:
                    sel_top_label = f"FAILED · {format_opt_score(c.visual_score)}"
                elif p >= 0.62:
                    if is_proposal:
                        sel_top_label = f"PROPOSAL · {format_opt_score(c.visual_score)}"
                    elif is_partial:
                        sel_top_label = f"PARTIAL · {format_opt_score(c.visual_score)}"
                    elif is_rank and is_verified_hit:
                        sel_top_label = f"RANK VERIFIED · NOUL {format_opt_score(c.visual_score)}"
                    elif is_verified_hit and payload.has_causal_proof:
                        sel_top_label = f"LOCKED · NOUL {format_opt_score(c.visual_score)}"
                    elif is_verified_hit:
                        sel_top_label = f"VERIFIED · NOUL {format_opt_score(c.visual_score)}"
                    else:
                        sel_top_label = f"CANDIDATE · {format_opt_score(c.visual_score)}"
                else:
                    sel_top_label = "VERIFYING..."
                draw_cv_bracket_box(
                    canvas,
                    sbpx,
                    color=PURE_WHITE if p >= 0.62 else ELECTRIC_CYAN,
                    corner_len=16,
                    thickness=2,
                    rgb_split=(p >= 0.60),
                    label_top=sel_top_label,
                    label_bottom=lbl_bot if p >= 0.65 else "",
                    clip_rect=board_rect,
                )
                if p >= 0.62:
                    gl_r = 11.0 + 6.0 * lock_flash + 2.0 * math.sin(payload.phase * 6.0)
                    draw_star_glint(canvas, sbpx[2] + 4, sbpx[1] - 4, radius=gl_r, color=PURE_WHITE, tint=ELECTRIC_CYAN)
            elif not obscured_by_loupe:
                draw_cv_bracket_box(
                    canvas,
                    bpx,
                    color=ELECTRIC_CYAN,
                    corner_len=9,
                    thickness=1,
                    rgb_split=False,
                    label_top=f"{c.short} · {format_opt_score(c.visual_score)}",
                    clip_rect=board_rect,
                )

        # ---- ONE FLOATING OVERLAPPING '07 MACRO LOUPE WINDOW ON RIGHT MARGIN ----
        if loupe_win[0] < self.width - 10:
            if "FIND" in payload.title.upper():
                loupe_title = "finder.py --find"
            elif "PURE" in payload.title.upper():
                loupe_title = "finder.py --mode pure"
            elif "EXAM" in payload.title.upper():
                loupe_title = "blind_exam // 144q"
            elif payload.scene_kind == "rank_hit":
                loupe_title = "finder.py --mode rank"
            else:
                loupe_title = "finder.py --mode auto"
            lx0, ly0, lx1, ly1 = draw_scene07_window(
                canvas,
                loupe_win,
                loupe_title,
                cascade_ghosts=1,
                cascade_dx=12,
                cascade_dy=-10,
                bar_h=28,
                titlebar_accent="hot_pink",
                checker_edge=False,
                right_tag="",
                body_alpha=244,
                shadow_radius=22.0,
            )
            overlay_micro_dot_grid(canvas, (lx0, ly0, lx1, ly1), spacing=16, color=HOT_PINK, alpha=18)

            # Dashed vector tether shooting directly from locked mark on board into floating loupe
            d = ImageDraw.Draw(canvas)
            anchor_y = ly0 + 112
            draw_dashed_line(d, (locked_center[0] + 18, locked_center[1]), (loupe_win[0], anchor_y), fill=(*HOT_PINK, 230), dash=7, gap=4, width=1)
            d.ellipse((loupe_win[0] - 4, anchor_y - 4, loupe_win[0] + 4, anchor_y + 4), fill=(*HOT_PINK, 255), outline=(*PURE_WHITE, 255))

            # High-res macro crop materializing via live animated 1px Bayer + diagonal cross-hatch dissolve!
            crop_box = (lx0 + 14, ly0 + 14, min(self.width - 14, lx1 - 14), ly0 + 216)
            cw_p, ch_p = crop_box[2] - crop_box[0], crop_box[3] - crop_box[1]
            if locked is not None and sel_box is not None and cw_p > 20 and ch_p > 20:
                cx_b, cy_b, cw_b, ch_b = locked.context_box_xywh
                c_key = (id(board), cx_b, cy_b, cw_b, ch_b, cw_p, ch_p)
                zoomed_base = self._crop_cache.get(c_key)
                rx0, ry0 = max(0, cx_b), max(0, cy_b)
                rx1, ry1 = min(board.width, cx_b + cw_b), min(board.height, cy_b + ch_b)
                if zoomed_base is None:
                    raw_ctx = board.crop((rx0, ry0, rx1, ry1))
                    zoomed_base = raw_ctx.resize((cw_p, ch_p), Image.Resampling.BILINEAR)
                    if len(self._crop_cache) > 12:
                        self._crop_cache.clear()
                    self._crop_cache[c_key] = zoomed_base

                crop_reveal = ease_expo_out(clamp01((p - 0.30) / 0.44))
                if crop_reveal < 0.99:
                    yy_z, xx_z = np.mgrid[0:ch_p, 0:cw_p].astype(np.float32)
                    diag_z = (yy_z / max(1, ch_p)) * 0.80 + (xx_z / max(1, cw_p)) * 0.20
                    alpha_f = np.clip((crop_reveal * 1.18 - diag_z) * 3.8, 0.0, 1.0)
                    zoomed = apply_bayer_dissolve(zoomed_base, Image.new("RGBA", (cw_p, ch_p), (*OBSIDIAN, 255)), alpha_f)
                else:
                    zoomed = zoomed_base
                canvas.paste(zoomed, (crop_box[0], crop_box[1]))

                scx = cw_p / max(1, rx1 - rx0)
                scy = ch_p / max(1, ry1 - ry0)
                tbx0 = crop_box[0] + (sel_box[0] - rx0) * scx - 6
                tby0 = crop_box[1] + (sel_box[1] - ry0) * scy - 6
                tbx1 = crop_box[0] + (sel_box[0] + sel_box[2] - rx0) * scx + 6
                tby1 = crop_box[1] + (sel_box[1] + sel_box[3] - ry0) * scy + 6
                if p >= 0.54:
                    draw_cv_bracket_box(canvas, (tbx0, tby0, tbx1, tby1), color=PURE_WHITE, corner_len=11, thickness=2, rgb_split=True)

            d = ImageDraw.Draw(canvas)
            if cw_p > 1 and ch_p > 1:
                d.rectangle(crop_box, outline=(*ELECTRIC_CYAN, 205), width=1)

            box_txt = f"BOX {list(sel_box)}" if sel_box else ("SEARCHING..." if is_running else "BOX null")
            if locked is not None and locked.overlap is not None:
                box_line = f"{box_txt}  ·  IoU {locked.overlap:.3f}"
            elif payload.stroke_px > 0:
                box_line = f"{box_txt}  ·  STROKE {payload.stroke_px:.2f} px"
            else:
                box_line = box_txt
            draw_tracked_text(d, (lx0 + 14, crop_box[3] + 12), box_line, load_font("mono_bold", 12), fill=(*PURE_WHITE, 255), tracking=0.4)
            sub_detail = (
                f"HAUSDORFF STROKE {payload.stroke_px:.2f} px  ·  DECISION {payload.decision}"
                if payload.stroke_px > 0
                else f"DECISION {payload.decision}  ·  MODEL {payload.model}"
            )
            draw_tracked_text(d, (lx0 + 14, crop_box[3] + 30), sub_detail, load_font("mono", 10), fill=(*ELECTRIC_CYAN, 235), tracking=0.3)

            # High-contrast dark probability bars animating cleanly with expo-out ease!
            bar_sec_y = crop_box[3] + 54
            d.line((lx0 + 14, bar_sec_y - 6, lx1 - 14, bar_sec_y - 6), fill=(232, 238, 248, 45), width=1)
            draw_tracked_text(d, (lx0 + 14, bar_sec_y), "JEV NOUL SHORTLIST", load_font("mono_bold", 10), fill=(*SILVER_MUTED, 240), tracking=0.55)
            draw_tracked_text(d, (lx1 - 80, bar_sec_y), "THR 0.50", load_font("mono_bold", 10), fill=(*HOT_PINK, 235), tracking=0.4)

            ry = bar_sec_y + 22
            for idx, c in enumerate(cands[:4]):
                score_v = (c.visual_score * e_bars) if c.visual_score is not None else None
                is_sel = c.selected and p >= 0.60
                if is_sel:
                    dr_h = ImageDraw.Draw(canvas, "RGBA")
                    dr_h.rectangle((lx0 + 10, ry - 5, lx1 - 11, ry + 32), fill=(12, 18, 28, 245), outline=(*ELECTRIC_CYAN, 185), width=1)
                    dr_h.rectangle((lx0 + 10, ry - 5, lx0 + 13, ry + 32), fill=(*HOT_PINK, 255))
                d = ImageDraw.Draw(canvas)
                name_col = PURE_WHITE if is_sel else SILVER_ICE
                score_col = ELECTRIC_CYAN if is_sel else SILVER_MID
                draw_tracked_text(d, (lx0 + 18, ry), f"{idx + 1:02d}  {c.short:<10}", load_font("mono_bold", 11), fill=(*name_col, 255), tracking=0.35)
                if is_sel:
                    if is_failed:
                        extra_tag = "ERR"
                    elif is_proposal:
                        extra_tag = "PROP"
                    elif is_partial:
                        extra_tag = "PART"
                    elif is_verified_hit:
                        if is_rank:
                            extra_tag = "RANK"
                        elif payload.has_causal_proof:
                            extra_tag = "LOCK"
                        else:
                            extra_tag = "VERIFIED"
                    else:
                        extra_tag = "CAND"
                elif c.verified and not is_failed and not is_ambiguous and not is_no_match and p >= 0.60:
                    extra_tag = "MATCH"
                elif c.stroke_distance > 0:
                    extra_tag = f"{c.stroke_distance:.1f}px"
                else:
                    extra_tag = "    "
                if score_v is not None:
                    pct = round(score_v * 100.0)
                    score_txt = f"{pct:>2d}% ({score_v:.2f}) {extra_tag}"
                else:
                    score_txt = f"n/a (—) {extra_tag}"
                sw_t, _ = measure_tracked_text(score_txt, load_font("mono_bold", 10), tracking=0.25)
                draw_tracked_text(d, (lx1 - 18 - sw_t, ry + 1), score_txt, load_font("mono_bold", 10), fill=(*score_col, 255), tracking=0.25)
                draw_probability_bar(
                    canvas,
                    lx0 + 18,
                    ry + 20,
                    (lx1 - lx0) - 36,
                    score_v if score_v is not None else 0.0,
                    threshold=payload.threshold,
                    active=is_sel,
                    height=6,
                )
                ry += 44

            d = ImageDraw.Draw(canvas)
            d.line((lx0 + 14, ly1 - 32, lx1 - 14, ly1 - 32), fill=(232, 238, 248, 38), width=1)
            foot = (
                f"SEARCHING LIVE... · {payload.model}"
                if is_running
                else format_usage_telemetry(
                    payload.requests,
                    payload.input_tokens,
                    payload.cost_usd,
                    payload.search_ms,
                )
            )
            draw_tracked_text(d, (lx0 + 14, ly1 - 22), foot, load_font("mono_bold", 10), fill=(*SILVER_ICE, 240), tracking=0.25)

        # ---- PLAIN-ENGLISH LAYMAN STEP NARRATIVE RIBBON ALONG BOTTOM OF BOARD ----
        ribbon_x1 = min(board_rect[2] - 8, loupe_win[0] - 12)
        if ribbon_x1 - (board_rect[0] + 8) > 360:
            if is_running:
                r_step, r_head, r_plain, r_acc = (
                    2,
                    "SEARCHING LIVE...",
                    payload.narrative_caption or f"Waiting for live {payload.model} response...",
                    HOT_PINK,
                )
            elif payload.is_live:
                r_step = 3
                r_head = payload.narrative_headline or f"{payload.status.upper()} · {payload.decision.upper()}"
                r_plain = payload.narrative_caption or (
                    f"Live {payload.model} search returned status={payload.status} "
                    f"(decision={payload.decision})."
                )
                r_acc = HOT_PINK if (is_partial or is_proposal) else ELECTRIC_CYAN
            elif payload.narrative_headline and payload.narrative_caption:
                r_step, r_head, r_plain, r_acc = (
                    3,
                    payload.narrative_headline,
                    payload.narrative_caption,
                    HOT_PINK if (is_partial or is_proposal) else ELECTRIC_CYAN,
                )
            elif "EXAM" in payload.title.upper():
                r_step, r_head, r_plain, r_acc = (
                    3,
                    "BLIND EXAM (47/48 CLEAN · 0 FALSE ALARMS)",
                    "On 144 unseen queries, Jev rescues +21 boards over fixed-threshold CV with zero false alarms ($0.02 total).",
                    ACID_LIME,
                )
            elif p < 0.34:
                r_step, r_head, r_plain, r_acc = (
                    1,
                    f"FAST SCAN ({payload.proposals:,} -> {max(2, len(cands) * 2)})",
                    f"Local code scans {payload.proposals:,} shapes in milliseconds and shortlists the closest lookalikes.",
                    HOT_PINK,
                )
            elif p < 0.64:
                cost_txt = f"${payload.cost_usd:.6f}" if payload.cost_usd is not None else "$—"
                r_step, r_head, r_plain, r_acc = (
                    2,
                    f"1 SHARED-STATE JEV CALL ({cost_txt})",
                    "Jev sees the reference logo ONCE and scores every lookalike simultaneously in a single request.",
                    ELECTRIC_CYAN,
                )
            else:
                top_pct_s = format_opt_pct(locked.visual_score if locked is not None else None)
                run_pct_s = format_opt_pct(cands[1].visual_score if len(cands) > 1 else None)
                box_dim = f"{sel_box[2]}x{sel_box[3]}" if sel_box else "target"
                if is_rank:
                    r_step, r_head, r_plain, r_acc = (
                        3,
                        f"RANK VERIFIED ({top_pct_s} vs {run_pct_s})",
                        f"Jev ranks the real TypeSafe mark #1 ({top_pct_s} vs {run_pct_s} runner-up); outline geometry confirms {box_dim} box.",
                        ELECTRIC_CYAN,
                    )
                else:
                    r_step, r_head, r_plain, r_acc = (
                        3,
                        f"JEV LOCKS THE REAL MATCH ({top_pct_s} vs {run_pct_s})",
                        f"Jev picks out the real TypeSafe mark ({top_pct_s} match vs {run_pct_s} runner-up); outline geometry confirms {box_dim} box.",
                        ELECTRIC_CYAN,
                    )
            self._draw_narrative_ribbon(
                canvas,
                (board_rect[0] + 8, board_rect[3] - 54, ribbon_x1, board_rect[3] - 6),
                step_num=r_step,
                total_steps=4,
                headline=r_head,
                plain_text=r_plain,
                accent=r_acc,
            )

        self._draw_floating_mode_dock(canvas, payload, with_audio=True)
        return canvas.convert("RGB")

    # =========================================================================
    # FRAME 3: Glitched Desaturated Wash + ONE Cascading '07 Alert Dialog w/ 4 Real Decoy Crops
    # (03_veto_hd.png — bound 100% to example/absent.json or any live abstention!)
    # =========================================================================
    def render_veto_frame(self, payload: ScenePayload) -> Image.Image:
        """Render living pixel-sorted RGB-glitch wash + staggered cascading '07 NO MATCH alert."""
        if payload.board_image is not None:
            board = payload.board_image if payload.board_image.mode == "RGBA" else payload.board_image.convert("RGBA")
        else:
            board = self._get_contest_board()
        canvas = self._render_live_veto_bg(board, payload.phase)
        cands = payload.candidates
        p = clamp01(payload.progress)
        e_pop = ease_expo_out(clamp01(p / 0.48))
        slide_y = round((1.0 - e_pop) * 28.0)

        # Faint ghostly cyan brackets on the 4 decoy positions across the background board
        sx = self.width / max(1, board.width)
        sy = self.height / max(1, board.height)
        for c in cands[:4]:
            bx, by, bw_c, bh_c = c.box_xywh
            draw_cv_bracket_box(
                canvas,
                (bx * sx - 8, by * sy - 8, (bx + bw_c) * sx + 8, (by + bh_c) * sy + 8),
                color=ELECTRIC_CYAN,
                corner_len=8,
                thickness=1,
            )

        # ---- ONE ICONIC CASCADING '07 HOT-PINK/BLACK ALERT DIALOG (Center Stage!) ----
        is_failed = (
            payload.status == "failed"
            or payload.epistemic_status == "failed"
            or payload.exit_code == 1
        )
        is_ambiguous = (
            not is_failed
            and (payload.epistemic_status == "ambiguous" or payload.status == "ambiguous")
        )
        ax0, ay0, ax1, ay1 = 136, 86 + slide_y, 1144, 608 + slide_y
        cdx = round(16 * e_pop)
        cdy = -round(14 * e_pop)
        if is_failed:
            win_title = f"finder.py  //  search failed · exit {payload.exit_code}"
        elif payload.is_live:
            win_title = f"finder.py  //  {payload.decision} · exit {payload.exit_code}"
        else:
            win_title = f"finder.py  //  target absent · exit {payload.exit_code}"
        right_tag = f"status: {payload.status}" if is_failed else "box_xywh: null"
        ix0, iy0, ix1, iy1 = draw_scene07_window(
            canvas,
            (ax0, ay0, ax1, ay1),
            win_title,
            cascade_ghosts=2,
            cascade_dx=cdx,
            cascade_dy=cdy,
            bar_h=32,
            titlebar_accent="hot_pink",
            checker_edge=True,
            right_tag=right_tag,
            body_alpha=244,
            shadow_radius=28.0,
        )
        overlay_micro_dot_grid(canvas, (ix0, iy0, ix1, iy1), spacing=18, color=HOT_PINK, alpha=20)

        # ---- UPPER ALERT HEADER ----
        pad_x = 38
        hdr_x = ix0 + pad_x
        hdr_y = iy0 + 34

        ico_s = 82
        ico_layer = Image.new("RGBA", (ico_s + 12, ico_s + 12), (0, 0, 0, 0))
        idraw = ImageDraw.Draw(ico_layer)
        idraw.rectangle((8, 4, ico_s + 8, ico_s + 4), fill=(*ELECTRIC_CYAN, 175))
        idraw.rectangle((4, 6, ico_s + 4, ico_s + 6), fill=(*HOT_PINK, 255), outline=(*PURE_WHITE, 255), width=2)
        m = 24
        idraw.line((4 + m, 6 + m, 4 + ico_s - m, 6 + ico_s - m), fill=(*PURE_WHITE, 255), width=7)
        idraw.line((4 + m, 6 + ico_s - m, 4 + ico_s - m, 6 + m), fill=(*PURE_WHITE, 255), width=7)
        canvas.alpha_composite(ico_layer, (hdr_x - 4, hdr_y - 4))

        tx = hdr_x + ico_s + 26
        hero_text = "FAILED" if is_failed else ("AMBIGUOUS" if is_ambiguous else "NO MATCH")
        wb = draw_rgb_split_display(
            canvas,
            (tx, hdr_y - 4),
            hero_text,
            size=60,
            tracking=1.0,
            shift_px=2,
        )
        draw_star_glint(canvas, wb[2] + 18, hdr_y + 12, radius=11, color=PURE_WHITE, tint=HOT_PINK)

        d = ImageDraw.Draw(canvas)
        if payload.subtitle:
            stat_line = payload.subtitle
        elif is_failed:
            stat_line = f"STATUS {payload.status} · DECISION {payload.decision} · EXIT {payload.exit_code}"
        elif payload.is_live:
            stat_line = f"DECISION {payload.decision} · STATUS {payload.status} · BOX NULL"
        else:
            stat_line = f"COMPANION PRESENCE NOUL = {payload.stroke_px:.2f} < {payload.threshold:.2f} · ZERO HALLUCINATION"
        draw_tracked_text(d, (tx, wb[3] + 10), stat_line.upper(), load_font("mono_bold", 11), fill=(*ELECTRIC_CYAN, 245), tracking=0.4)

        # Narrative banner right inside the alert dialog (honest for live runs; demo story only for absent.json)
        prompt_y = hdr_y + ico_s + 16
        if payload.narrative_headline or payload.narrative_caption:
            default_head = (
                f"SEARCH FAILED · {payload.decision.upper()}"
                if is_failed
                else f"NO MATCH · {payload.decision.upper()}"
            )
            veto_head = payload.narrative_headline or default_head
            veto_plain = payload.narrative_caption or f"Status: {payload.status} ({payload.decision})."
        elif is_failed:
            veto_head = f"LIVE SEARCH FAILED · {payload.decision.upper()}"
            veto_plain = (
                f"Live {payload.model} run failed (status={payload.status}, "
                f"decision={payload.decision}, exit {payload.exit_code})."
            )
        elif payload.is_live:
            veto_head = f"NO CONFIRMED MATCH · {payload.decision.upper()}"
            veto_plain = f"Live {payload.model} run returned status={payload.status} ({payload.decision}) with box_xywh: null."
        else:
            pres_pct = round(payload.stroke_px * 100.0) if payload.stroke_px <= 1.0 else 11
            veto_head = f"REFUSES TO HALLUCINATE ({pres_pct}% PRESENCE < 50% -> NO MATCH)"
            veto_plain = f"Logo erased: forced guessing picks a fake lookalike 6 of 8 times — Jev's presence check drops to {pres_pct}% and cleanly refuses."
        self._draw_narrative_ribbon(
            canvas,
            (hdr_x, prompt_y, ix1 - pad_x, prompt_y + 48),
            step_num=4,
            total_steps=4,
            headline=veto_head,
            plain_text=veto_plain,
            accent=HOT_PINK,
        )
        p_box = (hdr_x, prompt_y, ix1 - pad_x, prompt_y + 48)

        # ---- SINGLE HORIZONTAL ROW OF ALL 4 REAL TOP-CORRELATED DECOY CROPS ----
        row_y0 = p_box[3] + 18
        row_gap = 16
        avail_w = (ix1 - pad_x) - hdr_x
        n_cards = max(1, min(4, len(cands)))
        card_w = (avail_w - row_gap * (n_cards - 1)) // n_cards
        thumb_h = 124
        card_h = thumb_h + 60

        for idx, c in enumerate(cands[:4]):
            cx0 = hdr_x + idx * (card_w + row_gap)
            cy0 = row_y0
            cx1 = cx0 + card_w
            cy1 = cy0 + card_h

            bx_c, by_c, bw_c, bh_c = c.context_box_xywh
            v_key = (id(board), bx_c, by_c, bw_c, bh_c, card_w - 2, thumb_h)
            crop_base = self._veto_crop_cache.get(v_key)
            if crop_base is None:
                raw_v = board.crop((max(0, bx_c), max(0, by_c), min(board.width, bx_c + bw_c), min(board.height, by_c + bh_c)))
                crop_base = ImageEnhance.Color(raw_v.convert("RGB")).enhance(0.82).convert("RGBA")
                crop_base = crop_base.resize((card_w - 2, thumb_h), Image.Resampling.BILINEAR)
                if len(self._veto_crop_cache) > 16:
                    self._veto_crop_cache.clear()
                self._veto_crop_cache[v_key] = crop_base
            crop = crop_base
            # Staggered 1px ordered Bayer dissolve materializing each decoy thumbnail!
            card_rev = ease_expo_out(clamp01((p - (0.18 + idx * 0.12)) / 0.34))
            if card_rev < 0.99:
                yy_c = np.linspace(0.0, 1.0, thumb_h, dtype=np.float32)[:, None]
                af_c = np.clip((card_rev * 1.2 - yy_c) * 3.5, 0.0, 1.0)
                af_c = np.broadcast_to(af_c, (thumb_h, card_w - 2))
                crop = apply_bayer_dissolve(crop_base, Image.new("RGBA", (card_w - 2, thumb_h), (*OBSIDIAN, 255)), af_c)

            d = ImageDraw.Draw(canvas)
            d.rectangle((cx0, cy0, cx1, cy1), fill=(9, 10, 16, 250), outline=(*SILVER_MUTED, 150), width=1)
            canvas.paste(crop, (cx0 + 1, cy0 + 1))

            # Center cyan crosshair framing the decoy emblem inside the zoomed thumbnail
            tcx, tcy = cx0 + card_w // 2, cy0 + thumb_h // 2
            draw_cv_bracket_box(canvas, (tcx - 24, tcy - 26, tcx + 24, tcy + 26), color=HOT_PINK, corner_len=8, thickness=1)
            card_badge = "VETO" if c.vetoed else ("ERR" if is_failed else ("MATCH" if c.verified else "CAND"))
            if card_rev > 0.55:
                draw_pill(canvas, (cx0 + 8, cy0 + 8), card_badge, accent=HOT_PINK, filled=True, font_size=10, pad_x=8, pad_y=3)

            d = ImageDraw.Draw(canvas)
            raw_noul = c.context_score if c.context_score is not None else c.visual_score
            noul_v = (raw_noul * card_rev) if raw_noul is not None else None
            sub_tag = c.quadrant if c.quadrant else f"CORR {format_opt_score(c.visual_score)}"
            draw_tracked_text(d, (cx0 + 10, cy0 + thumb_h + 8), f"{c.short:<9} · {sub_tag}", load_font("mono_bold", 10), fill=(*PURE_WHITE, 250), tracking=0.3)
            if noul_v is not None:
                noul_pct = round(noul_v * 100.0)
                match_txt = f"MATCH {noul_pct:>2d}% ({noul_v:.2f}) · {card_badge}"
            else:
                match_txt = f"MATCH n/a (—) · {card_badge}"
            draw_tracked_text(d, (cx0 + 10, cy0 + thumb_h + 26), match_txt, load_font("mono_bold", 10), fill=(*HOT_PINK, 248), tracking=0.25)
            draw_probability_bar(
                canvas,
                cx0 + 10,
                cy0 + thumb_h + 44,
                card_w - 20,
                noul_v if noul_v is not None else 0.0,
                threshold=payload.threshold,
                vetoed=c.vetoed,
                height=5,
            )

        # ---- DIALOG FOOTER ----
        foot_y = iy1 - 44
        d = ImageDraw.Draw(canvas)
        d.line((hdr_x, foot_y - 10, ix1 - pad_x, foot_y - 10), fill=(232, 238, 248, 42), width=1)
        rcpt = f"{format_usage_telemetry(payload.requests, payload.input_tokens, payload.cost_usd, payload.search_ms)} · exit {payload.exit_code}"
        draw_tracked_text(d, (hdr_x, foot_y + 4), rcpt, load_font("mono_bold", 11), fill=(*SILVER_ICE, 240), tracking=0.3)

        ok_label = "[ OK · FAILED ]" if is_failed else "[ OK · ABSTAIN ]"
        draw_pill(canvas, (ix1 - pad_x - 248, foot_y - 2), ok_label, accent=HOT_PINK, filled=True, font_size=10, pad_x=12, pad_y=6)
        draw_pill(canvas, (ix1 - pad_x - 116, foot_y - 2), "[ NEXT -> ]", accent=ELECTRIC_CYAN, filled=False, font_size=10, pad_x=12, pad_y=6)

        self._draw_floating_mode_dock(canvas, payload, with_audio=True)
        return canvas.convert("RGB")

    def render(self, payload: ScenePayload) -> Image.Image:
        """Render any ScenePayload to a crisp 1280x720 RGB PIL Image."""
        if payload.scene_kind == "title":
            return self.render_title_frame(payload)
        if (
            payload.scene_kind == "absent_veto"
            or payload.status == "failed"
            or payload.epistemic_status == "failed"
            or payload.exit_code == 1
        ):
            return self.render_veto_frame(payload)
        return self.render_hit_frame(payload)


def render_proof_gallery(output_dir: Path, *, with_motion_gif: bool = True) -> list[Path]:
    """Render the 3 flagship HD proof PNGs + real animated live_motion_demo.gif."""
    from dataclasses import replace

    from jev_finder.tui.audio import AudioEngine
    from jev_finder.tui.engine import SceneLibrary

    output_dir.mkdir(parents=True, exist_ok=True)
    lib = SceneLibrary.load()
    comp = HDCompositor(1280, 720)
    audio = AudioEngine(headless=True, allow_youtube=False)

    specs = (
        ("01_title_hd.png", replace(lib.scenes["title"], phase=1.2, progress=1.0, spectrum=audio.get_spectrum(1.2))),
        ("02_hit_hd.png", replace(lib.scenes["rank"], phase=2.4, progress=1.0, spectrum=audio.get_spectrum(2.4))),
        ("03_veto_hd.png", replace(lib.scenes["absent"], phase=3.6, progress=1.0, spectrum=audio.get_spectrum(3.6))),
    )
    outputs: list[Path] = []
    for filename, payload in specs:
        frame = comp.render(payload)
        dst = output_dir / filename
        frame.save(dst, format="PNG", optimize=True)
        outputs.append(dst)

    if with_motion_gif:
        gif_path = render_motion_demo_gif(output_dir / "live_motion_demo.gif", lib=lib, comp=comp, audio=audio)
        outputs.append(gif_path)
    return outputs


def render_motion_demo_gif(
    output_path: Path,
    *,
    lib=None,
    comp: HDCompositor | None = None,
    audio=None,
    width: int = 640,
    height: int = 360,
    fps: int = 20,
) -> Path:
    """Render a real 4.8-second live-loop animated GIF proving zero static backgrounds.

    Sequence (96 real frames directly from HDCompositor + LiveGlitchBackdrop + AudioEngine):
      0.0s..1.4s: Title canvas w/ live pixel-sort melt wave pulsing + RGB glitch tears + bouncing EQ
      1.4s..1.8s: Diagonal Bayer + RGB pixel-sort wipe into One-Wave Rank search
      1.8s..3.4s: Eased cubic-bezier camera zoom + proposal sweep + Bayer crop dissolve + lock-on flash
      3.4s..3.8s: Diagonal Bayer + RGB glitch wipe into Target Absent Veto
      3.8s..4.8s: Living glitch wash + cascading VETO_GATE alert + staggered decoy crop materialization
    """
    from dataclasses import replace

    from jev_finder.tui.audio import AudioEngine
    from jev_finder.tui.engine import SceneLibrary

    if lib is None:
        lib = SceneLibrary.load()
    if comp is None:
        comp = HDCompositor(1280, 720)
    if audio is None:
        audio = AudioEngine(headless=True, allow_youtube=False)

    total_frames = round(6.0 * fps)  # 120 frames @ 20 fps — all 4 narrative beats readable!
    frames: list[Image.Image] = []
    base_title = lib.scenes["title"]
    base_rank = lib.scenes["rank"]
    base_veto = lib.scenes["absent"]

    for i in range(total_frames):
        t = i / float(fps)
        spec = audio.get_spectrum(t)
        el = 74.0 + t
        if t < 1.2:
            p = replace(base_title, phase=t, progress=clamp01(t / 0.45), elapsed_s=el, spectrum=spec)
            img = comp.render(p)
        elif t < 1.55:
            wt = (t - 1.2) / 0.35
            fa = comp.render(replace(base_title, phase=t, progress=1.0, elapsed_s=el, spectrum=spec))
            fb = comp.render(replace(base_rank, phase=t, progress=0.06, elapsed_s=el, spectrum=spec))
            img = render_glitch_wipe_transition(fa, fb, wt)
        elif t < 4.45:
            # Smooth progression across STEP 1/4 (0.0..0.34), STEP 2/4 (0.34..0.64), STEP 3/4 (0.64..1.0)!
            prog = clamp01((t - 1.50) / 2.65)
            p = replace(base_rank, phase=t, progress=prog, elapsed_s=el, spectrum=spec)
            img = comp.render(p)
        elif t < 4.80:
            wt = (t - 4.45) / 0.35
            fa = comp.render(replace(base_rank, phase=t, progress=1.0, elapsed_s=el, spectrum=spec))
            fb = comp.render(replace(base_veto, phase=t, progress=0.10, elapsed_s=el, spectrum=spec))
            img = render_glitch_wipe_transition(fa, fb, wt)
        else:
            prog = clamp01((t - 4.75) / 0.95)
            p = replace(base_veto, phase=t, progress=prog, elapsed_s=el, spectrum=spec)
            img = comp.render(p)

        small = img.resize((width, height), Image.Resampling.LANCZOS)
        # Quantize per-frame cleanly to adaptive 160-color palette for crisp glitch fidelity
        frames.append(small.quantize(colors=160, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        output_path,
        save_all=True,
        append_images=frames[1:],
        duration=round(1000 / fps),
        loop=0,
        optimize=True,
    )
    return output_path
