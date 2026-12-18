"""Real-time interactive hypervisual terminal application loop for jev_logo_finder.

Drives continuous per-frame procedural shader animation (`t` advancing smoothly),
cubic-bezier [0.16, 1, 0.3, 1] camera choreography, diagonal Bayer/RGB pixel-sort
scene wipes, auto-launched 60 fps HD Browser Canvas + Real-Text ANSI Control Console
on terminals without Kitty/Sixel, real `RiveR - Solo` audio ([M] mute, zero chiptune),
and effortless `[L]` drop-in live search (`any board + any logo + --where` or `--find`).
"""

from __future__ import annotations

import contextlib
import os
import queue
import sys
import threading
import time
import webbrowser
from dataclasses import dataclass, replace
from pathlib import Path
from typing import ClassVar

from PIL import Image

from jev_finder import jev
from jev_finder.tui.audio import AudioEngine
from jev_finder.tui.compositor import (
    DEFAULT_CONTEST_BOARD,
    DEFAULT_LOGO,
    HDCompositor,
    ScenePayload,
    format_opt_pct,
    format_usage_telemetry,
    is_rank_payload,
)
from jev_finder.tui.engine import (
    SceneLibrary,
    clean_user_path,
    pick_image_file,
    resolve_byo_api_key,
    run_live_search,
)
from jev_finder.tui.renderer import (
    RendererKind,
    TerminalDisplay,
    get_terminal_geometry,
    render_text_console,
)
from jev_finder.tui.shaders import clamp01, render_glitch_wipe_transition
from jev_finder.tui.web_preview import WebPreviewServer


def _poll_key_nonblocking() -> str | None:
    """Poll one keyboard event without blocking the animation loop."""
    if not sys.stdin or not sys.stdin.isatty():
        return None
    if os.name == "nt":
        try:
            import msvcrt

            if not msvcrt.kbhit():
                return None
            ch = msvcrt.getwch()
            if ch in ("\x00", "\xe0"):
                code = msvcrt.getwch()
                return {"K": "left", "M": "right", "H": "up", "P": "down"}.get(code)
            if ch == "\x1b":
                return "q"
            if ch == "\r":
                return "enter"
            if ch == "\t":
                return "tab"
            if ch == " ":
                return "space"
            if ch == "\x03":
                return "q"
            return ch.lower()
        except (ImportError, OSError):
            return None
    try:
        import select

        ready, _, _ = select.select([sys.stdin], [], [], 0.0)
        if not ready:
            return None
        ch = sys.stdin.read(1)
        if ch == "\x1b":
            r2, _, _ = select.select([sys.stdin], [], [], 0.01)
            if r2 and sys.stdin.read(1) == "[":
                r3, _, _ = select.select([sys.stdin], [], [], 0.01)
                if r3:
                    code = sys.stdin.read(1)
                    return {"D": "left", "C": "right", "A": "up", "B": "down"}.get(code)
            return "q"
        if ch in ("\r", "\n"):
            return "enter"
        if ch == "\t":
            return "tab"
        if ch == " ":
            return "space"
        return ch.lower()
    except (ImportError, OSError, ValueError):
        return None


def _narrative_for_payload(payload: ScenePayload) -> tuple[str, str]:
    """Return plain-English `(step_label, step_caption)` for the ANSI Control Console."""
    p = clamp01(payload.progress)
    if payload.status == "running":
        return (
            "SEARCHING LIVE...",
            payload.narrative_caption or f"Waiting for live {payload.model} response...",
        )
    if payload.status == "failed" or payload.epistemic_status == "failed":
        return (
            payload.narrative_headline or "SEARCH FAILED",
            payload.narrative_caption or payload.subtitle or "Live search did not complete.",
        )
    if payload.narrative_headline and payload.narrative_caption:
        return (payload.narrative_headline, payload.narrative_caption)
    if payload.scene_kind == "title":
        if payload.requests is not None and payload.cost_usd is not None:
            call_lbl = "call" if payload.requests == 1 else "calls"
            usage_bit = f" in {payload.requests} Jev {call_lbl} (${payload.cost_usd:.5f})"
        elif payload.requests is not None:
            call_lbl = "call" if payload.requests == 1 else "calls"
            usage_bit = f" in {payload.requests} Jev {call_lbl}"
        else:
            usage_bit = " with fast Jev verification"
        return (
            "READY · 4-STEP VISUAL GROUNDING WALKTHROUGH",
            f"Find a tiny 21x30 logo among 1,486 lookalikes{usage_bit}, and cleanly refuse fakes.",
        )
    if payload.scene_kind == "absent_veto":
        if payload.is_live:
            return (
                f"NO CONFIRMED MATCH · {payload.decision.upper()}",
                f"Live {payload.model} search returned status={payload.status} ({payload.decision}) with box_xywh: null.",
            )
        pres_pct = round(payload.stroke_px * 100.0) if payload.stroke_px <= 1.0 else 11
        return (
            f"STEP 4/4 · REFUSES TO HALLUCINATE ({pres_pct}% PRESENCE < 50% -> NO MATCH)",
            f"Logo erased: forced guessing picks a fake lookalike 6 of 8 times — Jev drops to {pres_pct}% and refuses (exit 2).",
        )
    if payload.is_live:
        return (
            f"{payload.status.upper()} · {payload.decision.upper()}",
            f"Live {payload.model} search returned status={payload.status} (decision={payload.decision}).",
        )
    if "EXAM" in payload.title.upper():
        return (
            "BLIND EXAM (47/48 CLEAN · 0 FALSE ALARMS)",
            "On 144 unseen blind queries, Jev rescues +21 boards over fixed-threshold CV with zero false alarms ($0.02 total).",
        )
    if p < 0.34:
        return (
            f"STEP 1/4 · FAST SCAN ({payload.proposals:,} -> 12)",
            f"Local code scans {payload.proposals:,} shapes in milliseconds and shortlists the 12 closest lookalikes.",
        )
    if p < 0.64:
        cost_txt = f"${payload.cost_usd:.6f}" if payload.cost_usd is not None else "$—"
        return (
            f"STEP 2/4 · 1 SHARED-STATE JEV CALL ({cost_txt})",
            "Jev sees the reference logo ONCE and scores all 12 lookalikes simultaneously in 1 request.",
        )
    locked = next((c for c in payload.candidates if c.selected), None)
    top_pct_s = format_opt_pct(locked.visual_score if locked is not None else None)
    run_pct_s = format_opt_pct(payload.candidates[1].visual_score if len(payload.candidates) > 1 else None)
    if is_rank_payload(payload):
        return (
            f"STEP 3/4 · RANK VERIFIED ({top_pct_s} vs {run_pct_s})",
            f"Jev ranks the real TypeSafe mark #1 ({top_pct_s} vs {run_pct_s} runner-up) and outline geometry confirms the exact box.",
        )
    return (
        f"STEP 3/4 · JEV LOCKS THE REAL MATCH ({top_pct_s} vs {run_pct_s})",
        f"Jev picks out the real TypeSafe mark ({top_pct_s} vs {run_pct_s} runner-up) and outline geometry confirms the exact box.",
    )


@dataclass
class AppConfig:
    """Runtime options for the hypervisual launcher."""

    initial_scene: str = "title"
    renderer: RendererKind = "auto"
    fps: float = 24.0
    muted: bool = False
    audio_path: Path | None = None
    allow_youtube: bool = True
    web_mirror: bool = False
    open_browser: bool = True
    headless: bool = False
    max_frames: int | None = None
    autoplay_tour: bool = False
    # Optional BYO-Key live search configuration
    live_mode: bool = False
    live_logo: Path | None = None
    live_board: Path | None = None
    live_where: str | None = None
    live_find: str | None = None
    live_find_all: bool = False
    live_solver_mode: str | None = None
    out_dir: Path | None = None


class LauncherApp:
    """Stateful real-time animated hypervisual TUI + Browser Canvas controller."""

    SCENE_KEYS: ClassVar[dict[str, str]] = {
        "1": "auto",
        "2": "rank",
        "3": "absent",
        "4": "pure",
        "5": "exam",
        "0": "title",
    }
    TOUR_SEQUENCE: ClassVar[tuple[str, ...]] = ("title", "auto", "rank", "absent", "pure", "exam")

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.library = SceneLibrary.load()
        self.compositor = HDCompositor(1280, 720)
        self.display = TerminalDisplay(
            renderer=config.renderer,
            probe_tty=not config.headless,
        )
        self._use_browser = bool(
            (config.web_mirror or self.display.resolved == "web") and not config.headless
        )
        self.audio = AudioEngine(
            audio_path=config.audio_path,
            muted=config.muted,
            allow_youtube=config.allow_youtube,
            headless=config.headless,
            browser_owns_playback=self._use_browser,
        )
        self._web: WebPreviewServer | None = None
        self._remote_keys: queue.Queue[str] = queue.Queue()

        self.current_scene: str = (
            config.initial_scene if config.initial_scene in self.library.scenes else "title"
        )
        self.prev_frame: Image.Image | None = None
        self.wipe_progress: float = 1.0
        self.scene_elapsed: float = 0.0
        self.scene_duration: float = 5.2
        self.paused: bool = not config.autoplay_tour
        self.zoom_toggle: bool = False
        self.running: bool = False
        self._phase: float = 0.0
        self._live_lock = threading.RLock()
        self._live_cond = threading.Condition(self._live_lock)
        self._export_lock = threading.Lock()
        self._live_generation: int = 0
        self._live_running: bool = False
        self._live_payload: ScenePayload | None = None
        self._live_error: str = ""
        self._live_thread: threading.Thread | None = None

    def _is_live_generation_current(self, generation: int) -> bool:
        with self._live_lock:
            return generation == self._live_generation

    def switch_scene(self, scene_name: str, *, last_frame: Image.Image | None = None) -> None:
        """Switch to `scene_name` with a smooth diagonal Bayer + RGB glitch wipe transition."""
        if scene_name != "live" and scene_name not in self.library.scenes:
            return
        if last_frame is not None:
            self.prev_frame = last_frame
            self.wipe_progress = 0.0
        self.current_scene = scene_name
        self.scene_elapsed = 0.0

    def run_interactive_live_wizard(self) -> None:
        """Frictionless terminal wizard for [L] LIVE: drag-drop paths or [P] OS file picker."""
        if self.config.headless or not (sys.stdin and sys.stdin.isatty()):
            self.trigger_live_search(interactive_prompt=False)
            return

        self.display.exit()
        try:
            print("\n=== JEV LIVE SEARCH WIZARD (ANY SCENE + ANY LOGO + OPTIONAL --where OR --find) ===")
            print("Tip: Drag & drop an image onto this terminal, or type 'p' for the native file picker.\n")

            def _ask_image(prompt_label: str, default_path: Path) -> Path:
                raw = input(f"{prompt_label} [Enter={default_path.name} | p=picker]: ").strip()
                if raw.lower() == "p":
                    picked = pick_image_file(prompt_label)
                    if picked is not None and picked.is_file():
                        print(f"  -> selected: {picked}")
                        return picked
                    print("  -> picker unavailable/cancelled; using default.")
                    return default_path
                if not raw:
                    return default_path
                cleaned = clean_user_path(raw)
                return cleaned if cleaned.is_file() else default_path

            board_path = _ask_image("Scene / board image", self.config.live_board or DEFAULT_CONTEST_BOARD)
            raw_logo = input(
                "Target logo image [Enter=skip for Find-Anything text | p=picker | path]: "
            ).strip()
            logo_path: Path | None
            find_query: str | None = None
            where_raw = ""
            if raw_logo.lower() == "p":
                picked = pick_image_file("Select target logo image")
                logo_path = picked if (picked is not None and picked.is_file()) else None
            elif raw_logo:
                cleaned_logo = clean_user_path(raw_logo)
                logo_path = cleaned_logo if cleaned_logo.is_file() else (self.config.live_logo or DEFAULT_LOGO)
            else:
                logo_path = None

            if logo_path is None:
                find_query = input(
                    'Find Anything (--find) description (e.g. "Waldo in a red-and-white striped shirt"): '
                ).strip()
                if not find_query:
                    logo_path = self.config.live_logo or DEFAULT_LOGO
            else:
                where_raw = input("Optional --where context prompt (Enter to skip): ").strip()

            api_key = resolve_byo_api_key(interactive_prompt=True)
            if not api_key:
                print("Cancelled: TYPESAFE_API_KEY not provided.")
                time.sleep(1.0)
                return
            self.config.live_board = board_path
            self.config.live_logo = logo_path
            self.config.live_where = where_raw or None
            self.config.live_find = find_query or None
            self.trigger_live_search(
                board_path=board_path,
                logo_path=logo_path,
                where=where_raw or None,
                find_query=find_query or None,
                find_all=self.config.live_find_all,
                api_key=api_key,
                interactive_prompt=False,
            )
        except (EOFError, KeyboardInterrupt):
            return
        finally:
            self.display.enter()

    def trigger_live_search(
        self,
        *,
        board_path: Path | None = None,
        logo_path: Path | None = None,
        where: str | None = None,
        find_query: str | None = None,
        find_all: bool | None = None,
        solver_mode: str | None = None,
        api_key: str | None = None,
        interactive_prompt: bool = False,
    ) -> None:
        """Run a BYO-Key live search asynchronously without freezing the animation loop."""
        key = api_key if api_key is not None else resolve_byo_api_key(interactive_prompt=interactive_prompt)
        if not key:
            self._live_error = "Set TYPESAFE_API_KEY env var (never stored in repo) to run live."
            return
        b_path = board_path or self.config.live_board or DEFAULT_CONTEST_BOARD
        f_query = find_query if find_query is not None else self.config.live_find
        f_all = self.config.live_find_all if find_all is None else bool(find_all)
        l_path = None if f_query else (logo_path or self.config.live_logo or DEFAULT_LOGO)
        w_prompt = where if where is not None else self.config.live_where
        s_mode = solver_mode or self.config.live_solver_mode
        out_dir = self.config.out_dir

        with self._live_lock:
            self._live_generation += 1
            generation = self._live_generation

        try:
            board_pil = Image.open(b_path).convert("RGBA")
        except OSError:
            board_pil = Image.new("RGBA", (320, 180), (6, 6, 10, 255))
        in_flight_payload = ScenePayload(
            scene_kind="rank_hit",
            title="LIVE FIND-ANYTHING // SEARCHING" if f_query else "LIVE BYO-KEY // SEARCHING",
            subtitle=f"Querying {jev.MODEL} on {b_path.name}...",
            where_prompt=f_query or w_prompt or "",
            status="running",
            decision="live_in_flight",
            epistemic_status="running",
            exit_code=-1,
            board_image=board_pil,
            selected_box=None,
            requests=None,
            input_tokens=None,
            cost_usd=None,
            search_ms=0.0,
            total_ms=0.0,
            stroke_px=0.0,
            proposals=0,
            model=jev.MODEL,
            active_tab=6,
            narrative_headline="SEARCHING LIVE...",
            narrative_caption=f"Waiting for live {jev.MODEL} response on {b_path.name}...",
            is_live=True,
        )
        def _worker() -> None:
            try:
                payload, _ = run_live_search(
                    b_path,
                    l_path,
                    key,
                    where=w_prompt,
                    find_query=f_query,
                    find_all=f_all,
                    mode=s_mode,
                    out_dir=out_dir,
                    save_artifacts=True,
                    is_current=lambda: self._is_live_generation_current(generation),
                    export_lock=self._export_lock,
                    commit_lock=self._live_lock,
                )
            except Exception as exc:  # noqa: BLE001 - worker boundary must publish failed state instead of leaving UI running
                err_msg = f"Live run error: {type(exc).__name__}"
                failed_payload = replace(
                    in_flight_payload,
                    scene_kind="absent_veto",
                    title="LIVE SEARCH // FAILED",
                    subtitle=err_msg,
                    status="failed",
                    decision="error",
                    epistemic_status="failed",
                    exit_code=1,
                    narrative_headline="SEARCH FAILED",
                    narrative_caption=err_msg,
                )
                with self._live_lock:
                    if generation == self._live_generation:
                        self._live_error = err_msg
                        self._live_payload = failed_payload
            else:
                with self._live_lock:
                    if generation == self._live_generation:
                        self._live_payload = payload
                        self._live_error = ""
                        self.scene_elapsed = 0.0
            finally:
                with self._live_lock:
                    if generation == self._live_generation:
                        self._live_running = False
                        self._live_cond.notify_all()

        thread = threading.Thread(target=_worker, name="jev-live-worker", daemon=True)
        with self._live_lock:
            if generation != self._live_generation:
                return
            self._live_payload = in_flight_payload
            self._live_error = ""
            self._live_running = True
            self._live_thread = thread
        self.switch_scene("live")
        thread.start()

    def handle_key(self, key: str, last_frame: Image.Image | None = None) -> None:
        """Process a single interactive keyboard command."""
        k = key.lower().strip()
        if k == "q":
            self.running = False
        elif k == "m":
            self.audio.toggle_mute()
        elif k == "space":
            self.paused = not self.paused
        elif k == "enter":
            self.scene_elapsed = self.scene_duration
        elif k == "tab":
            self.zoom_toggle = not self.zoom_toggle
        elif k in self.SCENE_KEYS:
            self.switch_scene(self.SCENE_KEYS[k], last_frame=last_frame)
        elif k in ("right", "n"):
            idx = self.TOUR_SEQUENCE.index(self.current_scene) if self.current_scene in self.TOUR_SEQUENCE else 0
            self.switch_scene(self.TOUR_SEQUENCE[(idx + 1) % len(self.TOUR_SEQUENCE)], last_frame=last_frame)
        elif k in ("left", "p"):
            idx = self.TOUR_SEQUENCE.index(self.current_scene) if self.current_scene in self.TOUR_SEQUENCE else 0
            self.switch_scene(self.TOUR_SEQUENCE[(idx - 1) % len(self.TOUR_SEQUENCE)], last_frame=last_frame)
        elif k == "b":
            if self._web is None:
                self._web = WebPreviewServer(
                    on_key=self._remote_keys.put,
                    audio_path_getter=lambda: self.audio.local_audio_path,
                )
                self._web.update_state(
                    {
                        "scene": self.current_scene,
                        "muted": self.audio.get_status().muted,
                        "paused": self.paused,
                        "fps": 60,
                    }
                )
                self._web.start(open_browser=self.config.open_browser)
            elif self.config.open_browser and self._web.browser_url:
                with contextlib.suppress(OSError, webbrowser.Error):
                    webbrowser.open(self._web.browser_url, new=2)
        elif k == "l":
            self.run_interactive_live_wizard()

    def _current_payload(self) -> ScenePayload:
        with self._live_lock:
            live_payload = self._live_payload
        base = (
            live_payload
            if (self.current_scene == "live" and live_payload is not None)
            else self.library.scenes.get(self.current_scene, self.library.scenes["title"])
        )
        ast = self.audio.get_status()
        spec = self.audio.get_spectrum(self._phase)
        prog = clamp01(self.scene_elapsed / 2.6)
        return replace(
            base,
            phase=self._phase,
            progress=prog,
            elapsed_s=ast.elapsed_s,
            duration_s=ast.duration_s,
            muted=ast.muted,
            track_title=ast.track_title,
            audio_tier=ast.tier,
            spectrum=spec,
            zoom_toggle=self.zoom_toggle,
            renderer_badge=self.display.badge,
        )

    def _build_console_screen(self, payload: ScenePayload) -> str:
        """Build 100% readable real-text ANSI Control Console view for the terminal window."""
        geom = get_terminal_geometry()
        step_label, step_caption = _narrative_for_payload(payload)
        is_rank = is_rank_payload(payload)
        is_running = payload.status == "running" or payload.epistemic_status == "running"
        is_failed = (
            payload.status == "failed"
            or payload.epistemic_status == "failed"
            or payload.exit_code == 1
        )
        is_prop = (not is_failed) and (payload.epistemic_status == "proposal" or payload.status == "proposal")
        is_partial = (not is_failed) and (payload.truncated or payload.epistemic_status in ("partial", "incomplete"))
        is_ambiguous = (not is_failed) and (payload.epistemic_status == "ambiguous" or payload.status == "ambiguous")
        is_no_match = (not is_failed) and (payload.epistemic_status == "no_match" or payload.exit_code == 2)
        is_verified_hit = (
            not is_running
            and not is_failed
            and not is_prop
            and not is_partial
            and not is_ambiguous
            and not is_no_match
            and payload.exit_code == 0
            and payload.scene_kind not in ("title", "absent_veto")
        )
        if is_running:
            status_badge = "SEARCHING LIVE..."
            box_text = "searching..."
            metrics_line = f"SEARCHING LIVE... · {payload.model} (waiting for response)"
        elif is_failed:
            status_badge = "FAILED · EXIT 1"
            box_text = "none (search failed)"
            metrics_line = payload.subtitle or "live search failed"
        else:
            if is_prop:
                status_badge = "LOCAL PROPOSAL · UNVERIFIED"
            elif is_partial:
                status_badge = "PARTIAL · TRUNCATED"
            elif is_ambiguous:
                status_badge = "AMBIGUOUS · EXIT 2"
            elif is_verified_hit:
                if is_rank:
                    status_badge = "RANK VERIFIED · EXIT 0"
                elif payload.has_causal_proof:
                    status_badge = "LOCKED · EXIT 0"
                else:
                    status_badge = "VERIFIED · EXIT 0"
            elif is_no_match:
                status_badge = "NO MATCH · EXIT 2"
            else:
                status_badge = "ZERO-KEY + LIVE READY"
            box_text = f"{list(payload.selected_box)}" if payload.selected_box else "null (clean abstention)"
            metrics_line = format_usage_telemetry(
                payload.requests,
                payload.input_tokens,
                payload.cost_usd,
                payload.search_ms,
            )
        cand_lines: list[str] = []
        for idx, c in enumerate(payload.candidates[:4]):
            if is_failed:
                tag = " [ERR]" if c.selected else (" [VETO]" if c.vetoed else "")
            elif is_running:
                tag = ""
            elif c.selected:
                if is_prop:
                    tag = " << PROP"
                elif is_partial:
                    tag = " << PARTIAL"
                elif is_verified_hit:
                    if is_rank:
                        tag = " << RANK"
                    elif payload.has_causal_proof:
                        tag = " << LOCK"
                    else:
                        tag = " << VERIFIED"
                elif c.vetoed:
                    tag = " [VETO]"
                else:
                    tag = ""
            elif c.verified and not is_ambiguous and not is_no_match:
                tag = " [MATCH]"
            elif c.vetoed:
                tag = " [VETO]"
            else:
                tag = ""
            extra = f" · stroke {c.stroke_distance:.2f} px" if c.stroke_distance > 0 else ""
            if c.visual_score is not None:
                pct = round(c.visual_score * 100.0)
                score_part = f"{pct:>3d}% ({c.visual_score:.2f})"
            else:
                score_part = "  — (n/a)"
            cand_lines.append(f"  {idx + 1:02d}  {c.short:<11}  {score_part}{extra}{tag}")

        ast = self.audio.get_status()
        mute_tag = "MUTED" if ast.muted else "ON"
        audio_line = f"{ast.track_title}  [{ast.tier} · {mute_tag}]  (press [M] to toggle)"
        return render_text_console(
            scene_title=payload.title,
            step_label=step_label,
            step_caption=step_caption,
            status_badge=status_badge,
            box_text=box_text,
            metrics_line=metrics_line,
            candidates_lines=cand_lines,
            audio_line=audio_line,
            model_label=payload.model or "",
            web_url=self._web.browser_url if self._web is not None else "",
            paused=self.paused,
            cols=geom.cols,
        )

    def advance_state_only(self, dt: float) -> ScenePayload:
        """Advance clocks and auto-tour state without invoking Python PIL rendering (for 60 FPS web/console)."""
        self._phase += dt
        if not self.paused:
            self.scene_elapsed += dt
            if self.config.autoplay_tour and self.current_scene != "live" and self.scene_elapsed >= self.scene_duration:
                idx = self.TOUR_SEQUENCE.index(self.current_scene) if self.current_scene in self.TOUR_SEQUENCE else 0
                next_scene = self.TOUR_SEQUENCE[(idx + 1) % len(self.TOUR_SEQUENCE)]
                self.switch_scene(next_scene, last_frame=None)
        return self._current_payload()

    def render_next_frame(self, dt: float) -> tuple[Image.Image, ScenePayload]:
        """Advance continuous animation clocks by `dt` seconds and render the next HD frame."""
        self._phase += dt
        if not self.paused:
            self.scene_elapsed += dt
            if self.config.autoplay_tour and self.current_scene != "live" and self.scene_elapsed >= self.scene_duration:
                idx = self.TOUR_SEQUENCE.index(self.current_scene) if self.current_scene in self.TOUR_SEQUENCE else 0
                next_scene = self.TOUR_SEQUENCE[(idx + 1) % len(self.TOUR_SEQUENCE)]
                cur_snap = self.compositor.render(self._current_payload())
                self.switch_scene(next_scene, last_frame=cur_snap)

        payload = self._current_payload()
        frame = self.compositor.render(payload)
        if self.prev_frame is not None and self.wipe_progress < 1.0:
            self.wipe_progress = clamp01(self.wipe_progress + dt * 2.6)
            frame = render_glitch_wipe_transition(self.prev_frame, frame, self.wipe_progress)
            if self.wipe_progress >= 1.0:
                self.prev_frame = None
        return frame, payload

    def run(self) -> int:
        """Execute the interactive (or bounded headless) real-time animation loop."""
        if self.config.live_mode:
            key = resolve_byo_api_key(interactive_prompt=not self.config.headless)
            if not key:
                print(
                    "Live mode requires TYPESAFE_API_KEY (set env var or enter at masked prompt).",
                    file=sys.stderr,
                )
                return 2
            self.trigger_live_search(api_key=key, interactive_prompt=False)

        self.audio.start()
        if self._use_browser:
            self._web = WebPreviewServer(
                on_key=self._remote_keys.put,
                audio_path_getter=lambda: self.audio.local_audio_path,
            )
            init_payload = self._current_payload()
            self._web.update_state(
                {
                    "scene": self.current_scene,
                    "muted": init_payload.muted,
                    "paused": self.paused,
                    "fps": 60,
                }
            )
            self._web.start(open_browser=self.config.open_browser)
            # Always emit the live local URL cleanly so users & automated runners can find it instantly
            print(f"*typesafe logo finder // 60 FPS HD Canvas live at: {self._web.browser_url}", flush=True)

        old_termios = None
        if os.name != "nt" and not self.config.headless and sys.stdin and sys.stdin.isatty():
            try:
                import termios
                import tty

                old_termios = termios.tcgetattr(sys.stdin.fileno())
                tty.setcbreak(sys.stdin.fileno())
            except (ImportError, OSError, ValueError):
                old_termios = None

        target_dt = 1.0 / max(1.0, float(self.config.fps))
        frames_rendered = 0
        last_frame: Image.Image | None = None
        stdout_is_tty = bool(sys.stdout and sys.stdout.isatty())
        self.running = True

        interrupted = False
        try:
            if not self.config.headless and stdout_is_tty:
                self.display.enter()
            prev_t = time.monotonic()
            while self.running:
                now = time.monotonic()
                dt = min(0.12, max(0.005, now - prev_t))
                prev_t = now

                if not self.config.headless:
                    k = _poll_key_nonblocking()
                    if k:
                        self.handle_key(k, last_frame=last_frame)
                while not self._remote_keys.empty():
                    try:
                        self.handle_key(self._remote_keys.get_nowait(), last_frame=last_frame)
                    except queue.Empty:
                        break
                if not self.running:
                    break

                render_pixels = self.display.uses_pixel_protocol and (stdout_is_tty or self.config.headless)
                if render_pixels:
                    frame, payload = self.render_next_frame(dt)
                    last_frame = frame
                else:
                    # Zero Python PIL frame rendering in web/console mode -> browser runs at locked 60 FPS!
                    payload = self.advance_state_only(dt)
                    frame = None
                frames_rendered += 1

                if self._web is not None:
                    self._web.update_state(
                        {
                            "scene": self.current_scene,
                            "muted": payload.muted,
                            "paused": self.paused,
                            "fps": 60,
                            "frames": frames_rendered,
                        }
                    )

                if not self.config.headless:
                    if self.display.uses_pixel_protocol and frame is not None:
                        req_s = f"{payload.requests} req" if payload.requests is not None else "— req"
                        cost_s = f"${payload.cost_usd:.6f}" if payload.cost_usd is not None else "$—"
                        ms_s = f"{payload.search_ms:.1f} ms" if payload.search_ms is not None else "— ms"
                        hdr = (
                            f" {payload.model.upper()} // SEARCHING LIVE... · {payload.subtitle}"
                            if payload.status == "running"
                            else f" {payload.model.upper()} // {payload.title} · {req_s} · {ms_s} · {cost_s}"
                        )
                        ftr = " [1] AUTO  [2] RANK  [3] VETO  [4] ERASE  [5] EXAM  [L] LIVE  [TAB] ZOOM  [B] WEB  [M] MUTE  [Q] QUIT"
                        self.display.present(
                            frame,
                            header_line=hdr,
                            footer_line=ftr,
                            geometry=get_terminal_geometry(),
                        )
                    elif stdout_is_tty:
                        # 100% crisp real-text ANSI Control Console (ZERO Braille dot mush!)
                        self.display.present_console(self._build_console_screen(payload))

                if self.config.max_frames is not None and frames_rendered >= self.config.max_frames:
                    break
                if self.config.headless and self.config.live_mode and self.config.max_frames is None:
                    with self._live_lock:
                        live_done = not self._live_running and (
                            self._live_thread is None or not self._live_thread.is_alive()
                        )
                    if live_done:
                        break

                elapsed = time.monotonic() - now
                loop_dt = target_dt if self.display.uses_pixel_protocol else 0.08
                if elapsed < loop_dt and (not self.config.headless or self.config.max_frames is None):
                    time.sleep(loop_dt - elapsed)
        except KeyboardInterrupt:
            interrupted = True
        finally:
            self.running = False
            self.audio.stop()
            if self._web is not None:
                self._web.stop()
            self.display.exit()
            if old_termios is not None:
                with contextlib.suppress(ImportError, OSError, ValueError):
                    import termios

                    termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, old_termios)
        is_noninteractive = bool(
            self.config.headless
            or self.config.max_frames is not None
            or not (sys.stdin and sys.stdin.isatty())
        )
        if self.config.live_mode and is_noninteractive and not interrupted:
            try:
                while True:
                    with self._live_lock:
                        live_running = self._live_running
                        live_thread = self._live_thread
                    if not live_running and (live_thread is None or not live_thread.is_alive()):
                        break
                    if live_thread is not None and live_thread.is_alive():
                        live_thread.join(timeout=0.05)
                    else:
                        with self._live_cond:
                            if self._live_running:
                                self._live_cond.wait(timeout=0.05)
            except KeyboardInterrupt:
                return 1
        with self._live_lock:
            live_payload = self._live_payload
            live_running = self._live_running
        if live_payload is not None:
            if live_payload.epistemic_status == "failed" or live_payload.status == "failed":
                return int(live_payload.exit_code) if live_payload.exit_code > 0 else 1
            if live_payload.status == "running" or live_running:
                return 1
            if live_payload.exit_code != 0:
                return int(live_payload.exit_code) if live_payload.exit_code > 0 else 1
        elif self.config.live_mode and (live_running or interrupted):
            return 1
        return 0
