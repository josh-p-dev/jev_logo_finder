"""Real-time interactive hypervisual terminal application loop for jev_logo_finder.

Drives continuous per-frame procedural shader animation (`t` advancing smoothly),
cubic-bezier [0.16, 1, 0.3, 1] camera choreography, diagonal Bayer/RGB pixel-sort
scene wipes, non-blocking keyboard input (Windows msvcrt + POSIX termios/select),
3-tier autoplay audio ([M] mute), and optional local browser canvas mirroring.
"""

from __future__ import annotations

import contextlib
import os
import queue
import sys
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import ClassVar

from PIL import Image

from tui.audio import AudioEngine
from tui.compositor import (
    DEFAULT_CONTEST_BOARD,
    DEFAULT_LOGO,
    HDCompositor,
    ScenePayload,
)
from tui.engine import (
    SceneLibrary,
    clean_user_path,
    pick_image_file,
    resolve_byo_api_key,
    run_live_search,
)
from tui.renderer import RendererKind, TerminalDisplay, get_terminal_geometry
from tui.shaders import clamp01, render_glitch_wipe_transition
from tui.web_preview import WebPreviewServer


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
        except (OSError, ImportError, ValueError):
            return None
    # POSIX non-blocking read (assumes cbreak/raw set by caller)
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
    except (OSError, ValueError):
        return None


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
    autoplay_tour: bool = True
    # Optional BYO-Key live search configuration
    live_mode: bool = False
    live_logo: Path | None = None
    live_board: Path | None = None
    live_where: str | None = None
    live_find: str | None = None
    live_solver_mode: str | None = None
    out_dir: Path | None = None


class LauncherApp:
    """Stateful real-time animated hypervisual TUI controller."""

    SCENE_KEYS: ClassVar[dict[str, str]] = {
        "1": "auto",
        "2": "rank",
        "3": "absent",
        "4": "pure",
        "5": "exam",
        "0": "title",
    }
    TOUR_SEQUENCE: tuple[str, ...] = ("title", "auto", "rank", "absent", "pure", "exam")

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.library = SceneLibrary.load()
        self.compositor = HDCompositor(1280, 720)
        self.display = TerminalDisplay(renderer=config.renderer)
        self.audio = AudioEngine(
            audio_path=config.audio_path,
            muted=config.muted,
            allow_youtube=config.allow_youtube,
            headless=config.headless,
        )
        self._web: WebPreviewServer | None = None
        self._remote_keys: queue.Queue[str] = queue.Queue()

        self.current_scene: str = (
            config.initial_scene if config.initial_scene in self.library.scenes else "title"
        )
        self.prev_frame: Image.Image | None = None
        self.wipe_progress: float = 1.0
        self.scene_elapsed: float = 0.0
        self.scene_duration: float = 4.6
        self.paused: bool = not config.autoplay_tour
        self.zoom_toggle: bool = False
        self.running: bool = False
        self._phase: float = 0.0
        self._live_payload: ScenePayload | None = None
        self._live_error: str = ""
        self._live_thread: threading.Thread | None = None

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
            print("\n=== JEV LIVE SEARCH WIZARD (ANY SCENE + ANY LOGO + OPTIONAL --where) ===")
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
        l_path = None if f_query else (logo_path or self.config.live_logo or DEFAULT_LOGO)
        w_prompt = where if where is not None else self.config.live_where
        s_mode = solver_mode or self.config.live_solver_mode
        out_dir = self.config.out_dir

        board_pil = Image.open(b_path).convert("RGBA")
        self._live_payload = ScenePayload(
            scene_kind="rank_hit",
            title="LIVE FIND-ANYTHING // RUNNING" if f_query else "LIVE BYO-KEY // RUNNING",
            subtitle=f"Querying jev-1.14.0 on {b_path.name}...",
            where_prompt=f_query or w_prompt or "",
            status="running",
            decision="live_in_flight",
            board_image=board_pil,
            active_tab=6,
        )
        self.switch_scene("live")

        def _worker() -> None:
            try:
                payload, _ = run_live_search(
                    b_path,
                    l_path,
                    key,
                    where=w_prompt,
                    find_query=f_query,
                    mode=s_mode,
                    out_dir=out_dir,
                    save_artifacts=True,
                )
                self._live_payload = payload
                self._live_error = ""
                self.scene_elapsed = 0.0
            except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
                self._live_error = f"Live run error: {type(exc).__name__}"

        self._live_thread = threading.Thread(target=_worker, name="jev-live-worker", daemon=True)
        self._live_thread.start()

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
                self._web = WebPreviewServer(on_key=self._remote_keys.put)
                self._web.start(open_browser=self.config.open_browser)
        elif k == "l":
            self.run_interactive_live_wizard()

    def _current_payload(self) -> ScenePayload:
        base = (
            self._live_payload
            if (self.current_scene == "live" and self._live_payload is not None)
            else self.library.scenes.get(self.current_scene, self.library.scenes["title"])
        )
        ast = self.audio.get_status()
        spec = self.audio.get_spectrum(self._phase)
        prog = clamp01(self.scene_elapsed / 2.0)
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
            self.trigger_live_search(interactive_prompt=False)

        self.audio.start()
        if self.config.web_mirror or self.display.resolved == "web":
            self._web = WebPreviewServer(on_key=self._remote_keys.put)
            url = self._web.start(open_browser=self.config.open_browser and not self.config.headless)
            if self.display.resolved == "web":
                print(f"JEV HD Canvas mirror running at {url} (press Ctrl+C or Q in browser to quit)")

        # POSIX raw cbreak setup for non-blocking interactive keys
        old_termios = None
        if os.name != "nt" and not self.config.headless and sys.stdin and sys.stdin.isatty():
            try:
                import termios
                import tty

                old_termios = termios.tcgetattr(sys.stdin.fileno())
                tty.setcbreak(sys.stdin.fileno())
            except (OSError, ImportError, ValueError):
                old_termios = None

        target_dt = 1.0 / max(1.0, float(self.config.fps))
        frames_rendered = 0
        last_frame: Image.Image | None = None
        self.running = True

        try:
            if not self.config.headless:
                self.display.enter()
            prev_t = time.monotonic()
            while self.running:
                now = time.monotonic()
                dt = min(0.12, max(0.005, now - prev_t))
                prev_t = now

                # Drain terminal & browser keystrokes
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

                frame, payload = self.render_next_frame(dt)
                last_frame = frame
                frames_rendered += 1

                if self._web is not None:
                    self._web.update_frame(
                        frame,
                        state={
                            "scene": self.current_scene,
                            "muted": payload.muted,
                            "fps": self.config.fps,
                            "frames": frames_rendered,
                        },
                    )

                if not self.config.headless:
                    hdr = f" JEV-1.14.0 // {payload.title} · {payload.requests} req · {payload.search_ms:.1f} ms · ${payload.cost_usd:.6f}"
                    ftr = " [1] AUTO  [2] RANK  [3] VETO  [4] ERASE  [5] EXAM  [L] LIVE  [TAB] ZOOM  [B] WEB  [M] MUTE  [Q] QUIT"
                    self.display.present(
                        frame,
                        header_line=hdr,
                        footer_line=ftr,
                        geometry=get_terminal_geometry(),
                    )

                if self.config.max_frames is not None and frames_rendered >= self.config.max_frames:
                    break

                elapsed = time.monotonic() - now
                if elapsed < target_dt and not self.config.headless:
                    time.sleep(target_dt - elapsed)
        except KeyboardInterrupt:
            pass
        finally:
            self.running = False
            self.audio.stop()
            if self._web is not None:
                self._web.stop()
            self.display.exit()
            if old_termios is not None:
                with contextlib.suppress(OSError, ImportError, ValueError):
                    import termios

                    termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, old_termios)
        return 0
