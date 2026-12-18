"""Flagship hypervisual native-HD launcher for jev_logo_finder.

Features:
  - Native true-pixel terminal graphics (Kitty Graphics Protocol + confirmed Sixel)
    with automatic 60 fps HD Browser Canvas + crisp Real-Text ANSI Control Console
    on standard Windows Terminal / PowerShell / macOS Terminal (never Braille mush!).
  - Real-time living procedural animation: vectorized pixel-sort melt waves, rolling RGB
    glitch tears, cubic-bezier [0.16, 1, 0.3, 1] camera choreography, 4-step plain-English
    narrative captions, and Bayer crop dissolves.
  - Real `RiveR - Solo` audio (local `.local/audio/river_solo.wav` / YouTube IFrame Embed /
    background `yt-dlp`, clean silence when unavailable — zero chiptune, zero audio in git).
  - Dual-mode engine: zero-key replay of all verified receipts (`auto`, `rank`, `absent`,
    `pure`, `exam`) + universal drop-in live search on any scene + any logo + `--where`
    or reference-free `--find`.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

from jev_finder.tui.app import AppConfig, LauncherApp
from jev_finder.tui.audio import AudioEngine
from jev_finder.tui.compositor import (
    DEFAULT_CONTEST_BOARD,
    DEFAULT_LOGO,
    HDCompositor,
    render_motion_demo_gif,
    render_proof_gallery,
)
from jev_finder.tui.engine import (
    SceneLibrary,
    clean_user_path,
    resolve_byo_api_key,
    run_live_search,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="launch.py",
        description="Hypervisual native-HD terminal launcher for TypeSafe jev_logo_finder.",
    )
    # Positional instant live launch: python launch.py [board_image] [logo_image]
    parser.add_argument(
        "board_image",
        nargs="?",
        default=None,
        help="Optional scene/board image path to immediately launch live search on your own image.",
    )
    parser.add_argument(
        "logo_image",
        nargs="?",
        default=None,
        help="Optional target logo image path for instant positional live launch.",
    )
    parser.add_argument(
        "--scene",
        choices=("title", "auto", "rank", "absent", "pure", "exam", "live"),
        default="title",
        help="Starting scene (default: title).",
    )
    parser.add_argument(
        "--renderer",
        choices=("auto", "sixel", "kitty", "braille", "web", "console"),
        default="auto",
        help="Display backend (default: auto -> Kitty/Sixel or HD Browser Canvas + Real-Text Console).",
    )
    parser.add_argument("--fps", type=float, default=24.0, help="Target frame rate (default: 24).")
    parser.add_argument("--mute", "--no-audio", dest="mute", action="store_true", help="Start with audio muted ([M] toggles live).")
    parser.add_argument("--audio", type=Path, default=None, help="Optional local audio track path.")
    parser.add_argument("--no-yt", action="store_true", help="Disable background yt-dlp audio fetch.")
    parser.add_argument("--web", "--browser", dest="web", action="store_true", help="Open frameless interactive HD browser mirror.")
    parser.add_argument("--no-open", action="store_true", help="Do not auto-open browser tab when --web is set.")
    parser.add_argument("--no-tour", action="store_true", help="Hold on initial scene instead of auto-cycling.")
    parser.add_argument("--frames", type=int, default=None, help="Render N frames and exit cleanly (headless/smoke).")
    parser.add_argument("--headless", action="store_true", help="Run without writing escape codes to stdout.")

    # Universal BYO-Key live mode options (NEVER reads typesafeAPI_key.txt or .env*)
    parser.add_argument("--live", action="store_true", help="Run real jev-1.16.0 solver live using TYPESAFE_API_KEY.")
    parser.add_argument("--logo", type=Path, default=DEFAULT_LOGO, help="Target logo image for --live mode.")
    parser.add_argument("--scene-image", type=Path, default=DEFAULT_CONTEST_BOARD, help="Scene image for --live mode.")
    parser.add_argument("--where", type=str, default=None, help="Natural-language visual context filter for --live mode.")
    parser.add_argument(
        "--find",
        dest="find_query",
        type=str,
        default=None,
        help="Reference-free Find-Anything description (supports comma-separated multi-category batches).",
    )
    parser.add_argument(
        "--all",
        dest="find_all",
        action="store_true",
        help="Find ALL distinct matching instances when used with --find (multi-target IOR search).",
    )
    parser.add_argument("--mode", choices=("auto", "rank", "hybrid", "pure"), default=None, help="Solver mode for --live.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory for live run artifacts (default: .local/runs/<timestamp>/).")

    # Headless visual export options
    parser.add_argument("--render-preview", type=Path, default=None, help="Render 3 HD proof PNGs + motion GIF to DIR and exit.")
    parser.add_argument("--export", type=Path, default=None, help="Export a single HD PNG frame for --scene at --at and exit.")
    parser.add_argument("--export-gif", type=Path, default=None, help="Export real animated live_motion_demo.gif to PATH and exit.")
    parser.add_argument("--at", type=float, default=1.0, help="Normalized animation progress [0..1] for --export (default: 1.0).")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.render_preview is not None:
        outputs = render_proof_gallery(args.render_preview, with_motion_gif=True)
        for p in outputs:
            print(p)
        return 0

    if args.export_gif is not None:
        out = render_motion_demo_gif(args.export_gif)
        print(out)
        return 0

    if args.find_all and not args.find_query:
        print("Error: --all requires --find <query>.", file=sys.stderr)
        return 1

    # Resolve positional drag-and-drop / instant-launch paths if provided
    positional_live = args.board_image is not None or args.find_query is not None
    live_board = clean_user_path(args.board_image) if args.board_image else args.scene_image
    if args.find_query and args.logo_image is None and args.logo == DEFAULT_LOGO:
        live_logo = None
    else:
        live_logo = clean_user_path(args.logo_image) if args.logo_image else args.logo
    is_live = bool(args.live or args.scene == "live" or positional_live)

    if args.export is not None:
        comp = HDCompositor(1280, 720)
        audio = AudioEngine(headless=True, allow_youtube=False, muted=args.mute)
        if is_live:
            key = resolve_byo_api_key(interactive_prompt=not args.headless)
            if not key:
                print("Error: TYPESAFE_API_KEY required for --live --export.", file=sys.stderr)
                return 2
            payload, _ = run_live_search(
                live_board,
                live_logo,
                key,
                where=args.where,
                find_query=args.find_query,
                find_all=args.find_all,
                mode=args.mode,
                out_dir=args.out_dir,
            )
        else:
            lib = SceneLibrary.load()
            payload = lib.scenes.get(args.scene, lib.scenes["title"])
        t = max(0.0, float(args.at))
        payload = replace(
            payload,
            progress=min(1.0, t),
            phase=t * 2.4,
            muted=args.mute,
            spectrum=audio.get_spectrum(t * 2.4),
        )
        frame = comp.render(payload)
        args.export.parent.mkdir(parents=True, exist_ok=True)
        frame.save(args.export, format="PNG", optimize=True)
        print(args.export)
        if is_live:
            if payload.epistemic_status == "failed" or payload.status == "failed":
                return int(payload.exit_code) if payload.exit_code > 0 else 1
            return int(payload.exit_code) if payload.exit_code >= 0 else 1
        return 0

    config = AppConfig(
        initial_scene="live" if is_live else args.scene,
        renderer=args.renderer,
        fps=args.fps,
        muted=args.mute,
        audio_path=args.audio,
        allow_youtube=not args.no_yt,
        web_mirror=args.web,
        open_browser=not args.no_open,
        headless=args.headless,
        max_frames=args.frames,
        autoplay_tour=not args.no_tour,
        live_mode=is_live,
        live_logo=live_logo,
        live_board=live_board,
        live_where=args.where,
        live_find=args.find_query,
        live_find_all=args.find_all,
        live_solver_mode=args.mode,
        out_dir=args.out_dir,
    )
    app = LauncherApp(config)
    return app.run()


if __name__ == "__main__":
    raise SystemExit(main())
