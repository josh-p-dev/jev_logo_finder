"""Honest head-to-head benchmark comparing Rust (`jev_fast`) vs pure-Python/NumPy fallback.

Measures real median latencies and speedup factors across every accelerated kernel plus
a 30-frame `HDCompositor(1280, 720)` + Sixel terminal pipeline on real repository assets
(`assets/HZicDELakAAsa1W.jpg`) and a 4K (`3840x2160`) board.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from typing import Any

import cv2 as cv
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from jev_finder import fast_cv, finder, jev_fast, ranking
from jev_finder.tui.compositor import HDCompositor
from jev_finder.tui.engine import SceneLibrary
from jev_finder.tui.renderer import encode_sixel
from jev_finder.tui.shaders import (
    LiveGlitchBackdrop,
    bayer_dither_rgb,
    pixel_sort_glitch_rgb,
)

HERO_BOARD = REPO_ROOT / "assets" / "HZicDELakAAsa1W.jpg"
HERO_LOGO = REPO_ROOT / "assets" / "typesafeLogo.png"


@contextmanager
def _force_python():
    prev = os.environ.get("JEV_DISABLE_RUST")
    os.environ["JEV_DISABLE_RUST"] = "1"
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop("JEV_DISABLE_RUST", None)
        else:
            os.environ["JEV_DISABLE_RUST"] = prev


def _time_median_ms(fn, *, warmup: int, runs: int) -> float:
    for _ in range(warmup):
        fn()
    samples: list[float] = []
    for _ in range(runs):
        t0 = perf_counter()
        fn()
        samples.append((perf_counter() - t0) * 1000.0)
    return float(statistics.median(samples))


def _bench_pair(
    name: str,
    workload: str,
    fn,
    *,
    warmup: int,
    runs: int,
    rust_ready: bool,
) -> dict[str, Any]:
    with _force_python():
        py_ms = _time_median_ms(fn, warmup=warmup, runs=runs)
    if rust_ready:
        rust_ms = _time_median_ms(fn, warmup=warmup, runs=runs)
        speedup = py_ms / max(rust_ms, 1e-6)
    else:
        rust_ms = None
        speedup = None
    return {
        "kernel": name,
        "workload": workload,
        "python_ms": round(py_ms, 4),
        "rust_ms": round(rust_ms, 4) if rust_ms is not None else None,
        "speedup": round(speedup, 2) if speedup is not None else None,
    }


def run_benchmarks(*, quick: bool = False) -> dict[str, Any]:
    rust_ready = jev_fast.available()
    warmup = 2 if quick else 4
    runs = 5 if quick else 15
    n_frames = 10 if quick else 30

    lib = SceneLibrary.load()
    comp = HDCompositor(1280, 720)
    sample_frame = comp.render(replace(lib.scenes["rank"], phase=1.4, progress=0.85))
    sample_rgb_hd = np.asarray(sample_frame, dtype=np.uint8)
    sample_rgb_half = np.asarray(sample_frame.resize((640, 360), Image.Resampling.BILINEAR), dtype=np.uint8)

    if HERO_BOARD.is_file():
        hero_bgr = finder.read_image(HERO_BOARD)
    else:
        hero_bgr = np.random.default_rng(7).integers(0, 256, size=(941, 1671, 3), dtype=np.uint8)
    hero_h, hero_w = hero_bgr.shape[:2]
    board_4k = cv.resize(hero_bgr, (3840, 2160), interpolation=cv.INTER_LINEAR)
    # Multi-ink 4K board with two distinct chromatic inks so fast_cv.ink_layers projects all planes.
    multi_ink_4k = np.full((2160, 3840, 3), (12, 14, 20), dtype=np.uint8)
    multi_ink_4k[180:980, 240:1740] = (230, 45, 25)
    multi_ink_4k[1080:1920, 1980:3560] = (30, 225, 65)

    # Dense NMS benchmark fixture (5,000 overlapping proposals).
    rng = np.random.default_rng(2026)
    n_boxes = 2000 if quick else 5000
    nms_boxes = np.stack(
        [
            rng.uniform(0.0, 1200.0, size=n_boxes),
            rng.uniform(0.0, 700.0, size=n_boxes),
            rng.uniform(16.0, 64.0, size=n_boxes),
            rng.uniform(16.0, 64.0, size=n_boxes),
        ],
        axis=1,
    ).astype(np.float32)
    nms_scores = rng.uniform(0.0, 1.0, size=n_boxes).astype(np.float32)

    # Real 64x64 stroke masks from hero board shortlist.
    if HERO_LOGO.is_file():
        ref_bgr = finder.read_image(HERO_LOGO)
        ink_h, ref_c, cands_h, _ = fast_cv.shortlist(hero_bgr, ref_bgr, limit=12)
        patches_12 = [fast_cv.crop(ink_h, box) for _, box in cands_h]
        ref_mask_64 = ranking._mask(ref_c, fast_cv.fit)
        cand_masks_12 = np.stack([ranking._mask(p, fast_cv.fit) for p in patches_12], axis=0)
    else:
        ref_mask_64 = np.zeros((64, 64), dtype=np.uint8)
        cv.rectangle(ref_mask_64, (14, 14), (50, 50), 1, 3)
        cand_masks_12 = np.stack([ref_mask_64] * 12, axis=0)
        patches_12 = [ref_mask_64 * 255] * 12
        ref_c = ref_mask_64 * 255

    # Backdrop shader fixture (1280x720 LiveGlitchBackdrop).
    backdrop = LiveGlitchBackdrop(sample_frame, 1280, 720, seed=2007)

    rows: list[dict[str, Any]] = []

    rows.append(
        _bench_pair(
            "encode_sixel",
            "1280x720 HD -> 384x216 (22 colors)",
            lambda: encode_sixel(sample_frame, max_width=384, max_height=216, colors=22),
            warmup=warmup,
            runs=runs,
            rust_ready=rust_ready,
        )
    )
    rows.append(
        _bench_pair(
            "bayer_dither_rgb",
            "1280x720 RGB24 4x4 ordered halftone",
            lambda: bayer_dither_rgb(sample_rgb_hd, levels=4, strength=1.0),
            warmup=warmup,
            runs=runs,
            rust_ready=rust_ready,
        )
    )
    rows.append(
        _bench_pair(
            "pixel_sort_glitch_rgb",
            "640x360 RGB24 sort + Bayer + tears",
            lambda: pixel_sort_glitch_rgb(sample_rgb_half, phase=1.25, strength=1.05, seed=2007),
            warmup=warmup,
            runs=runs,
            rust_ready=rust_ready,
        )
    )
    rows.append(
        _bench_pair(
            "LiveGlitchBackdrop.render",
            "1280x720 RGBA live procedural backdrop",
            lambda: backdrop.render(1.25),
            warmup=warmup,
            runs=runs,
            rust_ready=rust_ready,
        )
    )
    rows.append(
        _bench_pair(
            "ink_layers_bgr (Hero)",
            f"{hero_w}x{hero_h} BGR24 -> 3 maps",
            lambda: fast_cv.ink_layers_bgr(hero_bgr),
            warmup=warmup,
            runs=runs,
            rust_ready=rust_ready,
        )
    )
    rows.append(
        _bench_pair(
            "ink_layers_bgr (4K)",
            "3840x2160 BGR24 -> 3 maps",
            lambda: fast_cv.ink_layers_bgr(board_4k),
            warmup=1 if quick else 2,
            runs=3 if quick else 9,
            rust_ready=rust_ready,
        )
    )
    rows.append(
        _bench_pair(
            "fast_cv.ink_layers (4K)",
            "3840x2160 multi-ink whitened planes",
            lambda: list(fast_cv.ink_layers(multi_ink_4k)),
            warmup=1 if quick else 2,
            runs=3 if quick else 9,
            rust_ready=rust_ready,
        )
    )
    rows.append(
        _bench_pair(
            "nms_xywh",
            f"{n_boxes:,} dense proposals -> top 64",
            lambda: fast_cv.nms_xywh(nms_boxes, nms_scores, iou_threshold=0.5, max_keep=64),
            warmup=warmup,
            runs=runs,
            rust_ready=rust_ready,
        )
    )
    rows.append(
        _bench_pair(
            "hausdorff_l2_masks (12x)",
            "12 x 64x64 masks (ranking shortlist)",
            lambda: ranking._stroke_distances(ref_c, patches_12, fast_cv.fit),
            warmup=warmup,
            runs=runs * 2,
            rust_ready=rust_ready,
        )
    )

    # Pure mask-only Hausdorff microbenchmark (without fit() overhead) vs OpenCV DIST_MASK_PRECISE.
    def _hausdorff_only():
        if jev_fast.available():
            return jev_fast.hausdorff_l2_masks(ref_mask_64, cand_masks_12)
        da = cv.distanceTransform(1 - np.uint8(ref_mask_64 != 0), cv.DIST_L2, cv.DIST_MASK_PRECISE)
        out = []
        for i in range(cand_masks_12.shape[0]):
            cm = np.uint8(cand_masks_12[i] != 0)
            db = cv.distanceTransform(1 - cm, cv.DIST_L2, cv.DIST_MASK_PRECISE)
            out.append(float(max((ref_mask_64 * db).max(), (cm * da).max())))
        return out

    rows.append(
        _bench_pair(
            "hausdorff_l2_masks (raw)",
            "12 x 64x64 binary EDT + Hausdorff",
            _hausdorff_only,
            warmup=warmup,
            runs=runs * 3,
            rust_ready=rust_ready,
        )
    )

    # End-to-End 30-frame HDCompositor(1280, 720) + Sixel terminal pipeline.
    scenes = ("title", "rank", "absent")

    def _run_pipeline() -> tuple[float, float, float, int]:
        c = HDCompositor(1280, 720)
        # Warm caches once (matches steady-state live playback).
        for sc in scenes:
            p0 = replace(lib.scenes[sc], phase=0.1, progress=0.5)
            encode_sixel(c.render(p0), max_width=384, max_height=216, colors=22)

        render_s = 0.0
        sixel_s = 0.0
        total_bytes = 0
        for fi in range(n_frames):
            sc = scenes[fi % len(scenes)]
            phase = 0.25 + fi * 0.04
            prog = min(1.0, (fi % 10) / 9.0)
            payload = replace(lib.scenes[sc], phase=phase, progress=prog)
            t0 = perf_counter()
            frame = c.render(payload)
            t1 = perf_counter()
            sixel_str = encode_sixel(frame, max_width=384, max_height=216, colors=22)
            t2 = perf_counter()
            render_s += t1 - t0
            sixel_s += t2 - t1
            total_bytes += len(sixel_str)
        avg_render = (render_s / n_frames) * 1000.0
        avg_sixel = (sixel_s / n_frames) * 1000.0
        total_ms = avg_render + avg_sixel
        fps = 1000.0 / max(total_ms, 1e-6)
        return avg_render, avg_sixel, fps, round(total_bytes / n_frames)

    with _force_python():
        py_ren, py_six, py_fps, py_bytes = _run_pipeline()

    pipeline: dict[str, Any] = {
        "frames": n_frames,
        "python": {
            "render_ms": round(py_ren, 2),
            "sixel_ms": round(py_six, 2),
            "total_ms": round(py_ren + py_six, 2),
            "fps": round(py_fps, 2),
            "avg_bytes": py_bytes,
        },
        "rust": None,
        "sixel_speedup": None,
        "fps_gain": None,
    }
    if rust_ready:
        r_ren, r_six, r_fps, r_bytes = _run_pipeline()
        pipeline["rust"] = {
            "render_ms": round(r_ren, 2),
            "sixel_ms": round(r_six, 2),
            "total_ms": round(r_ren + r_six, 2),
            "fps": round(r_fps, 2),
            "avg_bytes": r_bytes,
        }
        pipeline["sixel_speedup"] = round(py_six / max(r_six, 1e-6), 2)
        pipeline["fps_gain"] = round(r_fps / max(py_fps, 1e-6), 2)

    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "rust_available": rust_ready,
        "library_path": str(jev_fast.library_path()) if rust_ready else None,
        "quick": quick,
        "kernels": rows,
        "pipeline_30f": pipeline,
    }


def format_markdown(report: dict[str, Any]) -> str:
    lines = [
        "| Kernel | Workload | Python / NumPy (ms) | Rust `jev_fast` (ms) | Speedup |",
        "|---|---|---:|---:|---:|",
    ]
    for r in report["kernels"]:
        rm = f"{r['rust_ms']:.3f}" if r["rust_ms"] is not None else "n/a"
        sp = f"**{r['speedup']:.2f}x**" if r["speedup"] is not None else "n/a"
        lines.append(f"| `{r['kernel']}` | {r['workload']} | {r['python_ms']:.3f} | {rm} | {sp} |")

    p = report["pipeline_30f"]
    lines.append("")
    lines.append(
        f"**End-to-End {p['frames']}-Frame `HDCompositor(1280x720)` + Sixel Pipeline:**"
    )
    py = p["python"]
    lines.append(
        f"- Pure Python/NumPy: **{py['fps']:.2f} FPS** (`{py['total_ms']:.2f} ms/frame`: "
        f"render `{py['render_ms']:.2f} ms`, sixel `{py['sixel_ms']:.2f} ms`, `{py['avg_bytes'] / 1024.0:.1f} KiB/frame`)"
    )
    if p["rust"] is not None:
        ru = p["rust"]
        lines.append(
            f"- Native Rust `jev_fast`: **{ru['fps']:.2f} FPS** (`{ru['total_ms']:.2f} ms/frame`: "
            f"render `{ru['render_ms']:.2f} ms`, sixel `{ru['sixel_ms']:.2f} ms`, `{ru['avg_bytes'] / 1024.0:.1f} KiB/frame`) — "
            f"**{p['sixel_speedup']:.2f}x** faster Sixel, **{p['fps_gain']:.2f}x** end-to-end FPS!"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Run reduced iteration count for CI.")
    parser.add_argument("--json", dest="json_out", type=Path, default=None, help="Write JSON report to PATH.")
    parser.add_argument("--json-stdout", action="store_true", help="Print JSON report to stdout.")
    args = parser.parse_args(argv)

    report = run_benchmarks(quick=args.quick)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if args.json_stdout:
        print(json.dumps(report, indent=2))
    else:
        print(f"Platform: {report['platform']} | Python {report['python']} | Rust: {report['rust_available']}")
        print()
        print(format_markdown(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
