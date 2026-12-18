---
title: "8K/16K Retrieval Math, Rust jev_fast & Falsified-Approach Graveyard"
status: "v1.3.0"
owners:
  - "l1-pr4-docs"
  - "core-maintainers"
code_anchors:
  - "jev_finder/fast_cv.py:_component_stats"
  - "jev_finder/fast_cv.py:_integral_area_rows"
  - "jev_finder/fast_cv.py:_normalized_area_templates_integral"
  - "jev_finder/fast_cv.py:_score_area_prescreen_integral"
  - "jev_finder/fast_cv.py:_axis_spatial_coherence"
  - "jev_finder/fast_cv.py:shortlist"
  - "jev_finder/fast_cv.py:windows"
  - "jev_finder/fast_cv.py:match_any_angle_polar_fft"
  - "jev_finder/finder.py:AutoProposalCache"
  - "jev_finder/finder.py:_InFlightScan"
  - "jev_finder/ranking.py:_stroke_distances"
  - "jev_finder/jev_fast.py:abi_version"
  - "rust/jev_fast/src/lib.rs:jev_abi_version"
  - "rust/jev_fast/src/lib.rs:jev_nms_xywh_f64"
  - "rust/jev_fast/src/lib.rs:jev_hausdorff_l2_masks"
  - "rust/jev_fast/src/cv.rs:project_bgr_planes_impl"
  - "rust/jev_fast/src/cv.rs:round_f32_to_u8"
related:
  - "INDEX.md"
  - "ARCHITECTURE.md"
  - "VERIFICATION.md"
  - "STUDIO_AND_REPLAYS.md"
  - "SWARM_PLAYBOOK.md"
  - "ROADMAP.md"
verified_by:
  - "python -m unittest discover -s tests -p test_fast_cv_and_transport.py"
  - "python -m unittest discover -s tests -p test_rust_accel.py"
  - "cargo test --manifest-path rust/jev_fast/Cargo.toml"
  - "PR #131, PR #133 & v1.3.0 (9866b2e) live jev-1.16.0 receipts"
---

# 8K/16K Retrieval Math, Rust `jev_fast` & Falsified-Approach Graveyard (`docs/PERFORMANCE.md`)

Exact deterministic computer-vision math, optional Rust C ABI parity guarantees, measured `v1.3.0` receipts, and the graveyard of falsified optimizations that must never be reintroduced.

> [!IMPORTANT]
> **Why Read This / What Breaks If You Skip It:** At 8K (`7680x4320`–`8192x4608`, `33.2–37.7 MP`) and 16K (`15360x8640`, `132.7 MP`), naive shortcuts fail catastrophically: `CV_16U` CCL overflows past `65,535` components, `2x2 max_pool` destroys sub-block shift invariance on thin strokes, `int32` integral images overflow past `2e9` (`37.7M * 255 = 9.62e9`), and unaligned FFI pointers cause UB. Every optimization here was verified for bit-exact or shift-invariant parity before landing.

## Measured `v1.3.0` Performance & Token Receipts

Live `v1.3.0` receipts recorded on `jev-1.16.0` LTSafe (`9866b2e`, 2026-12-18, `jev_fast.dll` ABI v1 active, 8 OpenCV threads, `$0.021 / 1M` promo rate; multiply USD by `2x` for `$0.042 / 1M` post-2026 standard pricing), paired with PR `#131` 16K & Rust parity checks:

| Workload / Mechanism | Measured Receipt | Honesty Ladder Rung | Source Receipt |
|---|---|---|---|
| 8K `Find-Jev-1.png` (`8192x4608`, 4/4 shifts, Auto + Tier-2A) | **4/4 hits, `IoU = 1.000`**, **`474.7 ms` warm med** (`371.1–929.6 ms` warm, `17.9–19.4 ms` local; `1,111.2 ms` cold), `p_best/p_none = 2.09x–3.27x` warm (`3.46x` cold), `3` reqs / `7,601` tok (`$0.000160`) | `integrated` + `live_run` (`jev-1.16.0`) | `v1.3.0` live (`9866b2e`) + PR `#131`/`#133` |
| 8K Absent Control (`8192x4608`, erased target logo) | **`0` false alarms**: Auto abstains in `837.9 ms` (`1` req / `3,385` tok, `ambiguous_rank` -> `ambiguous`); direct Tier-2A vetoes at **`1.08x`** (`margin_vs_none = +0.03`, `comparative_veto` -> `no_match`) | `integrated` + `live_run` (`jev-1.16.0`) | `v1.3.0` live (`9866b2e`) + PR `#133` |
| Hero Board (`1671x941`, Auto) | **`145.0 ms` warm / `188.9 ms` cold** (`1.1 ms` / `18.3 ms` local), `IoU = 1.000`, `1` req / `955` tok (`$0.000020`) | `integrated` + `live_run` (`jev-1.16.0`) | `v1.3.0` live (`9866b2e`) |
| 16K dense logo board (4/4 sub-block shifts, local shortlist) | **4/4 shortlist rank `#1`** across all `(dx, dy)` shifts (`CV_32S` CCL + per-box `cv.resize` prescreen above `45 MP`) | `integrated` + `unit_verified` | PR `#131` |
| Tile-first Wave-0 (`toys_spread.jpg`, 3 categories × 28 tiles) | **`3.00x` fewer tile uploads** (`28` shared-tile requests vs `84` per-category uploads, `545.4 ms`, `36,736` tok, `$0.000771`) | `integrated` + `live_run` (`jev-1.16.0`) | `v1.3.0` live (`9866b2e`) + PR `#133` |
| Isolated neighbor-safe causal deletion (`toys_spread.jpg`, octopus) | **`2.02x` verification input-token cut** (`2,904` vs `5,854` tok, `172.7 ms`, `0.97 -> 0.07`, `$0.000061`) | `integrated` + `live_run` (`jev-1.16.0`) | `v1.3.0` live (`9866b2e`) + PR `#133` |
| Rust `[f32; 256]` BGR projection LUTs vs OpenCV `cv.transform` | **`0 / 41.6M` pixel mismatches** (`max_diff == 0`) | `integrated` + `unit_verified` | PR `#131` (`test_rust_accel.py`) |
| Historical `jev-1.14.0` hero board (`1671x941`, Auto) | `391.5 ms` median, `955` input tokens, `1` request, `4/4` exact (`$0.000040` std) | `live_run` (archived) | [RESEARCH.md](RESEARCH.md) |

## Exact 8K/16K Retrieval & Prescreen Math (`jev_finder/fast_cv.py`)

### 1. Full-Resolution `CV_32S` Connected-Component Labeling (`_component_stats`)
On dense 8K and 16K symbol sheets, even temporary equivalence labels inside OpenCV's BBDT labeler exceed `65,535` (`uint16` limit). `_component_stats(mask)` enforces 32-bit signed labels unconditionally:
- Prefers `cv.connectedComponentsWithStatsWithAlgorithm(mask, 8, cv.CV_32S, cv.CCL_BBDT)` and falls back to `cv.connectedComponentsWithStats(mask, connectivity=8, ltype=cv.CV_32S)`.
- Frame/island detection (`_may_have_frames`) uses a `4x4`-binned integral count map for `>= 4,000,000` pixel boards to reject outer borders without O(`N^2`) pairwise box scans.

### 2. Phase-Invariant `8x8` Area Prescreen (`<= 45 MP` Integral / `> 45 MP` Per-Box Resize)
Quantizing candidate bounding boxes onto integer grid cells introduces 1-pixel phase jitter that drops thin-stroke candidates out of the top shortlist. [jev_finder/fast_cv.py](../jev_finder/fast_cv.py) eliminates phase sensitivity via two size-bounded paths (`_PRESCREEN_GRID = 8`, `_INTEGRAL_MAX_PIXELS = 45_000_000`):
- **Up to `45 MP` (`<= 8K`, including `8192x4608` = `37.7 MP`) — Continuous Bilinear `cv.integral`:**
  - *Overflow-Safe Depth Promotion (`_score_area_prescreen`):* Selects `cv.CV_32S` when `ink.size * 255 < 2_000_000_000` and automatically promotes to `cv.CV_64F` on 8K boards (`33.2M–37.7M * 255 = 8.46e9–9.62e9 > 2e9`) so cumulative sums never wrap.
  - *Exact Bilinear Boundary Evaluation (`_integral_area_rows`):* Because the indefinite integral of a piecewise-constant pixel image is piecewise-bilinear, evaluating `integral_img` bilinearly at exact fractional cell boundaries `(ux, uy)` produces the exact continuous box-area average for every `8x8` cell in `4,096`-box parallel chunks (`ThreadPoolExecutor(max_workers=4)`).
  - *Symmetric Template Operator (`_normalized_area_templates_integral`):* Applies the exact same continuous integral operator to reference templates before computing zero-mean L2-normalized dot products (`rows @ tpl_t`).
- **Above `45 MP` (`16K`, `132.7 MP`) — Per-Box `cv.resize` Fallback (`_score_area_prescreen`):** Bypasses allocating a `> 1 GB` `CV_64F` integral image and resizes each full-res `uint8` ink crop (bounded by `CV_32S` CCL boxes) directly with `cv.INTER_AREA` (or `cv.INTER_LINEAR` for `<= 8 px`) in parallel chunks.
- **Result:** 100% phase invariance across all 4 sub-block shifts (`IoU = 1.000` on 8K via continuous integral, `#1` shortlist rank on 16K via full-res `CV_32S` CCL + per-box resize).

### 3. 4-Direction Spatial Coherence Gate (`_axis_spatial_coherence`)
When separating multi-ink color planes (`ink_layers`), random color noise produces high variance without coherent strokes. `_axis_spatial_coherence(bgr, axis, lag, peak_yx)` evaluates 8-connected directional autocorrelation across **all 4 axes** (horizontal, vertical, main diagonal, anti-diagonal):
- For boards `<= 500,000` pixels: dense evaluation over all pixels.
- For large boards (`> 500,000` pixels): evaluates a symmetric `4x4` grid of contiguous `48x48` blocks **plus** a peak-centered `64x64` block around `peak_yx` so 1-pixel diagonal strokes are never skipped by strided subsampling.

### 4. Race-Safe `AutoProposalCache` (`jev_finder/finder.py`)
`AutoProposalCache` deduplicates expensive local 8K proposal scans between Studio preview pre-warming and live search execution while **never caching Jev API answers**:
- **4-Strip Parallel SHA-256 Digest (`_content_digest`):** Hashes raw contiguous bytes directly (parallelized across 4 strips for arrays `>= 1 MiB`) keyed by `(shape, dtype, sha256)` — zero collision risk.
- **Single-Flight `_InFlightScan` + Monotonic Sequence:** Assigns monotonic `_seq` **before** hashing so a slow older request stalled during fingerprinting can never evict a newer completed cache entry; concurrent callers on the same key join `flight.done.wait()` instead of duplicating full-board scans; exceptions clear `_inflight` and are never cached.

## Native Rust Accelerator (`rust/jev_fast/` + `jev_finder/jev_fast.py`)

Zero-dependency Rust `cdylib` (`[dependencies]` completely empty in [rust/jev_fast/Cargo.toml](../rust/jev_fast/Cargo.toml)) loaded via stdlib `ctypes` for Python 3.10–3.13 with zero CPython ABI lock-in.

### Exported C ABI Surface (`jev_abi_version() == 1`)

| C Symbol ([lib.rs](../rust/jev_fast/src/lib.rs)) | Implementation | Parity & Safety Contract |
|---|---|---|
| `jev_abi_version` | Returns `ABI_VERSION = 1` | Verified by `jev_fast.py` before enabling any native call |
| `jev_ink_layers_bgr` | [cv.rs](../rust/jev_fast/src/cv.rs): `ink_layers_bgr_impl` | Single-pass BGR24 -> `(chroma, dark_ink, bright_ink)`; parallelized up to 4 threads for `>= 500k` px |
| `jev_project_bgr_planes` | [cv.rs](../rust/jev_fast/src/cv.rs): `project_bgr_planes_impl` | L1-resident `[f32; 256]` channel LUTs (`1 KB`/channel) + `round_f32_to_u8` (`round_ties_even`), **`0/41.6M` mismatches** vs OpenCV `cv.transform` / `cvRound` |
| `jev_nms_xywh` / `jev_nms_xywh_f64` | [cv.rs](../rust/jev_fast/src/cv.rs): `nms_xywh_impl` / `nms_xywh_f64_impl` | Exact float32 and float64 score-sorted greedy IoU NMS matching Python tie-breaking |
| `jev_hausdorff_l2_masks` | [cv.rs](../rust/jev_fast/src/cv.rs): `hausdorff_l2_masks_impl` | Exact `O(H*W)` Felzenszwalb-Huttenlocher 2D L2 EDT + symmetric directed Hausdorff (`ranking.py:_stroke_distances`) |
| `jev_bayer_dither_rgb` / `jev_pixel_sort_glitch_rgb` / `jev_live_glitch_frame_rgba` | [shaders.rs](../rust/jev_fast/src/shaders.rs) | 60 FPS darkroom CV halftone & glitch shaders for Terminal TUI / Studio compositor |
| `jev_encode_sixel_rgb` / `jev_free_buf` | [sixel.rs](../rust/jev_fast/src/sixel.rs) | Flicker-free ANSI Sixel DCS encoder with matching heap deallocator |

### Hard FFI Safety & Parity Invariants
- **Panic Barrier (`ffi_guard`):** All fallible `i32`-returning `extern "C"` kernels wrap execution in `catch_unwind` and return `ERR_PANIC = -99` on panic, `ERR_NULL = -1` on null pointers, and `ERR_INVALID = -2` on invalid dimensions, overflow, or misaligned pointers (`jev_abi_version() -> u32` returns constant `1`, and `jev_free_buf` is a `catch_unwind`-guarded void deallocator).
- **Explicit Alignment Guards:** Every typed non-`u8` pointer (`transforms`, `boxes_xywh`, `scores`, `out_indices`, `out_count`, `out_dists`, `edge_1d`, `col_phase_1d`, Sixel out pointers) checks `.is_aligned()` BEFORE `slice::from_raw_parts`, returning `ERR_INVALID = -2` instead of triggering undefined behavior.
- **Pure-Python Fallback Parity:** Setting `JEV_DISABLE_RUST=1` bypasses the cdylib completely; `tests/test_rust_accel.py` verifies exact/tight-tolerance parity between Rust and NumPy/OpenCV implementations across CV kernels and shaders (with PR `#131` additionally verifying `0/41.6M` pixel mismatches on `project_bgr_planes` LUTs).

## The Falsified-Approach Graveyard (Anti-Regression Institutional Memory)

> [!WARNING]
> **Do Not Reintroduce These Optimizations:** Every approach below was benchmarked and falsified on real 8K/16K or occluded fixtures. Re-implementing them will regress accuracy, latency, or determinism.

| Falsified Approach | Why It Looked Attractive | Exact Failure Mode & Receipt | Replacement Shipped in `v1.3.0` |
|---|---|---|---|
| **`p95` percentile Hausdorff distance** | Seemed robust to 1–2 px edge noise in stroke distance checks | **Failed under partial occlusion & stroke edits:** ignoring the worst 5% of foreground pixels allowed decoys with missing/altered stroke segments to pass `<= MAX_DISTANCE` | Exact symmetric directed L2 Hausdorff (`ranking.py:_stroke_distances` + Rust FH 2D EDT) paired with strict `_denoise_candidate_mask()` (drops only a lone 1–2 px exterior speck outside both convex hulls when ref has no tiny features) |
| **`2x2 max_pool` downsampling before CCL / prescreen** | Cut 8K pixel count `4x` before connected components | **Destroyed phase invariance & dropped thin strokes:** shifting the board by 1 pixel altered `2x2` pool boundaries, dropping true targets out of the 8K/16K shortlist | Full-resolution `CV_32S` CCL (`_component_stats`) + continuous bilinear `cv.integral(CV_64F)` `8x8` prescreen (`<= 45 MP`: `4/4` shifts `IoU = 1.000` on 8K) and per-box `cv.resize` prescreen (`> 45 MP`: `4/4` `#1` on 16K) |
| **`cv.setNumThreads(1)`** | Intended to reduce OpenCV thread contention inside Python pools | **Slowed 8K processing** compared to OpenCV's multi-threaded C++ kernels (`min(8, os.cpu_count())`) | Let OpenCV use multi-threaded C++ kernels naturally alongside GIL-free `ThreadPoolExecutor(max_workers=4)` |
| **Global CRC32 `_PLANE_SIZES_CACHE`** | Cheap 32-bit hash for caching plane glyph sizes across calls | **Silent hash collision risk** across distinct images with matching dimensions + global mutable cache races | Race-safe `AutoProposalCache` keyed by `(shape, dtype, 4-strip parallel SHA-256)` with `_InFlightScan` single-flight coordination |

## Related Nodes

| Node | Relationship | Jump When You Need... |
|---|---|---|
| [INDEX.md](INDEX.md) | Knowledge Hub | Subsystem routing table and Honesty Ladder ledger |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Core Spoke | Full pipeline dataflow and Jev wire/image bounds |
| [VERIFICATION.md](VERIFICATION.md) | Core Spoke | Tier-2A comparative odds, isolated causal deletion, and budgets |
| [STUDIO_AND_REPLAYS.md](STUDIO_AND_REPLAYS.md) | Core Spoke | How Studio warms `AutoProposalCache` and uses Rust shaders |
| [SWARM_PLAYBOOK.md](SWARM_PLAYBOOK.md) | Core Spoke | `CARGO_TARGET_DIR` isolation and Windows `jev_fast.dll` locking rules |
| [ROADMAP.md](ROADMAP.md) | Core Spoke | `v2.0.0` streaming strip-pyramid (`#141`) and `fp16` glyph index (`#142`) |
| [RESEARCH.md](RESEARCH.md) | Historical Vault | Legacy `jev-1.14.0` blind Round 1/2 exams and latency comparisons |
