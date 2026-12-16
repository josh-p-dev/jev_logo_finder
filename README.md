<p align="center">
  <img src="assets/readme/hero-banner.svg" alt="*typesafe logo finder — stupid-fast Jev 1.14.0 visual search with zero hallucinations" width="100%">
</p>

<p align="center">
  <a href="https://github.com/josh-p-dev/jev_logo_finder/actions/workflows/checks.yml"><img src="https://github.com/josh-p-dev/jev_logo_finder/actions/workflows/checks.yml/badge.svg" alt="Offline checks"></a>
  <a href="https://github.com/josh-p-dev/jev_logo_finder/actions/workflows/quality-gates.yml"><img src="https://github.com/josh-p-dev/jev_logo_finder/actions/workflows/quality-gates.yml/badge.svg" alt="Quality gates"></a>
  <a href="https://github.com/josh-p-dev/jev_logo_finder/actions/workflows/rust.yml"><img src="https://github.com/josh-p-dev/jev_logo_finder/actions/workflows/rust.yml/badge.svg" alt="Rust native accelerator"></a>
  <a href="example/auto.json"><img src="https://img.shields.io/badge/fast%20path-1%20call%20%C2%B7%20361%20ms-00F0FF?style=flat-square&labelColor=070812" alt="1 Call · 361 ms"></a>
  <a href="docs/RESEARCH.md#blind-round-2"><img src="https://img.shields.io/badge/blind%20R2-47%2F48%20(0%20FA)-B8FF00?style=flat-square&labelColor=070812" alt="47/48 Blind R2"></a>
</p>

**It find typesafe logo fast — and now it finds literally anything else, too.** Drop in a massive cluttered image + tiny logo, *or* skip the logo file completely and just type what you want: every striped umbrella, every fake Waldo, or one weirdly specific viking under an umbrella. Powered by [TypeSafe AI’s Jev (`jev-1.14.0`)](https://docs.typesafe.ai/images) — stupid fast, fractions of a penny, and refuses to lie when nothing's there.

**[Live Interactive Showcase](https://josh-p-dev.github.io/jev_logo_finder/)** · **[Download & Run (v1.1.0)](https://github.com/josh-p-dev/jev_logo_finder/releases/tag/v1.1.0)** · **[60 FPS Walkthrough](https://josh-p-dev.github.io/jev_logo_finder/walkthrough.html)** · **[48-Board Blind Exam (47/48)](https://josh-p-dev.github.io/jev_logo_finder/challenge.html)**

<p align="center">
  <a href="https://josh-p-dev.github.io/jev_logo_finder/">
    <img src="assets/readme/typesafe-logo-hero.webp" alt="Real app finding TypeSafe's tiny pink 3D cube logo out of 1,486 lookalikes: [L] LIVE [LOGO MATCH], 1-call 361 ms / $0.00004 lock on [1176, 599], and [TAB] macro zoom onto the pink 3D cube" width="100%">
  </a>
</p>

<p align="center">
  <em>Real app finding TypeSafe's tiny pink 3D cube out of 1,486 lookalikes in 1 Jev call (361 ms, $0.00004) and zooming straight onto the lock — click for the <a href="https://josh-p-dev.github.io/jev_logo_finder/">Live Showcase</a> · <a href="https://josh-p-dev.github.io/jev_logo_finder/walkthrough.html">60 FPS Walkthrough</a>.</em>
</p>

## Try It Live With Jev in 10 Seconds

Plug in your `TYPESAFE_API_KEY` (env var or pasted straight into `[L] LIVE` → **RUN LIVE JEV**, localhost-only) and hunt on any image for **$0.00004** per logo lock *(bundled replays included for instant preview)*:

- **Windows 1-click:** Download [`typesafe-logo-finder-v1.1.0.zip`](https://github.com/josh-p-dev/jev_logo_finder/releases/tag/v1.1.0), unzip, and double-click `run-windows.bat`, or run:
  ```powershell
  irm https://raw.githubusercontent.com/josh-p-dev/jev_logo_finder/main/install-and-run.ps1 | iex
  ```
- **macOS / Linux 1-liner:**
  ```sh
  curl -fsSL https://raw.githubusercontent.com/josh-p-dev/jev_logo_finder/main/install-and-run.sh | bash
  ```
- **Or straight from Python (`3.10+`):**
  ```sh
  export TYPESAFE_API_KEY="your_key"
  python launch.py
  python finder.py assets/HZicDELakAAsa1W.jpg assets/typesafeLogo.png \
    --mode auto --replay
  python finder.py assets/toys_spread.jpg \
    --find "octopus, people wearing red and white stripes" --all --replay
  ```

## Why This Thing Hits Different

### 1. One Call, Four Thousandths of a Cent — and Zero Hallucinations

<p align="center">
  <img src="assets/readme/abstention-proof.svg" alt="Three recorded jev-1.14.0 proofs: Blind Round 2 clears 47/48 unseen boards with 0 false alarms, decoy veto overrules 6/8 forced votes at 0.11, and erasing the predicted box drops confidence 0.85 to 0.04" width="100%">
</p>

Normal detectors panic and pick the closest lookalike when a logo isn't there. Even when forced voting piles 6 out of 8 guesses onto a fake, Jev's built-in vibe check slams the brakes and returns a clean **NO MATCH** — clearing **47/48 unseen blind boards with zero false alarms**, and erasing its own locked box drops confidence from 85% to 4% to prove it really saw the cube.

<p align="center">
  <img src="assets/readme/packing-law.svg" alt="Jev 1.14.0 shared-state packing: reference sent once in state across parallel questions with $0.00 output tokens, hitting 361.1 ms and $0.000040" width="100%">
</p>

Send the reference logo once in Jev's shared state and run every candidate check in parallel with free output tokens — locking the target in **361 ms for $0.00004** (33× fewer tokens than a brute-force sweep). Under the hood, our zero-dependency native Rust engine speeds up 4K image preprocessing by up to **77×** and auto-falls back to pure Python if uncompiled.

### 2. Plot Twist — Throw Away the Logo File and Type Anything

<p align="center">
  <a href="https://josh-p-dev.github.io/jev_logo_finder/">
    <img src="assets/readme/live-studio-demo.webp" alt="Live 60 FPS studio demo on the 2560x1595 Toys spread: 9/9 zero-FP Tight Isolated Specimen Arrangement Board (1 octopus, 8 red-and-white striped people, 0 school buses), [I] Isolate/Context toggle, Octopus zoom dive, and non-linear horizontal whip-snap across Waldo and friends" width="100%">
  </a>
</p>

- **Comma batches with counts:** Type `"octopus, people wearing red and white stripes, bright yellow school bus"` on the [giant toy store spread](assets/toys_spread.jpg) → **1 octopus, 8 striped people (including Waldo), and 0 school buses** — zero false alarms.
- **Scales up to 4K crowds:** Same code, zero tweaks on a real 8-megapixel Where's Waldo page — even catching a tiny half-hidden Odlaw. *(Tip: specific descriptions keep false alarms at zero; vague one-word queries like `"robots"` pull in lookalikes.)*
- **Built to actually play with:** Fire up `launch.py` (`RiveR - Solo` bumping, `[M]` to mute), drop in any photo, hit `[G]` for the isolated specimen board, flip `[I]` between tight cutouts and full context, click any hit to dive straight in, and tap `[←]` / `[→]` to whip-snap across matches at locked 60 FPS.

## Want the PhD Math, Full Receipts & Source Code?

- **[Experiment Log (`docs/RESEARCH.md`)](docs/RESEARCH.md)** — Full Blind Round 2 (`47/48`, `0` FA) breakdown & all 14 live benchmark suites.
- **[Ranking & `--where` Rules (`docs/jev/rank.md`)](docs/jev/rank.md)** — One-request ranking, natural-language context filtering & tie-breaking.
- **[Blind Exam (`blind_exam/README.md`)](blind_exam/README.md)** · **[Offline Viewer](https://josh-p-dev.github.io/jev_logo_finder/challenge.html)** — 48-board blind protocol & offline rescoring kit.
- **[Native Rust Engine (`rust/jev_fast/`)](rust/jev_fast/Cargo.toml)** · **[Benchmarks (`scripts/bench_rust.py`)](scripts/bench_rust.py)** — Zero-dep `cdylib` kernels & Python FFI (`jev_finder/jev_fast.py`).
- **[Jev 1.14 Field Guide (`docs/jev/README.md`)](docs/jev/README.md)** — Primitives, image limits, packing playbooks & API reference.
- **[ECOC Screening (`jev_finder/ecoc.py`)](jev_finder/ecoc.py)** · [Guide](docs/ecoc-screening.md) — Multi-target error-correcting screening & token packing math.
- **[PR Gate (`jev_finder/jev_gate.py`)](jev_finder/jev_gate.py)** & **[Metacog (`jev_finder/jev_metacog.py`)](jev_finder/jev_metacog.py)** — System One PR auditor ([guide](docs/jev-pr-gate.md)) & router/curator ([guide](docs/metacognitive-jev.md)).

<details>
<summary><strong>Exact Receipts, Rust Benchmarks, Packing Law &amp; Full Repo Map</strong></summary>

### Verified Live `jev-1.14.0` Receipts (`$0.042 / 1M` input tokens · `$0` output)

| Route / Live Proof | Wall Time | Calls | Tokens (Cost) | Verified Result & Receipt |
| --- | ---: | ---: | ---: | --- |
| **Auto (`--mode auto`)** | `391.5 ms` med (`361.1` T1) | `1` | `955` (`$0.000040`) | `4/4` exact (`noul 0.78` vs `0.02`) · [`auto.json`](example/auto.json) · [`trials.json`](example/trials.json) |
| **Rank (`--mode rank`)** | `366.4 ms` | `1` | `3,385` (`$0.000142`) | Rank `#1` (`noul 0.77`, `2.20 px` stroke) · [`rank.json`](example/rank.json) |
| **Balanced grids (`hybrid`)** | `521.7 ms` med (`415.0` 1×) | `4` | `5,720` (`$0.000240`) | `4/4` exact (`8/8` votes, med `Noul 0.93`) · [`run.json`](example/run.json) · [`trials.json`](example/trials.json) |
| **Jev-only (`--mode pure`)** | `1,083.6 ms` med | `13` | `31,819` (`$0.001336`) | `4/4` hits (`IoU 0.55–0.69`, erase `0.85 → 0.04`) · [`pure.json`](example/pure.json) |
| **Absent control (`hybrid`)** | `472.6 ms` | `4` | `5,720` (`$0.000240`) | `6/8` decoy votes vetoed by `Noul 0.11` (`exit 2`) · [`absent.json`](example/absent.json) |
| **`--find` Hero (zero ref PNG)** | `734.2 ms` | `14` | `31,397` (`$0.001319`) | `[1176, 595, 18, 34]` (GT IoU `0.7692`, erase `0.89 → 0.07`) · [PR #40](https://github.com/josh-p-dev/jev_logo_finder/pull/40) |
| **`--find` Waldo (120+ crowd)** | `542.9 ms` | `14` | `22,759` (`$0.000956`) | `[906, 481, 40, 76]` (`support=4`, erase `0.75 → 0.06`) · [PR #40](https://github.com/josh-p-dev/jev_logo_finder/pull/40) |
| **`--find --all` Market Canopies** | `1,557.6 ms` | `30` | `80,902` (`$0.003398`) | `4/4` canopies (`6` IOR gray-mask rounds, `0` FP) · [PR #49](https://github.com/josh-p-dev/jev_logo_finder/pull/49) |
| **`--find --all` Absent Vikings** | `402.0 ms` | `12` | `14,940` (`$0.000627`) | `0` hits, clean `exit 2` (`peak_visible 0.08`) · [PR #49](https://github.com/josh-p-dev/jev_logo_finder/pull/49) |
| **Multi-cat Toys (`2560×1595`)** | `19.88 s` | `887` | `2,845,969` (`$0.119531`) | `9/9` zero-FP (`octopus: 1` `0.92→0.02`/`0.88 ex`/`2.82/3`, `striped: 8` `2.37–2.95/3`, `bus: 0` `peak 0.18`) · [`toys_batch.json`](example/toys_batch.json) · [PR #84](https://github.com/josh-p-dev/jev_logo_finder/pull/84) |
| **4K Waldo Odlaw (`3564×2256`)** | `6,393.2 ms` | `33` | `109,289` (`$0.004590`) | `36×49` occluded Odlaw (`0.88 → 0.09`, `exact 0.51`, `2.43/3`) · [PR #69](https://github.com/josh-p-dev/jev_logo_finder/pull/69) |

*Snapshot note:* Blind Round 2's 144 live queries (`47/48`, `95/96` present, `48/48` absent, `$0.02047`) ran on the archived Round 2 solver snapshot ([reproduce offline](blind_exam/README.md#reproduce-round-2)); current `main` keeps exact Rank `#1` `[1176, 599, 21, 30]` parity with `jev_finder/fast_cv.py` (`1,479` hero proposals).

### Native Rust (`rust/jev_fast/`) vs Pure Python (`scripts/bench_rust.py`)

| Kernel / Pipeline | Pure Python | Native Rust (`jev_fast`) | Speedup |
| --- | ---: | ---: | ---: |
| **4K `ink_layers_bgr` (`3840×2160`)** | `976.75 ms` | **`12.66 ms`** | **`77.14×`** |
| **Hero `ink_layers_bgr` (`1671×941`)** | `94.96 ms` | **`1.86 ms`** | **`50.98×`** |
| **Box NMS (`5,000` proposals)** | `14.58 ms` | **`0.61 ms`** | **`23.86×`** |
| **Ordered Bayer Halftone (`1280×720`)** | `60.67 ms` | **`3.27 ms`** | **`18.57×`** |
| **Pixel-Sort Glitch (`640×360`)** | `23.21 ms` | **`1.83 ms`** | **`12.70×`** |
| **Terminal Sixel Encoder (`1280×720`)** | `5.95 ms` | **`1.07 ms`** | **`5.58×`** |
| **Exact FH EDT Hausdorff (`12× 64×64`)** | `1.26 ms` | **`0.38 ms`** | **`3.28×`** |
| **Full 30-Frame Sixel Pipeline (`1280×720`)** | `27.58 FPS` | **`38.31 FPS`** | **`1.39×`** (`4.83×` Sixel) |

### Shared-State Packing Law

When evaluating `T` candidate images with `Q` parallel questions per image, `T` concurrent shared-`state` calls cost fewer visual tokens than packing every image into one request whenever:

$$(T - 1) \cdot V_{\text{ref}} < T \cdot (Q - 1) \cdot V_p$$

### Verify Locally (Zero API Key)

```sh
# Offline receipt replay (toggle Hide region: 0.85 -> 0.04) & 4-grid proof
python -m jev_finder.replay assets/HZicDELakAAsa1W.jpg \
  assets/typesafeLogo.png example/pure.json replay.html
python -m jev_finder.proof assets/HZicDELakAAsa1W.jpg \
  assets/typesafeLogo.png example/run.json proof.png

# Full offline CI parity (7/7 checks: Python 3.10-3.13 + Rust Ubuntu/Win)
ruff check . && python scripts/check_docs.py \
  && python scripts/check_repo_hygiene.py
python -m unittest discover -s tests -v
python -m unittest discover -s blind_exam -p "test_*.py" -v
python finder.py assets/HZicDELakAAsa1W.jpg assets/typesafeLogo.png \
  --offline --replay

# Optional native Rust build + head-to-head benchmark (~4s offline)
cargo build --release --manifest-path rust/jev_fast/Cargo.toml
python scripts/bench_rust.py
```

### Full Repo Map

#### Core Solver & Native Rust
- **[`finder.py`](finder.py)** · **[`jev_finder/finder.py`](jev_finder/finder.py)** — Main CLI & search router (`--mode`, `--where`, `--find`, `--all`, `--any-angle`, `--offline`, `--replay`).
- **[`jev_finder/jev.py`](jev_finder/jev.py)** — Pooled multipart `jev-1.14.0` client, image bounds & `<= 32 MiB` validator, `zstd`/`gzip` compression, telemetry.
- **[`jev_finder/fast_cv.py`](jev_finder/fast_cv.py)** · **[`jev_finder/imaging.py`](jev_finder/imaging.py)** — Fast CV shortlisting, Strategy A-72 rotation matching, EXIF & alpha matte loader.
- **[`jev_finder/ranking.py`](jev_finder/ranking.py)** · **[`jev_finder/pyramid.py`](jev_finder/pyramid.py)** · **[`jev_finder/windows.py`](jev_finder/windows.py)** — 1-call ranking + `--where` context crops, 4K/8K tile search + Masked IOR + 4-primitive close-up audit.
- **[`jev_finder/jev_fast.py`](jev_finder/jev_fast.py)** · **[`rust/jev_fast/`](rust/jev_fast/Cargo.toml)** · **[`scripts/bench_rust.py`](scripts/bench_rust.py)** — Zero-dep Rust `cdylib` kernels (`ctypes` FFI, `JEV_DISABLE_RUST=1` pure-Python fallback).

#### Launcher, Packaging & Verification
- **[`launch.py`](launch.py)** · **[`jev_finder/launch.py`](jev_finder/launch.py)** · **[`jev_finder/tui/`](jev_finder/tui/__init__.py)** — 60 FPS GPU Live Visual Hunt Studio (`[G]` Arrangement Mode, `[I]` tight isolated specimen cards, click-to-zoom, non-linear `[←]`/`[→]` whip-snap, SSE streaming, `RiveR - Solo`, `38 FPS` Rust Sixel).
- **[`pyproject.toml`](pyproject.toml)** · **[`run-windows.bat`](run-windows.bat)** · **[`install-and-run.ps1`](install-and-run.ps1)** · **[`install-and-run.sh`](install-and-run.sh)** · **[`scripts/build_release_bundle.py`](scripts/build_release_bundle.py)** — 1-click installers, wheel/sdist packaging & release bundler.
- **[`jev_finder/replay.py`](jev_finder/replay.py)** · **[`jev_finder/proof.py`](jev_finder/proof.py)** · **[`example/`](example/trials.json)** · **[`jev_finder/benchmark.py`](jev_finder/benchmark.py)** — Strict-CSP offline `replay.html`, 4-grid `proof.png`, recorded receipts (incl. [`toys_batch.json`](example/toys_batch.json)) & synthetic suites.
- **[`scripts/check_docs.py`](scripts/check_docs.py)** · **[`scripts/check_repo_hygiene.py`](scripts/check_repo_hygiene.py)** · **[`docs/quality-gates.md`](docs/quality-gates.md)** — OpenAPI schema, link & secret hygiene gates.

#### Research Modules & Agent Docs
- **[`blind_exam/`](blind_exam/README.md)** · **[`scripts/blind_predict.py`](scripts/blind_predict.py)** · **[`scripts/blind_compare.py`](scripts/blind_compare.py)** — 48-board blind exam protocol (`protocol.sha256`, Round 1 summaries, Round 2 scorer).
- **[`jev_finder/ecoc.py`](jev_finder/ecoc.py)** · **[`jev_finder/jev_gate.py`](jev_finder/jev_gate.py)** · **[`jev_finder/jev_metacog.py`](jev_finder/jev_metacog.py)** — Standalone offline-verified ECOC screening, PR integrity gate & metacognitive extensions.
- **[`AGENTS.md`](AGENTS.md)** · **[`docs/jev/README.md`](docs/jev/README.md)** — Engineering rules + 11-doc Jev `1.14.0` reference (`openapi.json`, `llms.txt`, `vision-search-playbook.md`).

</details>
