<p align="center">
  <img src="assets/readme/hero-banner.svg" alt="*typesafe logo finder — fast Jev 1.16.0 visual search with zero false alarms" width="100%">
</p>

<p align="center">
  <a href="https://github.com/josh-p-dev/jev_logo_finder/actions/workflows/checks.yml"><img src="https://github.com/josh-p-dev/jev_logo_finder/actions/workflows/checks.yml/badge.svg" alt="Offline checks"></a>
  <a href="https://github.com/josh-p-dev/jev_logo_finder/actions/workflows/quality-gates.yml"><img src="https://github.com/josh-p-dev/jev_logo_finder/actions/workflows/quality-gates.yml/badge.svg" alt="Quality gates"></a>
  <a href="https://github.com/josh-p-dev/jev_logo_finder/actions/workflows/rust.yml"><img src="https://github.com/josh-p-dev/jev_logo_finder/actions/workflows/rust.yml/badge.svg" alt="Rust native accelerator"></a>
  <a href="example/auto.json"><img src="https://img.shields.io/badge/fast%20path-1%20call%20%C2%B7%20149%20ms-00F0FF?style=flat-square&labelColor=070812" alt="1 Call · 149 ms"></a>
  <a href="docs/RESEARCH.md#blind-round-2"><img src="https://img.shields.io/badge/blind%20R2-47%2F48%20(0%20FA)-B8FF00?style=flat-square&labelColor=070812" alt="47/48 Blind R2"></a>
</p>

**It find typesafe logo fast** — or anything else you type or drop in. Give it a cluttered image and a tiny logo, *or* search in plain English, by reference image(s), or both. Powered by **[TypeSafe AI’s Jev 1.16 LTSafe (`jev-1.16.0`)](https://docs.typesafe.ai/models)**: 1 call (`149 ms`, `$0.00002` at the 50%-off launch rate through Dec 31, 2026), and refuses to guess when nothing's there.

**[Full Demo Video (2:01)](https://www.youtube.com/watch?v=unhH8TvCmc0)** · **[Live Demo](https://josh-p-dev.github.io/jev_logo_finder/)** · **[Walkthrough](https://josh-p-dev.github.io/jev_logo_finder/walkthrough.html)** · **[Download v1.2.1](https://github.com/josh-p-dev/jev_logo_finder/releases/tag/v1.2.1)** · **[48-Board Blind Exam (47/48)](https://josh-p-dev.github.io/jev_logo_finder/challenge.html)**

<p align="center">
  <a href="https://www.youtube.com/watch?v=unhH8TvCmc0">
    <img src="assets/readme/full-demo-youtube.jpg" alt="Full Demo Jev Finder (2:01) — live v1.2.1 walkthrough on jev-1.16.0 showing Logo Match, spatial --where queries, multimodal Target Image search, and Find All with sound" width="100%">
  </a>
</p>

<p align="center">
  <em><strong><a href="https://www.youtube.com/watch?v=unhH8TvCmc0">Watch the full 2:01 demo on YouTube</a></strong> — live <code>v1.2.1</code> on <code>jev-1.16.0</code>: 1-call logo locks, spatial filtering, Target Image search, and high-recall Find All.</em>
</p>

## Quickstart

Pass your `TYPESAFE_API_KEY` (env var or saved locally in the Search panel → **Run with Jev**) to search any image for **$0.00002** per logo lock on `jev-1.16.0` *(packaged samples, offline local logo matching, and auto-recorded run replays included)*:

- **Windows 1-click:** Download [`typesafe-logo-finder-v1.2.1.zip`](https://github.com/josh-p-dev/jev_logo_finder/releases/tag/v1.2.1), unzip, and double-click `run-windows.bat`, or run:
  ```powershell
  irm https://raw.githubusercontent.com/josh-p-dev/jev_logo_finder/main/install-and-run.ps1 | iex
  ```
- **macOS / Linux 1-liner:**
  ```sh
  curl -fsSL https://raw.githubusercontent.com/josh-p-dev/jev_logo_finder/main/install-and-run.sh | bash
  ```
- **Or run directly via `uvx`:**
  ```sh
  uvx --from git+https://github.com/josh-p-dev/jev_logo_finder typesafe-logo-finder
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

## How It Works

### 1. One Call, `$0.00002`, Zero False Alarms

<p align="center">
  <img src="assets/readme/abstention-proof.svg" alt="Three recorded jev-1.14.0 proofs: Blind Round 2 clears 47/48 unseen boards with 0 false alarms, decoy veto overrules 6/8 forced votes at 0.11, and erasing the predicted box drops confidence 0.85 to 0.04" width="100%">
</p>

Standard detectors return the closest lookalike when a logo is missing. Even when forced choice puts 6 of 8 votes on a decoy, an independent `noul` presence check vetoes it and returns **NO MATCH** (`exit 2`) — clearing **47/48 unseen blind boards with zero false alarms**. Masking out the predicted box drops confidence from 85% to 4%, proving those exact pixels caused the lock.

<p align="center">
  <img src="assets/readme/packing-law.svg" alt="Jev 1.14.0 shared-state packing: reference sent once in state across parallel questions with $0.00 output tokens, hitting 361.1 ms and $0.000040" width="100%">
</p>

Send the reference logo once in Jev's shared `state` and evaluate every candidate in parallel with free output tokens — locking the target in **149 ms for `$0.00002`** on `jev-1.16.0` (`361 ms` / `$0.00004` on the archived `jev-1.14.0` baseline above; `33×` fewer tokens than pure tiling). Locally, a zero-dependency native Rust module (`rust/jev_fast/`) speeds up 4K image preprocessing by up to **77×** and falls back to pure Python automatically if uncompiled.

### 2. Skip the Logo — Search Anything in Plain English (or Target Images)

<p align="center">
  <a href="https://josh-p-dev.github.io/jev_logo_finder/">
    <img src="assets/readme/live-studio-demo.webp" alt="Interactive match grid on the 2560x1595 Toys spread: 9 verified matches with zero false alarms (1 octopus, 8 red-and-white striped people, 0 school buses), tight crops vs context toggle, zoom-in view, and arrow-key navigation" width="100%">
  </a>
</p>

- **Comma-separated queries with counts:** Run `"octopus, people wearing red and white stripes, bright yellow school bus"` on the [2560×1595 toy spread](assets/toys_spread.jpg) → **1 octopus, 8 striped people (including Waldo), and 0 school buses** (zero false alarms). Set **Max Matches (`1–200`)** in the UI or `--max-matches` in the CLI for dense scenes.
- **Scales to 4K crowds & general objects:** Same code, no tweaks on an 8-megapixel Where's Waldo page (`4/4`, including a half-hidden 36×49 Odlaw) and domain-general scenes (`"pie balanced on a finger"`, `"food"`, `"yellow car"`). *(Specific descriptions keep false alarms at zero; vague one-word queries like `"robots"` pull in lookalikes.)*
- **Interactive Hi-DPI viewer (`launch.py`):** Up to 4K (`3840×2160`) Hi-DPI canvas, clickable shortcut pills, floating loupe window controls (`[_]` `[□]` `[×]`), hover/click `[V]` veto & runner-up audit, live elapsed-time speed pill, cursor-anchored wheel zoom & drag pan, persistent local library + saved `TYPESAFE_API_KEY` + auto-recorded run replays, multimodal **Target Image/s** + plain-English queries, `[G]` match grid, `[I]` tight crops vs context, and `RiveR - Solo` + independent UI SFX.

## Math, Benchmarks & Source

- **[Experiment Log (`docs/RESEARCH.md`)](docs/RESEARCH.md)** — Full Blind Round 2 (`47/48`, `0` FA) breakdown & all 14 live benchmark suites.
- **[Ranking & `--where` Rules (`docs/jev/rank.md`)](docs/jev/rank.md)** — One-request ranking, natural-language context filtering & tie-breaking.
- **[Blind Exam (`blind_exam/README.md`)](blind_exam/README.md)** · **[Offline Viewer](https://josh-p-dev.github.io/jev_logo_finder/challenge.html)** — 48-board blind protocol & offline rescoring kit.
- **[Native Rust Engine (`rust/jev_fast/`)](rust/jev_fast/Cargo.toml)** · **[Benchmarks (`scripts/bench_rust.py`)](scripts/bench_rust.py)** — Zero-dep `cdylib` kernels & Python FFI (`jev_finder/jev_fast.py`).
- **[Jev 1.16 Field Guide (`docs/jev/README.md`)](docs/jev/README.md)** — LTSafe model specs, primitives, image limits, packing playbooks & API reference.
- **[ECOC Screening (`jev_finder/ecoc.py`)](jev_finder/ecoc.py)** · [Guide](docs/ecoc-screening.md) — Multi-target error-correcting screening & token packing math.
- **[PR Gate (`jev_finder/jev_gate.py`)](jev_finder/jev_gate.py)** & **[Metacog (`jev_finder/jev_metacog.py`)](jev_finder/jev_metacog.py)** — System One PR auditor ([guide](docs/jev-pr-gate.md)) & router/curator ([guide](docs/metacognitive-jev.md)).

<details>
<summary><strong>Exact Receipts, Rust Benchmarks, Packing Law &amp; Full Repo Map</strong></summary>

### Live `jev-1.16.0` Spot Verification (`$0.021 / 1M` promo through 2026-12-31 UTC · `$0.042 / 1M` std)

- **Auto logo lock (`--mode auto`):** `148.9 ms`, `1 req`, `955 tok` (`$0.000020`), exact `[1176, 599, 21, 30]`, presence **`0.89`** (up from `0.81` on `jev-1.14.0`).
- **Plain-English & multimodal search (`--find` / `--ref`):** Toys green cartoon octopus **`0.96`** (`[232, 904, 94, 133]`), multimodal image+text octopus **`0.96 → 0.05`** (`0.945 exact_match`), image-only octopus **`0.95`** (`[237, 904, 89, 134]`), `"pie balanced on a finger"` **`0.94 → 0.19`** (`1.88 s`, `[924, 273, 62, 27]`), `"food"` **`48/48`** matches, cat **`0.85 → 0.05`**, absent controls **`0` false alarms**.

### Archived `jev-1.14.0` Full Benchmark Receipts (`$0.042 / 1M` input tokens · `$0` output)

| Route / Live Proof | Wall Time | Calls | Tokens (Cost) | Verified Result & Receipt |
| --- | ---: | ---: | ---: | --- |
| **Auto (`--mode auto`)** | `391.5 ms` med (`361.1` T1) | `1` | `955` (`$0.000040`) | `4/4` exact (`noul 0.78` vs `0.02`) · [`auto.json`](example/auto.json) · [`trials.json`](example/trials.json) |
| **Rank (`--mode rank`)** | `366.4 ms` | `1` | `3,385` (`$0.000142`) | Rank `#1` (`noul 0.77`, `2.20 px` stroke) · [`rank.json`](example/rank.json) |
| **Balanced grids (`hybrid`)** | `521.7 ms` med (`415.0` 1×) | `4` | `5,720` (`$0.000240`) | `4/4` exact (`8/8` votes, med `Noul 0.93`) · [`run.json`](example/run.json) · [`trials.json`](example/trials.json) |
| **Jev-only (`--mode pure`)** | `1,083.5 ms` med | `13` | `31,819` (`$0.001336`) | `4/4` hits (`IoU 0.55–0.69`, erase `0.85 → 0.04`) · [`pure.json`](example/pure.json) |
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
- **[`finder.py`](finder.py)** · **[`jev_finder/finder.py`](jev_finder/finder.py)** — Main CLI & search router (`--mode`, `--where`, `--find`, `--ref`, `--all`, `--any-angle`, `--offline`, `--replay`).
- **[`jev_finder/jev.py`](jev_finder/jev.py)** — Pooled multipart `jev-1.16.0` client, image bounds & `<= 32 MiB` validator, `zstd`/`gzip` compression, telemetry.
- **[`jev_finder/fast_cv.py`](jev_finder/fast_cv.py)** · **[`jev_finder/imaging.py`](jev_finder/imaging.py)** — Fast CV shortlisting, Strategy A-72 rotation matching, EXIF & alpha matte loader.
- **[`jev_finder/ranking.py`](jev_finder/ranking.py)** · **[`jev_finder/pyramid.py`](jev_finder/pyramid.py)** · **[`jev_finder/windows.py`](jev_finder/windows.py)** — 1-call ranking + `--where` context crops, 4K/8K tile search + Masked IOR + 4-primitive close-up audit.
- **[`jev_finder/jev_fast.py`](jev_finder/jev_fast.py)** · **[`rust/jev_fast/`](rust/jev_fast/Cargo.toml)** · **[`scripts/bench_rust.py`](scripts/bench_rust.py)** — Zero-dep Rust `cdylib` kernels (`ctypes` FFI, `JEV_DISABLE_RUST=1` pure-Python fallback).

#### Launcher, Packaging & Verification
- **[`launch.py`](launch.py)** · **[`jev_finder/launch.py`](jev_finder/launch.py)** · **[`jev_finder/tui/`](jev_finder/tui/__init__.py)** — Interactive web & terminal viewer (`[G]` match grid, `[I]` tight crops vs context, click-to-zoom, `[←]`/`[→]` match stepping, live SSE streaming, `RiveR - Solo`, Rust Sixel renderer).
- **[`pyproject.toml`](pyproject.toml)** · **[`run-windows.bat`](run-windows.bat)** · **[`install-and-run.ps1`](install-and-run.ps1)** · **[`install-and-run.sh`](install-and-run.sh)** · **[`scripts/build_release_bundle.py`](scripts/build_release_bundle.py)** — 1-click installers, wheel/sdist packaging & release bundler.
- **[`jev_finder/replay.py`](jev_finder/replay.py)** · **[`jev_finder/proof.py`](jev_finder/proof.py)** · **[`example/`](example/trials.json)** · **[`jev_finder/benchmark.py`](jev_finder/benchmark.py)** — Strict-CSP offline `replay.html`, 4-grid `proof.png`, recorded receipts (incl. [`toys_batch.json`](example/toys_batch.json)) & synthetic suites.
- **[`scripts/check_docs.py`](scripts/check_docs.py)** · **[`scripts/check_repo_hygiene.py`](scripts/check_repo_hygiene.py)** · **[`docs/quality-gates.md`](docs/quality-gates.md)** — OpenAPI schema, link & secret hygiene gates.

#### Research Modules & Agent Docs
- **[`blind_exam/`](blind_exam/README.md)** · **[`scripts/blind_predict.py`](scripts/blind_predict.py)** · **[`scripts/blind_compare.py`](scripts/blind_compare.py)** — 48-board blind exam protocol (`protocol.sha256`, Round 1 summaries, Round 2 scorer).
- **[`jev_finder/ecoc.py`](jev_finder/ecoc.py)** · **[`jev_finder/jev_gate.py`](jev_finder/jev_gate.py)** · **[`jev_finder/jev_metacog.py`](jev_finder/jev_metacog.py)** — Standalone offline-verified ECOC screening, PR integrity gate & metacognitive extensions.
- **[`AGENTS.md`](AGENTS.md)** · **[`docs/jev/README.md`](docs/jev/README.md)** — Engineering rules + 11-doc Jev `1.16.0` reference (`openapi.json`, `llms.txt`, `vision-search-playbook.md`).

</details>
