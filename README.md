<p align="center">
  <img src="assets/readme/hero-banner.svg" alt="*typesafe logo finder v1.3.0 — deterministic local CV and Rust jev_fast paired with TypeSafe AI Jev 1.16.0 LTSafe perceptual verification and zero false alarms" width="100%">
</p>

<p align="center">
  <a href="https://github.com/josh-p-dev/jev_logo_finder/actions/workflows/checks.yml"><img src="https://github.com/josh-p-dev/jev_logo_finder/actions/workflows/checks.yml/badge.svg" alt="Offline checks"></a>
  <a href="https://github.com/josh-p-dev/jev_logo_finder/actions/workflows/quality-gates.yml"><img src="https://github.com/josh-p-dev/jev_logo_finder/actions/workflows/quality-gates.yml/badge.svg" alt="Quality gates"></a>
  <a href="https://github.com/josh-p-dev/jev_logo_finder/actions/workflows/rust.yml"><img src="https://github.com/josh-p-dev/jev_logo_finder/actions/workflows/rust.yml/badge.svg" alt="Rust native accelerator"></a>
  <a href="docs/jev/README.md"><img src="https://img.shields.io/badge/model-jev--1.16.0%20LTSafe-00F0FF?style=flat-square&labelColor=06060A" alt="Model jev-1.16.0 LTSafe"></a>
  <a href="https://github.com/josh-p-dev/jev_logo_finder/releases/tag/v1.3.0"><img src="https://img.shields.io/badge/release-v1.3.0-CCFF00?style=flat-square&labelColor=06060A" alt="Release v1.3.0"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MITNC--1.0-FF1E8A?style=flat-square&labelColor=06060A" alt="MIT + NO CLAUDE License (MITNC-1.0)"></a>
</p>

**Judgments from Jev, decisions in code.** TypeSafe Logo Finder locates small logos, spatial `--where` targets, and open-vocabulary objects across dense 1080p–16K boards by pairing deterministic local computer vision and an optional zero-dependency Rust `cdylib` (`rust/jev_fast/`) with narrow, atomic perceptual calls to **[TypeSafe AI's Jev 1.16 LTSafe (`jev-1.16.0`)](https://docs.typesafe.ai/models)**. Every forced-choice or bounding-box call is guarded by companion `noul` abstention, cyclic order-balanced comparative odds, causal mask deletion, or bimodal MAD filtering so absent boards fail closed (`no_match` or `ambiguous`, `exit 2`) rather than guessing.

**[Full Demo Video (2:01)](https://www.youtube.com/watch?v=unhH8TvCmc0)** · **[Live Demo](https://josh-p-dev.github.io/jev_logo_finder/)** · **[Walkthrough](https://josh-p-dev.github.io/jev_logo_finder/walkthrough.html)** · **[Release v1.3.0](https://github.com/josh-p-dev/jev_logo_finder/releases/tag/v1.3.0)** · **[48-Board Blind Exam](https://josh-p-dev.github.io/jev_logo_finder/challenge.html)** · **[Agent Knowledge Graph (`docs/INDEX.md`)](docs/INDEX.md)**

<p align="center">
  <a href="https://www.youtube.com/watch?v=unhH8TvCmc0">
    <img src="assets/readme/full-demo-youtube.jpg" alt="Full Demo Jev Finder (2:01) — live walkthrough on jev-1.16.0 showing Logo Match, spatial --where queries, multimodal Target Image search, and Find All" width="100%">
  </a>
</p>

---

## Quickstart (`v1.3.0`)

Provide `TYPESAFE_API_KEY` via environment variable or save it locally inside the Darkroom Studio (stored with pre-write current-user ACL restrictions on Windows and `0600` permissions on POSIX). Offline local matching and recorded replays work with zero API key.

### Tag-Pinned `v1.3.0` Installers (SHA-256 Verified Before Extraction)

Both installers are pinned to release tag `v1.3.0` and verify `SHA256SUMS.txt` against the downloaded release archive before extracting a single file. Verification fails closed unless `TYPESAFE_LOGO_FINDER_ALLOW_UNVERIFIED_MAIN=1` is explicitly set. *(Release note: `v1.3.0` tag and GitHub Release asset links activate when `v1.3.0` is tagged after PR 4 merges; prior published release is [`v1.2.3`](https://github.com/josh-p-dev/jev_logo_finder/releases/latest), and checkout commands below work immediately.)*

- **Windows PowerShell (`v1.3.0`):**
  ```powershell
  irm https://raw.githubusercontent.com/josh-p-dev/jev_logo_finder/v1.3.0/install-and-run.ps1 | iex
  ```
  *(Or download [`typesafe-logo-finder-v1.3.0.zip`](https://github.com/josh-p-dev/jev_logo_finder/releases/tag/v1.3.0) + `SHA256SUMS.txt`, verify locally, unzip, and run `run-windows.bat`.)*
- **macOS / Linux (`v1.3.0`):**
  ```sh
  curl -fsSL https://raw.githubusercontent.com/josh-p-dev/jev_logo_finder/v1.3.0/install-and-run.sh | bash
  ```
- **Run via `uvx` (pinned tag):**
  ```sh
  uvx --from git+https://github.com/josh-p-dev/jev_logo_finder@v1.3.0 typesafe-logo-finder
  ```

### CLI & Darkroom Studio (Python `3.10+`)

```sh
export TYPESAFE_API_KEY="your_key"

# Localhost '07 Darkroom Studio (loopback Host/Origin, CSRF, strict CSP, NTFS/POSIX key ACL)
python launch.py --web

# Fast Auto logo lock + self-contained offline replay.html (lossless PNG <= 2048 px; < 3 MB Q90+1:1 crops > 2048 px)
python finder.py assets/HZicDELakAAsa1W.jpg assets/typesafeLogo.png --mode auto --replay

# Single-request ranking with natural-language spatial or visual-context filtering
python finder.py assets/HZicDELakAAsa1W.jpg assets/typesafeLogo.png \
  --mode rank --where "the left logo"

# Multi-category open-vocabulary search with Masked IOR + isolated causal deletion
python finder.py assets/toys_spread.jpg \
  --find "octopus, people wearing red and white stripes, bright yellow school bus" \
  --all --replay

# System One PR diff integrity audit (cyclic order-bias verification)
python -m jev_finder.jev_gate --base origin/main --live --verify-order
```

---

## Architecture — Judgments from Jev, Decisions in Code

<p align="center">
  <img src="assets/readme/architecture-pipeline.svg" alt="4-stage optical verification pipeline: Stage 1 Local CV and Rust jev_fast, Stage 2 Shared-State noul Screening, Stage 3 Cyclic Tier-2A choice and Isolated Causal Mask Deletion, Stage 4 6-State VerificationRecord and Darkroom Studio, with fail-closed veto shunt exiting with code 2" width="100%">
</p>

All coordinate math, tiling, proposal caching, thresholding, budget enforcement, and replay serialization stay deterministic in Python and Rust. Jev receives only narrow perceptual questions over images validated against the `jev-1.16.0` contract (`TypeSafe-Danger-Zone-Images: true`, `multipart/form-data`, still PNG or baseline JPEG, `280–1568 px` per side, `78,400–2,458,624` total pixels, EXIF-transposed upright, `<= 32 MiB` body/processed/expanded).

1. **Stage 1 — Local CV & Native Rust (`jev_finder/imaging.py`, `jev_finder/fast_cv.py`, `rust/jev_fast/`):**
   - `imaging.py:decode_image_bytes` normalizes EXIF orientation, alpha compositing, and Unicode file paths once at ingest.
   - `fast_cv.py` runs full-resolution `CV_32S` connected-component labeling (avoiding `CV_16U`'s 65,535-component overflow on 8K/16K boards), phase-invariant `8x8` area prescreening (continuous bilinear `cv.integral` — `CV_32S` when `ink.size * 255 < 2e9`, promoting to `CV_64F` up to `45 MP` / 8K — switching to per-box `cv.resize` on `uint8` ink above `45 MP` on 16K), a 4-direction spatial coherence gate, and race-safe SHA-256 `AutoProposalCache` single-flight deduplication (`finder.py`).
   - Optional zero-dependency Rust `cdylib` (`rust/jev_fast/`, loaded via stdlib `ctypes` in [`jev_finder/jev_fast.py`](jev_finder/jev_fast.py); disable anytime with `JEV_DISABLE_RUST=1` for pure-Python fallback) provides exact `[f32; 256]` BGR projection LUTs (`0 / 41.6M` mismatches vs OpenCV `cvRound`), alignment-guarded `jev_nms_xywh_f64`, and exact `O(N)` Felzenszwalb-Huttenlocher 2D EDT Hausdorff stroke distance (`jev_hausdorff_l2_masks`).
2. **Stage 2 — Shared-State `noul` Screening (`jev_finder/jev.py`, `jev_finder/pyramid.py`, `jev_finder/ranking.py`):**
   - Tile-first Wave-0 screening evaluates multiple query categories over each shared tile image once (**`3.0x`** fewer uploads vs per-category pyramid sweeps on the 3-category Toys benchmark).
   - Output tokens on System One are billed at **`$0.00`**, so packing parallel `noul` / `choice` / `score` / `box` questions over one shared `state` amortizes image input tokens.
3. **Stage 3 — Cyclic Tier-2A Comparative `choice` & Causal Mask Deletion:**
   - When single-pass ranking is close or ambiguous on dense boards, `ranking.py:comparative_verify` runs cyclic order-permuted comparative `choice` passes with an explicit `"none"` option, accepting only when `p_best / p_none`, margin over second place, exact-match probability, grade mean, and (when grade `probabilities` are returned) MAD confidence all clear thresholds.
   - Causal mask deletion uses two specialized paths: `--mode pure` (`pyramid.py:verify()`) masks candidates with black (`0`, requiring drop `>= 0.25`), while open-vocabulary `--find` (`pyramid.py:verify_query()`) masks peer siblings and covers the target with neutral gray (`128`, standard drop `>= 0.35`, with corroborated `>= 0.28` and strong causal/identity paths; see [`docs/VERIFICATION.md`](docs/VERIFICATION.md)) over isolated shared-state crops, cutting verification input tokens **`2.02x`** vs the `v1.2.3` verification layout.
   - `pyramid.py:SearchBudget` guards logical `ask()` request counts atomically before dispatch (HTTP retries share a logical call while counting toward future budget admissions, and concurrent in-flight responses accumulate tokens post-response) and cooperative `cancel_event` (`jev.py:SearchCancelledError`) checks cancellation before waves, retries, fallbacks, and queued dispatches.
4. **Stage 4 — Unified 6-State `VerificationRecord`, Verifiable Replays & Darkroom Studio:**
   - Every CLI, TUI, Studio, and replay consumer maps solver results through `jev_finder/evidence.py:VerificationRecord` into one of 6 canonical states.
   - [`jev_finder/replay.py`](jev_finder/replay.py) produces self-contained `replay.html` artifacts with recomputed `board_sha256` integrity checks, strict SHA-256 `style-src`/`script-src` CSP hashes, and zero-hit cross-category isolation: for standard `> 2048 px` (4K/8K) reports it targets a compact **`< 3 MB`** HTML budget (`<= 3840 px` `Q >= 90` overview + bounded native `1:1` primary crops, shrinking overview/reference/secondary crops to fit), while smaller `<= 2048 px` boards embed lossless PNG.
   - Localhost Studio ([`launch.py`](launch.py) `--web`, [`jev_finder/tui/web_preview.py`](jev_finder/tui/web_preview.py), [`jev_finder/tui/hunt_runner.py`](jev_finder/tui/hunt_runner.py), [`jev_finder/tui/library_store.py`](jev_finder/tui/library_store.py)) enforces loopback `Host`/`Origin` checks, split-sentinel `X-Jev-CSRF`, `STUDIO_CSP`, newest-request-wins monotonic generation ordering, and pre-write Windows NTFS `icacls` current-user ACLs on `saved_api_key.txt`.

> **Packaging Boundaries (`v1.3.0` release):** Candidate windowing, CCL, integral prescreening, and shortlisting live together in [`jev_finder/fast_cv.py`](jev_finder/fast_cv.py). [`jev_finder/jev_gate.py`](jev_finder/jev_gate.py) ships inside the default wheel (`python -m jev_finder.jev_gate --live --verify-order`). [`jev_finder/ecoc.py`](jev_finder/ecoc.py) and [`jev_finder/jev_metacog.py`](jev_finder/jev_metacog.py) remain in git with offline unit tests as unwired research modules excluded from the default `v1.3.0` wheel and sdist.

---

## Epistemic Calibration & Verification Contract

<p align="center">
  <img src="assets/readme/epistemic-calibration.svg" alt="Three-panel epistemic calibration instrument: Panel A shows verified 8K comparative p_best/p_none 2.09x to 3.27x across 4 warm shifts (3.46x cold) and Toys --find isolated causal drop 0.97 to 0.07 versus erased 8K Tier-2A veto at 1.08x; Panel B contrasts unimodal score distribution passing MAD confidence 0.86 against bimodal split-pole distribution vetoed at 0.00; Panel C diagrams the shared-state packing law and SearchBudget guards" width="100%">
</p>

### Canonical 6-State Epistemic Contract (`jev_finder/evidence.py:VerificationRecord`)

| Canonical State | Exit Code (CLI) | Meaning & Contract Rule |
|---|---:|---|
| `verified` | `0` | Target located **and** backed by a valid hit (`box_xywh` / verified match) that cleared presence, comparative, or causal gates. Bare `status="found"` without a hit never promotes to `verified`. |
| `proposal` | `0` | Offline local CV shortlist only (`--offline`); no Jev perceptual verification occurred and no causal/presence proof is fabricated. |
| `ambiguous` | `2` | Multiple competing candidates or tied spatial/comparative evidence failed margin separation; system refuses to pick arbitrarily. |
| `no_match` | `2` | Target absent or vetoed by companion `noul`, Tier-2A `"none"` odds (`p_best / p_none`), causal deletion, or MAD score gate. |
| `partial` | `0` / `2` | Atomic `SearchBudget` or subdivision cap fired (`truncated=True` at top level or inside any `categories[*]` entry) with explicit `stop_reason`. |
| `failed` | `1` | Transport, validation, image-bounds, or runtime error; never mislabeled as `no_match`. |

### Five Verification Mechanisms

1. **Companion `noul` Presence Gate:** Forced-choice `choice` and `box` always emit an answer even on blank or erased boards. Pairing every selection with an independent `noul` check enforces abstention when target presence drops below threshold.
2. **Order-Balanced Cyclic Tier-2A `choice`:** Permutes candidate ordering across passes and compares `p_best` against an explicit `"none"` choice (`ranking.py:COMPARATIVE_MIN_NONE_RATIO = 1.5`). On 8K live runs, present boards score `2.09x–3.27x` across the 4 warm shifts (`3.46x` on the cold `(0,0)` repeat), while an erased 8K control is vetoed at `1.08x` (`no_match`, `exit 2`; production Auto abstains as `ambiguous`, `exit 2`).
3. **Isolated Neighbor-Safe Causal Mask Deletion:** Measures `show → hide` inside a local context crop (`0.97 → 0.07`, `Δ -0.90`, `2.02x` fewer tokens on [`assets/toys_spread.jpg`](assets/toys_spread.jpg)). Rank-only checks never fabricate `hidden` or `causal_drop` values (`null` unless an actual mask intervention ran).
4. **MAD Bimodal `score` Veto (`jev_finder/jev.py:score_mad_confidence`):** Computes `max(0, 1 - sum(p_i * |i - mode|) / MAD_unif)` with conservative tie-breaking. A split-pole distribution `[0.45, 0.03, 0.04, 0.48]` has `E[score] = 1.55 / 3` and `mode = 3` (which fools naive mean/mode cutoffs) yet evaluates to `score_mad_confidence = 0.00` and is rejected, whereas unimodal `[0.00, 0.02, 0.10, 0.88]` passes cleanly at `0.86`.
5. **Shared-State Packing Law & Atomic `SearchBudget`:** When evaluating `T` candidate crops with `Q` parallel questions per crop, `T` concurrent shared-`state` requests consume fewer visual input tokens than packing every image into one monolithic call whenever:

$$(T - 1) \cdot V_{\text{ref}} < T \cdot (Q - 1) \cdot V_p$$

Input token pricing (`jev_finder/jev.py:price_per_1m_input_tokens`, `estimate_cost_usd`) uses **`$0.021 / 1M`** promotional pricing for `jev-1.16.0` through **`2026-12-31 UTC`**, switching automatically to the **`$0.042 / 1M`** standard rate on **`2027-01-01 UTC`**. Output tokens remain **`$0.00`**.

---

## Verified `v1.3.0` (`jev-1.16.0`) Live Receipts

Live measurements recorded on **`jev-1.16.0` LTSafe** with native Rust `jev_fast.dll` (`ABI v1`, 8 OpenCV threads, commit `9866b2e`, 2026-12-18, `$0.021 / 1M` promo rate; multiply costs by `2.0x` for post-2026 `$0.042 / 1M` standard pricing), alongside PR `#131` 16K/Rust parity and PR 3 replay receipts:

| Benchmark / Capability | Board Size | Wall Time | Calls | Input Tokens (Promo Cost) | Verified Receipt & Scope |
|---|---:|---:|---:|---:|---|
| **8K Phase-Invariance (`Find-Jev-1.png`, 4 shifts, Auto + Tier-2A)** | `8192×4608` | `474.7 ms` warm med (`371.1–929.6` warm; `1,111.2` cold) | `3` | `7,601` (`$0.000160`) | **`4/4` exact `IoU = 1.000`** (`local_ms 17.9–19.4 ms` warm), `p_best / p_none = 2.09x–3.27x` warm (`3.46x` cold), `min_mad_conf 0.60–0.65` |
| **16K Phase-Invariance (4 shifts, local shortlist)** | `16K` | local shortlist | `0` | `0` | **`4/4` shortlist `#1`** across all `(dx, dy)` shifts via full-res `CV_32S` CCL + per-box `cv.resize` prescreen (`> 45 MP`, PR `#131`) |
| **8K Absent Control (erased target logo)** | `8192×4608` | `837.9 ms` Auto / `1,027.3 ms` Tier-2A | `1` / `3` | `3,385` (`$0.000071`) / `7,601` (`$0.000160`) | **`0` false alarms** — Auto abstains (`ambiguous_rank` → `ambiguous`, `exit 2`); direct Tier-2A vetoes at **`1.08x`** (`margin_vs_none 0.03` → `no_match`, `exit 2`) |
| **Hero Board (`--mode auto`)** | `1671×941` | `145.0 ms` warm (`188.9` cold) | `1` | `955` (`$0.000020`) | **`IoU = 1.000`** (`[1176, 599, 21, 30]`), `presence 0.89`, `clear_pair`, `1.1 ms` warm local |
| **Hero Board (`--mode rank` & `--where`)** | `1671×941` | `372.1 ms` rank / `511.1 ms` `--where` | `1` | `3,385` (`$0.000071`) / `8,568` (`$0.000180`) | **`IoU = 1.000`** (`presence 0.90`, stroke `2.24 px`); `"bottom right quadrant"` locked, `"near the middle"` & `"top left corner"` `0` FA |
| **Hero Board (`--mode pure`)** | `1671×941` | `737.4 ms` | `13` | `31,819` (`$0.000668`) | `IoU = 0.715`, causal erase **`0.91 → 0.03`** (`Δ -0.88`) |
| **Isolated Causal Mask Packing (`toys_spread.jpg`, octopus)** | `2560×1595` | `172.7 ms` | `2` | `2,904` vs `5,854` (`$0.000061`) | **`2.02x` input-token cut**, `show 0.97 → hide 0.07` (`Δ -0.90`), `exact_match 0.98`, `MAD conf 0.51` |
| **Tile-First Wave-0 Screening (3 categories × 28 tiles)** | `2560×1595` | `545.4 ms` | `28` vs `84` | `36,736` (`$0.000771`) | **`3.0x` upload reduction**; peaks: octopus `0.97`, striped `0.98`, absent bus `0.15` (`0` FA in full `--all` batch, peak `0.11`, explicit `truncated: true / subdivision_cap` on crowded stripes) |
| **Rust `jev_fast` Exact Parity & Compact 4K/8K Replays** | `8K` / `41.6M` px | offline | `0` | `0` | **`0 / 41.6M`** LUT pixel mismatches vs OpenCV `cvRound` (PR `#131`); high-entropy 8K (`> 2048 px`) `replay.html` **`< 3.0 MB`** with `Q >= 90` DQT + exact `1:1` primary crop + recomputed SHA-256 CSP (PR 3; `<= 2048 px` boards stay lossless PNG) |

<details>
<summary><strong>Archived <code>jev-1.14.0</code> Blind Round 2 (47/48, 0 FA), Zero-API Local Checks &amp; Source Map</strong></summary>

### Archived `jev-1.14.0` Blind Round 2 &amp; Historical Baseline (`$0.042 / 1M` input tokens · `$0` output)

> **Scope & Provenance:** Blind Round 2's 144 live queries (`47/48` boards, `95/96` present, `48/48` absent, `0` false alarms, `$0.02047` total) ran on `jev-1.14.0` against frozen solver snapshot `e34a049` ([reproduce offline](blind_exam/README.md#reproduce-round-2)). Full historical experiment logs live in [`docs/RESEARCH.md`](docs/RESEARCH.md).

| Archived `jev-1.14.0` Route | Wall Time | Calls | Tokens (Std Cost) | Recorded Receipt |
|---|---:|---:|---:|---|
| **Blind Round 2 (`--mode rank`, 48 boards)** | 144 queries | `144` | `$0.02047` total | **`47/48`** (`95/96` present, `48/48` absent, `0` FA) · [`blind_exam/README.md`](blind_exam/README.md) |
| **Auto (`--mode auto`, Hero)** | `391.5 ms` med (`361.1` T1) | `1` | `955` (`$0.000040`) | `4/4` exact (`noul 0.78` vs `0.02`) · [`example/auto.json`](example/auto.json) · [`example/trials.json`](example/trials.json) |
| **Rank (`--mode rank`, Hero)** | `366.4 ms` | `1` | `3,385` (`$0.000142`) | Rank `#1` (`noul 0.77`, `2.20 px` stroke) · [`example/rank.json`](example/rank.json) |
| **Balanced 2×2 grids (`hybrid`, Hero)** | `521.7 ms` med | `4` | `5,720` (`$0.000240`) | `4/4` exact (`8/8` votes, med `noul 0.93`) · [`example/run.json`](example/run.json) |
| **Jev-only (`--mode pure`, Hero)** | `1,083.5 ms` med | `13` | `31,819` (`$0.001336`) | `4/4` hits (`IoU 0.55–0.69`, erase `0.85 → 0.04`) · [`example/pure.json`](example/pure.json) |
| **Absent control (`hybrid`, Hero)** | `472.6 ms` | `4` | `5,720` (`$0.000240`) | `6/8` decoy votes vetoed by `noul 0.11` (`exit 2`) · [`example/absent.json`](example/absent.json) |
| **Multi-cat Toys (`2560×1595`)** | `19.88 s` | `887` | `2,845,969` (`$0.119531`) | `9/9` zero-FP (`octopus: 1`, `striped: 8`, `bus: 0`) · [`example/toys_batch.json`](example/toys_batch.json) |

### Verify Locally (Zero API Key)

```sh
# Offline receipt replay & 4-grid proof rendering
python -m jev_finder.replay assets/HZicDELakAAsa1W.jpg \
  assets/typesafeLogo.png example/pure.json replay.html
python -m jev_finder.proof assets/HZicDELakAAsa1W.jpg \
  assets/typesafeLogo.png example/run.json proof.png

# Full offline CI parity (lint, docs/OpenAPI, secret hygiene, unit + blind tests)
ruff check .
python scripts/check_docs.py
python scripts/check_repo_hygiene.py
python -m unittest discover -s tests -v
python -m unittest discover -s blind_exam -p "test_*.py" -v
python finder.py assets/HZicDELakAAsa1W.jpg assets/typesafeLogo.png --offline --replay

# Native Rust cdylib tests & benchmark (optional; pure Python fallback is automatic)
cargo fmt --manifest-path rust/jev_fast/Cargo.toml --check
cargo test --manifest-path rust/jev_fast/Cargo.toml
cargo build --release --manifest-path rust/jev_fast/Cargo.toml
python scripts/bench_rust.py
```

### Source Map

- **Core Solver & Native Rust:** [`finder.py`](finder.py) · [`jev_finder/finder.py`](jev_finder/finder.py) · [`jev_finder/imaging.py`](jev_finder/imaging.py) · [`jev_finder/fast_cv.py`](jev_finder/fast_cv.py) · [`jev_finder/ranking.py`](jev_finder/ranking.py) · [`jev_finder/pyramid.py`](jev_finder/pyramid.py) · [`jev_finder/jev.py`](jev_finder/jev.py) · [`jev_finder/jev_fast.py`](jev_finder/jev_fast.py) · [`rust/jev_fast/Cargo.toml`](rust/jev_fast/Cargo.toml) · [`scripts/bench_rust.py`](scripts/bench_rust.py)
- **Epistemic Evidence, Replays & Darkroom Studio:** [`jev_finder/evidence.py`](jev_finder/evidence.py) · [`jev_finder/replay.py`](jev_finder/replay.py) · [`jev_finder/proof.py`](jev_finder/proof.py) · [`launch.py`](launch.py) · [`jev_finder/tui/web_preview.py`](jev_finder/tui/web_preview.py) · [`jev_finder/tui/hunt_codec.py`](jev_finder/tui/hunt_codec.py) · [`jev_finder/tui/hunt_runner.py`](jev_finder/tui/hunt_runner.py) · [`jev_finder/tui/library_store.py`](jev_finder/tui/library_store.py) · [`jev_finder/tui/static/studio.js`](jev_finder/tui/static/studio.js)
- **Packaging, CI & Gates:** [`pyproject.toml`](pyproject.toml) · [`install-and-run.ps1`](install-and-run.ps1) · [`install-and-run.sh`](install-and-run.sh) · [`scripts/build_release_bundle.py`](scripts/build_release_bundle.py) · [`jev_finder/jev_gate.py`](jev_finder/jev_gate.py) · [`scripts/check_docs.py`](scripts/check_docs.py) · [`scripts/check_repo_hygiene.py`](scripts/check_repo_hygiene.py)
- **Research Modules (git-only, excluded from wheel) & Blind Exam:** [`jev_finder/ecoc.py`](jev_finder/ecoc.py) · [`jev_finder/jev_metacog.py`](jev_finder/jev_metacog.py) · [`blind_exam/README.md`](blind_exam/README.md)

</details>

---

## Agent-Native Obsidian Knowledge Graph (`docs/INDEX.md`)

All engineering documentation is organized as a bidirectional, Obsidian-compatible Markdown knowledge graph with YAML frontmatter (`code_anchors`, `related`, `verified_by`) so both engineers and autonomous agent swarms load only the single spoke relevant to the subsystem they are modifying.

| Knowledge Node | Scope & Primary Use | Key Code Anchors |
|---|---|---|
| **[`docs/INDEX.md`](docs/INDEX.md)** | Master Knowledge Graph Hub, Mermaid topology, progressive-disclosure *"Read X Before Touching Y"* router, and Honesty Ladder ledger | All core runtime & Studio entry points |
| **[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)** | End-to-end dataflow, TypeSafe `jev-1.16.0` image/API contract, module ownership, and wheel packaging boundaries | `imaging.py`, `finder.py`, `fast_cv.py`, `jev.py`, `pyproject.toml` |
| **[`docs/VERIFICATION.md`](docs/VERIFICATION.md)** | 6-state `VerificationRecord` state machine, companion `noul`, cyclic Tier-2A, isolated causal deletion, MAD bimodal gate, and atomic `SearchBudget` | `evidence.py`, `ranking.py`, `pyramid.py`, `jev.py` |
| **[`docs/PERFORMANCE.md`](docs/PERFORMANCE.md)** | 8K/16K `CV_32S` CCL & continuous bilinear `CV_64F` integral math, Rust `jev_fast` C ABI parity, and the **Falsified-Approach Graveyard** | `fast_cv.py`, `jev_fast.py`, `rust/jev_fast/src/*` |
| **[`docs/STUDIO_AND_REPLAYS.md`](docs/STUDIO_AND_REPLAYS.md)** | Darkroom Studio security (`Host`/`Origin`, CSRF, `STUDIO_CSP`, Windows pre-write NTFS `icacls` ACL), newest-request-wins concurrency, and verifiable replays (`< 3 MB` `> 2048 px`) | `replay.py`, `tui/web_preview.py`, `tui/hunt_runner.py`, `tui/library_store.py` |
| **[`docs/SWARM_PLAYBOOK.md`](docs/SWARM_PLAYBOOK.md)** | Multi-level `L0 → L1 → L2` `/swarm` execution, Windows worktree & DLL lock gotchas, Astra red-team audits, and CI rules | [`AGENTS.md`](AGENTS.md), `.github/workflows/*` |
| **[`docs/ROADMAP.md`](docs/ROADMAP.md)** | Shipped `v1.3.0` baseline vs. `v2.0.0` Frontier (Epic `#130`: `#141`, `#142`, `#143`) with explicit falsification entry bars | Planned `v2.0.0` proposals |

### Reference Vaults & Historical Experiment Logs

- **[Jev `1.16.0` Field Guide (`docs/jev/README.md`)](docs/jev/README.md)** — Official LTSafe specs, primitives (`noul`, `choice`, `score`, `box`), OpenAPI schema (`docs/jev/openapi.json`), image limits, [`rank.md`](docs/jev/rank.md), and packing playbooks.
- **[System One PR Gate (`docs/jev-pr-gate.md`)](docs/jev-pr-gate.md)** · **[Quality Gates (`docs/quality-gates.md`)](docs/quality-gates.md)** — Diff-integrity auditing (`--verify-order`), OpenAPI validation, link verification, and secret hygiene.
- **[Experiment Log (`docs/RESEARCH.md`)](docs/RESEARCH.md)** · **[ECOC Screening (`docs/ecoc-screening.md`)](docs/ecoc-screening.md)** · **[Metacognitive Jev (`docs/metacognitive-jev.md`)](docs/metacognitive-jev.md)** — Archived `jev-1.14.0` Blind Round 2 results and git-only research designs.
