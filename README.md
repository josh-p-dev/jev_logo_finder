<p align="center">
  <img src="assets/readme/hero-banner.svg" alt="*typesafe logo finder — 1-request Jev 1.14.0 visual logo search and zero-hallucination abstention" width="100%">
</p>

<p align="center">
  <a href="https://github.com/josh-p-dev/jev_logo_finder/actions/workflows/checks.yml"><img src="https://github.com/josh-p-dev/jev_logo_finder/actions/workflows/checks.yml/badge.svg" alt="Offline checks"></a>
  <a href="https://github.com/josh-p-dev/jev_logo_finder/actions/workflows/quality-gates.yml"><img src="https://github.com/josh-p-dev/jev_logo_finder/actions/workflows/quality-gates.yml/badge.svg" alt="Quality gates"></a>
  <a href="docs/jev/README.md"><img src="https://img.shields.io/badge/model-jev--1.14.0-FF1E8A?style=flat-square&labelColor=070812" alt="jev-1.14.0"></a>
  <a href="example/auto.json"><img src="https://img.shields.io/badge/fast%20path-1%20request%20%C2%B7%20361.1%20ms-00F0FF?style=flat-square&labelColor=070812" alt="1 Request · 361.1 ms"></a>
  <a href="RESEARCH.md#blind-round-2"><img src="https://img.shields.io/badge/blind%20R2-47%2F48%20(0%20FA)-B8FF00?style=flat-square&labelColor=070812" alt="47/48 Blind R2"></a>
</p>

**Spot a microscopic `21 × 30 px` logo buried inside a `1,671 × 941 px` sea of lookalikes — or skip the logo image completely and find *anything* from plain English — in under half a second without hallucinating when it isn't there.**

Powered by [TypeSafe AI’s Jev (`jev-1.14.0`)](https://docs.typesafe.ai/images): fast local CV does the grunt work, and Jev brings the actual eyesight — instant **1-request** candidate locking (`$0.000040`), natural-language `--where` tie-breaking, reference-free `--find` ("Where's Waldo" mode), and hard **NO MATCH** vibe checks when the target is gone.

**[Download & Run (v1.0.0)](https://github.com/josh-p-dev/jev_logo_finder/releases/tag/v1.0.0)** · **[Interactive Walkthrough](https://josh-p-dev.github.io/jev_logo_finder/nightmix.html)** · **[Live Explorer](https://josh-p-dev.github.io/jev_logo_finder/)** · **[Same-Pixels `--where` Demo](https://josh-p-dev.github.io/jev_logo_finder/intent.html)** · **[Blind Exam Viewer](https://josh-p-dev.github.io/jev_logo_finder/challenge.html)**

<p align="center">
  <a href="https://josh-p-dev.github.io/jev_logo_finder/nightmix.html">
    <img src="assets/readme/live-demo.gif" alt="4-step animated hunt on the 1671x941 puzzle: local scan (1,486 to 12), 1 shared-state Jev call, 77% vs 6% target lock, and 11% decoy veto" width="100%">
  </a>
</p>

<p align="center">
  <em>Recorded live receipts in motion: fast shortlist → 1 shared-state Jev call → 77% vs 6% instant lock → 11% clean NO MATCH veto (click to open the interactive walkthrough).</em>
</p>

<p align="center"><img src="assets/readme/divider-rail.svg" alt="" width="100%"></p>

## Try It in 10 Seconds (Zero API Key to Watch, Drop Any Image to Run Live)

Fire up the **60 FPS GPU launcher** (`launch.py`) with zero API key to play through every recorded receipt with real `RiveR - Solo` audio (`[M]` mute), crisp `30 FPS` Sixel or auto-opened browser canvas (zero unreadable Braille mush), and `[L]` drag-and-drop / `[P]` file picker to hunt on **any image you throw at it**.

- **Windows 1-click:** Grab [`typesafe-logo-finder-v1.0.0.zip`](https://github.com/josh-p-dev/jev_logo_finder/releases/tag/v1.0.0) and double-click `run-windows.bat`, or run in PowerShell:
  ```powershell
  irm https://raw.githubusercontent.com/josh-p-dev/jev_logo_finder/main/install-and-run.ps1 | iex
  ```
- **macOS / Linux 1-liner:**
  ```sh
  curl -fsSL https://raw.githubusercontent.com/josh-p-dev/jev_logo_finder/main/install-and-run.sh | bash
  ```

### Direct CLI (`Python 3.10+`)

No key needed for `launch.py`, `--offline`, or offline `replay.py`. For live runs on new images, set `TYPESAFE_API_KEY` (or hit `[L]` inside `launch.py`; live runs send crops/tiles to `https://api.typesafe.ai/v1/systemone`, `jev-1.14.0`):

```sh
python -m pip install -r requirements.txt

# 1. Zero-key 60 FPS walkthrough (+ [L] drag-and-drop / [P] picker)
python launch.py

# 2. Zero-key offline receipt replay (toggle Hide region: 0.85 -> 0.04)
python replay.py assets/HZicDELakAAsa1W.jpg assets/typesafeLogo.png \
  example/pure.json replay.html

# 3. Reference-free --find ("Where's Waldo" mode — NO logo image needed!)
python finder.py scene.jpg \
  --find "tiny person in a red-and-white striped shirt and red knit beanie" \
  --replay

# 4. Any scene + logo + plain-English --where context filter (1 call!)
python finder.py scene.jpg logo.png \
  --mode rank --where "inside the dark header banner" --replay

# 5. Fast 1-request adaptive lock on the hero puzzle ($0.000040)
python finder.py assets/HZicDELakAAsa1W.jpg assets/typesafeLogo.png \
  --mode auto --replay
```

- **Exit codes & outputs:** Zero-based `[x, y, w, h]` boxes with automatic EXIF + alpha handling (`imaging.py`). Exits **`0`** on a verified hit, **`2`** on clean **NO MATCH** (`box_xywh: null`), and **`1`** on real input/API errors (never quietly faked as `"absent"`). Add `--json PATH` for full receipts, `--any-angle` for rotated marks, or `--offline` for zero-API local proposals.

<p align="center"><img src="assets/readme/divider-rail.svg" alt="" width="100%"></p>

## Why Jev 1.14 Is Built Different

### 1. Refuses to Hallucinate (Zero-False-Alarm Vibe Check + Erase Proof)

<p align="center">
  <img src="assets/readme/abstention-proof.svg" alt="Three recorded jev-1.14.0 proofs: Blind Round 2 clears 47/48 unseen boards with 0 false alarms, absent decoy veto overrules 6/8 forced votes with companion noul 0.11, and causal erase drops 0.85 to 0.04" width="100%">
</p>

Classical detectors panic when the target isn't there — they crank out a confident guess on the closest lookalike anyway. Jev refuses to fake it:

- **47/48 unseen boards · 144 live queries · `0` false alarms:** On [Blind Round 2](https://github.com/josh-p-dev/jev_logo_finder/issues/20#issuecomment-7721375647) (`$0.02047` total, 1 request/query), `--mode rank` cleared **`47/48` boards** (`95/96` present hits, `48/48` absent rejections) — smoking local wide NCC (`26/48`, **`+21` boards, `0` regressions**) and local top-3 + strokes (`31/48`, **`+16` boards** purely from Jev reordering). *(Full-pool stroke math only hits `48/48` on clean single-copy synthetic boards with zero instructions; it epic-fails on `--where` instructions, identical duplicates, and real-world ambiguity — [compare all 4 methods](RESEARCH.md#blind-round-2).)*
- **Decoy veto (`example/absent.json`):** Erase the logo and forced-choice localization still dumps **6 of 8** votes onto decoy `#1` — Jev's companion `noul` craters to **`0.11`** and cleanly aborts (`box_xywh: null`, `exit 2`).
- **Causal erase proof (`example/pure.json`):** Paint over *only* the predicted `20 × 26 px` box (`show` vs `hide`) and Jev's presence score collapses **`0.85 → 0.04`** (`Δ -0.81`). If erasing the guess doesn't kill the score, we don't ship the guess.

### 2. No Logo Image? Just Type Plain English (`--find` "Where's Waldo" Mode)

Skip the reference PNG completely. Pass `--find "<what you want>"` and Jev runs a **3-wave native-resolution search** — up to `36` overlapping tiles at crisp `1:1` detail (built-in **4K/8K scale hardening** so `30 px` characters never turn to soup), zoom-refines the top hits, and runs the causal erase check (`show` vs `hide`) before locking on:

| Live `--find` Scene | Plain-English Query | Outcome | Causal Erase Check | Time / Cost |
| --- | --- | --- | --- | ---: |
| **Hero Puzzle** (`1671×941`, zero ref PNG!) | *"interlocking 3D isometric hexagon cube outline logo..."* | **LOCKED** `[1176, 595, 18, 34]` (**GT IoU `0.7692`**) | **`0.89 → 0.07`** (`drop 0.82`) | `734.2 ms` · `$0.001319` |
| **120+ Person Waldo Plaza** (`1248×832`) | *"tiny person wearing a red-and-white striped shirt and red knit beanie"* | **LOCKED** `[906, 481, 40, 76]` (`support=4`) | **`0.75 → 0.06`** (`drop 0.69`) | `542.9 ms` · `$0.000956` |
| **Waldo Plaza (Absent Control)** | *"a bright yellow school bus parked in the middle"* | **NO MATCH** (`exit 2`, `no_coarse_match`) | `peak_visible = 0.07` | `409.0 ms` · `$0.000566` |

*(Unmodified live `jev-1.14.0` receipts from [PR #40](https://github.com/josh-p-dev/jev_logo_finder/pull/40): `40` total requests, `0` retries, `$0.002841` combined spend.)*

### 3. Same Pixels? Plain English Breaks the Tie (`--where` in 1 Call)

Paste two **pixel-identical** copies of the logo side-by-side (`3,342 × 941 px`) — both have identical **`2.20 px`** stroke error, so pixel math is lowkey helpless. Add `--mode rank --where "..."` and Jev scores tight stroke crops, wide board-aspect visual-context crops, and location gates **all in one single HTTP call**:

- `--where "only the left copy"` ([`left.json`](example/left.json)): visual tie **`0.81` vs `0.81`** → location **`0.58` vs `0.05`** → locks `(1186, 614)` in **`386.7 ms`** (`3,521` tok).
- `--where "in the right half of the board"` ([`right.json`](example/right.json)): visual `0.83` vs `0.85` → location **`0.03` vs `0.84`** → flips cleanly to `(2857, 614)` in **`411.8 ms`** (`3,524` tok).
- Works on open scenes too (`--where "inside the dark header banner"`) via Bayesian joint ranking `P(visual) × P(eligible)` — **[click around the live Same-Pixels `--where` demo](https://josh-p-dev.github.io/jev_logo_finder/intent.html)** or read [`docs/jev/rank.md`](docs/jev/rank.md).

### 4. One Call, `$0.000040` (The Shared-State Trick)

<p align="center">
  <img src="assets/readme/packing-law.svg" alt="Jev 1.14.0 shared-state packing signal flow: reference encoded once in state across parallel noul fan-out with $0.00 output tokens" width="100%">
</p>

Normally, checking 12 crops means re-sending the reference logo 12 times. With Jev `1.14.0`, we drop the reference **once** into shared `state` — Jev encodes it once, charges **`$0.00` for output tokens**, and evaluates every candidate + `--where` check in parallel inside **one request** ([`docs/jev/images-and-box.md`](docs/jev/images-and-box.md)):

- **`--mode auto` (2-crop fast lock):** **`1` request · `361.1 ms`** single ([`auto.json`](example/auto.json)) / **`391.5 ms`** 4-trial median ([`trials.json`](example/trials.json)) · **`955` input tokens (`$0.000040`)** · **`4/4` exact** (`noul 0.78` vs `0.02`) — **`6.0×` fewer tokens** than 4-grid `hybrid` (`5,720` tok) and **`33.3×` fewer tokens & `2.8×` faster median** than 13-call Zero-CV `pure` (`31,819` tok, `1,083.6 ms` med).
- **`--mode rank` (12-crop pool + stroke check):** `1,486` proposals → `12` crops → **`1` request · `366.4 ms`** ([`rank.json`](example/rank.json)) · **`3,385` tokens (`$0.000142`)** · Rank `#1` (`noul 0.77` vs `0.06`), **`2.20 px`** stroke error.

<p align="center">
  <img src="assets/readme/target-loupe.png" alt="Recorded 1-request jev-1.14.0 rank localization on the 1671x941 puzzle: target locked at [1176, 599, 21, 30] with 0.77 Noul and 2.20 px stroke error in 366.4 ms" width="100%">
</p>

<details>
<summary><strong>PhD Deep-Dive:</strong> Shared-State Packing Law Formula &amp; System Architecture Flowchart</summary>

#### Shared-State Packing Law
When evaluating `T` candidate images with `Q` parallel questions per image, `T` concurrent shared-`state` calls cost fewer visual tokens than packing all images into one request whenever:

$$(T - 1) \cdot V_{\text{ref}} < T \cdot (Q - 1) \cdot V_p$$

Deterministic code owns segmentation, geometry, coordinate unmapping, search trees, and abstention gates; Jev `jev-1.14.0` owns atomic perceptual judgments (`noul`, `choice`, `box`, `score`) over [`jev.py`](jev.py)'s pooled multipart client (`280–1568 px`, `<= 32 MiB`, AST asset ref counting, depth `<= 64`, optional `zstd`/`gzip`).

```mermaid
flowchart TD
    IN["Board + Optional Ref (imaging.py)"] --> MODE{"CLI Route"}
    MODE -->|"--find query"| FIND["pyramid.py: 1:1 4K/8K tiles -> zoom -> show/hide erase"]
    MODE -->|"--mode rank"| RANK["12 crops + optional --where -> 1-call Jev Noul + 4 px stroke check"]
    MODE -->|"--mode auto"| AUTO["2-crop probe (1 call) -> widen to 12 -> pure fallback"]
    MODE -->|"--mode hybrid"| HYB["4 Latin-Square 2x2 Grids (Box + Choice + Noul)"]
    MODE -->|"--mode pure"| FIND

    FIND --> GATE{"Verified & Unique?"}
    RANK --> GATE
    AUTO --> GATE
    HYB --> GATE

    GATE -->|"Yes"| HIT["Verified box_xywh + marked.jpg + replay.html (exit 0)"]
    GATE -->|"No"| VETO["Clean NO MATCH Abstention: box_xywh null (exit 2)"]
```

</details>

### Explore Interactive Demos & Deep Dives

**[Interactive Walkthrough](https://josh-p-dev.github.io/jev_logo_finder/nightmix.html)** · **[Live Explorer](https://josh-p-dev.github.io/jev_logo_finder/)** · **[Same-Pixels `--where` Demo](https://josh-p-dev.github.io/jev_logo_finder/intent.html)** · **[Blind Exam Viewer (32/48 offline)](https://josh-p-dev.github.io/jev_logo_finder/challenge.html)** · **[Release v1.0.0](https://github.com/josh-p-dev/jev_logo_finder/releases/tag/v1.0.0)** · [Walkthrough archive](https://github.com/josh-p-dev/jev_logo_finder/releases/tag/nightmix-film-v1) · [Round 1 release](https://github.com/josh-p-dev/jev_logo_finder/releases/tag/blind-exam-v1) · [Blind exam protocol](blind_exam/README.md) · [Experiment log](RESEARCH.md) · [Jev 1.14 guide](docs/jev/README.md) · [ECOC screening](docs/ecoc-screening.md) · [PR integrity gate](docs/jev-pr-gate.md) · [Metacognitive Jev](docs/metacognitive-jev.md) · [CI quality gates](docs/quality-gates.md)

<p align="center"><img src="assets/readme/divider-rail.svg" alt="" width="100%"></p>

## Verified Live Receipts (`jev-1.14.0`)

> All numbers below are archived verbatim under `example/` and `benchmarks/runs/` and cross-checked offline by [`tests/test_evidence.py`](tests/test_evidence.py). Pricing: `$0.042 / 1M` input tokens (`$0` output tokens).

### Hero Puzzle (`1671 × 941`, 4 Live Trials per Route) & Absent Control

| Live Route | Wall Time (Med / Range) | Calls | Tokens (Cost) | Verified Result & Receipt |
| --- | ---: | ---: | ---: | --- |
| **Auto (`--mode auto`)** | **`391.5 ms`** (`343–569`, T1 `361.1`) | `1` | **`955`** (`$0.000040`) | **`4/4` exact** (`noul 0.78` vs `0.02`, `47 KB`) · [`auto.json`](example/auto.json) · [`trials.json`](example/trials.json) |
| **Rank (`--mode rank`)** | **`366.4 ms`** *(1 run)* | `1` | **`3,385`** (`$0.000142`) | **`1/1` exact** (Rank `#1`, `noul 0.77`, `2.20 px`, `185 KB`) · [`rank.json`](example/rank.json) |
| **Balanced grids (`hybrid`)** | `521.7 ms` (`468–1,716`, single `415.0`) | `4` | `5,720` (`$0.000240`) | **`4/4` exact** (`8/8` votes, med `Noul 0.93`, `321 KB`) · [`trials.json`](example/trials.json) · [`run.json`](example/run.json) |
| **Screen 12 (`--screen 12`)** | `708.2 ms` (`553–1,181`) | `1` | `3,385` (`$0.000142`) | **`4/4` exact** (`IoU 1.000`, `185 KB`) · [`trials.json`](example/trials.json) |
| **Jev-only (`--mode pure`)** | `1,083.6 ms` (`804–2,633`) | `13` | `31,819` (`$0.001336`) | `4/4` hits (`IoU 0.55–0.69`; erase `0.85 → 0.04`) · [`pure.json`](example/pure.json) · [`trials.json`](example/trials.json) |
| **Absent control (`hybrid`)** | `472.6 ms` *(1 run)* | `4` | `5,720` (`$0.000240`) | **`6/8` decoy votes vetoed by `Noul 0.11`** (`exit 2`) · [`absent.json`](example/absent.json) |

*Note:* [`auto.json`](example/auto.json) (`361.1 ms`, `38.9 ms` CV) is Trial 1 of [`trials.json`](example/trials.json) and [`pure.json`](example/pure.json) (`2,633.3 ms`) is Trial 2; [`run.json`](example/run.json) (`415.0 ms`, `82.0 ms` CV) is an earlier standalone single run.

<details>
<summary>Inspect the 4 rotated Latin-square grids (<code>example/proof.png</code>)</summary>

Rotating the 2×2 grid cancels quadrant bias across 4 views (`box` + `choice` + companion `noul` over shared `state`). Rebuild offline with `python proof.py assets/HZicDELakAAsa1W.jpg assets/typesafeLogo.png example/run.json proof.png`.

![Green rectangles are Jev's returned boxes in the four shuffled views](example/proof.png)

</details>

### Multi-Board Generalization Suites & Blind Exam

Present hits require `IoU >= 0.5`; absent boards pass only on clean abstention. See [`RESEARCH.md`](RESEARCH.md) for the [Issue #5](https://github.com/josh-p-dev/jev_logo_finder/issues/5) margin gate (`winner > 0.5`, `runner-up <= 0.5`, `margin >= 0.25`).

| Suite & Live Route | Pres | Abs | Total | Tok / p50 ms | Log |
| --- | ---: | ---: | ---: | ---: | --- |
| **12-Board Loops — Hybrid** | `6/6` | `5/6` | `11/12` (1 FA) | `77,286` / `522` | [`loops/base.json`](benchmarks/runs/loops/base.json) |
| **12-Board Loops — Auto** | `5/6` | `6/6` | `11/12` (1 miss) | `82,581` / `675` | [`loops/auto.json`](benchmarks/runs/loops/auto.json) |
| **12-Board Loops — Screen 12** | **`6/6`** | **`6/6`** | **`12/12`** | **`69,220`** / `814` | [`loops/wide.json`](benchmarks/runs/loops/wide.json) |
| **16-Board Letters — Hybrid** | `6/12` | `4/4` | `10/16` | `91,520` / `332` | [`sealed/base.json`](benchmarks/runs/sealed/base.json) |
| **16-Board Letters — Screen 12 / Auto** | **`12/12`** | **`4/4`** | **`16/16`** | `88k–90k` / `965–1,100` | [`wide.json`](benchmarks/runs/sealed/wide.json) · [`auto.json`](benchmarks/runs/sealed/auto.json) |
| **16-Board Letters — Pure (Zero-CV)** | `7/12` | `4/4` | `11/16` | `317,748` / `754` | [`sealed/pure.json`](benchmarks/runs/sealed/pure.json) |
| **16-Board Letters — Review repeat** | `12/12` | `3/4` | `15/16` *(case 8)* | `75k–88k` / `888–1,217` | [`auto.json`](benchmarks/runs/review/auto.json) · [`wide.json`](benchmarks/runs/review/wide.json) |
| **16-Board Letters — Post-Issue #5** | **`12/12`** | **`4/4`** | **`16/16`** | `88k–96k` / `1,271–2,465` | [`auto.json`](benchmarks/runs/margin/auto.json) · [`wide.json`](benchmarks/runs/margin/wide.json) |

- **Blind Exam Round 1 (`blind-exam-v1`, Offline Local Controls):** Across 48 unseen constant-topology boards (24 Orchard + 24 Radial, 144 queries; digests in [`blind_exam/protocol.sha256`](blind_exam/protocol.sha256)), local controls had `96/96` targets in pool yet choked on near-miss decoys (Board 01 absent decoy `0.96386` vs `0.96311` cutoff): **Contour `32/48`** (`14` FA, [`local-summary.json`](blind_exam/local-summary.json)) and **Wide `29/48`** (`2` FA, [`wide-summary.json`](blind_exam/wide-summary.json)). Browse all 48 in the **[Blind Exam Viewer](https://josh-p-dev.github.io/jev_logo_finder/challenge.html)**.
- **Blind Exam Round 2 (`47/48`, `0` FA) snapshot note:** Those 144 live queries (`95/96` present, `48/48` absent, `$0.02047`) ran on the archived Round 2 solver snapshot ([reproduce & rescore all 144 queries](blind_exam/README.md#reproduce-round-2) · [inspect the 1 miss in `RESEARCH.md`](RESEARCH.md#blind-round-2)). Current `main` uses the faster [`fast_cv.py`](fast_cv.py) frontend (`1,479` hero proposals, exact Rank `#1` `[1176, 599, 21, 30]` parity — check offline with `python finder.py assets/HZicDELakAAsa1W.jpg assets/typesafeLogo.png --offline`).

<details>
<summary><strong>Offline Speedups &amp; Standalone Research Modules</strong> (PR #23 micro-benchmarks, ECOC, PR Gate, Metacog)</summary>

> **Tier: Offline / Local Verified (Zero Live API Inference).** Standalone modules default to `--dry-run`, validate all `POST /v1/systemone` payloads against [`docs/jev/openapi.json`](docs/jev/openapi.json), and require explicit `--live` opt-in.

- **Accelerated CV & Pooled Transport ([`fast_cv.py`](fast_cv.py), [`jev.py`](jev.py), [`tests/test_fast_cv_and_transport.py`](tests/test_fast_cv_and_transport.py)):** Local PR #23 micro-benchmarks measured `fast_cv.shortlist()` at `4.27×` faster (`96.03 ms → 22.48 ms` med, `14.65 ms` min), `foreground()` at `4.02×`, `windows()` at `1.88×–3.78×`, and Strategy A-72 `--any-angle` at `192/192` blind offline rotations Top-1 (`0.25°` med error, `8.57 ms`). `jev.Jev` pools TCP via thread-local `requests.Session` + shared `HTTPAdapter(16, 16)` (`50%` fewer burst sockets) and encodes tiles as baseline JPEG Q90 (`15.3×–17.2×` faster, `7.3×–7.5×` smaller than PNG-1 locally).
- **Projective-Plane ECOC Screening ([`ecoc.py`](ecoc.py) · [`docs/ecoc-screening.md`](docs/ecoc-screening.md)):** Standalone `PG(2,2)` Fano-7 (`5,632` / `7,168` visual tok) and `PG(2,3)` Singer-13 (`13,568` / `16,640` tok) screening with companion-`noul`-gated `choice`, 4-level `score` MAD bimodal veto (`max(0, 1 - Σ pᵢ |i - m|)`), and dependence-safe Vovk-Wang / conformal e-value abstention (`tests/test_ecoc.py`).
- **System One PR Integrity Gate ([`jev_gate.py`](jev_gate.py) · [`docs/jev-pr-gate.md`](docs/jev-pr-gate.md)):** Pure-text diff & receipt auditor (`jev-gate/1.0`, `~2,400` est. tok / `~$0.00010` per ~100-line PR) batching `6` atomic `noul` checks + 5-level `score` MAD + 3-way `choice` separation & `--verify-order` rotation.
- **Multimodal Router, Semantic Search & Decoy Curator ([`jev_metacog.py`](jev_metacog.py) · [`docs/metacognitive-jev.md`](docs/metacognitive-jev.md)):** Three System One extensions (`jev-metacog/1.0`): `route` (`3,181` est. tok, own contour pass reporting `1,486` hero proposals), `semantic` tile search (`10,272` W1 / `14,547` max est. tok), and shared-state `curate` hard-negative ranker (`5,846` est. tok, `47.4%–49.4%` visual token savings).

</details>

## Honest Limits & Verify Locally

1. **Near-tie repeat variance:** Live probabilities can wobble on borderline cases — `16/16` letters repeated as `15/16` on absent case 8 before the [Issue #5](https://github.com/josh-p-dev/jev_logo_finder/issues/5) margin gate.
2. **Benchmark scope:** Synthetic suites (`loops.json`, `letters.json`) have narrow distributions; Blind Round 2 tested constant-topology synthetic families, while large-scale real-world photo suites and live post-`fast_cv.py` blind rounds remain ahead.
3. **Correlated views:** Rotating a 2×2 grid kills *positional* bias, not shared perceptual mistakes — which is why [`absent.json`](example/absent.json) put `6/8` decoy votes on one lookalike before companion `noul = 0.11` stepped in.
4. **Mode tradeoffs:** Default `--mode hybrid --screen 4` can miss touching/broken strokes (use `--screen 12`, `--mode auto`, or `--mode rank`). `--mode pure` & `--find` trade pixel-exact contours for zero-CV freedom (`IoU ~0.55–0.77`).
5. **Offline-only research modules:** `ecoc.py`, `jev_gate.py`, `jev_metacog.py`, and `--any-angle` are offline-verified until calibrated in paired live runs.

All **5 GitHub Actions checks** ([`checks.yml`](.github/workflows/checks.yml) Python `3.10`/`3.13` + [`quality-gates.yml`](.github/workflows/quality-gates.yml) `hygiene`, Python `3.11`/`3.12`) run offline with zero API key:

```sh
ruff check . && python tools/check_docs.py \
  && python scripts/check_repo_hygiene.py
python -m unittest discover -s tests -v
python -m unittest discover -s blind_exam -p "test_*.py" -v
python finder.py assets/HZicDELakAAsa1W.jpg assets/typesafeLogo.png \
  --offline --replay
python benchmarks/loops.py && python benchmarks/letters.py \
  && cmp benchmarks/letters.json results/letters/manifest.json \
  && cmp benchmarks/loops.json results/loops/manifest.json \
  && python benchmark.py results/letters/manifest.json
```

<p align="center"><img src="assets/readme/divider-rail.svg" alt="" width="100%"></p>

## Repo Map & PhD Deep-Dives

### Core Solver
- **[`finder.py`](finder.py)** — Main CLI & search router (`--mode hybrid/auto/pure/rank`, `--where`, reference-free `--find`, `--json`, `--screen 4..16`, `--quarter-turns`, `--any-angle`, `--compress`, `--offline`, `--replay`).
- **[`jev.py`](jev.py)** — Thread-safe pooled multipart `jev-1.14.0` client, strict `280–1568 px` / `<= 32 MiB` validator, `zstd`/`gzip` compression, `score` validation, telemetry.
- **[`fast_cv.py`](fast_cv.py)** — Fast deterministic CV frontend (`foreground`, `shortlist`, `windows`, `ink_layers`, Strategy A-72 `match_any_angle`).
- **[`ranking.py`](ranking.py)** · [Decision rules](docs/jev/rank.md) — 1-request shared-`state` visual ranking, multimodal `--where` context crops + atomic routing, Bayesian joint scoring, and Hausdorff stroke check.
- **[`pyramid.py`](pyramid.py)** · **[`windows.py`](windows.py)** — Zero-CV overlapping tile beam + 4K/8K native-resolution screen + causal `show`/`hide` erase check (`--mode pure` & `--find`), plus dense multi-scale window reference.
- **[`imaging.py`](imaging.py)** — EXIF-upright image loader and automatic contrasting alpha matte for transparent PNGs.

### Interactive Launcher, Packaging & Verification
- **[`launch.py`](launch.py)** · **[`tui/`](tui/__init__.py)** — Locked `60 FPS` GPU `<canvas>` browser app + real-text ANSI console + `30 FPS` Sixel/Kitty launcher, real `RiveR - Solo` audio (`[M]` mute), `[L]` drag-and-drop & `[P]` file picker.
- **[`pyproject.toml`](pyproject.toml)** · **[`run-windows.bat`](run-windows.bat)** · **[`install-and-run.ps1`](install-and-run.ps1)** · **[`install-and-run.sh`](install-and-run.sh)** · **[`scripts/build_release_bundle.py`](scripts/build_release_bundle.py)** — PEP 621 packaging (`typesafe-logo-finder` / `jev-logo-finder`), fast 1-click Windows/macOS/Linux installers, and deterministic release ZIP bundler.
- **[`replay.py`](replay.py)** · **[`proof.py`](proof.py)** — Zero-key offline `replay.html` generator (with `show`/`hide` mask toggle and `--find` support) and 4-grid proof sheet renderer.
- **[`example/`](example/trials.json)** · **[`assets/readme/`](assets/readme/hero-banner.svg)** — Recorded live `jev-1.14.0` receipts ([`auto.json`](example/auto.json), [`rank.json`](example/rank.json), [`run.json`](example/run.json), [`absent.json`](example/absent.json), [`pure.json`](example/pure.json), [`trials.json`](example/trials.json), [`left.json`](example/left.json), [`right.json`](example/right.json)) and README graphics.
- **[`tools/intent_demo.py`](tools/intent_demo.py)** · **[`tools/blind_predict.py`](tools/blind_predict.py)** · **[`tools/blind_compare.py`](tools/blind_compare.py)** · **[`benchmark.py`](benchmark.py)** · **[`RESEARCH.md`](RESEARCH.md)** — Offline intent HTML builder, blind-exam runner/scorer, synthetic generators (`benchmarks/letters.py`, `benchmarks/loops.py`), and full experiment log.
- **[`tools/check_docs.py`](tools/check_docs.py)** · **[`scripts/check_repo_hygiene.py`](scripts/check_repo_hygiene.py)** · **[`docs/quality-gates.md`](docs/quality-gates.md)** — OpenAPI 3.1 JSON Schema validator (10 examples), Markdown link checker, and secret/telemetry hygiene gates.

### PhD / Research Flex Modules *(Intact & Offline-Verified)*
- **[`blind_exam/`](blind_exam/README.md)** — 48-board constant-topology blind exam protocol (`frozen.json`, `protocol.sha256`, Round 1 summaries, Round 2 offline rescore guide).
- **[`ecoc.py`](ecoc.py)** · [Guide](docs/ecoc-screening.md) — `PG(2,2)` / `PG(2,3)` projective-plane screening, Shared-State Packing Law, 4-level `score` MAD gate, and dependence-safe e-value abstention.
- **[`jev_gate.py`](jev_gate.py)** · [Guide](docs/jev-pr-gate.md) — System One PR integrity gate (`jev-gate/1.0`): audits diffs & benchmark receipts in one pure-text parallel call.
- **[`jev_metacog.py`](jev_metacog.py)** · [Guide](docs/metacognitive-jev.md) — Multimodal router (`route`), zero-reference semantic tile search (`semantic`), and shared-state decoy curator (`curate`).
- **[`AGENTS.md`](AGENTS.md)** · **[`docs/jev/README.md`](docs/jev/README.md)** — Agent-native Jev 1.14 docs: [`rank.md`](docs/jev/rank.md), [`api-reference.md`](docs/jev/api-reference.md), [`primitives-and-confidence.md`](docs/jev/primitives-and-confidence.md), [`images-and-box.md`](docs/jev/images-and-box.md), [`patterns-and-cookbooks.md`](docs/jev/patterns-and-cookbooks.md), [`jaggedness-and-craft.md`](docs/jev/jaggedness-and-craft.md), [`python-sdk.md`](docs/jev/python-sdk.md), [`vision-search-playbook.md`](docs/jev/vision-search-playbook.md), [`official-skill.md`](docs/jev/official-skill.md) ([MIT](docs/jev/LICENSE-typesafe.txt)), [`openapi.json`](docs/jev/openapi.json), [`llms.txt`](docs/jev/llms.txt).
