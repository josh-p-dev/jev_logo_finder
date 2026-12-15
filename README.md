# *typesafe logo finder

[![Offline checks](https://github.com/josh-p-dev/jev_logo_finder/actions/workflows/checks.yml/badge.svg)](https://github.com/josh-p-dev/jev_logo_finder/actions/workflows/checks.yml)
[![Quality gates](https://github.com/josh-p-dev/jev_logo_finder/actions/workflows/quality-gates.yml/badge.svg)](https://github.com/josh-p-dev/jev_logo_finder/actions/workflows/quality-gates.yml)

Find a tiny `21 × 30 px` logo in a crowded `1,671 × 941 px` board — or pick between pixel-identical copies from plain English — in **one `POST /v1/systemone` request** powered by [TypeSafe AI’s Jev (`jev-1.14.0`)](https://docs.typesafe.ai/images). Local code proposes boxes and verifies stroke geometry; **Jev supplies the calibrated visual, language-conditioned, and presence judgments classical CV cannot compute.**

**[Watch the Nightmix Director's Cut](https://josh-p-dev.github.io/jev_logo_finder/nightmix.html)** · **[Try the Two-Copy Tie-Break Live](https://josh-p-dev.github.io/jev_logo_finder/intent.html)** · **[Interactive Showcase](https://josh-p-dev.github.io/jev_logo_finder/)** · **[48-Board Blind Exam Viewer](https://josh-p-dev.github.io/jev_logo_finder/challenge.html)** · **[60 fps MP4 Release (`nightmix-film-v1`)](https://github.com/josh-p-dev/jev_logo_finder/releases/tag/nightmix-film-v1)**

Zero setup required: play the beat-synced Director's Cut or toggle the live two-copy intent experiment directly in your browser, or download the 60 fps MP4 masters ([35.5s master](https://github.com/josh-p-dev/jev_logo_finder/releases/download/nightmix-film-v1/Find-this-Nightmix.mp4) · [15s hype cut](https://github.com/josh-p-dev/jev_logo_finder/releases/download/nightmix-film-v1/Find-this-Nightmix-15s.mp4) · [offline player](https://github.com/josh-p-dev/jev_logo_finder/releases/download/nightmix-film-v1/Find-this-Replay.html)) from Release [`nightmix-film-v1`](https://github.com/josh-p-dev/jev_logo_finder/releases/tag/nightmix-film-v1).

<p align="center">
  <a href="https://josh-p-dev.github.io/jev_logo_finder/nightmix.html">
    <img src="https://josh-p-dev.github.io/jev_logo_finder/nightmix-cover.jpg" alt="Watch Find This! Jev Nightmix — 60 fps beat-synced Director's Cut with interactive evidence pauses" width="460">
  </a>
</p>

<p align="center">
  <em>Click the poster to open the interactive Director's Cut (pause on all 5 recorded receipts or scrub at 0.5× speed — bright flashes &amp; fast cuts).</em>
</p>

## Why Jev Makes It Cooler

### 1. Where Classical CV Physically Fails — Two-Copy Language Tie-Break

Put two identical copies of the puzzle side by side (`3,342 × 941 px`). Both logos have the exact same **`2.20 px` (`2.1969 px`) stroke error** on a `64 × 64` canvas — and local correlation even ranks the right copy `#1` (`0.980` vs `0.900`) regardless of what you ask for. Classical template matching and Hausdorff geometry are physically blind to user intent. In **one parallel `jev-1.14.0` request**, `--mode rank --where` scores all 12 candidate crops *and* evaluates the plain-English constraint across occupied quadrants simultaneously (`eligibility > 0.50`):

| Ask Jev (`--where`) | Visual Scores (Left / Right) | Location Eligibility (Left / Right) | Returned Center | Recorded Run (`1` Request) |
| --- | :---: | ---: | ---: | --- |
| [“only the left copy”](example/left.json) | **`0.81` / `0.81`** *(visual tie)* | **`0.58`** / `0.05` | **`(1186, 614)`** | `386.7 ms` · `3,521` tok (`$0.000148`) |
| [“in the right half of the board”](example/right.json) | `0.83` / `0.85` *(same `2.20 px` gap)* | `0.03` / **`0.84`** | **`(2857, 614)`** | `411.8 ms` · `3,524` tok (`$0.000148`) |

**[Toggle the two-copy tie-break live in your browser →](https://josh-p-dev.github.io/jev_logo_finder/intent.html)** · Build the same zero-JS page offline with `python tools/intent_demo.py` · Read both live runs and the first design that failed (plus how quadrant packing cut input from `4,261` to `3,521` tokens) in [`docs/jev/rank.md`](docs/jev/rank.md).

### 2. Real `jev-1.14.0` API Physics — The Shared-State Packing Law

In `POST /v1/systemone`, placing the reference image in `state` instead of `instructions` or `criteria` encodes and bills it **once** across every parallel question — with **free output tokens** and without multiplying against the `32 MiB` expanded request limit ([`docs/jev/images-and-box.md`](docs/jev/images-and-box.md)). On the `1,671 × 941 px` [hero puzzle](assets/HZicDELakAAsa1W.jpg) (target mark `21 × 30 px` at `(1186, 614)`), shared-state packing lets `--mode auto` settle a clear pair in **1 request · `361.1 ms` single (`391.5 ms` 4-trial median) · `955` input tokens · `$0.000040`**:

- **`6.0×` cheaper (`83%` fewer tokens)** than our recorded 4-grid `--mode hybrid` baseline (`5,720` tok, `521.7 ms` med).
- **`33.3×` cheaper & `2.8×` faster median** than our recorded 13-call Zero-CV `--mode pure` sweep (`31,819` tok, `1,083.6 ms` med).
- **`~71.1×` cheaper & `~13.0×` faster median (`14.1×` single)** vs an *analytic* 13-wave sequential sweep (`~67.9k` tok, `~5.1 s`).

When evaluating $T$ candidate images with $Q$ parallel questions per image, this packing law gives the exact threshold where $T$ concurrent shared-`state` calls cost fewer visual tokens than packing all images into one request:

$$(T - 1)\,V_{\text{ref}} < T(Q - 1)\,V_p$$

- **`--mode auto` (2-crop clear-pair probe):** `2` crops → **`1` Jev request**, **`361.1 ms`** single ([`example/auto.json`](example/auto.json)) / **`391.5 ms`** 4-trial median ([`example/trials.json`](example/trials.json)), **`955` input tokens** (`$0.000040`), **`4/4` exact** (`[1176, 599, 21, 30]`, `noul = 0.78` vs `0.02`).
- **`--mode rank` (12-crop pool + stroke check):** `1,486` proposals *(frozen Round 2 solver)* → `12` crops → **`1` Jev request**, **`366.4 ms`** ([`example/rank.json`](example/rank.json)), **`3,385` input tokens** (`$0.000142`), Rank `#1` (`noul = 0.77` vs `0.06`), stroke error **`2.20 px`** (limit `4.0 px`).

![The puzzle, target and matching crop from the separate two-crop auto search](example/auto.jpg)

### 3. First-Class Abstention & Radical Honesty

- **Clean `"no match"` (`exit 2`), causal deletion & offline receipts:** When the logo was erased from the hero board ([`example/absent.json`](example/absent.json)), forced localization still put **6 of 8 votes** on decoy `#1` — but Jev's companion `noul` fell to **`0.11`**, vetoing the false alarm cleanly. In Zero-CV `--mode pure` ([`example/pure.json`](example/pure.json)), masking the predicted box (`show` vs `hide`) dropped Jev's recorded presence score from **`0.85` to `0.04`**. Every run exports a zero-key offline replayable receipt ([`replay.py`](replay.py) → `replay.html`, [`proof.py`](proof.py) → `proof.png`).
- **Blind Round 2 (`47/48` live) & the deliberate `48/48` geometry ablation:** On [cryptographically committed Blind Round 2](https://github.com/josh-p-dev/jev_logo_finder/issues/20#issuecomment-7721375647) (48 unseen boards, 144 queries, `--where` off, 1 request/query, `487,440` input tokens = `$0.02047` total), **`--mode rank` cleared `47/48` boards (`95/96` present hits, `48/48` absent rejections, `0` false alarms)** — beating the frozen `wide` baseline (`26/48`, `+21` boards, `0` regressions) and local top-3 + stroke check (`31/48`, `+16` boards purely from Jev reordering).
- **Why we publish the `48/48` full-pool geometry ablation & the single miss:** Letting Hausdorff stroke error choose across all 12 crops cleared `48/48` on those two clean, single-copy synthetic families with zero instructions — and we expose that ablation directly alongside **[Replay the one miss — Rank `#5`, `1.4 px` (frozen Round 2 solver, HTML)](https://github.com/josh-p-dev/jev_logo_finder/releases/download/blind-exam-v2-rc1/Rank-five.html)** and **[Rescore all 144 queries — ZIP (frozen Round 2 solver)](https://github.com/josh-p-dev/jev_logo_finder/releases/download/blind-exam-v2-rc1/Jev-Round-2.zip)** ([compare all 4 methods](RESEARCH.md#blind-round-2) · [verify offline](blind_exam/README.md#reproduce-round-2)). Full-pool geometry works *only* on clean, single-copy synthetic boards with zero instructions; it collapses on **natural-language constraints (`--where`), duplicate marks, and open-world ambiguity** — where Jev takes over.

> **Provenance & 1-line check:** Blind Round 2 (`47/48`) and the recorded `1,486`-proposal hero receipts belong to [`blind-exam-v2-rc1` (frozen Round 2 solver, `e34a049`)](https://github.com/josh-p-dev/jev_logo_finder/tree/blind-exam-v2-rc1). Current `main` runs the `4.27×`-faster [`fast_cv.py`](fast_cv.py) frontend (`1,479` proposals on the hero board, `10.7 ms` local CV, identical Rank `#1` `[1176, 599, 21, 30]` and Top-4 box parity): verify locally with `python finder.py assets/HZicDELakAAsa1W.jpg assets/typesafeLogo.png --offline`.

## Explore the project

**[Round 1 viewer](https://josh-p-dev.github.io/jev_logo_finder/challenge.html)** · **[Nightmix 60 fps release (Latest)](https://github.com/josh-p-dev/jev_logo_finder/releases/tag/nightmix-film-v1)** · **[Round 1 release](https://github.com/josh-p-dev/jev_logo_finder/releases/tag/blind-exam-v1)** · [Round 2 release (frozen Round 2 solver)](https://github.com/josh-p-dev/jev_logo_finder/releases/tag/blind-exam-v2-rc1) · [Blind exam protocol](blind_exam/README.md) · [Experiment log](RESEARCH.md) · [ECOC screening](docs/ecoc-screening.md) · [PR integrity gate](docs/jev-pr-gate.md) · [Metacognitive Jev](docs/metacognitive-jev.md) · [Jev 1.14 guide](docs/jev/README.md) · [CI quality gates](docs/quality-gates.md) · [Review history](https://github.com/josh-p-dev/jev_logo_finder/pulls?q=is%3Apr+is%3Aclosed)

## System Architecture

Deterministic code owns segmentation, geometry, coordinate unmapping, search trees, and abstention gates; Jev `jev-1.14.0` owns narrow, atomic perceptual judgments (`noul`, `choice`, `box`, `score`).

### 1. Retrieval, Shared-State Adjudication & Verification Pipeline

```mermaid
flowchart TD
    IN["Input: Board + Reference Image (imaging.py EXIF + alpha matte)"] --> MODE{"CLI Route (--mode)"}

    MODE -->|"--mode rank"| POOL["Up to 12 crops from contours and windows"]
    POOL -->|"Empty"| ABS
    POOL -->|"One request"| SCORES["Jev ranks crops and scores any location hint by quadrant"]
    SCORES --> CHECK{"Unique best verified score among the top 3 eligible crops and no valid tie in the pool?"}
    CHECK -->|"Yes"| OUT
    CHECK -->|"No"| ABS

    MODE -->|"--mode hybrid (default)"| FG["fast_cv.foreground() + shortlist(): LUT contrast, gradient fallback, 2x integral + CCL + 24x24 NCC"]
    FG --> RET{"--screen K (4..16)"}
    RET -->|"K = 4 (non-empty)"| GRID
    RET -->|"K = 4 (empty)"| ABS
    RET -->|"K = 5..16"| DENSE["Contours + whitened ink_layers() + dense windows() Top-K"]

    MODE -->|"--mode auto"| AUTOSHORT["fast_cv.foreground() + shortlist(limit=12) (--quarter-turns / --any-angle)"]
    AUTOSHORT --> PROBE{"At least 2 candidates and 1 - ncc1 under 0.5 * (1 - ncc2)?"}
    PROBE -->|"Yes: 1-req 2-crop Noul at least 0.75 vs at most 0.25"| OUT
    PROBE -->|"No, empty, or uncertain -> widen to screen = 12"| DENSE

    DENSE -->|"empty proposals"| AUTOCHK
    DENSE --> SCR["1-Request verify_split(): parallel Noul over shared reference state"]
    SCR -->|"clear hit (isolated_match / two_retrievers_and_jev)"| OUT["Verified box_xywh + center_xy + marked.jpg + crop.png (exit 0)"]
    SCR -->|"top Noul below 0.25 (sets no_screen_support only when full)"| AUTOCHK
    SCR -->|"ambiguous Top-4"| GRID

    GRID["4 Concurrent Latin-Square 2x2 Grids: Box + Choice + Noul"] --> DEC{"Median Noul > 0.5 and Majority Votes?"}
    DEC -->|"Unanimous (and prior crop > 0.25 if screened)"| OUT
    DEC -->|"Split vote -> verify_split() separated() margin check"| SEP{"separated() passes?"}
    SEP -->|"Winner > 0.5, runner-up at most 0.5, margin at least 0.25"| OUT
    SEP -->|"No"| AUTOCHK{"--mode auto and not no_screen_support?"}
    DEC -->|"No (absent 0.11 Noul or conflicting_crop veto)"| AUTOCHK
    AUTOCHK -->|"No"| ABS["Clean Abstention (box_xywh: null, exit 2)"]
    AUTOCHK -->|"Yes: escalate"| PYR

    MODE -->|"--mode pure (zero CV heuristics)"| PYR["pyramid.py: coarse Noul frontier() if over 12 tiles"]
    PYR --> LOC["Parallel locate(): 25%-overlap tiles with Box + companion Noul"]
    LOC --> CLU["cluster(): IoU at least 0.3 fusion weighted by Noul * Box.confidence"]
    CLU --> VER["1-Request verify(): close-up show(i) + masked deletion hide(i) + fine box(i)"]
    VER --> VCHK{"Unique cluster: show > 0.5, hide at most 0.5, IoU at least 0.25?"}
    VCHK -->|"Yes"| OUT
    VCHK -->|"Identity OK, geometry drift (1 recenter retry)"| VER
    VCHK -->|"No"| ABS

    OUT --> REP["Zero-key offline audit: replay.py (replay.html) + proof.py"]
    ABS --> REP

    ECOC["Standalone offline-verified module: ecoc.py (PG(2,2) / PG(2,3) + 4-level score MAD + Vovk-Wang e-value)"] -.->|"Optional building blocks (docs/ecoc-screening.md)"| GRID
```

### 2. Jev `jev-1.14.0` Shared-State Packing Law & Pooled Multipart Wire Layer

How the packing law $(T - 1)\,V_{\text{ref}} < T(Q - 1)\,V_p$ maps each `jev-1.14.0` primitive (`noul`, `choice`, `box`, `score`) onto 1-request `instructions` fan-out (`Q = 1`) vs concurrent shared-`state` waves (`Q >= 2`) over [`jev.py`](jev.py)'s pooled multipart client ([`docs/jev/images-and-box.md`](docs/jev/images-and-box.md)):

```mermaid
flowchart LR
    subgraph PRIMS["Jev 1.14 Primitives (Output Tokens = Free)"]
        NOUL["noul (Live): presence gate, absent veto, deletion control"]
        CHOICE["choice (Live): balanced 4-quadrant vote (1x per slot)"]
        BOX["box (Live): normalized 0..1 localization (always paired with noul)"]
        SCORE["score (jev.py + ecoc.py): 4-level rubric + MAD bimodal veto"]
    end

    subgraph PACK["Shared-State Packing Law: (T - 1) * V_ref below T * (Q - 1) * V_p"]
        Q1["Q = 1 (verify_split Noul fan-out / ECOC noul_only)"] -->|"1 single request"| P1["state: ref; each crop referenced once in instructions"]
        Q2["Q >= 2 (Box + Choice + Noul + Score)"] -->|"T concurrent requests"| P2["state: ref + img_t billed once across all Q questions"]
    end

    subgraph WIRE["jev.py Pooled Multipart Client (jev-1.14.0)"]
        VAL["Binary still-PNG / baseline-JPEG check (280..1568 px, max 32 MiB, AST refs, depth max 64)"]
        POOL["Thread-local Session + shared HTTPAdapter(16, 16) + optional zstd/gzip (window_log max 23)"]
        VAL --> POOL
    end

    NOUL --> Q1
    NOUL --> Q2
    CHOICE --> Q2
    BOX --> Q2
    SCORE --> Q2
    P1 --> VAL
    P2 --> VAL
```

---

## Try the Recorded Search Without a Key

Use Python 3.10 or later. No API key or network access is needed to inspect the recorded live runs:

```sh
python -m pip install -r requirements.txt
python tools/intent_demo.py
python replay.py assets/HZicDELakAAsa1W.jpg assets/typesafeLogo.png example/pure.json replay.html
```

Open `replay.html` in any browser. Select a region, press **← →** to step through the search, or **↑ ↓** to compare candidates. On the final hit, toggle **Hide the predicted region** — Jev's recorded presence score dropped from **`0.85` to `0.04`** when the predicted rectangle was masked out.

- Open `results/intent.html` to switch between the two recorded location requests. For a single-board replay, replace `example/pure.json` in the command above with [`example/rank.json`](example/rank.json).
- Swap in [`example/auto.json`](example/auto.json) to inspect the 1-request exact match (`[1176, 599, 21, 30]`), or [`example/run.json`](example/run.json) to inspect the four-grid balanced vote.
- Prefer zero setup? Explore the recorded replays and metrics directly in the **[Live Interactive Showcase](https://josh-p-dev.github.io/jev_logo_finder/)** or inspect all 48 blind-exam boards in the **[48-Board Blind Exam Viewer](https://josh-p-dev.github.io/jev_logo_finder/challenge.html)**.
- *Privacy note:* generated `replay.html` files work completely offline by embedding both input images; share them only when those images may be shared.

---

## Search a New Board (CLI Guide)

Set `TYPESAFE_API_KEY` in your environment or place your key on a single line in the gitignored path `typesafeAPI_key.txt` (or pass `--key-file PATH`). Live runs upload cropped/framed images to TypeSafe (`https://api.typesafe.ai/v1/systemone`, `jev-1.14.0`) and incur API charges; `--mode auto` and `--mode pure` can send tiles containing surrounding pixels.

```sh
# Rank up to 12 crops in one request and verify the top three locally
python finder.py assets/HZicDELakAAsa1W.jpg assets/typesafeLogo.png --mode rank --replay

# Recommended adaptive route: 1-request clear-pair fast path -> screen 12 -> Pure-Jev fallback
python finder.py assets/HZicDELakAAsa1W.jpg assets/typesafeLogo.png --mode auto --replay

# Wide screen for touching marks, detached strokes, or multi-ink boards
python finder.py assets/HZicDELakAAsa1W.jpg assets/typesafeLogo.png --screen 12

# Default 4-way Latin-square balanced grids (1 wave, 4 concurrent requests)
python finder.py assets/HZicDELakAAsa1W.jpg assets/typesafeLogo.png

# Zero-CV Pure-Jev tile pyramid with masked deletion control (experimental)
python finder.py assets/HZicDELakAAsa1W.jpg assets/typesafeLogo.png --mode pure

# Rotated targets: 90/180/270 deg quarter-turns OR arbitrary 0..360 deg de-rotation
python finder.py assets/HZicDELakAAsa1W.jpg assets/typesafeLogo.png --quarter-turns
python finder.py assets/HZicDELakAAsa1W.jpg assets/typesafeLogo.png --any-angle

# Optional HTTP Content-Encoding compression (zstd if installed, graceful gzip fallback)
python finder.py assets/HZicDELakAAsa1W.jpg assets/typesafeLogo.png --mode auto --compress auto

# Zero-key local proposal inspection (no API call; cannot verify presence)
python finder.py assets/HZicDELakAAsa1W.jpg assets/typesafeLogo.png --offline --replay
```

### CLI Options (`finder.py --help`)

| Option | Default | Behavior |
| --- | --- | --- |
| `--mode {hybrid,pure,auto,rank}` | `hybrid` | [`rank`](docs/jev/rank.md) scores up to 12 crops in one request and checks the three best eligible results. It skips the grid vote. `hybrid`: local shortlist → 4 concurrent balanced `2×2` grids. `auto`: Lowe-ratio 2-crop `Noul` probe → `--screen 12` → automatic `pyramid.py` fallback on abstention (unless `no_screen_support`). `pure`: zero-CV overlapping tile pyramid (`pyramid.py`) + 1-call masked deletion control. |
| `--where "right half"` | Off | Optional location phrase for `rank` only. Jev scores each occupied quadrant in the same request. Code keeps locations scoring above 0.5. |
| `--screen K` (`4..16`) | `4` (`12` for rank) | Omit for `rank`, which uses a fixed budget of 12. For hybrid, `5..16` mixes contour proposals with dense multi-scale `windows()` across `ink` and whitened `ink_layers()`, runs a 1-request `verify_split` `Noul` fan-out with early-exit gates, then sends the top 4 to the balanced grid judge if still ambiguous. |
| `--quarter-turns` | Off | Evaluates `0°`, `90°`, `180°`, and `270°` templates in one batched pass and aligns finalists upright before Jev adjudication. |
| `--any-angle` | Off | Evaluates a 72-angle (`5°` step) subpixel-centered template bank with circular parabolic angle estimation, peak rescore, and canonical crop de-rotation before Jev adjudication. |
| `--compress {none,auto,zstd,gzip}` | `none` | Optional HTTP `Content-Encoding` for Jev requests enforcing `zstd` `window_log <= 23` (`<= 8 MiB`) and `32 MiB` caps, with automatic `gzip` fallback when optional `zstandard` is not installed (`auto` skips incompressible payloads). |
| `--offline` | Off | Returns only the top local proposal (`--mode hybrid --screen 4`, compatible with `--quarter-turns` and `--any-angle`); cannot verify presence or abstain on absent targets. |
| `--out OUT` | `results` | Output directory for `result.json`, optional `replay.html`, and (on a hit) `marked.jpg` and `crop.png`. |
| `--replay` | Off | Also generates a self-contained offline `replay.html` in `--out`. |
| `--key-file KEY_FILE` | `typesafeAPI_key.txt` | Path to single-line API key file when `TYPESAFE_API_KEY` is unset. |

- **Option guards:** `--mode pure` disallows `--screen > 4`, `--quarter-turns`, and `--any-angle`; `--offline` requires `--mode hybrid --screen 4` (while allowing `--quarter-turns` and `--any-angle`).
- **Coordinates & transparent PNGs:** Boxes use zero-based `[x, y, width, height]` from the top-left of the original board. Transparent PNGs automatically select a contrasting black or white matte from visible pixels while applying EXIF orientation (`imaging.py`).
- **Exit codes:** `0` for a localization hit (or a non-empty `--offline` proposal), `2` for clean abstention / no candidates (`box_xywh: null`, including blank boards under `--offline`), and `1` for an input or API error (HTTP failures are never silently converted into `"absent"`).

---

## Verified Live Jev API Benchmarks (`jev-1.14.0`)

> **Tier: Verified Live `jev-1.14.0` API Runs.** Every number in this section was produced by live TypeSafe API calls and archived verbatim under `example/` (see [`example/trials.json`](example/trials.json)) and `benchmarks/runs/` (summarized in [`RESEARCH.md`](RESEARCH.md)). All saved benchmark totals are recomputed automatically by [`tests/test_evidence.py`](tests/test_evidence.py).

### 1. Hero Puzzle (`1671 × 941`, 4 Rotated Live Trials per Route) & Target-Absent Control

Timing covers retrieval, encoding, inference, retries, and decision logic (excluding Python startup, image decode, and disk writes). Pricing uses TypeSafe's published `$0.042 / 1M` input tokens (`$0` output tokens).

| Live Route | Median Wall Time | Range (4 Trials) | Requests / Waves | Median Upload | Input Tokens (Est. Cost) | Exact Boxes / Result | Evidence |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| **Auto (`--mode auto`)** | **`391.5 ms`** *(Trial 1: `361.1 ms`)* | `343.3–568.7 ms` | `1` / `1` | `46,855 B` | **`955`** (`~$0.000040`) | **`4/4` exact** (`[1176, 599, 21, 30]`, `IoU 1.000`; `clear_pair` `0.78` vs `0.02`) | [`auto.json`](example/auto.json) · [`trials.json`](example/trials.json) |
| **Rank (`--mode rank`)** | **`366.4 ms`** *(1 run)* | — | `1` / `1` | `185,411 B` | **`3,385`** (`~$0.000142`) | **`1/1` exact** (`[1176, 599, 21, 30]`, Rank `#1`, `noul 0.77` vs `0.06`, stroke gap `2.20 px`) | [`rank.json`](example/rank.json) |
| **Balanced grids (`--mode hybrid`)** | `521.7 ms` *(earlier single run: `415.0 ms`)* | `468.0–1,716.4 ms` | `4` / `1` | `320,857 B` | `5,720` (`~$0.000240`) | **`4/4` exact** (`8/8` votes, median `Noul 0.93`, `IoU 1.000`) | [`trials.json`](example/trials.json) · [`run.json`](example/run.json) |
| **Screen 12 (`--screen 12`)** | `708.2 ms` | `553.4–1,180.8 ms` | `1` / `1` | `185,411 B` | `3,385` (`~$0.000142`) | **`4/4` exact** (`IoU 1.000`) | [`trials.json`](example/trials.json) |
| **Jev-only (`--mode pure`)** | `1,083.6 ms` *(exact med `1,083.55 ms`)* | `804.0–2,633.3 ms` | `13` / `2` | `2,157,509 B` | `31,819` (`~$0.001336`) | `0/4` exact (`4/4` hits `IoU 0.546–0.686`; causal mask `0.85 → 0.04`) | [`pure.json`](example/pure.json) · [`trials.json`](example/trials.json) |
| **Target-absent control (Balanced grids)** | `472.6 ms` *(1 run)* | — | `4` / `1` | — *(not recorded)* | `5,720` (`~$0.000240`) | **`6/8` decoy votes vetoed by median `Noul = 0.11`** → clean abstention (`exit 2`) | [`absent.json`](example/absent.json) |

*Note:* [`example/auto.json`](example/auto.json) (`361.1 ms`, `38.9 ms` local CV) is Trial 1 of [`example/trials.json`](example/trials.json) and [`example/pure.json`](example/pure.json) (`2,633.3 ms`) is Trial 2; [`example/run.json`](example/run.json) (`415.0 ms`, `82.0 ms` local CV) is the earlier standalone single-run receipt outside the 4-trial batch.

#### Why rotate the grid?

A model biased toward one quadrant casts an equal number of votes for every candidate across four Latin-square rotations. Each layout asks a `box` for location, a `choice` for quadrant, and a companion `noul` for presence over shared `state`. When the true logo was erased from the board ([`example/absent.json`](example/absent.json)), forced localization still put **6 of 8 votes** on decoy `#1` — but median `Noul` fell to **`0.11`**, vetoing the false alarm cleanly.

<details>
<summary>Inspect the four recorded Latin-square layouts and returned Jev boxes (<code>example/proof.png</code>)</summary>

![Green rectangles are Jev's returned boxes in the four shuffled views](example/proof.png)

Regenerate this sheet offline from the recorded JSON: `python proof.py assets/HZicDELakAAsa1W.jpg assets/typesafeLogo.png example/run.json proof.png`.

</details>

### 2. Multi-Board Live Generalization Suites (`benchmarks/runs/`)

Every target-present case requires `IoU >= 0.5`; every target-absent case passes only on clean abstention.

#### 12-Board Near-Miss Suite ([`benchmarks/loops.json`](benchmarks/loops.json) — 6 present, 6 absent; 70 connected symbols/board)

Sealed separately from the Issue #5 margin fix (each route ran once per case):

| Live Route | Present Hits | Absent Rejections | Total | Requests | Input Tokens | Median ms | Archive |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **Balanced grids** | `6/6` | `5/6` | `11/12` (1 false alarm) | `54` | `77,286` | `522` | [`loops/base.json`](benchmarks/runs/loops/base.json) |
| **Auto** | `5/6` | `6/6` | `11/12` (1 miss) | `35` | `82,581` | `675` | [`loops/auto.json`](benchmarks/runs/loops/auto.json) |
| **Screen 12** | **`6/6`** | **`6/6`** | **`12/12`** | **`32`** | **`69,220`** | `814` | [`loops/wide.json`](benchmarks/runs/loops/wide.json) |

#### 16-Board Letter & Number Suite ([`benchmarks/letters.json`](benchmarks/letters.json) — 12 present incl. 6 touching strokes, 4 absent)

| Live Batch & Route | Present Hits | Absent Rejections | Total | Requests | Input Tokens | Median ms | Archive |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **Sealed — Balanced grids** | `6/12` | `4/4` | `10/16` | `64` | `91,520` | `332` | [`sealed/base.json`](benchmarks/runs/sealed/base.json) |
| **Sealed — Screen 12** | **`12/12`** | **`4/4`** | **`16/16`** | `40` | `88,480` | `1,100` | [`sealed/wide.json`](benchmarks/runs/sealed/wide.json) |
| **Sealed — Jev-only** | `7/12` | `4/4` | `11/16` | `130` | `317,748` | `754` | [`sealed/pure.json`](benchmarks/runs/sealed/pure.json) |
| **Sealed — Auto** | **`12/12`** | **`4/4`** | **`16/16`** | `44` | `90,406` | `965` | [`sealed/auto.json`](benchmarks/runs/sealed/auto.json) |
| **Review repeat — Auto / Screen 12** | `12/12` | `3/4` | **`15/16`** *(case 8 flip)* | `38` / `40` | `74,950` / `88,480` | `888` / `1,217` | [`review/auto.json`](benchmarks/runs/review/auto.json) · [`review/wide.json`](benchmarks/runs/review/wide.json) |
| **Post-[Issue #5](https://github.com/josh-p-dev/jev_logo_finder/issues/5) fix — Auto / Screen 12** | **`12/12`** | **`4/4`** | **`16/16`** | `48` / `40` | `96,126` / `88,480` | `1,271` / `2,465` | [`margin/auto.json`](benchmarks/runs/margin/auto.json) · [`margin/wide.json`](benchmarks/runs/margin/wide.json) |

On the review repeat, absent case 8's top two crop scores drifted from `0.45`/`0.43` to `0.55`/`0.50` and a split grid promoted a decoy. [Issue #5](https://github.com/josh-p-dev/jev_logo_finder/issues/5) added the `separated()` rule (winner `> 0.5`, runner-up `<= 0.5`, margin `>= 0.25`) while preserving the failed repeat in-repo; on the post-fix rerun, Balanced grids remained `10/16` ([`margin/base.json`](benchmarks/runs/margin/base.json)). See [`RESEARCH.md`](RESEARCH.md) for complete methodology and dataset caveats.

---

## Cryptographically Committed Blind Exam (`blind-exam-v1`) — Offline Local Baselines

> **Tier: Offline Local Baselines (Zero Live API Inference).** Built to test the frozen solver at [`48e785b5d5fc7a786387a341ec3ad8f115ece671`](https://github.com/josh-p-dev/jev_logo_finder/tree/48e785b5d5fc7a786387a341ec3ad8f115ece671) on post-freeze boards where hole-count shortcuts do not exist. Full archive (`Jev-Blind-Test.zip`) and standalone viewer (`Jev-Challenge.html`) are published on Release **[`blind-exam-v1`](https://github.com/josh-p-dev/jev_logo_finder/releases/tag/blind-exam-v1)** and browsable live at **[`challenge.html`](https://josh-p-dev.github.io/jev_logo_finder/challenge.html)**.

Each exam deals **48 boards** across two constant-topology families — **24 Orchard** boards (63 six-branch trees, all `0` holes) and **24 Radial** boards (80 five-tooth glyphs, all `1` hole) — with **3 queries per board** (**144 queries**: 96 present, 48 absent). Every Round 1 PNG byte and answer label is SHA-256 committed in [`blind_exam/commitment.txt`](blind_exam/commitment.txt) (Manifest `31ec7509...`, Key `2c056117...`) and [`blind_exam/protocol.sha256`](blind_exam/protocol.sha256).

| Offline Local Control (Calibrated Once on Letters + Loops) | Clean Boards (All 3 Right) | Orchard / Radial Boards | Present Hits (`In Pool`) | Wrong Place | Declined Target | False Alarms | Correct Rejections | Summary |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **Contour similarity (`local`)** | `32/48` | `24/24` · `8/24` | `90/96` (`96/96`) | `1` | `5` | `14/48` | `34/48` | [`local-summary.json`](blind_exam/local-summary.json) |
| **Wide correlation (`wide`, `screen-12` pool)** | `29/48` | `12/24` · `17/24` | `76/96` (`96/96`) | `1` | `19` | `2/48` | `46/48` | [`wide-summary.json`](blind_exam/wide-summary.json) |

**What Round 1 exposed:** Both local controls already had the true box inside their candidate pool on **`96/96` present queries**, yet neither score cutoff could separate present targets from near-miss decoys (6 boards defeated both; on Board 01 an absent decoy scored `0.96386` against the `0.96311` contour cutoff). A reviewer can deal an unseen round (`python deal.py fresh --groups 8`) and run a paired live comparison on the exact same candidate pool using `--method jev-screen --live` — see [`blind_exam/README.md`](blind_exam/README.md) for the full commit-and-reveal workflow.

---

## Offline Deterministic CV, Rotation & Wire Transport Benchmarks

> **Tier: Offline / Local Measurements (Zero Live API Inference; Zero New `requirements.txt` Dependencies).** Implemented in [`fast_cv.py`](fast_cv.py), [`jev.py`](jev.py), and [`finder.py`](finder.py) and regression-tested in [`tests/test_fast_cv_and_transport.py`](tests/test_fast_cv_and_transport.py).

| Component | Offline / Local Measurement | Mechanism & Parity Guarantee |
| --- | --- | --- |
| **`fast_cv.shortlist()`** | **`4.27×` faster** on `1671 × 941` hero board (`96.03 ms → 22.48 ms` median; `14.65 ms` min) | Fused 1D LUT noise subtraction, `2×` integral-image coarse prescreening + `CV_16U` BBDT CCL, and `1 px` finalist contour snapping — exact Rank `#1` (`[1176, 599, 21, 30]`, `IoU 1.0`) and Top-4 box parity. |
| **`fast_cv.foreground()` & `windows()`** | **`4.02×` faster** standalone `foreground()` (`18.13 ms → 4.51 ms`); **`1.88×–3.78×` faster** dense `windows()` | Smooth local background subtraction fallback for heavy multi-stop gradients; preserves `RETR_TREE` frame/hole scale estimation. |
| **`--any-angle` (`fast_cv.match_any_angle`)** | **`192/192`** blind offline rotation trials Top-1; **`0.25°` median error**; `0.9472` upright NCC; `8.57 ms` | Strategy A-72: subpixel-centered 72-angle (`5°` step) tight-bbox template bank + circular parabolic angle interpolation + finalist peak rescore + canonical de-rotation before Jev adjudication. |
| **Pooled `jev.Jev` HTTP transport** | **`50%` fewer burst TCP connections** on loopback `12 + 12` waves (`24 → 12`); **`0` urllib3 pool evictions** | Thread-local `requests.Session` mounting one shared `HTTPAdapter(pool_connections=16, pool_maxsize=16)` with `WeakSet` tracking, deterministic `resp.close()` on retry/error paths, and `client.close()` lifecycle in `finder.find()`. |
| **Image wire encoding & guards** | Baseline JPEG Q90 (`jev.encode(..., jpeg=True)`, `IMWRITE_JPEG_PROGRESSIVE=0`) for 3-ch color tiles (`pyramid.py` `--mode pure`): **`15.3×–17.2×` faster**, **`7.3×–7.5×` smaller** than PNG-1 | Monochrome `finder.py` candidate grids stay lossless PNG-1; binary still-PNG / 8-bit baseline-JPEG validator rejects APNG (`acTL`), progressive/12-bit JPEG (`SOF2`, non-8-bit sample precision), MIME mismatches, truncated streams, and out-of-bounds dimensions (`280–1568 px`, `78,400–2,458,624 px`). |
| **Contract & compression hardening** | Offline unit-verified (`tests/test_fast_cv_and_transport.py`) | AST JSON-value asset ref counting (ignoring object keys), per-field nesting depth `<= 64`, full `score` validation in `validate_answers()`, numeric + RFC 7231 HTTP-date `Retry-After` (`<= 10 s` cap), optional `--compress {none,auto,zstd,gzip}` enforcing `zstd` `window_log <= 23` (`<= 8 MiB`) and `32 MiB` caps, plus `detailed_metrics()` preserving the 4-key default `metrics()` contract. |

---

## Error-Correcting Projective-Plane Screening (`ecoc.py`) — Standalone Offline Module

> **Tier: Standalone Offline-Verified Module ([`ecoc.py`](ecoc.py), [`tests/test_ecoc.py`](tests/test_ecoc.py), [`docs/ecoc-screening.md`](docs/ecoc-screening.md)).** Does not alter the default `finder.py` fast path; live `jev-1.14.0` accuracy on ECOC pools has not yet been measured.

| Design | Cyclic Singer Difference Set | Items / Pools | Pool Geometry & Slot Balance | $d_{\min}$ / $d_0$ | Single / Dual-Target Correction | Visual Tokens (`Q=1` 1-call / `Q>=2` concurrent) |
| --- | --- | ---: | --- | ---: | --- | --- |
| **`PG(2,2)` Fano-7** | `{0, 1, 3} mod 7` | `7 / 7` (size 3) | `840 × 280` strip · 100% cyclic Youden | `4` / `3` | 1 err / 0-err (`pair_min_d = 2`) | `5,632` tok (1 call) / `7,168` tok (7 calls) |
| **`PG(2,3)` Singer-13** | `{0, 1, 3, 9} mod 13` | `13 / 13` (size 4) | `560 × 560` `2×2` · 100% cyclic Youden | `6` / `4` | 2 errs* / 1 err (`pair_min_d = 4`) | `13,568` tok (1 call) / `16,640` tok (13 calls) |

*\*`PG(2,3)` separates distinct targets by `d_min = 6` and the absent codeword by `d_0 = 4`; symmetric 2-of-4 `noul` false negatives rely on companion `choice` log-Bayes-factor evidence on the surviving positive pools to break the absent tie.*

- **Companion-gated decoding (`decode_ecoc()`):** Fuses Noisy-OR pool `noul` log-likelihood with an unbiased uniform-null `choice` log-Bayes-factor, strictly gated by `noul > presence_threshold` and `min_positive_pools >= 2` so forced `choice` on negative pools cannot manufacture false positives.
- **4-level ordered `score` MAD gate (`build_score_question()`, `evaluate_score_gate()`):** Uses official Jev MAD confidence $\max(0, 1 - \sum_i p_i |i - m|)$ ($\text{MAD}_{\text{unif}} = 1.0$ for 4 levels; see [`docs/jev/primitives-and-confidence.md`](docs/jev/primitives-and-confidence.md)) and match tail $p_2 + p_3$ at zero extra visual tokens over shared `state` — accepting crisp `(0.00, 0.02, 0.10, 0.88)` (`MAD=0.86`) and 15%-occluded `(0.02, 0.08, 0.72, 0.18)` (`MAD=0.70`), rejecting topological near-misses `(0.15, 0.75, 0.08, 0.02)` (`p2+p3=0.10`), and escalating bimodal impostors `(0.45, 0.05, 0.05, 0.45)` (`MAD=0.00`, bimodal veto).
- **Dependence-safe e-value abstention:** Provides `conformal_e_value()`, `vovk_wang_average()` (valid under 100% vote correlation), and `TestSupermartingale` (reserving optional stopping strictly for conditionally calibrated waves; unconditional averages require a prespecified `fixed_horizon`; `rlcd_e_value()` is explicitly marked as an uncalibrated heuristic that never emits `reject_null=True`).

---

## Beyond Image Processing: System One Across Code, Search Control & Curation

> **Tier: Standalone Offline-Verified Modules (`--dry-run` default; explicit `--live` opt-in).** Both [`jev_gate.py`](jev_gate.py) (`jev-gate/1.0`, [`docs/jev-pr-gate.md`](docs/jev-pr-gate.md)) and [`jev_metacog.py`](jev_metacog.py) (`jev-metacog/1.0`, [`docs/metacognitive-jev.md`](docs/metacognitive-jev.md)) validate every generated `POST /v1/systemone` payload against [`docs/jev/openapi.json`](docs/jev/openapi.json) offline and enforce strict Jev 1.14 wire, image, MAD confidence, and companion-`noul` gates. Token/cost figures below are offline estimates at `$0.042 / 1M` input tokens (`$0` output tokens).

Because `jev-1.14.0` evaluates mixed parallel questions over any structured JSON + image `state` with free output tokens, the exact same System One architecture generalizes beyond fixed-template logo search to **PR integrity auditing**, **multimodal search-compute routing**, **zero-reference semantic localization**, and **active hard-negative curation**:

| Capability & Module | System One Design (`jev-1.14.0`) | Headers & Packing Discipline | Offline Est. Tokens / Cost | Guide |
| --- | --- | --- | ---: | --- |
| **PR Integrity Gate** ([`jev_gate.py`](jev_gate.py)) | **1 batched pure-text call/chunk (`8` questions):** `6` atomic `noul` checks (`hardcodes_coordinates`, `hardcodes_palette`, `peeks_at_labels`, `suppresses_failures`, `leaks_secrets`, `uses_jev_genuinely`) + 5-level `engineering_craft` `score` (`MAD_unif = 1.2`) + 3-way `verdict` `choice` (`p_max / p_second` + `--verify-order` cyclic rotation); exits `0` / `2` / `3` / `1` | Omits `TypeSafe-Danger-Zone-Images`; strict UTF-8 no-BOM, finite JSON, depth `<= 64`, `32k/64k` default (`262k` w/ `--long-context`) | `~2,400` tok / **`~$0.00010`** *(~100-line PR)* | [`docs/jev-pr-gate.md`](docs/jev-pr-gate.md) |
| **Multimodal Metacognitive Router** ([`jev_metacog.py`](jev_metacog.py) `route`) | Fuses `896 px` board overview + `280 × 280` reference + pre-bucketed OpenCV telemetry (`1,486` proposals, `top_corr = 0.980`, `corr_margin = 0.127` on `HZicDELakAAsa1W.jpg`) in **1 shared `state`** (`target_present`, in-request reversed `scene_regime`/`multiplicity`, `needs_rotation`, `cv_shortlist_reliable`, 4-level `visual_difficulty` MAD) → routes across 6 strategies | `TypeSafe-Danger-Zone-Images: true`; 1x image encoding across 8 parallel questions; zero extra round-trip for order debiasing | `3,181` tok / **`~$0.000134`** *(1 router call)* | [`docs/metacognitive-jev.md`](docs/metacognitive-jev.md) |
| **Zero-Reference & Hybrid Semantic Search** ([`jev_metacog.py`](jev_metacog.py) `semantic`) | Composable `text_only` (**zero reference PNG**, impossible for OpenCV), `reference_only`, or `hybrid` (`--reference` + `--where` predicate) across overlapping Wave 1 tiles (`noul` + `box` + 4-level `score`) → `2.5×` zoom-refine Wave 2 + exact `unmap_box` + companion-`noul` & MAD abstention | `TypeSafe-Danger-Zone-Images: true`; every tile strictly `[280, 1568]` px; skips Wave 2 completely when Wave 1 `noul` rejects | `10,272` W1 / `14,547` max / **`~$0.000611`** *(`text_only`, 8 tiles)* | [`docs/metacognitive-jev.md`](docs/metacognitive-jev.md) |
| **Active Blind-Exam Decoy Curator** ([`jev_metacog.py`](jev_metacog.py) `curate`) | Generates 9 deterministic structural mutations (incl. exact-copy control) or loads `--candidates-dir`; evaluates `is_identical` (`noul`) + 4-level `silhouette_similarity` (`score`), strictly rejecting duplicates (`> 0.15`), flagging bimodal ratings (`MAD < 0.50`) as `ambiguous`, and ranking top-K hard negatives | `TypeSafe-Danger-Zone-Images: true`; packs `reference` + all candidates **once** in shared `state` (**47.4%–49.4% visual token savings** across `2 × N` questions, auto-chunked `<= 64k/32k` & `32 MiB`) | `5,846` tok / **`~$0.000246`** *(9 candidates, 1 call)* | [`docs/metacognitive-jev.md`](docs/metacognitive-jev.md) |

### Try Beyond-Vision Modules (1-Line `--dry-run` & `--live` Commands)

All commands default to offline `--dry-run` (zero network access, zero API key reads); pass `--live` explicitly with `TYPESAFE_API_KEY` (or `--key-file PATH`) to execute against `https://api.typesafe.ai/v1/systemone`:

```sh
# 1. PR Integrity Gate — offline dry-run (default) vs live audit of current diff
python jev_gate.py --base origin/main --verify-order
python jev_gate.py --base origin/main --verify-order --live --json-out gate.json --markdown-out comment.md

# 2. Multimodal Metacognitive Search Controller — offline dry-run vs live routing plan
python jev_metacog.py route assets/HZicDELakAAsa1W.jpg assets/typesafeLogo.png --dry-run
python jev_metacog.py route assets/HZicDELakAAsa1W.jpg assets/typesafeLogo.png --live --json-out route_plan.json

# 3. Zero-Reference Semantic Search (no reference PNG!) — offline dry-run vs live
python jev_metacog.py semantic assets/HZicDELakAAsa1W.jpg --query "two interlocking isometric hexagons forming an 8-hole vertical prism" --dry-run
python jev_metacog.py semantic assets/HZicDELakAAsa1W.jpg --query "two interlocking isometric hexagons forming an 8-hole vertical prism" --live --json-out semantic_hit.json

# 4. Active Blind-Exam Decoy Curator — offline dry-run vs live hard-negative ranking
python jev_metacog.py curate assets/typesafeLogo.png --dry-run
python jev_metacog.py curate assets/typesafeLogo.png --live --json-out curated_decoys.json
```

---

## Honest Limits & Failure Modes

Following [`RESEARCH.md`](RESEARCH.md) and [`docs/jev/jaggedness-and-craft.md`](docs/jev/jaggedness-and-craft.md):

1. **Repeat variance on near-ties:** Live Jev probabilities can drift slightly across identical requests — the `16/16` letter result repeated as `15/16` on absent case 8 prior to the [Issue #5](https://github.com/josh-p-dev/jev_logo_finder/issues/5) margin gate. Always test abstention margins under repeated trials.
2. **Synthetic suite shortcuts & blind-exam scope:** In [`benchmarks/loops.json`](benchmarks/loops.json), every target has one enclosed hole while distractors have zero or two; in [`benchmarks/letters.json`](benchmarks/letters.json), absent boards share one polarity and sequence position. [`blind_exam/`](blind_exam/README.md) removes hole-count shortcuts and separates solver freeze from deal seed — Blind Round 2 measured live `--mode rank` (`47/48` clean boards, frozen Round 2 solver) on a fresh draw of the two constant-topology families, while real-world photographs, unseen logo families, and live post-`fast_cv.py` blind rounds remain to be measured.
3. **Single-model correlated votes:** Latin-square quadrant rotation eliminates *positional* bias, not shared perceptual errors made by `jev-1.14.0` across permutations (which is why [`example/absent.json`](example/absent.json) placed `6/8` votes on one decoy before companion `Noul = 0.11` vetoed it).
4. **Segmentation and budget tradeoffs:** Default `--mode hybrid --screen 4` misses touching or disconnected strokes (use `--screen 12` or `--mode auto`). On ambiguous boards, `--mode auto` can traverse clear-pair → screen 12 → four grids → tile pyramid and spend more tokens than the baseline. In `--mode pure`, coarse pruning can drop small marks, and hero boxes hit `4/4` at `IoU >= 0.5` (`0.546–0.686`) rather than pixel-exact contours.
5. **Offline-only coverage on newer modules:** `ecoc.py`, `jev_gate.py`, `jev_metacog.py`, `--any-angle` de-rotation, and the `blind-exam-v1` Round 1 controls are verified offline/locally (including OpenAPI contract validation and mock oracles) and should not be conflated with live `jev-1.14.0` accuracy until calibrated in paired live runs.

---

## Verify Locally & CI Quality Gates

All **5 GitHub Actions checks** — [`checks.yml`](.github/workflows/checks.yml) (`Python 3.10`, `3.13`) and [`quality-gates.yml`](.github/workflows/quality-gates.yml) (`hygiene`, `Python 3.11`, `3.12`) — run completely offline with zero API key:

```sh
ruff check .
python tools/check_docs.py
python scripts/check_repo_hygiene.py
python -m unittest discover -s tests -v
python finder.py assets/HZicDELakAAsa1W.jpg assets/typesafeLogo.png --offline --replay
python benchmarks/loops.py
python benchmarks/letters.py
cmp benchmarks/letters.json results/letters/manifest.json
cmp benchmarks/loops.json results/loops/manifest.json
python benchmark.py results/letters/manifest.json
```

The offline test suite recomputes all 14 saved benchmark reports from their boxes and frozen manifests, validates `jev.py` multipart wire contracts and real loopback pooling, checks `fast_cv.py` parity and rotation recovery, verifies `ecoc.py` math, validates `jev_gate.py` and `jev_metacog.py` OpenAPI 3.1 payloads, calibration gates, coordinate unmapping, and mock oracles, and checks `blind_exam/` SHA-256 commitments (`python -m unittest discover -s blind_exam -p "test_*.py" -v`). Paid benchmarking and beyond-vision live calls always require an explicit `--live` flag.

---

## Repository & Documentation Map

### Core Solver
| Path | Purpose |
| --- | --- |
| [`finder.py`](finder.py) | Main CLI & search orchestrator (`--mode hybrid/auto/pure/rank`, `--where`, `--screen 4..16`, `--quarter-turns`, `--any-angle`, `--compress`, `--offline`, `--replay`) |
| [`jev.py`](jev.py) | Thread-safe pooled multipart `jev-1.14.0` client, binary image & contract validator, `zstd`/`gzip` compression, `score` validation, telemetry |
| [`fast_cv.py`](fast_cv.py) | Accelerated deterministic CV frontend (`foreground`, `shortlist`, `windows`, `ink_layers`, Strategy A-72 `match_any_angle`) |
| [`imaging.py`](imaging.py) | EXIF-upright image loader and automatic contrasting alpha matte for transparent PNGs |
| [`ranking.py`](ranking.py) · [Decision rules](docs/jev/rank.md) | Shared-state visual ranking, `--where` quadrant eligibility, deterministic Hausdorff stroke check, and tie abstention |
| [`pyramid.py`](pyramid.py) · [`windows.py`](windows.py) | Zero-CV overlapping tile pyramid + causal `show`/`hide` deletion control (`--mode pure`) and dense multi-scale window reference |

### Verification & Audit
| Path | Purpose |
| --- | --- |
| [`replay.py`](replay.py) · [`proof.py`](proof.py) | Zero-key offline interactive `replay.html` generator (with `show`/`hide` mask toggle) and four-grid visual proof sheet renderer |
| [`blind_exam/`](blind_exam/README.md) | Cryptographically committed 48-board blind exam protocol (`blind-exam-v1` & Round 2 verification instructions, `frozen.json`, `protocol.sha256`, Round 1 summaries) |
| [`tools/intent_demo.py`](tools/intent_demo.py) · [`tools/blind_predict.py`](tools/blind_predict.py) · [`tools/blind_compare.py`](tools/blind_compare.py) | Offline two-copy intent HTML builder (`results/intent.html`), blind-exam runner, and commitment-verifying paired scorer |
| [`example/`](example/trials.json) | Recorded live `jev-1.14.0` JSON receipts ([`auto.json`](example/auto.json), [`rank.json`](example/rank.json), [`left.json`](example/left.json), [`right.json`](example/right.json), [`run.json`](example/run.json), [`absent.json`](example/absent.json), [`pure.json`](example/pure.json), [`trials.json`](example/trials.json)) and visual proofs (`auto.jpg`, `proof.png`, `replay.jpg`) |
| [`benchmark.py`](benchmark.py) · [`benchmarks/letters.py`](benchmarks/letters.py) · [`benchmarks/loops.py`](benchmarks/loops.py) · [`RESEARCH.md`](RESEARCH.md) | Reproducible synthetic generators, 14 archived live benchmark runs, experiment log, and methodology |
| [`tools/check_docs.py`](tools/check_docs.py) · [`scripts/check_repo_hygiene.py`](scripts/check_repo_hygiene.py) · [`docs/quality-gates.md`](docs/quality-gates.md) | OpenAPI 3.1 JSON Schema validator (10 examples), local Markdown link checker, and repository/secret/telemetry hygiene gates |

### Bonus Research / Rigor *(Standalone Offline-Verified Modules)*
| Path | Purpose |
| --- | --- |
| [`ecoc.py`](ecoc.py) · [`docs/ecoc-screening.md`](docs/ecoc-screening.md) | Standalone `PG(2,2)` / `PG(2,3)` projective-plane screening, Shared-State Packing Law, 4-level `score` MAD gate, and dependence-safe e-value abstention |
| [`jev_gate.py`](jev_gate.py) · [`docs/jev-pr-gate.md`](docs/jev-pr-gate.md) | System One PR integrity gate (`jev-gate/1.0`): audits diffs & benchmark receipts in one pure-text parallel call (`6 noul` + 5-level `score` MAD + `choice` separation & `--verify-order`) |
| [`jev_metacog.py`](jev_metacog.py) · [`docs/metacognitive-jev.md`](docs/metacognitive-jev.md) | Multimodal metacognitive router (`route`), zero-reference & hybrid semantic tile search (`semantic`), and shared-state active blind-exam decoy curator (`curate`) (`jev-metacog/1.0`) |

### Agent & Jev 1.14 Reference
- [`AGENTS.md`](AGENTS.md) · [`docs/jev/README.md`](docs/jev/README.md) — Agent-native Jev 1.14 index: [`rank.md`](docs/jev/rank.md), [`api-reference.md`](docs/jev/api-reference.md), [`primitives-and-confidence.md`](docs/jev/primitives-and-confidence.md), [`images-and-box.md`](docs/jev/images-and-box.md), [`patterns-and-cookbooks.md`](docs/jev/patterns-and-cookbooks.md), [`jaggedness-and-craft.md`](docs/jev/jaggedness-and-craft.md), [`python-sdk.md`](docs/jev/python-sdk.md), [`vision-search-playbook.md`](docs/jev/vision-search-playbook.md), [`official-skill.md`](docs/jev/official-skill.md) ([MIT notice](docs/jev/LICENSE-typesafe.txt)), [`openapi.json`](docs/jev/openapi.json), and [`llms.txt`](docs/jev/llms.txt).
