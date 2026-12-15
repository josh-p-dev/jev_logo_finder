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

Find a tiny `21 × 30 px` logo in a crowded `1,671 × 941 px` board — with zero-hallucination abstention and natural-language visual-context filtering — in **one `POST /v1/systemone` request (on clear matches and ranked pools)** powered by [TypeSafe AI’s Jev (`jev-1.14.0`)](https://docs.typesafe.ai/images). Local code proposes boxes and verifies stroke geometry; **Jev supplies the perceptual, visual-context, and presence judgments classical CV cannot compute.**

**[Watch the 60 fps Director's Cut](https://josh-p-dev.github.io/jev_logo_finder/nightmix.html)** · **[Interactive Showcase](https://josh-p-dev.github.io/jev_logo_finder/)** · **[Round 1 Blind Exam Viewer (32/48 offline)](https://josh-p-dev.github.io/jev_logo_finder/challenge.html)** · **[60 fps Film Release](https://github.com/josh-p-dev/jev_logo_finder/releases/tag/nightmix-film-v1)**

Zero setup required: play the interactive film or inspect live recorded receipts directly in your browser, or download the 60 fps MP4 masters ([35.5s master](https://github.com/josh-p-dev/jev_logo_finder/releases/download/nightmix-film-v1/Find-this-Nightmix.mp4) · [15s cut](https://github.com/josh-p-dev/jev_logo_finder/releases/download/nightmix-film-v1/Find-this-Nightmix-15s.mp4) · [offline player](https://github.com/josh-p-dev/jev_logo_finder/releases/download/nightmix-film-v1/Find-this-Replay.html)) from the [60 fps Film Release](https://github.com/josh-p-dev/jev_logo_finder/releases/tag/nightmix-film-v1).

<p align="center">
  <a href="https://josh-p-dev.github.io/jev_logo_finder/nightmix.html">
    <img src="https://josh-p-dev.github.io/jev_logo_finder/nightmix-cover.jpg" alt="Watch the 60 fps Director's Cut — beat-synced interactive film with 5 recorded evidence pauses" width="460">
  </a>
</p>

<p align="center">
  <em>Click the poster to open the 60 fps Director's Cut (pause on all 5 recorded receipts or scrub at 0.5× speed — bright flashes &amp; fast cuts).</em>
</p>

<p align="center"><img src="assets/readme/divider-rail.svg" alt="" width="100%"></p>

## Why Jev Makes It Cooler

### 1. Perceptual Rescue & Zero-Hallucination Abstention

<p align="center">
  <img src="assets/readme/abstention-proof.svg" alt="Three recorded jev-1.14.0 proofs: Blind Round 2 47/48 with 0 false alarms, absent decoy veto 6/8 forced votes overruled by noul 0.11, and causal mask deletion dropping 0.85 to 0.04" width="100%">
</p>

- **Blind Round 2 (`47/48` live, `0` false alarms):** On [cryptographically committed Blind Round 2](https://github.com/josh-p-dev/jev_logo_finder/issues/20#issuecomment-7721375647) (48 unseen boards, 144 queries, `--where` off, 1 request/query, `487,440` input tokens = `$0.02047` total), **`--mode rank` cleared `47/48` boards (`95/96` present hits, `48/48` absent rejections)** — beating frozen NCC `wide` (`26/48`, **`+21` boards, `0` regressions**) and local top-3 + strokes (`31/48`, **`+16` boards** purely from Jev reordering).
- **Decoy veto (`example/absent.json`) & causal mask deletion (`example/pure.json`):** Erasing the logo from the hero board still drove **6 of 8** forced localization votes onto decoy `#1`, yet Jev's companion `noul` dropped to **`0.11`** and abstained cleanly (`box_xywh: null`, `exit 2`). In Zero-CV `--mode pure`, erasing only the predicted `20 × 26` box (`show` vs `hide`) collapsed Jev's presence score **`0.85 → 0.04`** (`Δ -0.81`).
- **General 1-request visual-context `--where` (`ranking.py`):** Passing `--mode rank --where "..."` on any board extracts both tight `280 × 280` stroke crops and wide board-aspect visual-context crops alongside atomic Jev routing (`need_visual` / `need_position`) in **one single `POST /v1/systemone` request**, ranking eligible copies by `P(visual) × P(eligible)` and cleanly abstaining (`exit 2`) if none satisfies the prompt ([`docs/jev/rank.md`](docs/jev/rank.md)).
- **Deliberate `48/48` ablation & the single miss:** Full-pool stroke geometry cleared `48/48` only on clean, single-copy synthetic boards with zero instructions — it cannot handle `--where` visual-context filtering, pixel-identical duplicate disambiguation, semantic abstention, or fixed-NCC threshold collapse (`26/48 → 47/48`), where Jev takes over — **[Replay the one miss — Rank `#5`, `1.4 px` (frozen Round 2 solver, HTML)](https://github.com/josh-p-dev/jev_logo_finder/releases/download/blind-exam-v2-rc1/Rank-five.html)** · **[Rescore all 144 queries — ZIP (frozen Round 2 solver)](https://github.com/josh-p-dev/jev_logo_finder/releases/download/blind-exam-v2-rc1/Jev-Round-2.zip)** ([compare all 4 methods](RESEARCH.md#blind-round-2) · [verify offline](blind_exam/README.md#reproduce-round-2)).

> **Provenance & 1-line check:** Blind Round 2 (`47/48`) and the recorded `1,486`-proposal receipts belong to [`blind-exam-v2-rc1` (frozen Round 2 solver, `e34a049`)](https://github.com/josh-p-dev/jev_logo_finder/tree/blind-exam-v2-rc1). Current `main` uses [`fast_cv.py`](fast_cv.py) (`1,479` proposals on the hero board, identical Rank `#1` `[1176, 599, 21, 30]` and Top-4 box parity) — verify offline with `python finder.py assets/HZicDELakAAsa1W.jpg assets/typesafeLogo.png --offline`.

### 2. Real `jev-1.14.0` API Physics — Shared-State Packing Law

<p align="center">
  <img src="assets/readme/packing-law.svg" alt="Jev 1.14.0 shared-state packing signal flow: reference encoded once in state across parallel noul fan-out with free output tokens" width="100%">
</p>

On the `1,671 × 941 px` [hero puzzle](assets/HZicDELakAAsa1W.jpg) (target mark `21 × 30 px` at `(1186, 614)`), combining **fast local candidate shortlisting with 1-call shared-`state` Jev verification** lets `--mode auto` settle a clear pair in **1 request · `361.1 ms` single (`391.5 ms` 4-trial median) · `955` input tokens · `$0.000040`** — **`6.0×` fewer tokens (`83%` savings)** than our recorded 4-grid `--mode hybrid` baseline (`5,720` tok, `521.7 ms` med) and **`33.3×` fewer tokens & `2.8×` faster median** than our recorded 13-call Zero-CV `--mode pure` sweep (`31,819` tok, `1,083.6 ms` med). For multi-crop and multi-question fan-out (`--mode rank` scoring 12 crops + parallel `--where` context crops in 1 call, and `ecoc.py`), placing the reference once in `state` avoids re-billing it per question (with **free output tokens** and without multiplying against the `32 MiB` expanded request cap, [`docs/jev/images-and-box.md`](docs/jev/images-and-box.md)).

When evaluating `T` candidate images with `Q` parallel questions per image, this packing law gives the exact threshold where `T` concurrent shared-`state` calls cost fewer visual tokens than packing all images into one request:

$$(T - 1)\,V_{\text{ref}} < T(Q - 1)\,V_p$$

- **`--mode auto` (2-crop clear-pair probe):** `2` crops → **`1` Jev request**, **`361.1 ms`** single ([`example/auto.json`](example/auto.json)) / **`391.5 ms`** 4-trial median ([`example/trials.json`](example/trials.json)), **`955` input tokens** (`$0.000040`), **`4/4` exact** (`[1176, 599, 21, 30]`, `noul = 0.78` vs `0.02`).
- **`--mode rank` (12-crop pool + stroke check):** `1,486` proposals *(frozen Round 2 solver)* → `12` crops → **`1` Jev request**, **`366.4 ms`** ([`example/rank.json`](example/rank.json)), **`3,385` input tokens** (`$0.000142`), Rank `#1` (`noul = 0.77` vs `0.06`), stroke error **`2.20 px`** (limit `4.0 px`).

<p align="center">
  <img src="assets/readme/target-loupe.png" alt="Recorded 1-request jev-1.14.0 rank localization on the 1671x941 puzzle: target locked at [1176, 599, 21, 30] with 0.77 Noul and 2.20 px stroke error in 366.4 ms" width="100%">
</p>

### 3. Zero-Key Offline Verification & Explore

Every live run exports a self-contained offline receipt: step through every search stage and toggle **`show` vs `hide`** with [`replay.py`](replay.py) (`replay.html`), or render the 4-grid balanced vote proof sheet with [`proof.py`](proof.py) (`proof.png`).

**[Round 1 Blind Exam Viewer (32/48 offline)](https://josh-p-dev.github.io/jev_logo_finder/challenge.html)** · **[60 fps Film Release (Latest)](https://github.com/josh-p-dev/jev_logo_finder/releases/tag/nightmix-film-v1)** · **[Round 1 release](https://github.com/josh-p-dev/jev_logo_finder/releases/tag/blind-exam-v1)** · [Round 2 release (frozen Round 2 solver)](https://github.com/josh-p-dev/jev_logo_finder/releases/tag/blind-exam-v2-rc1) · [Blind exam protocol](blind_exam/README.md) · [Experiment log](RESEARCH.md) · [ECOC screening](docs/ecoc-screening.md) · [PR integrity gate](docs/jev-pr-gate.md) · [Metacognitive Jev](docs/metacognitive-jev.md) · [Jev 1.14 guide](docs/jev/README.md) · [CI quality gates](docs/quality-gates.md) · [Review history](https://github.com/josh-p-dev/jev_logo_finder/pulls?q=is%3Apr+is%3Aclosed)

<p align="center"><img src="assets/readme/divider-rail.svg" alt="" width="100%"></p>

## System Architecture

Deterministic code owns segmentation, geometry, coordinate unmapping, search trees, and abstention gates; Jev `jev-1.14.0` owns atomic perceptual judgments (`noul`, `choice`, `box`, `score`) over [`jev.py`](jev.py)'s pooled multipart client (strict `280–1568 px` / `<= 32 MiB` still-PNG or baseline-JPEG validation, AST asset ref counting, nesting depth `<= 64`, optional `zstd`/`gzip`).

```mermaid
flowchart TD
    IN["Board + Reference (imaging.py EXIF + alpha matte)"] --> MODE{"CLI Route (--mode)"}
    MODE -->|"--mode rank"| POOL["Up to 12 crops -> 1-req Jev Noul + optional --where visual-context and quadrant Noul"]
    POOL --> RCHK{"Unique best stroke error at most 4 px in top 3 eligible and no valid tie?"}
    RCHK -->|"Yes"| OUT["Verified box_xywh + center_xy + marked.jpg + crop.png (exit 0)"]
    RCHK -->|"No"| ABS["Clean Abstention (box_xywh: null, exit 2)"]

    MODE -->|"--mode auto"| PROBE{"2-crop Lowe-ratio probe: 1-req Noul at least 0.75 vs at most 0.25?"}
    PROBE -->|"Yes"| OUT
    PROBE -->|"No -> widen to screen = 12"| SCR["1-req parallel Noul over shared reference state"]

    MODE -->|"--mode hybrid (default)"| RET{"--screen K (4..16)"}
    RET -->|"K = 4"| GRID["4 Concurrent Latin-Square 2x2 Grids: Box + Choice + Noul"]
    RET -->|"K = 5..16"| SCR

    SCR -->|"clear hit"| OUT
    SCR -->|"top Noul below 0.25 (full)"| AUTOCHK{"--mode auto and not no_screen_support?"}
    SCR -->|"ambiguous top-4"| GRID

    GRID -->|"median Noul above 0.5 and unanimous (or separated() split margin at least 0.25)"| OUT
    GRID -->|"absent veto (e.g. Noul 0.11) or failed split"| AUTOCHK
    AUTOCHK -->|"No"| ABS
    AUTOCHK -->|"Yes: escalate"| PYR

    MODE -->|"--mode pure (zero CV)"| PYR["pyramid.py: overlapping tiles (Box + Noul) -> IoU fusion -> 1-req show/hide verify"]
    PYR -->|"unique cluster: show above 0.5, hide at most 0.5, IoU at least 0.25"| OUT
    PYR -->|"No"| ABS

    OUT --> REP["Zero-key offline audit: replay.py (replay.html) + proof.py"]
    ABS --> REP
```

<p align="center"><img src="assets/readme/divider-rail.svg" alt="" width="100%"></p>

## Quickstart: Offline Replay & Live CLI

Use Python 3.10+. **No API key or network access is needed** to inspect recorded live runs:

```sh
python -m pip install -r requirements.txt
python replay.py assets/HZicDELakAAsa1W.jpg assets/typesafeLogo.png example/pure.json replay.html
python proof.py assets/HZicDELakAAsa1W.jpg assets/typesafeLogo.png example/run.json proof.png
```

Open `replay.html` in any browser (**← →** steps stages, **↑ ↓** compares candidates; toggle **Hide the predicted region** to see Jev's recorded score drop **`0.85 → 0.04`**). Swap `example/pure.json` for [`example/rank.json`](example/rank.json), [`example/auto.json`](example/auto.json), [`example/run.json`](example/run.json), or [`example/absent.json`](example/absent.json), or browse zero-setup in the **[Live Interactive Showcase](https://josh-p-dev.github.io/jev_logo_finder/)** and **[Round 1 Blind Exam Viewer (32/48 offline)](https://josh-p-dev.github.io/jev_logo_finder/challenge.html)**. *(Generated `replay.html` embeds both input images offline; share only when those images may be shared.)*

To search a new board live, set `TYPESAFE_API_KEY` (or place a single-line key in gitignored `typesafeAPI_key.txt` / `--key-file PATH`). Live runs upload cropped/framed images to `https://api.typesafe.ai/v1/systemone` (`jev-1.14.0`) and incur API charges; `--mode auto`, `--mode pure`, and `--mode rank --where` send context/tile pixels surrounding candidates.

```sh
python finder.py assets/HZicDELakAAsa1W.jpg assets/typesafeLogo.png --mode rank --replay        # 1-req 12-crop rank + stroke check (supports --where "...")
python finder.py assets/HZicDELakAAsa1W.jpg assets/typesafeLogo.png --mode auto --replay        # 1-req 2-crop clear-pair -> screen 12 -> pure fallback
python finder.py assets/HZicDELakAAsa1W.jpg assets/typesafeLogo.png --screen 12                 # Wide screen (4..16) for touching / multi-ink marks
python finder.py assets/HZicDELakAAsa1W.jpg assets/typesafeLogo.png                             # Default hybrid: 4 concurrent Latin-square 2x2 grids
python finder.py assets/HZicDELakAAsa1W.jpg assets/typesafeLogo.png --mode pure                 # Zero-CV tile pyramid + causal show/hide deletion check
python finder.py assets/HZicDELakAAsa1W.jpg assets/typesafeLogo.png --any-angle                 # 0..360 deg de-rotation (or --quarter-turns for 90/180/270)
python finder.py assets/HZicDELakAAsa1W.jpg assets/typesafeLogo.png --mode auto --compress auto # Optional HTTP zstd (window_log<=23) / gzip
python finder.py assets/HZicDELakAAsa1W.jpg assets/typesafeLogo.png --offline --replay          # Zero-key local proposal only (cannot verify presence)
```

- **Flags & guards:** `--where` requires `--mode rank`; `--json PATH` writes the full JSON receipt directly; `--mode pure` disallows `--screen > 4`, `--quarter-turns`, and `--any-angle`; `--offline` requires `--mode hybrid --screen 4` (rotation flags allowed); `--out DIR` defaults to `results`.
- **Coordinates & exit codes:** Zero-based `[x, y, w, h]` boxes with automatic EXIF orientation and contrasting alpha matte (`imaging.py`). Exits `0` on hit (or non-empty `--offline` proposal), `2` on clean abstention (`box_xywh: null`), and `1` on input or API errors (HTTP failures are never coerced into `"absent"`).

<p align="center"><img src="assets/readme/divider-rail.svg" alt="" width="100%"></p>

## Verified Live Jev API Benchmarks (`jev-1.14.0`)

> **Tier: Verified Live `jev-1.14.0` API Runs.** Archived verbatim under `example/` and `benchmarks/runs/` and recomputed automatically by [`tests/test_evidence.py`](tests/test_evidence.py). Pricing: `$0.042 / 1M` input tokens (`$0` output tokens).

### 1. Hero Puzzle (`1671 × 941`, 4 Rotated Live Trials per Route) & Target-Absent Control

| Live Route | Median Wall Time | Range (4 Trials) | Requests / Waves | Median Upload | Input Tokens (Est. Cost) | Exact Boxes / Result | Evidence |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| **Auto (`--mode auto`)** | **`391.5 ms`** *(Trial 1: `361.1 ms`)* | `343.3–568.7 ms` | `1` / `1` | `46,855 B` | **`955`** (`~$0.000040`) | **`4/4` exact** (`[1176, 599, 21, 30]`, `IoU 1.000`; `clear_pair` `0.78` vs `0.02`) | [`auto.json`](example/auto.json) · [`trials.json`](example/trials.json) |
| **Rank (`--mode rank`)** | **`366.4 ms`** *(1 run)* | — | `1` / `1` | `185,411 B` | **`3,385`** (`~$0.000142`) | **`1/1` exact** (`[1176, 599, 21, 30]`, Rank `#1`, `noul 0.77` vs `0.06`, stroke gap `2.20 px`) | [`rank.json`](example/rank.json) |
| **Balanced grids (`--mode hybrid`)** | `521.7 ms` *(earlier single run: `415.0 ms`)* | `468.0–1,716.4 ms` | `4` / `1` | `320,857 B` | `5,720` (`~$0.000240`) | **`4/4` exact** (`8/8` votes, median `Noul 0.93`, `IoU 1.000`) | [`trials.json`](example/trials.json) · [`run.json`](example/run.json) |
| **Screen 12 (`--screen 12`)** | `708.2 ms` | `553.4–1,180.8 ms` | `1` / `1` | `185,411 B` | `3,385` (`~$0.000142`) | **`4/4` exact** (`IoU 1.000`) | [`trials.json`](example/trials.json) |
| **Jev-only (`--mode pure`)** | `1,083.6 ms` *(exact med `1,083.55 ms`)* | `804.0–2,633.3 ms` | `13` / `2` | `2,157,509 B` | `31,819` (`~$0.001336`) | `0/4` exact (`4/4` hits `IoU 0.546–0.686`; causal mask `0.85 → 0.04`) | [`pure.json`](example/pure.json) · [`trials.json`](example/trials.json) |
| **Target-absent control (Balanced grids)** | `472.6 ms` *(1 run)* | — | `4` / `1` | — *(not recorded)* | `5,720` (`~$0.000240`) | **`6/8` decoy votes vetoed by median `Noul = 0.11`** → clean abstention (`exit 2`) | [`absent.json`](example/absent.json) |

*Note:* [`example/auto.json`](example/auto.json) (`361.1 ms`, `38.9 ms` local CV) is Trial 1 of [`example/trials.json`](example/trials.json) and [`example/pure.json`](example/pure.json) (`2,633.3 ms`) is Trial 2; [`example/run.json`](example/run.json) (`415.0 ms`, `82.0 ms` local CV) is the earlier standalone single-run receipt outside the 4-trial batch.

<details>
<summary>Why rotate the 2×2 grid? Inspect the four recorded Latin-square layouts (<code>example/proof.png</code>)</summary>

A model biased toward one quadrant casts equal votes for every candidate across four Latin-square rotations (`box` + `choice` + companion `noul` over shared `state`). Regenerate offline: `python proof.py assets/HZicDELakAAsa1W.jpg assets/typesafeLogo.png example/run.json proof.png`.

![Green rectangles are Jev's returned boxes in the four shuffled views](example/proof.png)

</details>

### 2. Multi-Board Live Generalization Suites (`benchmarks/runs/`) & Round 1 Offline Baselines

Present cases require `IoU >= 0.5`; absent cases pass only on clean abstention. See [`RESEARCH.md`](RESEARCH.md) for methodology, the [Issue #5](https://github.com/josh-p-dev/jev_logo_finder/issues/5) `separated()` margin rule (`winner > 0.5`, `runner-up <= 0.5`, `margin >= 0.25`) added after absent case 8 flipped on repeat, and full caveats.

| Suite & Live Route | Present Hits | Absent Rejections | Total | Requests | Input Tokens | Median ms | Archive |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **12-Board Near-Miss (`loops.json`) — Balanced grids** | `6/6` | `5/6` | `11/12` (1 FA) | `54` | `77,286` | `522` | [`loops/base.json`](benchmarks/runs/loops/base.json) |
| **12-Board Near-Miss — Auto** | `5/6` | `6/6` | `11/12` (1 miss) | `35` | `82,581` | `675` | [`loops/auto.json`](benchmarks/runs/loops/auto.json) |
| **12-Board Near-Miss — Screen 12** | **`6/6`** | **`6/6`** | **`12/12`** | **`32`** | **`69,220`** | `814` | [`loops/wide.json`](benchmarks/runs/loops/wide.json) |
| **16-Board Letters (`letters.json`) — Sealed Balanced grids** | `6/12` | `4/4` | `10/16` | `64` | `91,520` | `332` | [`sealed/base.json`](benchmarks/runs/sealed/base.json) |
| **16-Board Letters — Sealed Screen 12 / Auto** | **`12/12`** | **`4/4`** | **`16/16`** | `40` / `44` | `88,480` / `90,406` | `1,100` / `965` | [`sealed/wide.json`](benchmarks/runs/sealed/wide.json) · [`sealed/auto.json`](benchmarks/runs/sealed/auto.json) |
| **16-Board Letters — Sealed Jev-only (`--mode pure`)** | `7/12` | `4/4` | `11/16` | `130` | `317,748` | `754` | [`sealed/pure.json`](benchmarks/runs/sealed/pure.json) |
| **16-Board Letters — Review repeat (Auto / Screen 12)** | `12/12` | `3/4` | **`15/16`** *(case 8 flip)* | `38` / `40` | `74,950` / `88,480` | `888` / `1,217` | [`review/auto.json`](benchmarks/runs/review/auto.json) · [`review/wide.json`](benchmarks/runs/review/wide.json) |
| **16-Board Letters — Post-Issue #5 (Auto / Screen 12)** | **`12/12`** | **`4/4`** | **`16/16`** | `48` / `40` | `96,126` / `88,480` | `1,271` / `2,465` | [`margin/auto.json`](benchmarks/runs/margin/auto.json) · [`margin/wide.json`](benchmarks/runs/margin/wide.json) |

**Cryptographically Committed Blind Exam Round 1 (`blind-exam-v1`, Offline Local Baselines):** Built for frozen commit [`48e785b`](https://github.com/josh-p-dev/jev_logo_finder/tree/48e785b5d5fc7a786387a341ec3ad8f115ece671) across 48 constant-topology boards (24 Orchard `0`-hole + 24 Radial `1`-hole, 144 queries; SHA-256 committed in [`blind_exam/commitment.txt`](blind_exam/commitment.txt) & [`blind_exam/protocol.sha256`](blind_exam/protocol.sha256)). Both local controls had `96/96` targets in pool yet failed to separate near-miss decoys (Board 01 absent decoy `0.96386` vs `0.96311` cutoff): **Contour (`local`) `32/48`** (`24/24` Orchard, `8/24` Radial, `14/48` FA, [`local-summary.json`](blind_exam/local-summary.json)) and **Wide (`screen-12`) `29/48`** (`12/24` Orchard, `17/24` Radial, `2/48` FA, [`wide-summary.json`](blind_exam/wide-summary.json)). Inspect all 48 boards in the **[Round 1 Blind Exam Viewer (32/48 offline)](https://josh-p-dev.github.io/jev_logo_finder/challenge.html)** or see [`blind_exam/README.md`](blind_exam/README.md).

<p align="center"><img src="assets/readme/divider-rail.svg" alt="" width="100%"></p>

## Offline Deterministic CV, Transport & Standalone Research Modules

> **Tier: Offline / Local Verified (Zero Live API Inference).** Local CV speedups below are PR #23 local micro-benchmark timings (not committed JSON receipts); standalone modules default to `--dry-run`, validate all `POST /v1/systemone` payloads against [`docs/jev/openapi.json`](docs/jev/openapi.json), and require explicit `--live` opt-in.

- **Accelerated CV & Pooled Transport ([`fast_cv.py`](fast_cv.py), [`jev.py`](jev.py), [`tests/test_fast_cv_and_transport.py`](tests/test_fast_cv_and_transport.py)):** Local micro-benchmarks measured `fast_cv.shortlist()` at `4.27×` faster (`96.03 ms → 22.48 ms` med, `14.65 ms` min), `foreground()` at `4.02×`, `windows()` at `1.88×–3.78×`, and Strategy A-72 `--any-angle` at `192/192` blind offline rotations Top-1 (`0.25°` median error, `0.9472` upright NCC, `8.57 ms`). `jev.Jev` pools connections via thread-local `requests.Session` + shared `HTTPAdapter(16, 16)` (`50%` fewer loopback burst TCP connections, `0` evictions), encodes color tiles as baseline JPEG Q90 (`15.3×–17.2×` faster, `7.3×–7.5×` smaller than PNG-1 in local timing), and enforces all Jev 1.14 wire/image/compression limits.
- **Projective-Plane ECOC Screening ([`ecoc.py`](ecoc.py) · [`docs/ecoc-screening.md`](docs/ecoc-screening.md)):** Standalone `PG(2,2)` Fano-7 (`5,632` / `7,168` visual tok) and `PG(2,3)` Singer-13 (`13,568` / `16,640` tok) screening with companion-`noul`-gated `choice` decoding, 4-level `score` MAD bimodal veto (`max(0, 1 - Σ pᵢ |i - m|)`), and dependence-safe Vovk-Wang / conformal e-value abstention (`tests/test_ecoc.py`).
- **System One PR Integrity Gate ([`jev_gate.py`](jev_gate.py) · [`docs/jev-pr-gate.md`](docs/jev-pr-gate.md)):** Pure-text diff & receipt auditor (`jev-gate/1.0`, `~2,400` est. tok / `~$0.00010` per ~100-line PR) batching `6` atomic `noul` checks + 5-level `score` MAD + 3-way `choice` separation & `--verify-order` rotation (`python jev_gate.py --base origin/main --verify-order`).
- **Multimodal Router, Semantic Search & Decoy Curator ([`jev_metacog.py`](jev_metacog.py) · [`docs/metacognitive-jev.md`](docs/metacognitive-jev.md)):** Three System One extensions (`jev-metacog/1.0`): `route` (`3,181` est. tok / `~$0.000134`, using its own OpenCV contour pass which reports `1,486` proposals on the hero board), zero-reference/hybrid `semantic` tile search (`10,272` W1 / `14,547` max est. tok / `~$0.000611` for `text_only`), and shared-state `curate` hard-negative ranker (`5,846` est. tok / `~$0.000246`, `47.4%–49.4%` visual token savings) (`python jev_metacog.py {route,semantic,curate} ... --dry-run`).

## Honest Limits & Failure Modes

1. **Repeat variance on near-ties:** Live Jev probabilities can drift across identical calls — `16/16` letters repeated as `15/16` on absent case 8 prior to the [Issue #5](https://github.com/josh-p-dev/jev_logo_finder/issues/5) margin gate.
2. **Synthetic suite shortcuts & blind-exam scope:** `loops.json` has a 1-hole target vs 0/2-hole distractors; `letters.json` absent boards share one polarity/position. [`blind_exam/`](blind_exam/README.md) removes hole-count shortcuts — Blind Round 2 measured live `--mode rank` (`47/48` clean boards, frozen Round 2 solver) on a fresh draw of the two constant-topology families, while real-world photographs, unseen logo families, and live post-`fast_cv.py` blind rounds remain to be measured.
3. **Single-model correlated votes:** Latin-square rotation removes *positional* bias, not shared perceptual errors across views (which is why [`example/absent.json`](example/absent.json) put `6/8` votes on one decoy before companion `Noul = 0.11` vetoed it).
4. **Segmentation & budget tradeoffs:** Default `--mode hybrid --screen 4` misses touching/detached strokes (use `--screen 12` or `--mode auto`). On hard boards, `--mode auto` can escalate through pair → screen 12 → grids → tiles and spend more tokens than baseline; `--mode pure` hits `IoU 0.546–0.686` rather than pixel-exact contours.
5. **Offline-only coverage on newer modules:** `ecoc.py`, `jev_gate.py`, `jev_metacog.py`, `--any-angle`, and Round 1 local controls are verified offline/locally and should not be conflated with live `jev-1.14.0` accuracy until calibrated in paired live runs.

## Verify Locally & CI Quality Gates

All **5 GitHub Actions checks** — [`checks.yml`](.github/workflows/checks.yml) (`Python 3.10`, `3.13`) and [`quality-gates.yml`](.github/workflows/quality-gates.yml) (`hygiene`, `Python 3.11`, `3.12`) — run completely offline with zero API key:

```sh
ruff check . && python tools/check_docs.py && python scripts/check_repo_hygiene.py
python -m unittest discover -s tests -v && python -m unittest discover -s blind_exam -p "test_*.py" -v
python finder.py assets/HZicDELakAAsa1W.jpg assets/typesafeLogo.png --offline --replay
python benchmarks/loops.py && python benchmarks/letters.py && cmp benchmarks/letters.json results/letters/manifest.json && cmp benchmarks/loops.json results/loops/manifest.json && python benchmark.py results/letters/manifest.json
```

<p align="center"><img src="assets/readme/divider-rail.svg" alt="" width="100%"></p>

## Repository & Documentation Map

### Core Solver
| Path | Purpose |
| --- | --- |
| [`finder.py`](finder.py) | Main CLI & search orchestrator (`--mode hybrid/auto/pure/rank`, `--where`, `--json`, `--screen 4..16`, `--quarter-turns`, `--any-angle`, `--compress`, `--offline`, `--replay`) |
| [`jev.py`](jev.py) | Thread-safe pooled multipart `jev-1.14.0` client, binary image & contract validator, `zstd`/`gzip` compression, `score` validation, telemetry |
| [`fast_cv.py`](fast_cv.py) | Accelerated deterministic CV frontend (`foreground`, `shortlist`, `windows`, `ink_layers`, Strategy A-72 `match_any_angle`) |
| [`imaging.py`](imaging.py) | EXIF-upright image loader and automatic contrasting alpha matte for transparent PNGs |
| [`ranking.py`](ranking.py) · [Decision rules](docs/jev/rank.md) | 1-request shared-state visual ranking, multimodal `--where` context crops + atomic routing, Bayesian joint ranking, and Hausdorff stroke check |
| [`pyramid.py`](pyramid.py) · [`windows.py`](windows.py) | Zero-CV overlapping tile pyramid + causal `show`/`hide` deletion control (`--mode pure`) and dense multi-scale window reference |

### Verification, Assets & Audit
| Path | Purpose |
| --- | --- |
| [`replay.py`](replay.py) · [`proof.py`](proof.py) | Zero-key offline interactive `replay.html` generator (with `show`/`hide` mask toggle) and four-grid visual proof sheet renderer |
| [`blind_exam/`](blind_exam/README.md) | Cryptographically committed 48-board blind exam protocol (`blind-exam-v1` & Round 2 verification instructions, `frozen.json`, `protocol.sha256`, Round 1 summaries) |
| [`tools/intent_demo.py`](tools/intent_demo.py) · [`tools/blind_predict.py`](tools/blind_predict.py) · [`tools/blind_compare.py`](tools/blind_compare.py) | Offline intent HTML builder (`results/intent.html`), blind-exam runner, and commitment-verifying paired scorer |
| [`example/`](example/trials.json) · [`assets/readme/`](assets/readme/hero-banner.svg) | Recorded live `jev-1.14.0` receipts ([`auto.json`](example/auto.json), [`rank.json`](example/rank.json), [`run.json`](example/run.json), [`absent.json`](example/absent.json), [`pure.json`](example/pure.json), [`trials.json`](example/trials.json), spatial [`left.json`](example/left.json)/[`right.json`](example/right.json)), visual proofs, and GitHub-native animated README SVGs |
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
