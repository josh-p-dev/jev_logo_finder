---
title: "Roadmap — Shipped v1.3.0 Baseline vs v2.0.0 Frontier"
status: "v1.3.0"
owners:
  - "l0-orchestrator"
  - "l1-pr4-docs"
  - "core-maintainers"
code_anchors:
  - "jev_finder/fast_cv.py:shortlist"
  - "jev_finder/ranking.py:comparative_verify"
  - "jev_finder/pyramid.py:SearchBudget"
  - "jev_finder/evidence.py:VerificationRecord"
  - "jev_finder/replay.py:render"
  - "jev_finder/tui/web_preview.py:WebPreviewServer"
  - "jev_finder/tui/library_store.py:LibraryStore"
  - "rust/jev_fast/src/lib.rs:jev_abi_version"
  - "pyproject.toml:project"
related:
  - "INDEX.md"
  - "ARCHITECTURE.md"
  - "VERIFICATION.md"
  - "PERFORMANCE.md"
  - "STUDIO_AND_REPLAYS.md"
  - "SWARM_PLAYBOOK.md"
verified_by:
  - "PR #131 CI 7/7 + 8K/16K receipts"
  - "PR #133 CI 7/7 + live jev-1.16.0 receipts"
  - "PR #145 MegaUltraSwarm bootstrap"
  - "PR #146 Epic #127 CI 7/7 + Playwright 4/4 + Node DOM + Windows ACL receipts"
---

# Roadmap — Shipped `v1.3.0` Baseline vs `v2.0.0` Frontier (`docs/ROADMAP.md`)

Honesty-Ladder ledger distinguishing verified `v1.3.0` capabilities (Master Epic `#129`) from planned `v2.0.0` frontier workstreams (Master Epic `#130`), complete with architectural entry criteria and falsification bars.

> [!IMPORTANT]
> **Why Read This / What Breaks If You Skip It:** Conflating planned `v2.0.0` specs with shipped `v1.3.0` code leads agents to reference nonexistent APIs (`zune-png`, `fp16` index, Split-CRC) or cite obsolete `jev-1.14.0` synthetic numbers as current `jev-1.16.0` calibration proof. Every row below carries its exact Honesty Ladder rung.

## Shipped & Active `v1.3.0` Baseline (Master Epic `#129`)

| Epic / PR | Sub-Issues | Scope Delivered | Honesty Ladder Rung | Deep-Dive Node |
|---|---|---|---|---|
| **Epic `#125` · PR `#131`** (`5d969c3`) | Retrieval & Rust Parity | Full-res `CV_32S` CCL, phase-invariant `8x8` prescreen (continuous bilinear `cv.integral(CV_64F)` `<= 45 MP` -> `4/4` 8K shifts `IoU = 1.000`; per-box `cv.resize` `> 45 MP` -> `4/4` 16K `#1`), 4-dir coherence, Rust `[f32; 256]` LUTs (`0/41.6M` mismatches), `jev_nms_xywh_f64` alignment guards, shared `decode_image_bytes`, race-safe `AutoProposalCache` | `integrated` + `live_run` (CI 7/7 green) | [PERFORMANCE.md](PERFORMANCE.md) |
| **Epic `#126` · PR `#133`** (`1c5e625`) | Zero-False-Alarm Verification & Packing | Zero-false-alarm Auto + cyclic Tier-2A comparative (`v1.3.0` live `9866b2e`: `2.09x–3.27x` warm / `3.46x` cold present vs `1.08x` erased 8K veto; PR `#133`: `2.33x–3.79x` vs `1.21x`), isolated shared-state `verify_query` causal packing (`2.02x` token cut, `2,904` vs `5,854` tok, octopus `0.97 -> 0.07`), tile-first Wave-0 (`3.00x` fewer uploads, `28` vs `84`), atomic `SearchBudget` & truncation, date-aware `jev.estimate_cost_usd` | `integrated` + `live_run` on `jev-1.16.0` (CI 7/7 green) | [VERIFICATION.md](VERIFICATION.md) |
| **Epic `#144` · PR `#145`** | Org OS Bootstrap | Repo-scoped MegaUltraSwarm Layer-1 plugin (`.agents/plugins/megaultraswarm/`), lean Layer-2 cartridge ([AGENTS.md](../AGENTS.md)), `.ops/` mission state, portable `.codex/` bridge | `integrated` | [SWARM_PLAYBOOK.md](SWARM_PLAYBOOK.md) |
| **Epic `#127` · PR `#146`** (`3d920c3`) | `#134`, `#135`, `#136` | Canonical 6-state `evidence.py`, compact `< 3 MB` (`> 2048 px` `Q >= 90`) replays with `board_sha256` & SHA-256 CSP, modular Studio split (`hunt_codec.py`, `hunt_runner.py`, `static/studio.*`), Host/Origin/CSRF/CSP/pre-write NTFS ACL hardening, cooperative cancellation, newest-request-wins | `integrated` + `experientially_evaluated` (CI 7/7 green) | [STUDIO_AND_REPLAYS.md](STUDIO_AND_REPLAYS.md) |
| **Epic `#128` · PR 4A** | `#137`, `#138` | Retire `jev_finder/windows.py` & dead demo `.webp`, exclude research-only `ecoc.py`/`jev_metacog.py` from default wheel/sdist, `SHA256SUMS.txt`-verified tag-pinned installers, `v1.3.0` bump + fresh `jev_fast.dll`, live `jev-1.16.0` receipts, GitHub Release & `origin/gh-pages` sync | `integrated` + `live_run` | [ARCHITECTURE.md](ARCHITECTURE.md) |
| **Epic `#132` · PR 4B** | `#139`, `#140` | Animated SVGs (`hero-banner`, `architecture-pipeline`, `epistemic-calibration`), updated [README.md](../README.md), cross-linked Obsidian-style `docs/` knowledge graph, lean `AGENTS.md` router & 4 Anti-Mud Velocity Laws | `integrated` + `experientially_evaluated` | [INDEX.md](INDEX.md) |

## `v2.0.0` Frontier Architecture (Master Epic `#130` — Status: `intended`)

```mermaid
flowchart LR
    V13["v1.3.0 Baseline (8K/16K Shift-Invariant + Verified Studio)"] --> T141["#141 Streaming Strip-Pyramid (<250 MB RAM at 16K/32K)"]
    V13 --> T142["#142 Lazy fp16 Glyph Descriptor Index (<3 ms/query)"]
    V13 --> T143["#143 Frozen 150-300 Board jev-1.16.0 Blind Exam + Split-CRC"]

    T141 --> V20["v2.0.0 Release Gate (Gigapixel Memory + Sub-3ms Multi-Logo + Formal Risk Control)"]
    T142 --> V20
    T143 --> V20
```

> [!NOTE]
> **Status Warning (`intended`):** Tickets `#141`, `#142`, and `#143` are architectural specifications only — **zero** production code has landed yet. Every ticket below defines hard entry criteria and falsification bars that future swarms MUST pass before merging.

### Ticket `#141` — Streaming Strip-Pyramid (`< 250 MB` Peak RSS at 16K / 32K)
- **Problem Statement:** Full-frame 16K (`132.7 MP`) and 32K (`530.8 MP`) uncompressed BGR24 + `CV_32S` label arrays exceed `1.5–4.0 GB` peak RSS when decoded eagerly into RAM, causing OOM pressure on 8–16 GB laptops and CI runners.
- **Target Architecture (`rust/jev_fast/`):**
  - Integrate a streaming row-wise PNG decoder (`zune-png` or equivalent bounded row iterator behind a dedicated Cargo feature so core `v1.3.0` ABI stays clean) decoding bounded horizontal strips (`H_strip` rows at a time).
  - Run streaming strip-local CCL with Disjoint-Set Union-Find equivalence merging across adjacent strip boundaries, emitting global `(x, y, w, h, area)` component stats plus bounded integral row bands without ever holding a full 32K RGB or `int32` label buffer in memory.
- **Entry Criteria:** `v1.3.0` merged green; baseline 8K/16K shift-invariance fixtures locked as parity regression gates.
- **Falsification Bar (Must Pass ALL or Reject):**
  1. Peak RSS strictly **`< 250 MB`** on 16K and 32K benchmark PNGs (measured with OS peak working set / `tracemalloc` + Rust heap profiler).
  2. **100% component box parity** (`0` dropped targets) against full-frame `CV_32S` CCL across all 4 sub-block shifts on 8K and 16K fixtures (no repeat of the falsified `2x2 max_pool` failure documented in [PERFORMANCE.md](PERFORMANCE.md)).
  3. `JEV_DISABLE_RUST=1` graceful fallback preserved with explicit memory warning on `> 16K` inputs.

### Ticket `#142` — Lazy `fp16` Glyph Descriptor Index (`< 3 ms / query`)
- **Problem Statement:** Multi-logo batches (`N` target logos against the same dense 8K/16K board) currently re-extract and re-score candidate glyph descriptors per query, scaling linearly with `N`.
- **Target Architecture:**
  - Build a lazy, content-addressed (`board_sha256`, scale-set) compact `float16` normalized descriptor matrix for extracted board glyphs (plus quantized coarse `8x8` integral descriptors) stored in memory or bounded disk cache under `LibraryStore`.
  - Serve repeat and multi-brand queries via a single batched `fp16 -> fp32` GEMM shortlist lookup followed by exact full-precision top-K reranking and FH EDT Hausdorff verification.
- **Entry Criteria:** Ticket `#141` strip component stats schema stabilized (or clean abstraction over `fast_cv.py` component table).
- **Falsification Bar (Must Pass ALL or Reject):**
  1. Warm query latency strictly **`< 3 ms / query`** (p95) on 8K boards across `10+` distinct reference logos.
  2. Zero shortlist rank regressions (`100%` top-12 recall parity vs exact `float32` `fast_cv.py` descriptors on rotated and upright targets).
  3. Strict SHA-256 content-addressed invalidation — zero stale-board hits (never repeat the falsified CRC32 cache in [PERFORMANCE.md](PERFORMANCE.md)).

### Ticket `#143` — Frozen 150–300 Board `jev-1.16.0` Blind Benchmark & Split-CRC / Learn-Then-Test Calibration
- **Problem Statement:** The repository's historical blind exam ([RESEARCH.md](RESEARCH.md)) tested `48` synthetic boards (`Orchard`/`Radial` families) on earlier `jev-1.14.0`, and the separate `12`-case `loops.py` stress generator allowed hole-count topology shortcuts. Current `jev-1.16.0` thresholds (`AUTO_MIN_SCORE`, `COMPARATIVE_MIN_*`, `CAUSAL_MIN_*`, `IDENTITY_MIN_*`) need statistically rigorous calibration on a fresh, uncontaminated multi-domain benchmark.
- **Target Architecture:**
  - Construct and commit-hash-seal a **150–300 board** multi-domain benchmark covering: (a) real-world photographs with lighting/perspective distortion, (b) dense multi-object crowds, (c) multi-brand sprite/logo sheets at 4K–16K, and (d) **matched-topology absent controls** (same hole count, stroke density, and contrast distribution as present boards so topology shortcuts fail).
  - Split sealed boards strictly into **Calibration** and **Held-Out Test** partitions (manifest + answer SHA-256 hashes published before prediction, matching the blind-exam audit protocol).
  - Apply **Split Conformal Risk Control (Split-CRC)** and **Learn-Then-Test (LTT)** multiple-hypothesis calibration to select thresholds with finite-sample upper bounds on false-positive rate (FPR) across absent controls while maximizing true-positive IoU `>= 0.5` recall.
- **Entry Criteria:** `v1.3.0` live `jev-1.16.0` runtime frozen; label isolation enforced via commit-hashed sealed manifests, separate evaluator custody of answer hashes, and static `jev_gate.py` diff checks against peeking patterns.
- **Falsification Bar (Must Pass ALL or Reject):**
  1. Zero data leakage: commit-hashed manifest + sealed answer hashes + independent evaluator verification.
  2. Empirical held-out absent-board FPR within the Split-CRC / LTT certified risk bound (`alpha <= 0.02` target) with non-degraded present-board recall across all four domains.
  3. Every published table separates Calibration vs Held-Out Test metrics and records exact `jev-1.16.0` model ID, token usage, and USD cost via `jev.estimate_cost_usd`.

## Related Nodes

| Node | Relationship | Jump When You Need... |
|---|---|---|
| [INDEX.md](INDEX.md) | Knowledge Hub | Subsystem routing table and Honesty Ladder ledger |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Core Spoke | Current `v1.3.0` module boundaries and wheel packaging rules |
| [VERIFICATION.md](VERIFICATION.md) | Core Spoke | Current `v1.3.0` thresholds that Ticket `#143` will calibrate via Split-CRC |
| [PERFORMANCE.md](PERFORMANCE.md) | Core Spoke | Current 8K/16K retrieval math and graveyard constraints for `#141` & `#142` |
| [STUDIO_AND_REPLAYS.md](STUDIO_AND_REPLAYS.md) | Core Spoke | Shipped Epic `#127` Studio security & compact `< 3 MB` replay invariants |
| [SWARM_PLAYBOOK.md](SWARM_PLAYBOOK.md) | Core Spoke | Multi-swarm `gh_board.py` governance for executing Epic `#130` waves |
| [RESEARCH.md](RESEARCH.md) | Historical Vault | Legacy `jev-1.14.0` 48-board blind exam with Ticket `#143` as planned successor |
