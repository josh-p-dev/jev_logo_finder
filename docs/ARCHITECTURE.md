---
title: "System Architecture, Dataflow & Module Contracts"
status: "v1.3.0"
owners:
  - "l1-pr4-docs"
  - "core-maintainers"
code_anchors:
  - "jev_finder/imaging.py:decode_image_bytes"
  - "jev_finder/fast_cv.py:shortlist"
  - "jev_finder/fast_cv.py:proposals"
  - "jev_finder/finder.py:find"
  - "jev_finder/finder.py:find_anything"
  - "jev_finder/finder.py:AutoProposalCache"
  - "jev_finder/finder.py:_should_fallback_to_pyramid"
  - "jev_finder/ranking.py:search"
  - "jev_finder/ranking.py:comparative_verify"
  - "jev_finder/pyramid.py:search"
  - "jev_finder/pyramid.py:search_query"
  - "jev_finder/jev.py:Jev"
  - "jev_finder/jev.py:make_client"
  - "jev_finder/jev_fast.py:available"
  - "jev_finder/evidence.py:VerificationRecord"
  - "jev_finder/replay.py:render"
  - "jev_finder/tui/web_preview.py:WebPreviewServer"
  - "jev_finder/jev_gate.py:evaluate_gate"
related:
  - "INDEX.md"
  - "VERIFICATION.md"
  - "PERFORMANCE.md"
  - "STUDIO_AND_REPLAYS.md"
  - "SWARM_PLAYBOOK.md"
  - "ROADMAP.md"
verified_by:
  - "python -m unittest discover -s tests -p test_imaging.py"
  - "python -m unittest discover -s tests -p test_find_geometry.py"
  - "python -m unittest discover -s tests -p test_find_context.py"
  - "python -m unittest discover -s tests -p test_find_anything.py"
  - "python scripts/check_docs.py"
---

# System Architecture, Dataflow & Module Contracts (`docs/ARCHITECTURE.md`)

End-to-end runtime topology, TypeSafe Jev wire/image bounds, packaging boundaries, and deterministic routing logic for `jev_logo_finder` (`v1.3.0`).

> [!IMPORTANT]
> **Why Read This / What Breaks If You Skip It:** `jev_logo_finder` enforces a strict architectural split: **judgments come from Jev (`jev-1.16.0`), decisions live in deterministic Python/Rust code.** Violating image bounds (`280–1568 px`), sending unmatted alpha PNGs, bypassing shared `decode_image_bytes`, or importing retired/research-only modules breaks production parity, CI hygiene, or wheel builds.

## End-to-End Runtime Dataflow

```mermaid
flowchart TD
    IN["Input Bytes / Paths (Board + Reference / Query)"] --> IMG["jev_finder/imaging.py: decode_image_bytes / read_image"]
    IMG --> ROUTE{"finder.py: find() / find_anything()"}

    ROUTE -- "Logo Modes (auto / rank / hybrid / offline)" --> CACHE["finder.py: AutoProposalCache (SHA-256 single-flight)"]
    CACHE --> FCV["jev_finder/fast_cv.py (CV_32S CCL + Integral 8x8 + Windows)"]
    FCV <--> RUST["jev_finder/jev_fast.py -> rust/jev_fast cdylib (optional C ABI v1)"]

    FCV -- "--offline" --> EVID
    FCV -- "auto / rank" --> RANK["jev_finder/ranking.py (1-wave Noul + FH EDT Hausdorff + Tier-2A Comparative)"]
    FCV -- "hybrid" --> HYB["finder.py: verify_split() / judge() (4-pass balanced grid)"]

    RANK -- "Auto fallback (empty or <=4K NCC < 0.72)" --> PYR
    ROUTE -- "pure / --find / --ref / --all" --> PYR["jev_finder/pyramid.py (Tile-First Wave-0 -> Locate/IOR -> Isolated Causal Deletion)"]

    RANK --> JEV["jev_finder/jev.py: Jev / TypeSafeSDKAdapter (Pooled Multipart + zstd/gzip)"]
    HYB --> JEV
    PYR --> JEV
    JEV <--> API["TypeSafe API: POST /v1/systemone (jev-1.16.0 LTSafe)"]

    RANK --> EVID["jev_finder/evidence.py: VerificationRecord (6 Canonical States)"]
    HYB --> EVID
    PYR --> EVID

    EVID --> REP["jev_finder/replay.py: render() (Offline HTML + SHA-256 CSP, <3 MB >2K)"]
    EVID --> TUI["jev_finder/tui/* (Darkroom CV Studio SSE + Terminal TUI)"]
```

## TypeSafe Jev Image & API Wire Contract

All live calls pass through [jev_finder/jev.py](../jev_finder/jev.py) (`Jev` / `TypeSafeSDKAdapter` / `make_client`), which enforces every server bound locally before transmitting a single byte (see [jev/images-and-box.md](jev/images-and-box.md) and [jev/api-reference.md](jev/api-reference.md)).

| Contract Parameter | Enforced Constant / Rule (`jev_finder/jev.py`) | Failure Behavior |
|---|---|---|
| Default Model | `MODEL = "jev-1.16.0"` (LTSafe); `ENDPOINT = "https://api.typesafe.ai/v1/systemone"` | Pin explicit version IDs when calibrating thresholds |
| Required Image Header | `TypeSafe-Danger-Zone-Images: true` on all requests with `assets` or `box` | Omitted on pure-text requests (`jev_gate.py`) |
| Transport Format | `multipart/form-data` with `"request"` JSON strictly as first part (`multipart()`) | Avoids `+33%` base64 inflation; tracked via `bytes_saved_vs_base64()` |
| Compression | `compress` in `{"none", "auto", "zstd", "gzip"}`; `zstd` window capped at `MAX_ZSTD_WINDOW_LOG = 23` (`8 MiB`) | `compress_body()` enforces `<= 32 MiB` on both raw and compressed payloads |
| Pixel Formats | Still PNG (no APNG `acTL` chunk) or 8-bit baseline JPEG (`SOF0`/`SOF1`, `IMWRITE_JPEG_PROGRESSIVE = 0`) | `validate_image_bytes()` rejects APNG, progressive JPEG `SOF2`, WebP, or MIME mismatch |
| Side & Area Bounds | `MIN_SIDE = 280`, `MAX_SIDE = 1568`; `MIN_PIXELS = 78,400`, `MAX_PIXELS = 2,458,624` | Hard `ValueError` in `encode()` and `validate_image_bytes()` |
| Orientation & Alpha | `imaging.py:decode_image_bytes` / `read_pil_bgr`: EXIF-transposed upright, transparent pixels composited onto contrasting `0` or `255` matte | Prevents upside-down phone crops and black-on-black alpha logos |
| Payload & AST Limits | Per-image `<= 16 MiB`; wire body, combined images, and reference-expanded body `<= MAX_BODY` (`32 MiB`); `MAX_NESTING_DEPTH = 64` | `count_asset_references()` scans JSON string values only (never object keys); rejects unused or overlapping keys |
| Token Context Caps | Default `32k` per-question / `64k` per-request (`long_context=True` sets `TypeSafe-Danger-Zone-Long-Context: true`, up to `262k`) | Shared `state` images are billed once across all parallel questions; output tokens cost `$0` |
| Primitives & Schema | `noul`, `choice` (`1..255` options), `score` (`1..10` levels), `box` (no `criteria`) | `validate_answers()` rejects `bool`, `NaN`/`Inf`, inverted boxes, or unknown keys |

## Module Ownership & Packaging Boundaries (`v1.3.0`)

| Layer | Modules / Paths | Runtime Ownership | Packaging Status (`v1.3.0`) |
|---|---|---|---|
| Shared Image Decode | [jev_finder/imaging.py](../jev_finder/imaging.py) | Single EXIF + alpha-matte decoder (`decode_image_bytes`, `read_image`, `read_pil_bgr`) shared by CLI, Replay, and Studio | Included in wheel & sdist |
| Deterministic Local CV | [jev_finder/fast_cv.py](../jev_finder/fast_cv.py) | `CV_32S` CCL, exact bilinear `cv.integral` `8x8` prescreen, sliding-window correlations (`windows`), polar-FFT `match_any_angle_polar_fft`, 4-dir ink coherence | Included in wheel & sdist (`jev_finder/windows.py` retired into `fast_cv.py` in `v1.3.0`) |
| Optional Rust Accelerator | [jev_finder/jev_fast.py](../jev_finder/jev_fast.py), [rust/jev_fast/Cargo.toml](../rust/jev_fast/Cargo.toml) | Zero-dependency `cdylib` (`jev_abi_version() == 1`) loaded via stdlib `ctypes`; `JEV_DISABLE_RUST=1` forces pure-Python fallback | Built per-platform / verified via `SHA256SUMS.txt`; excluded from pure-Python universal wheel |
| Search & Verification | [jev_finder/finder.py](../jev_finder/finder.py), [jev_finder/ranking.py](../jev_finder/ranking.py), [jev_finder/pyramid.py](../jev_finder/pyramid.py), [jev_finder/jev.py](../jev_finder/jev.py) | Routing (`find`, `find_anything`), `AutoProposalCache`, 1-wave rank + Tier-2A comparative, Tile-First pyramid + isolated causal deletion, atomic `SearchBudget`, pooled HTTP | Included in wheel & sdist |
| Epistemic & Replay | `jev_finder/evidence.py`, [jev_finder/replay.py](../jev_finder/replay.py) | Canonical 6-state `VerificationRecord`, lossless relocation normalization, offline HTML replay with SHA-256 CSP & `board_sha256` (`< 3 MB` for `> 2048 px`; lossless PNG `<= 2048 px`) | Included in wheel & sdist |
| Studio & Terminal TUI | [jev_finder/tui/web_preview.py](../jev_finder/tui/web_preview.py), `hunt_codec.py`, `hunt_runner.py`, [library_store.py](../jev_finder/tui/library_store.py), `static/studio.{html,css,js}`, [engine.py](../jev_finder/tui/engine.py), [compositor.py](../jev_finder/tui/compositor.py), [app.py](../jev_finder/tui/app.py) | Localhost-hardened 60 FPS darkroom CV Studio, SSE cancellation, atomic key ACLs, terminal compositor | Included in wheel & sdist |
| Integrity Gate | [jev_finder/jev_gate.py](../jev_finder/jev_gate.py) | Batched 8-question System One PR audit (`--base origin/main --verify-order --live`) | Included in wheel & sdist |
| Research-Only | [jev_finder/ecoc.py](../jev_finder/ecoc.py), [jev_finder/jev_metacog.py](../jev_finder/jev_metacog.py) | Standalone offline-tested research modules (`PG(2,2)`/`PG(2,3)` ECOC, metacognitive router); **not imported by live search paths** | Kept in git + unit tests; **excluded from default `v1.3.0` wheel** |

> [!NOTE]
> **Retirement of `jev_finder/windows.py`:** Sliding-window correlation and glyph-size estimation were fully absorbed into [jev_finder/fast_cv.py](../jev_finder/fast_cv.py) (`windows()`, `_glyph_sizes_from_stats()`, `ink_layers()`). In `v1.3.0`, the legacy shim `jev_finder/windows.py` and the obsolete demo `assets/readme/live-studio-demo.webp` are retired per the Anti-Lobotomy rule ("delete dead shims when replaced").

## Search Routing Decision Tree

`finder.py:find()` and `finder.py:validate_options()` route every invocation deterministically based on flags and board evidence (default `--mode` is `"hybrid"`, `--mode auto` selects the adaptive fast path, and `--ref` requires `--find` — pass `--find ""` for image-only reference search):

```mermaid
flowchart TD
    START["CLI / API Entry (finder.py:find)"] --> Q{"--find supplied? (--ref requires --find)"}
    Q -- "Yes" --> FIND["mode='find' -> pyramid.py:search_query / search_queries (text, --ref, --all, multi-category)"]
    Q -- "No" --> OFF{"--offline (no key)?"}
    OFF -- "Yes" --> PROP["fast_cv.py shortlist + proposals -> status='proposal' (epistemic='proposal' or 'no_match')"]
    OFF -- "No" --> MODE{"Requested --mode (default: hybrid)"}

    MODE -- "pure" --> PURE["pyramid.py:search (Jev-only tiles + zoom + causal deletion)"]
    MODE -- "hybrid (default)" --> HYB["finder.py:hybrid (screen=4..16: verify_split -> 4-pass judge if ambiguous)"]
    MODE -- "rank" --> RANK["ranking.py:search (12-crop Noul + FH EDT Hausdorff; supports --where visual/position gates)"]
    MODE -- "auto (adaptive)" --> PAIR{"Lowe ratio: 1-NCC1 < 0.5*(1-NCC2) and stroke gap?"}

    PAIR -- "Yes -> 2-crop probe passes (>=0.75 / <=0.25)" --> CLEAR["decision='clear_pair' (1 request fast exit)"]
    PAIR -- "No / inconclusive" --> POOL12["12-crop ranking.search + AUTO_MIN_SCORE (>=0.25) veto"]

    POOL12 --> COMP{"2+ stroke-valid crops within 0.25 Noul margin?"}
    COMP -- "Yes (rank eligible)" --> T2A["ranking.py:comparative_verify (cyclic multi-pass choice + any_exact + 4-level score MAD)"]
    COMP -- "No (or Wave-1 ambiguous_rank)" --> AMB{"decision == 'ambiguous_rank'?"}
    AMB -- "Yes" --> AMBOUT["epistemic='ambiguous' (exit 2, NO comparative or pyramid escalation)"]
    AMB -- "No" --> FBCHECK

    T2A -- "accepted" --> VER["decision='verified_comparative' (epistemic='verified')"]
    T2A -- "vetoed" --> VETO["decision='comparative_veto' (epistemic='no_match', exit 2, NO pyramid escalation)"]

    FBCHECK{"_should_fallback_to_pyramid? (empty OR <=4K & 0 stroke passes & max NCC < 0.72)"} -- "Yes" --> PURE
    FBCHECK -- "No" --> DONE["Return Auto result (verified, ambiguous, or no_match)"]
```

### Exact Auto-to-Pyramid Escalation Guard (`finder.py:_should_fallback_to_pyramid`)
Auto escalates to `pyramid.search()` **only** when:
1. `result["status"] == "no_candidates"` (zero local proposals), **OR**
2. `result["status"] == "uncertain"`, `decision` is NOT in `("comparative_veto", "ambiguous_rank")`, `max(board.shape[:2]) <= AUTO_PYRAMID_FALLBACK_MAX_SIDE` (`4096`), zero candidates pass `stroke_distance <= ranking.MAX_DISTANCE` (`4.0`), AND maximum local correlation is `< AUTO_PYRAMID_FALLBACK_MAX_NCC` (`0.72`).

This prevents Auto from wasting 10+ pyramid calls on an erased 8K board where Wave-1 already abstained (`ambiguous_rank` -> `ambiguous`, `exit 2`, `1` request on `live_v130_receipts.json`) or where direct Tier-2A comparative verification proved absence (`comparative_veto` -> `no_match`, `exit 2`, `1.08x`), while preserving pyramid recovery on low-contrast or stylized `<= 4K` boards where local contours missed the target.

## Related Nodes

| Node | Relationship | Jump When You Need... |
|---|---|---|
| [INDEX.md](INDEX.md) | Knowledge Hub | Subsystem routing table and Honesty Ladder ledger |
| [VERIFICATION.md](VERIFICATION.md) | Core Spoke | 6-state epistemic machine, comparative thresholds, causal deletion, and budgets |
| [PERFORMANCE.md](PERFORMANCE.md) | Core Spoke | Exact `fast_cv.py` 8K/16K math, Rust `jev_fast` ABI, and falsified-approach graveyard |
| [STUDIO_AND_REPLAYS.md](STUDIO_AND_REPLAYS.md) | Core Spoke | Localhost Studio security, SSE job runner, ACLs, and verifiable offline replays |
| [SWARM_PLAYBOOK.md](SWARM_PLAYBOOK.md) | Core Spoke | Multi-swarm `L0/L1/L2` execution rules and Windows worktree/CI gotchas |
| [ROADMAP.md](ROADMAP.md) | Core Spoke | `v1.3.0` shipped architecture vs `v2.0.0` streaming strip-pyramid & `fp16` index |
| [jev/README.md](jev/README.md) | API Vault | Official TypeSafe Jev OpenAPI schema and primitive specs |
| [AGENTS.md](../AGENTS.md) | Repo Cartridge | Top-level non-negotiable engineering rules and fast check commands |
