---
title: "TypeSafe Logo Finder Knowledge Graph Hub"
status: "v1.3.0"
owners:
  - "l0-orchestrator"
  - "l1-pr4-docs"
  - "core-maintainers"
code_anchors:
  - "jev_finder/imaging.py:decode_image_bytes"
  - "jev_finder/fast_cv.py:shortlist"
  - "jev_finder/finder.py:find"
  - "jev_finder/ranking.py:comparative_verify"
  - "jev_finder/pyramid.py:SearchBudget"
  - "jev_finder/jev.py:Jev"
  - "jev_finder/jev_fast.py:abi_version"
  - "jev_finder/evidence.py:VerificationRecord"
  - "jev_finder/replay.py:render"
  - "jev_finder/tui/web_preview.py:WebPreviewServer"
  - "jev_finder/jev_gate.py:evaluate_gate"
related:
  - "ARCHITECTURE.md"
  - "VERIFICATION.md"
  - "PERFORMANCE.md"
  - "STUDIO_AND_REPLAYS.md"
  - "SWARM_PLAYBOOK.md"
  - "ROADMAP.md"
verified_by:
  - "python scripts/check_docs.py"
  - "python scripts/check_repo_hygiene.py"
  - "python -m unittest discover -s tests"
  - "ruff check ."
  - "cargo test --manifest-path rust/jev_fast/Cargo.toml"
---

# TypeSafe Logo Finder — Obsidian Knowledge Graph Hub (`docs/INDEX.md`)

Central progressive-disclosure router for humans and autonomous agent swarms working on `jev_logo_finder` (`v1.3.0`, powered by TypeSafe AI's `jev-1.16.0` LTSafe).

> [!IMPORTANT]
> **Why Read This / What Breaks If You Skip It:** Reading every file in the repository wastes context and invites regressions on subtle cross-module invariants (such as `CV_32S` 8K CCL, 6-state epistemic precedence, Windows pre-write NTFS ACLs, and `jev_fast.dll` file locks). Start here, jump directly to the single spoke covering the subsystem you are editing, and verify with the paired test command before opening a PR.

## Knowledge Graph Map

```mermaid
flowchart LR
    AGENTS["AGENTS.md (Lean Router)"] --> INDEX["INDEX.md (Knowledge Hub)"]
    README["README.md (Public Overview)"] --> INDEX

    INDEX <--> ARCH["ARCHITECTURE.md (Dataflow & Packaging)"]
    INDEX <--> VER["VERIFICATION.md (6-State Epistemics & Budget)"]
    INDEX <--> PERF["PERFORMANCE.md (8K/16K Math, Rust & Graveyard)"]
    INDEX <--> STUDIO["STUDIO_AND_REPLAYS.md (Security, SSE & Verifiable Replays)"]
    INDEX <--> SWARM["SWARM_PLAYBOOK.md (L0/L1/L2 Ops & Windows Gotchas)"]
    INDEX <--> ROAD["ROADMAP.md (v1.3.0 Baseline & v2.0.0 Frontier)"]

    ARCH <--> VER
    ARCH <--> PERF
    ARCH <--> STUDIO
    VER <--> STUDIO
    PERF <--> ROAD
    SWARM <--> VER

    INDEX --> JEV["docs/jev/README.md (TypeSafe Jev Spec Vault)"]
    VER --> GATE["docs/jev-pr-gate.md (System One PR Gate)"]
    SWARM --> QG["docs/quality-gates.md (CI Hygiene & Matrix)"]

    subgraph EXP["Research-Only / Excluded from Default Wheel"]
        RES["docs/RESEARCH.md (Historical jev-1.14.0 Blind Exams)"]
        ECOC["docs/ecoc-screening.md (jev_finder/ecoc.py)"]
        META["docs/metacognitive-jev.md (jev_finder/jev_metacog.py)"]
    end

    INDEX -. "Historical & Experimental" .-> EXP
```

## Progressive-Disclosure Routing Table ("Read X Before Touching Y")

| If You Are Touching... | Read This Node First | Companion Reference | Mandatory Verification Command |
|---|---|---|---|
| `jev_finder/imaging.py`, `finder.py` routing, CLI flags, `pyproject.toml` | [ARCHITECTURE.md](ARCHITECTURE.md) | [jev/images-and-box.md](jev/images-and-box.md) | `python -m unittest discover -s tests -p "test_imaging.py"` and `test_find_geometry.py` |
| `jev_finder/fast_cv.py`, `jev_finder/jev_fast.py`, `rust/jev_fast/src/*` | [PERFORMANCE.md](PERFORMANCE.md) | [ARCHITECTURE.md](ARCHITECTURE.md) | `python -m unittest discover -s tests -p "test_fast_cv_and_transport.py"` and `cargo test --manifest-path rust/jev_fast/Cargo.toml` |
| `jev_finder/ranking.py`, `jev_finder/pyramid.py`, `jev_finder/jev.py`, `jev_finder/evidence.py` | [VERIFICATION.md](VERIFICATION.md) | [jev/primitives-and-confidence.md](jev/primitives-and-confidence.md), [jev/rank.md](jev/rank.md) | `python -m unittest discover -s tests -p "test_rank.py"`, `test_pyramid.py`, `test_evidence.py`, `test_jev.py` |
| `jev_finder/replay.py`, `jev_finder/tui/*`, `jev_finder/tui/static/studio.*` | [STUDIO_AND_REPLAYS.md](STUDIO_AND_REPLAYS.md) | [VERIFICATION.md](VERIFICATION.md) | `python -m unittest discover -s tests -p "test_tui.py"`, `test_rank_replay.py`, `test_evidence.py` |
| `jev_finder/jev_gate.py`, `.github/workflows/*`, `scripts/check_*.py` | [jev-pr-gate.md](jev-pr-gate.md) | [quality-gates.md](quality-gates.md), [SWARM_PLAYBOOK.md](SWARM_PLAYBOOK.md) | `python -m unittest discover -s tests -p "test_jev_gate.py"` and `python -m jev_finder.jev_gate --base origin/main` |
| Multi-agent waves, worktrees, GitHub Project `#2`, Astra audits, releases | [SWARM_PLAYBOOK.md](SWARM_PLAYBOOK.md) | [AGENTS.md](../AGENTS.md) | `python scripts/check_repo_hygiene.py` and `python scripts/check_docs.py` |
| `v2.0.0` strip-pyramid, `fp16` index, or fresh 150-300 board blind benchmark | [ROADMAP.md](ROADMAP.md) | [PERFORMANCE.md](PERFORMANCE.md), [RESEARCH.md](RESEARCH.md) | See falsification entry bars in [ROADMAP.md](ROADMAP.md) |
| `jev_finder/ecoc.py` or `jev_finder/jev_metacog.py` | [ecoc-screening.md](ecoc-screening.md) / [metacognitive-jev.md](metacognitive-jev.md) | [ARCHITECTURE.md](ARCHITECTURE.md) | `python -m unittest discover -s tests -p "test_ecoc.py"` and `test_jev_metacog.py` |

> [!WARNING]
> **Research-Only Modules Are NOT Wired Into Runtime:** `jev_finder/ecoc.py` ([ecoc-screening.md](ecoc-screening.md)) and `jev_finder/jev_metacog.py` ([metacognitive-jev.md](metacognitive-jev.md)) remain in git with offline unit tests, are **not** called by `finder.py`, `ranking.py`, or `pyramid.py`, and are excluded from the default `v1.3.0` distribution wheel. Never cite their dry-run numbers as active production latency or default search paths.

## Honesty Ladder Status Ledger (`v1.3.0` vs Research vs `v2.0.0`)

| Capability / Track | Primary Code Anchors | Current Honesty Ladder Rung | Governing Spec |
|---|---|---|---|
| 8K/16K retrieval (`CV_32S` CCL, bilinear `cv.integral` `8x8` prescreen, 4-dir coherence, `AutoProposalCache`) | [fast_cv.py](../jev_finder/fast_cv.py), [finder.py](../jev_finder/finder.py), [imaging.py](../jev_finder/imaging.py) | `integrated` + `live_run` (PR `#131`, CI 7/7 green) | [PERFORMANCE.md](PERFORMANCE.md) |
| Rust `jev_fast` C ABI v1 (`[f32; 256]` LUTs, `jev_nms_xywh_f64`, FH 2D EDT Hausdorff, `JEV_DISABLE_RUST=1`) | [jev_fast.py](../jev_finder/jev_fast.py), [lib.rs](../rust/jev_fast/src/lib.rs), [cv.rs](../rust/jev_fast/src/cv.rs) | `integrated` + `unit_verified` (PR `#131`, `0/41.6M` LUT mismatches) | [PERFORMANCE.md](PERFORMANCE.md) |
| Zero-false-alarm Auto + cyclic Tier-2A comparative, isolated causal deletion, tile-first Wave-0, atomic `SearchBudget` | [ranking.py](../jev_finder/ranking.py), [pyramid.py](../jev_finder/pyramid.py), [jev.py](../jev_finder/jev.py) | `integrated` + `live_run` on `jev-1.16.0` (PR `#133`, CI 7/7 green) | [VERIFICATION.md](VERIFICATION.md) |
| Unified 6-state `VerificationRecord`, compact 4K/8K (`< 3 MB`) / PNG (`<= 2048 px`) replays, modular Studio security/concurrency/ACL | [evidence.py](../jev_finder/evidence.py), [replay.py](../jev_finder/replay.py), [web_preview.py](../jev_finder/tui/web_preview.py), [hunt_codec.py](../jev_finder/tui/hunt_codec.py), [hunt_runner.py](../jev_finder/tui/hunt_runner.py), [library_store.py](../jev_finder/tui/library_store.py) | `integrated` + `experientially_evaluated` (PR `#146`, CI 7/7 green) | [VERIFICATION.md](VERIFICATION.md), [STUDIO_AND_REPLAYS.md](STUDIO_AND_REPLAYS.md) |
| Packaging cleanup (`windows.py` retirement, wheel/sdist excludes, SHA-256 tag-pinned installers, `v1.3.0` release) | [pyproject.toml](../pyproject.toml), [build_release_bundle.py](../scripts/build_release_bundle.py) | `integrated` + `unit_verified` (PR 4 Epics `#128` & `#132`) | [ARCHITECTURE.md](ARCHITECTURE.md), [ROADMAP.md](ROADMAP.md) |
| System One PR Integrity Gate (`jev_gate.py`) & CI hygiene matrix | [jev_gate.py](../jev_finder/jev_gate.py), [check_docs.py](../scripts/check_docs.py), [check_repo_hygiene.py](../scripts/check_repo_hygiene.py) | `integrated` + `live_run` | [jev-pr-gate.md](jev-pr-gate.md), [quality-gates.md](quality-gates.md) |
| Projective-plane ECOC (`ecoc.py`) & Metacognitive router (`jev_metacog.py`) | [ecoc.py](../jev_finder/ecoc.py), [jev_metacog.py](../jev_finder/jev_metacog.py) | `unit_verified` (**Research-Only / Unwired / Wheel-Excluded**) | [ecoc-screening.md](ecoc-screening.md), [metacognitive-jev.md](metacognitive-jev.md) |
| `v2.0.0` Frontier (Strip-Pyramid `#141`, `fp16` index `#142`, 150-300 board `jev-1.16.0` Split-CRC exam `#143`) | Planned (Master Epic `#130`) | `intended` (Architectural spec only) | [ROADMAP.md](ROADMAP.md) |

## Vault Directory (All Documentation Nodes)

### Core Knowledge Graph Spokes
- [ARCHITECTURE.md](ARCHITECTURE.md) — End-to-end pipeline dataflow, Jev wire/image bounds, module ownership, wheel packaging, search routing decision tree.
- [VERIFICATION.md](VERIFICATION.md) — Canonical 6-state `VerificationRecord` machine, the 5 epistemic laws, comparative odds, isolated causal deletion, MAD veto, atomic budgets, and date-aware pricing.
- [PERFORMANCE.md](PERFORMANCE.md) — 8K/16K retrieval math (`CV_32S` CCL, bilinear `cv.integral`), Rust `jev_fast` C ABI parity, and the Falsified-Approach Graveyard.
- [STUDIO_AND_REPLAYS.md](STUDIO_AND_REPLAYS.md) — Modular `'07 darkroom CV` Studio architecture, localhost defense-in-depth (Host/Origin/CSRF/CSP/pre-write ACL), concurrency/cancellation, and verifiable offline replays (`< 3 MB` on `> 2048 px` boards).
- [SWARM_PLAYBOOK.md](SWARM_PLAYBOOK.md) — `L0 -> L1 -> L2` MegaUltraSwarm execution topology, model routing bans, GitHub board governance, and Windows/CI/DLL gotchas.
- [ROADMAP.md](ROADMAP.md) — Shipped `v1.3.0` receipt ledger (Epic `#129`) vs `v2.0.0` architectural frontier (`#141`, `#142`, `#143`, Epic `#130`).

### Vendored TypeSafe Jev Spec & Specialized Vaults
- [jev/README.md](jev/README.md) — Vendored TypeSafe Jev documentation index ([api-reference.md](jev/api-reference.md), [openapi.json](jev/openapi.json), [primitives-and-confidence.md](jev/primitives-and-confidence.md), [images-and-box.md](jev/images-and-box.md), [rank.md](jev/rank.md), [patterns-and-cookbooks.md](jev/patterns-and-cookbooks.md), [jaggedness-and-craft.md](jev/jaggedness-and-craft.md), [python-sdk.md](jev/python-sdk.md), [vision-search-playbook.md](jev/vision-search-playbook.md), [official-skill.md](jev/official-skill.md), [llms.txt](jev/llms.txt)).
- [jev-pr-gate.md](jev-pr-gate.md) — Batched 8-question System One diff integrity gate (`jev_finder/jev_gate.py`).
- [quality-gates.md](quality-gates.md) — `ruff==0.17.7`, `check_docs.py`, `check_repo_hygiene.py`, and Python 3.10–3.13 CI matrix.
- [RESEARCH.md](RESEARCH.md) — Historical `jev-1.14.0` blind Round 1/2 exams, one-board four-budget trials, and symbol-generator stress tests.
- [ecoc-screening.md](ecoc-screening.md) — Research-only `PG(2,2)` / `PG(2,3)` screening and dependence-safe e-values (`jev_finder/ecoc.py`).
- [metacognitive-jev.md](metacognitive-jev.md) — Research-only multimodal router, semantic search, and adversarial decoy curator (`jev_finder/jev_metacog.py`).
- Root entry points: [README.md](../README.md) · [AGENTS.md](../AGENTS.md).

## Related Nodes

| Node | Relationship | Jump When You Need... |
|---|---|---|
| [ARCHITECTURE.md](ARCHITECTURE.md) | Core Spoke | Full module boundaries, Jev API wire contract, or routing decision tree |
| [VERIFICATION.md](VERIFICATION.md) | Core Spoke | 6-state epistemic rules, comparative odds, causal proof, or `SearchBudget` |
| [PERFORMANCE.md](PERFORMANCE.md) | Core Spoke | 8K/16K retrieval math, Rust `jev_fast` ABI, or falsified-approach graveyard |
| [STUDIO_AND_REPLAYS.md](STUDIO_AND_REPLAYS.md) | Core Spoke | Studio HTTP/SSE security, ACL-before-write, cancellation, or verifiable offline replays |
| [SWARM_PLAYBOOK.md](SWARM_PLAYBOOK.md) | Core Spoke | Multi-swarm `L0/L1/L2` ops, model rules, `gh_board.py`, or Windows test gotchas |
| [ROADMAP.md](ROADMAP.md) | Core Spoke | `v1.3.0` shipped baseline receipts or `v2.0.0` ticket specs (`#141`–`#143`) |
