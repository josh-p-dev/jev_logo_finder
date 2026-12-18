# Current Mission State (`jev_logo_finder`)

## Current Goal
Ship **TypeSafe Logo Finder `v1.3.0`** (Master Epic `#129`, tracked on GitHub Project `#2`) with full-system retrieval/Rust/verification hardening, epistemic Studio security & compact replays, SHA-256 verified packaging, bespoke animated SVG `README.md`, Obsidian-style cross-linked `docs/` knowledge graph, fresh live `jev-1.16.0` receipts, GitHub Release `v1.3.0`, and synced `origin/gh-pages`.

## Verified Recent Landings (Honesty Ladder)
- **PR `#131` (`5d969c3`, Fixes `#125`) — Integrated + Live-Run + CI 7/7 Green:** Full-res `CV_32S` CCL + exact continuous bilinear `cv.integral(CV_64F)` `8x8` prescreen, 4-direction spatial coherence gate, Rust `[f32; 256]` LUTs (`0/41.6M` mismatches) + `jev_nms_xywh_f64` alignment guards, shared `decode_image_bytes`, race-safe `AutoProposalCache`.
- **PR `#133` (`1c5e625`, Fixes `#126`) — Integrated + Live-Run (`jev-1.16.0`) + CI 7/7 Green:** Zero-false-alarm Auto + cyclic Tier-2A comparative verification (`Find-Jev-1.png` 4/4 shifts `IoU=1.000`, `469–526 ms` warm; erased absent 8K cleanly vetoed), isolated causal deletion (`2.02x` token cut), tile-first Wave-0 (`3x` fewer uploads), atomic `SearchBudget` & explicit truncation, centralized `jev.estimate_cost_usd`.

## Active Fronts & Owners
1. **Bootstrap PR (`chore/bootstrap-megaultraswarm-org`) — In Progress:** Unpack repo-scoped `.agents/plugins/megaultraswarm/` + Layer-2 `.ops/` + `.codex/` bridge and land cleanly to `main`.
2. **PR 3 (Epic `#127`, Tickets `#134`, `#135`, `#136`, branch `feat/studio-epistemic-security-and-compact-replays`) — Unit-Verified + Live Browser QA 3/3 PASS:** `evidence.py`, compact `~1.8 MB` replays, modular `web_preview.py` split (`static/studio.{html,css,js}`, `hunt_codec.py`, `hunt_runner.py`), Host/Origin/CSRF/CSP/ACL hardening, concurrency guards. Finalizing GPT-6.3 Astra Ultra audit + live `jev_gate.py` -> merge.
3. **PR 4 (Epics `#128` + `#132`, Tickets `#137`–`#140`) — Ready for L1/L2 `/swarm` Fan-Out:**
   - **L1-Distro (`#128` -> `#137`, `#138`):** Retire `windows.py`/dead demo webp, wheel excludes for unwired `ecoc.py`/`jev_metacog.py`, `SHA256SUMS.txt`-verified tag-pinned installers, `v1.3.0` bump & fresh `jev_fast.dll` build, live `jev-1.16.0` receipts, `v1.3.0` GitHub Release & `origin/gh-pages` sync.
   - **L1-Docs (`#132` -> `#139`, `#140`):** Bespoke SMIL/CSS animated SVGs (`hero-banner.svg`, `architecture-pipeline.svg`, `epistemic-calibration.svg`), zero-slop `README.md`, Obsidian-style cross-linked `docs/` knowledge graph (`INDEX`, `ARCHITECTURE`, `VERIFICATION`, `PERFORMANCE`, `STUDIO_AND_REPLAYS`, `SWARM_PLAYBOOK`, `ROADMAP`).

## Active Constraints & Known Gotchas
- CI pins `ruff==0.17.7` (check `RUF012,SIM117,RUF023,RUF046,PLR1730,I001` + `cargo fmt --check` locally).
- Always run `python -m unittest discover -s tests` (not module paths) and never run `test_installer.py` concurrently with another Python process holding `jev_fast.dll`.
- Live `jev-1.16.0` authorized via saved key (`LibraryStore.get_saved_api_key()`); never read/print `typesafeAPI_key.txt` or `.env*`.
- Preserve the `'07 darkroom CV` Studio identity; cut `v1.3.0` release once PR 3 + PR 4 merge green.

## Next Decision / Move
Land bootstrap PR + PR 3 to `main`, then hand off cleanly to fresh **L0 Shift 2** to orchestrate PR 4 via independent `L1 -> L2` `/swarm` conversations (`org_bus.py`), cut `v1.3.0`, sync `origin/gh-pages`, and close Epic `#129`.
