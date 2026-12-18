# `jev_logo_finder` — Project Cartridge (`AGENTS.md`)

> **Layer 1 Org OS:** Antigravity loads org rules, hooks, and `/l0` `/l1` `/l2` `/pcp` `/shift-handoff` `/astra-sniper` `/borax-party` from `.agents/plugins/megaultraswarm/`.
> **Live Mission State:** Read `.ops/CURRENT.md` (auto-injected at `SessionStart` when `.ops/MISSION.json` is active & in-scope). Founder's newest words always outrank every doc.

## Cross-Harness Org Kernel (Antigravity & Codex/Astra)
- **Honesty Ladder:** Never conflate *Intended*, *Implemented*, *Unit-Verified*, *Integrated*, *Live-Run*, *Experientially Evaluated*, and *Founder-Accepted*.
- **Anti-Monkey-Paw & Anti-Lobotomy:** Optimize for real human outcomes, never toy fixtures or capability-cutting shortcuts; delete dead shims when replaced.
- **Safety Rails:** Zero secrets in logs/git (`typesafeAPI_key.txt`, `.env*`, `.local/saved_api_key.txt`); real GitHub Issues + feature-branch PRs only (no force-push, direct push to `main`, `--no-verify`, or `> 50 MB` blobs); exact numeric PID kills only; `git worktree remove` (never `rm -rf`); zero unapproved billable spend.
- **Org Routing:** Launch `L0 -> L1 -> L2` `/swarm` coordinators via `.agents/plugins/megaultraswarm/scripts/org_bus.py` (L0 = `gemini-4-neon-high`; default L1 = `gemini-4-neon-medium`; default L2 = `gemini-4-hydrogen-high`; default subagent/helper = `gemini-4-hydrogen-medium`; `0%` Carbon, `0%` Flash-Lite, `0%` Claude; `gpt-6.3-astra` via `.agents/plugins/megaultraswarm/scripts/invoke_astra_portable.py --mode audit`).

## Vision & Non-Negotiable Engineering Rules
Generalizable, ultra-fast visual logo & object finder powered by **TypeSafe AI's Jev (`jev-1.16.0` LTSafe)** (Python 3.10+ + optional Rust `jev_fast` cdylib).

1. **Judgments from Jev, decisions in code:** Keep geometry, coordinate unmapping, search trees, thresholding, and verification deterministic; send narrow, atomic perceptual judgments to Jev.
2. **Images & `box` require `TypeSafe-Danger-Zone-Images: true` and `jev-1.14.0+` (default `jev-1.16.0` LTSafe)** (pin versioned IDs when tuning thresholds).
3. **Never violate image bounds:** PNG or baseline JPEG, `280–1568 px` per side, `78,400–2,458,624` total pixels, EXIF-transposed upright, `<= 32 MiB` body/processed/expanded. Prefer `multipart/form-data`.
4. **Always pair `choice` and `box` with a companion `noul`** when the target can be absent; never rely on forced-choice confidence alone.
5. **Mitigate option-order bias:** Permute/balance `choice` ordering (or use independent per-candidate `noul` fan-out over shared `state`).
6. **Batch questions over shared `state`:** Output tokens are free; parallel questions in one call pay for `state` once.
7. **Zero overfitting & honest evals:** Never hardcode colors, coordinates, scales, or fixture quirks; evaluate on blind boards and absent controls.
8. **Secret hygiene:** Never read, print, log, or commit `typesafeAPI_key.txt`, `.env*`, or `.local/saved_api_key.txt`.
9. **Continuous GitHub Issues, Project `#2`, feature-branch PRs & green CI only:** Track & continuously sync every change in GitHub Issues & Project `#2` via `.agents/plugins/megaultraswarm/scripts/gh_board.py` (`board` + `sync` on wake-up; `--epic`/`--issue` auto-claim on `org_bus.py`; `create` for deferred findings; `transition --status in-review` on PR open; `transition --status done` + `sync` on merge), open a PR (`gh pr create --base main`), pass all CI + `python -m jev_finder.jev_gate --base origin/main` + peer review, and land via `gh pr merge`.

## Build, Test & Progressive-Disclosure Docs
- **Fast Checks:** `ruff check .` · `python scripts/check_docs.py` · `python scripts/check_repo_hygiene.py` · `python -m unittest discover -s tests` · `cargo fmt --manifest-path rust/jev_fast/Cargo.toml --check` · `cargo test --manifest-path rust/jev_fast/Cargo.toml`.
- **Knowledge Graph (Start Here):** [`docs/INDEX.md`](docs/INDEX.md) · [`ARCHITECTURE.md`](docs/ARCHITECTURE.md) · [`VERIFICATION.md`](docs/VERIFICATION.md) · [`PERFORMANCE.md`](docs/PERFORMANCE.md) · [`STUDIO_AND_REPLAYS.md`](docs/STUDIO_AND_REPLAYS.md) · [`SWARM_PLAYBOOK.md`](docs/SWARM_PLAYBOOK.md) · [`ROADMAP.md`](docs/ROADMAP.md).
- **Jev Docs (Read On Demand):** [`docs/jev/README.md`](docs/jev/README.md) · [`rank.md`](docs/jev/rank.md) · [`api-reference.md`](docs/jev/api-reference.md) · [`openapi.json`](docs/jev/openapi.json) · [`primitives-and-confidence.md`](docs/jev/primitives-and-confidence.md) · [`images-and-box.md`](docs/jev/images-and-box.md) · [`patterns-and-cookbooks.md`](docs/jev/patterns-and-cookbooks.md) · [`jaggedness-and-craft.md`](docs/jev/jaggedness-and-craft.md) · [`python-sdk.md`](docs/jev/python-sdk.md) · [`vision-search-playbook.md`](docs/jev/vision-search-playbook.md) · [`official-skill.md`](docs/jev/official-skill.md) · [`llms.txt`](docs/jev/llms.txt).
