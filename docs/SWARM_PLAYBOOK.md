---
title: "Agent-Native Multi-Swarm Execution Playbook"
status: "v1.3.0"
owners:
  - "l0-orchestrator"
  - "l1-pr4-docs"
  - "megaultraswarm-ops"
code_anchors:
  - "jev_finder/jev_gate.py:evaluate_gate"
  - "jev_finder/jev_gate.py:build_gate_requests"
  - "jev_finder/tui/library_store.py:LibraryStore"
  - "jev_finder/jev_fast.py:available"
  - "scripts/check_docs.py:check"
  - "scripts/check_repo_hygiene.py:main"
related:
  - "INDEX.md"
  - "ARCHITECTURE.md"
  - "VERIFICATION.md"
  - "PERFORMANCE.md"
  - "STUDIO_AND_REPLAYS.md"
  - "ROADMAP.md"
verified_by:
  - "python scripts/check_docs.py"
  - "python scripts/check_repo_hygiene.py"
  - "ruff check ."
  - "python -m unittest discover -s tests"
  - "cargo fmt --manifest-path rust/jev_fast/Cargo.toml --check"
---

# Agent-Native Multi-Swarm Execution Playbook (`docs/SWARM_PLAYBOOK.md`)

Operational manual for running `L0 -> L1 -> L2` MegaUltraSwarm waves on `jev_logo_finder` without corrupting worktrees, tripping Windows DLL locks, leaking secrets, or drifting from CI.

> [!IMPORTANT]
> **Why Read This / What Breaks If You Skip It:** Running `python -m unittest tests/test_foo.py` fails due to missing `tests/__init__.py`; running `test_installer.py` in parallel with another Python process holding `jev_fast.dll` fails with Windows file locks; defaulting to `workspace:"share"` bloats `C:`; and violating model tiering or PR gates blocks merges. Follow this playbook verbatim.

## Multi-Level Org Topology (`L0 -> L1 -> L2`)

`jev_logo_finder` runs Layer-1 MegaUltraSwarm rules (`.agents/plugins/megaultraswarm/`) paired with the lean Layer-2 repo cartridge ([AGENTS.md](../AGENTS.md)) and live `.ops/MISSION.json` / `.ops/CURRENT.md` state.

```mermaid
flowchart TD
    FOUNDER["Founder (Final Authority)"] --> L0["L0 Executive Orchestrator (Gemini 4 Neon High)"]
    L0 -- "org_bus.py launch-one + watch" --> L1A["L1 Domain Coordinator A (Default: Neon Medium, own /swarm)"]
    L0 -- "org_bus.py launch-one + watch" --> L1B["L1 Domain Coordinator B (Default: Neon Medium, own /swarm)"]
    L1A -- "org_bus.py launch-one" --> L2A["L2 Execution Lead (Default: Hydrogen High, disjoint files)"]
    L1A -- "swarm add (workspace:inherit)" --> W1["Intra-L1 Helper / Subagent (Default: Hydrogen Medium)"]
    L0 -. "invoke_astra_portable.py --mode audit" .-> ASTRA["GPT-6.3 Astra (Read-Only Adversarial Red-Team)"]
    L1A -. "invoke_subagent (leaf ONLY)" .-> LEAF["Browser QA / Image Gen / Quick Recon"]
```

| Mechanism | Canonical Use Case | Hard Constraints |
|---|---|---|
| `org_bus.py` (`launch-one` / `watch` / `retire --archive`) | `L0 -> L1` domain leads, `L1 -> L2` deep workstreams, `Shift N -> Shift N+1` rotations | Line 1 = `/swarm`; zero-token OS `watch` (`WaitMsBeforeAsync=500`) — **never** LLM polling loops; write `deliverable.md` BEFORE atomic `DONE.json` |
| `swarm{action:"add", workspace:"inherit"}` | `1–5` parallel workers editing strictly disjoint files inside an L1/L2 worktree | **Never** pass `workspace:"share"` or `"branch"` on Windows (materializes worktrees on `C:`); `swarm{action:"kill"}` every helper before `DONE.json` |
| `invoke_subagent` | Leaf tasks only: `browser` UI QA, `image-generator`, or quick read-only lookup | **NEVER** for L1/L2 coordinators (subagent tabs cannot host `/swarm`) |
| `invoke_astra_portable.py --mode audit` | Cross-harness `gpt-6.3-astra` PR red-team, eval-leakage audit, forensics, multimodal QA | Default `-s read-only`; frame all prompts in defensive audit terms (no exploit/offensive framing) |

## Universal Model Routing Law & Hard Bans

| Org Tier | Default / Allowed Models | Hard Bans |
|---|---|---|
| **L0 Coordinator** | **`Gemini 4 Neon High`** (`gemini-4-neon-high`) | `0%` Carbon, `0%` Flash-Lite, `0%` Claude/Anthropic |
| **L1 Coordinators** | Default **`Gemini 4 Neon Medium`** (`gemini-4-neon-medium`) | `0%` Carbon, `0%` Flash-Lite, `0%` Claude/Anthropic |
| **L2 Execution / Recon Leads** | Default **`Gemini 4 Hydrogen High`** (`gemini-4-hydrogen-high`) | `0%` Carbon, `0%` Flash-Lite, `0%` Claude/Anthropic |
| **Subagents & `/swarm` Helpers** | Default **`Gemini 4 Hydrogen Medium`** (`gemini-4-hydrogen-medium`) | **`0%` Carbon**, **`0%` Flash-Lite**, **`0%` Claude/Anthropic** |
| **Cross-Harness Peer** | `gpt-6.3-astra` via `invoke_astra_portable.py` | Read-only default; never grant unreviewed write access to `main` |

## GitHub Jira-Style Board & PR Governance

1. **Track & Continuously Sync Every `main` Change via `gh_board.py` (Zero Manual Reminders!):** Master Epics (e.g., `#129` `v1.3.0`, `#130` `v2.0.0`) decompose into Domain Epics (`#125`–`#128`, `#132`) and native Sub-Issues (`#134`–`#143`), auto-synced to GitHub Project `#2` (`PVT_kwHODwXw0s4BwRAj`) via `.ops/ORG_CONFIG.json`:
   - **Wake-Up:** Run `gh_board.py sync` + `gh_board.py board`.
   - **Spawn (Auto-Claim):** Always pass `--epic <E> --issue <M>` to `org_bus.py launch-one` (`org_bus.py` automatically marks the GitHub Issue `status:in-progress`, moves Project `#2` to `In Progress`, and posts the shift CID comment).
   - **Triage:** File any deferred P2/P3 finding immediately via `gh_board.py create --epic <E> ...`.
   - **PR Open:** Run `gh_board.py transition --issue <M> --status in-review --comment "PR #<N> opened"`.
   - **PR Merge / Closeout:** Run `gh_board.py transition --issue <M> --status done --close --comment "Merged in PR #<N> (<sha>): <receipts>"` + `gh_board.py sync` (strips lingering `status:*` labels and moves issues + merged PRs to `Done` on Project `#2`).
2. **Feature-Branch PRs Only:** Branch from `origin/main` -> commit on feature branch -> pass all local checks + CI + `jev_gate.py` + peer review -> merge via `gh pr merge` -> `git pull --ff-only origin main`.
3. **Absolute Git Prohibitions:** Never push directly to `main`, never force-push or rewrite history, never pass `--no-verify`, never pile new commits onto an already-merged branch, and never stage blobs `> 50 MB`.
4. **L2 Worktree Mutating Rule:** When an L1 spawns sibling L2s into a shared feature worktree on disjoint file sets, L2s save edits cleanly on disk without running `git commit`/`checkout`/`stash`/`reset`; L1 owns integration, combined verification, Astra audit, and git commit.

## Anti-Mud Shipping Velocity Laws (Four Hard Process Guarantees)

1. **Turn-0 Worktree Parallelism (Zero Serialized Epics):** Never queue independent Epics sequentially behind one checkout. At Turn 1, L0 provisions one isolated data-drive worktree (`D:\find_typesafe_logo\.local\worktrees\<slug>`) + dedicated `CARGO_TARGET_DIR` per mutating L1 so all domain swarms execute simultaneously from minute zero.
2. **Hard 2-Round Peer-Audit Cap & Coordinator Adjudication (Zero Audit Doom-Loops):**
   - **Round 1:** Full read-only `gpt-6.3-astra` diff audit (`--mode audit`). Fix all real, reproducible P0/P1 production defects.
   - **Round 2 (Delta-Only & Final):** Verify strictly that Round-1 fixes hold without introducing P0 regressions.
   - **Hard Stop at Round 2 (`0` Round 3+ loops):** Adversarial prompts will invent increasingly synthetic fault-injection hypotheticals forever if given unbounded veto power. L1/L0 exercises engineering judgment after Round 2: log non-P0 / synthetic fault-injection hypotheticals as follow-up issues via `gh_board.py create` and ship.
3. **Overlap GitHub CI With Peer Review (Early Draft PRs):** As soon as Round-0 local lint + unit tests pass on a feature branch, push the branch and open a Draft PR (`gh pr create --draft`) *before* starting the 5-minute Astra audit and live `jev_gate.py --live --verify-order` run so the 7-job Linux/macOS/Windows CI matrix runs concurrently rather than adding serial tail latency.
4. **10-Minute Executive Watch Cadence (`--max-wait 600`):** Cap `org_bus.py watch --max-wait` at `600s` (not `1800s`) during active build and review waves so L0 spots and breaks any stalled child or review loop within 10 minutes.

## Windows & Local Environment Gotchas (Empirical Receipts)

> [!WARNING]
> **Five Real Gotchas That Break Unprepared Swarms on Windows:**

1. **Keep Worktrees Off `C:`:** Always place git worktrees under the data drive (`D:\find_typesafe_logo\.local\worktrees\<slug>`). Remove them exclusively with `git worktree remove` (never `rm -rf`). Stop stray processes strictly by exact numeric PID (never by process name).
2. **Isolate `CARGO_TARGET_DIR` & Respect `jev_fast.dll` Locks:**
   - Give parallel Rust builds distinct `CARGO_TARGET_DIR` directories so Cargo lockfiles do not collide.
   - Windows holds an exclusive OS file lock on loaded `.dll` binaries: **never** run `test_installer.py` concurrently with any other Python process that imports `jev_fast` (or run `JEV_DISABLE_RUST=1` if isolating Python-only tests).
3. **Use `unittest discover`, Never File Paths:**
   - **Wrong:** `python -m unittest tests/test_evidence.py` -> fails with `ModuleNotFoundError` because `tests/` intentionally omits `__init__.py` (and avoids Conda shadowing).
   - **Right:** `python -m unittest discover -s tests` (full suite) or `python -m unittest discover -s tests -p "test_evidence.py" -v` (targeted module).
4. **Match Exact CI Linter & Hygiene Selectors Locally:**
   - CI pins `ruff==0.17.7` and `jsonschema==4.25.1` (see [quality-gates.md](quality-gates.md)). Run:
     ```powershell
     ruff check .
     ruff check --select RUF012,SIM117,RUF023,RUF046,PLR1730,I001,BLE001,TRY201 .
     python scripts/check_docs.py
     python scripts/check_repo_hygiene.py
     cargo fmt --manifest-path rust/jev_fast/Cargo.toml --check
     cargo test --manifest-path rust/jev_fast/Cargo.toml
     ```
   - `scripts/check_docs.py` checks **every** Markdown link pattern across root `*.md`, `docs/*.md`, and `docs/jev/*.md` for target existence on disk — never leave broken relative links or raw link-like syntax inside prose/code blocks.
5. **Rule #8 Compliant Live `jev_gate.py` Execution:**
   - **Never** read, print, log, or commit `typesafeAPI_key.txt`, `.env*`, or `.local/saved_api_key.txt`.
   - For authorized live `jev-1.16.0` runs and `python -m jev_finder.jev_gate --base origin/main --verify-order --live`, resolve credentials programmatically in-process via `LibraryStore.get_saved_api_key()` (or an already-populated `TYPESAFE_API_KEY` env var) without echoing key bytes to stdout/stderr or logs (see [jev-pr-gate.md](jev-pr-gate.md)).

## Honesty Ladder & Shift Continuity Discipline

- **Honesty Ladder (Never Skip or Conflate Rungs):**
  `Intended` -> `Implemented` -> `Unit-Verified` -> `Integrated` -> `Live-Run` -> `Experientially Evaluated` -> `Founder-Accepted`.
  Every `deliverable.md` MUST separate **Verified Tool Receipts** (exact commands + exit codes), **Deductions**, and **Open Tensions / Unverified Edges**.
- **Anti-Monkey-Paw & Anti-Lobotomy Law:** Optimizing speed or cost by dropping a required capability (e.g., removing shift invariance or disabling `Q >= 90`) is a capability regression, not an optimization. Never ship toy fixtures or keep dead shims once replaced.
- **Automatic `/pcp` & `/shift-handoff`:** On `CHECKPOINT #1`, `pcp_recovery_hook.py` injects your DRY Role + LevelN invariants; on `CHECKPOINT #2+`, it emits `[SHIFT_ROTATION_TRIGGER]`. Execute `/shift-handoff` (`SHIFT_HANDOFF.md` + `SHIFT_HANDOFF.json`), verify cold-start continuity, and retire finished shifts cleanly with `org_bus.py retire --archive`.

## Related Nodes

| Node | Relationship | Jump When You Need... |
|---|---|---|
| [INDEX.md](INDEX.md) | Knowledge Hub | Subsystem routing table and Honesty Ladder ledger |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Core Spoke | Module boundaries, packaging excludes, and wire contracts |
| [VERIFICATION.md](VERIFICATION.md) | Core Spoke | 6-state epistemic rules and live `jev-1.16.0` calibration laws |
| [PERFORMANCE.md](PERFORMANCE.md) | Core Spoke | Rust build targets, `JEV_DISABLE_RUST=1` parity, and graveyard |
| [STUDIO_AND_REPLAYS.md](STUDIO_AND_REPLAYS.md) | Core Spoke | Live Studio QA surface, ACL verification, and Node DOM replay tests |
| [ROADMAP.md](ROADMAP.md) | Core Spoke | Active Epic `#129` (`v1.3.0`) and planned Epic `#130` (`v2.0.0`) tickets |
| [quality-gates.md](quality-gates.md) | CI Spec | Exact CI jobs (`hygiene` and Python 3.10–3.13 `matrix`) |
| [jev-pr-gate.md](jev-pr-gate.md) | Gate Spec | System One PR integrity gate CLI & deterministic exit codes |
| [AGENTS.md](../AGENTS.md) | Repo Cartridge | Always-loaded Layer-2 rules and quick command sheet |
