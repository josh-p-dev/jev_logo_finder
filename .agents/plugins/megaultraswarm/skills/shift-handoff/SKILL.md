---
name: shift-handoff
description: >-
  Detect shift staleness objectively (Green/Yellow/Red rubric) and execute a
  lossless Shift N -> Parent -> Shift N+1 conversation rotation using
  SHIFT_HANDOFF.md + SHIFT_HANDOFF.json, cold-start verification, and clean
  org_bus.py retirement.
---

# `/shift-handoff` — Shift-Staleness Detection & Lossless Shift Transfer

Long-running conversations accumulate hidden context rot, compaction summaries that erase nuances, and tunnel vision. Rotating cleanly to **Shift N+1** preserves velocity and forest-level clarity — **without** falling into fake "quota-conservation" stopping.

---

## 1. Shift-Staleness Rubric (Green / Yellow / Red)

Evaluate BOTH quantitative signals (also monitored automatically by `hooks/shift_staleness_guard.py`) AND qualitative signals:

| Signal | 🟢 GREEN (Keep Executing) | 🟡 YELLOW (Finish Current Step, Prepare Handoff) | 🔴 RED (Rotate Immediately at Next Safe Boundary) |
| :--- | :--- | :--- | :--- |
| **Trajectory Steps** (`initialNumSteps`) | `< 160` steps | `160–279` steps | `>= 280` steps |
| **Compaction Cycles** | `0–1` compactions | `2–3` compactions | `>= 4` compactions (or any lost constraint re-explained by user) |
| **Transcript Size** | `< 4 MB` | `4–10 MB` | `>= 10 MB` |
| **Wall-Clock Age** | `< 4 h` | `4–8 h` | `>= 8 h` or crosses overnight/calendar day |
| **Phase Boundary** | Mid-atomic task | Natural phase seam reached (e.g., Recon -> Build, Build -> Soak) | Scope/mission mutated cleanly to a new campaign phase |
| **Mental Model / Error Loop** | Clean progress, fresh reads | Re-reading the same unmodified file `>= 2x`, or `>= 3` consecutive micro-fixes on one symptom | Re-arguing a resolved decision, contradicting earlier receipts, or `>= 4` failed fix loops |

### Anti-Premature-Stop Guardrail (CRITICAL!)
- **NEVER** trigger `/shift-handoff` in 🟢 GREEN solely to "conserve quota", dodge a hard bug, or avoid running a ready verification test while authorized resources sit idle.
- **DO** trigger `/shift-handoff` cleanly on 🟡 YELLOW at a natural phase boundary or immediately on 🔴 RED — handoff transfers momentum to a fresh Shift N+1; it never abandons the mission.

---

## 2. Lossless Shift Handoff Packet (Write BOTH Files!)

Write BOTH `<shift_dir>/SHIFT_HANDOFF.md` (human/LLM narrative) AND `<shift_dir>/SHIFT_HANDOFF.json` (machine-checkable schema — see `SHIFT_RUBRIC_AND_SCHEMA.md` and validate via `org_bus.py validate --kind handoff`).

Every handoff packet MUST contain **all 6 mandatory sections**:

1. **Original Founder / Parent Intent (Verbatim Anchor + Immutable Constraints):**
   - Quote the exact original user/parent directive verbatim (prevents multi-shift telephone-game drift!).
   - List every non-negotiable constraint (read-only boundaries, model policy, budget caps, locked stack).
2. **Verified Receipts & Ground Truth Ledger (Honesty Ladder Tagged):**
   - Exact file paths, git commit SHAs / PR numbers, command exit codes, and SHA-256 hashes where relevant.
   - Tag EVERY item with its exact Honesty Ladder rung (`intended` | `implemented` | `unit_verified` | `integrated` | `live_run` | `experientially_evaluated` | `founder_accepted`).
   - Explicitly list what was **NOT** verified yet.
3. **Active Work, Live Processes/GPUs & Ownership Map:**
   - Exact numeric PIDs of any live background services/tunnels/keepalives, active remote GPUs/ports (never orphaned!), open git branches/worktrees, active child conversation IDs, and watch manifest paths.
   - Confirm whether all intra-shift `/swarm` workers are retired (`0` zombies).
4. **Reasoning Trace & Rejected-Path Mini-Graveyard:**
   - Every dead end, falsified hypothesis, CLI gotcha, or rejected design explored during Shift N **and WHY it failed** — so Shift N+1 never burns an hour rediscovering the same trap!
5. **Unresolved Contradictions, Design Tensions & Open Risks (NEVER SANITIZE!):**
   - Explicitly forbidden to smooth over disagreements, flaky tests, half-wired seams, or rival hypotheses.
   - List every unresolved contradiction between docs/code/telemetry and every decision that still requires parent or Founder input.
6. **Concrete First-3-Moves Entry Sequence for Shift N+1 (Mandatory Cold-Start Audit!):**
   - **Move 1 MUST be a Cold-Start Verification Check** (e.g., `git status`, verify cited SHAs/files/PIDs/tests directly) so Shift N+1 audits Shift N's claims rather than blindly inheriting illusions!
   - **Move 2 & Move 3:** Highest-leverage immediate actions to maintain zero-stall momentum.

---

## 3. Exact 5-Step Handshake Protocol (`Shift N -> Parent -> Shift N+1`)

1. **Shift N Stabilizes & Writes Packet:**
   - Finish or cleanly pause any atomic file write/commit, retire all intra-shift `/swarm` workers (`swarm{action:"kill"}`), confirm `0` dirty unowned locks, sync GitHub Issue/Epic state (`gh_board.py sync` + `gh issue comment` with checkpoint SHA on active tickets), and write `SHIFT_HANDOFF.md` + `SHIFT_HANDOFF.json`.
   - Run mechanical validation:
     ```powershell
     python -X utf8 "<PLUGIN_ROOT>/scripts/org_bus.py" validate --kind handoff --file "<shift_dir>/SHIFT_HANDOFF.json"
     ```
   - Call `send_message` to your Parent (`L0` or `L1`) with the handoff path, trigger level (`yellow`/`red`/`phase_boundary`), and top 3 unresolved tensions.
2. **Parent Audits Completeness:**
   - Parent reads `SHIFT_HANDOFF.md` + `SHIFT_HANDOFF.json` and checks for missing receipts, vague intent paraphrasing, or hidden unresolved tensions. If incomplete, Parent bounces it back to Shift N for one tight patch.
3. **Parent Spawns Shift N+1 (`org_bus.py launch-one`):**
   - Parent launches a fresh full `/swarm` conversation (`[L1-X Shift N+1] ...`) pointing directly at `<shift_dir>/SHIFT_HANDOFF.md` + `SHIFT_HANDOFF.json`, with Move #1 mandating Cold-Start Verification.
4. **Shift N+1 Performs Cold-Start Audit & Acks:**
   - Shift N+1 independently verifies Shift N's cited git SHA, files, tests/PIDs, and live state.
   - If Shift N's claims hold -> Shift N+1 sends `[HANDOFF_ACK]` to Parent and executes Move #2.
   - If Shift N's claims fail verification -> Shift N+1 sends `[HANDOFF_DISCREPANCY]` citing exact file:line/output diffs (Parent can query Shift N while Shift N is still unretired!).
5. **Parent Retires Shift N Cleanly:**
   - Only AFTER receiving `[HANDOFF_ACK]` (or resolving any discrepancy), Parent runs:
     ```powershell
     python -X utf8 "<PLUGIN_ROOT>/scripts/org_bus.py" retire --conversation-id "<SHIFT_N_CID>" --archive
     ```
   - Note: Never `DeleteConversation` on a completed shift; `retire --archive` preserves the forensic transcript while clearing the active sidebar!
