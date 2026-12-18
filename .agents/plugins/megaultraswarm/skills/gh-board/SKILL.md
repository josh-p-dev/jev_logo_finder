---
name: gh-board
description: Manage Jira-style GitHub Epics, native Sub-Issues, priority/status/level labels, and multi-swarm ticket transitions via gh_board.py. Activate when planning a wave, claiming an L1 Epic or L2 Ticket, rotating shifts, or reporting executive backlog status.
---

# `/gh-board` — Jira-Style GitHub Epics, Sub-Issues & Swarm Tracking

Every mission in a **MegaUltraSwarm** organization is tracked in GitHub Issues so humans and shifts share one durable source of truth:
- **L0** owns Milestones, Board Decision Gates (`type:decision`, `status:blocked-decision`), and cross-Epic prioritization.
- **L1 Coordinators** own an **Epic** (`type:epic`, `level:L1`) with native GitHub Sub-Issues (`addSubIssue`) rendering live completion bars (`3 / 5`).
- **L2 Conversations & PRs** own an atomic **Ticket** (`level:L2`, `priority:P0..P2`, `status:ready -> status:in-progress -> status:in-review`) with verified `file:line` context, non-overlapping file ownership, and testable acceptance criteria.

## Core Commands (`scripts/gh_board.py`)

Resolve `<PLUGIN_ROOT>` (`~/.gemini/config/plugins/megaultraswarm` or `.agents/plugins/megaultraswarm`):

1. **Bootstrap Jira Labels on a Repo (Idempotent, Run During `/init-org`):**
   ```bash
   python "<PLUGIN_ROOT>/scripts/gh_board.py" bootstrap
   ```
2. **View High-SNR Executive Backlog Roll-Up:**
   ```bash
   python "<PLUGIN_ROOT>/scripts/gh_board.py" board
   ```
3. **Create an Epic or Linked Child Ticket (`--epic <N>` wires native GitHub `addSubIssue`):**
   ```bash
   python "<PLUGIN_ROOT>/scripts/gh_board.py" create --title "[EPIC] Core Storage Cutover" --label "type:epic,priority:P0,level:L1,status:ready" --body-file epic.md
   python "<PLUGIN_ROOT>/scripts/gh_board.py" create --epic 101 --title "[STORE-1] Atomic WAL fsync fence" --label "type:bug,priority:P0,level:L2,status:ready" --body-file ticket.md
   ```
4. **Spawn an L1/L2 Shift Bound Directly to Its Epic & Ticket (Survives Compaction via `/pcp`!):**
   Pass `--epic <N> --issue <M>` to `org_bus.py launch-one` (or `"epic_issue"` / `"ticket_issue"` in a manifest) so `pcp_engine.py` automatically embeds the active GitHub Epic and Ticket inside the shift's Post-Compaction Prompt (`PCP`) card.
5. **Transition Ticket Status on Claim, PR Open, or Shift Handoff:**
   ```bash
   python "<PLUGIN_ROOT>/scripts/gh_board.py" transition --issue 102 --status in-progress --comment "Claimed by L2 shift <conversation_id>."
   python "<PLUGIN_ROOT>/scripts/gh_board.py" transition --issue 102 --status in-review --comment "PR #<pr> opened; @skeptic + Astra audit running."
   ```

## Hard Discipline
- Never mark an issue closed or `done` without a merged PR SHA and verified test/silicon receipt.
- Keep Founder/Board choices explicitly tagged `type:decision` + `status:blocked-decision` until approved—never bury policy choices inside implementation PRs.
