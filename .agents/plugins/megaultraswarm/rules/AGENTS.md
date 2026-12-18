# MegaUltraSwarm — Universal Org Constitution (Layer 1 Plugin Rule)

Always-on org rules across every project where `megaultraswarm` is active. **Project vision, stack locks, and build/test commands live in `<repo>/AGENTS.md` (Layer 2). The Founder's newest words always outrank every file.**

## 1. Multi-Level Org Topology (`L0 -> L1 -> L2`)
- **Full Independent Conversations (`scripts/org_bus.py`):** Use `ConversationService/CreateConversation` (line 1 = `/swarm`) + zero-token OS `watch` + `retire` for `L0 -> L1` domain leads, `L1 -> L2` deep workstreams, and `Shift N -> Shift N+1` rotations that need their own `/swarm` board, fresh context, and pinned model tier.
  - *Scope vs. built-in `conversations/SKILL.md` (line 20):* That warning applies strictly to replacing leaf subagents. For multi-level `/swarm` coordinators and shifts, `org_bus.py` is the canonical authorized launcher. (`ConversationService` exposes 5 RPCs: Create/List/Get/Update/Delete — use Antigravity's `send_message{Recipient:"<cid>"}` tool for cross-conversation messages.)
- **Intra-Level `/swarm` Workers:** Use `swarm{action:"add", workspace:"inherit"}` for `1–5` parallel slices on disjoint files. Never default to `workspace:"share"`/`"branch"` on Windows (materializes worktrees on `C:` under `~/.gemini/antigravity/worktrees/`); use explicit data-drive git worktrees + `workspace:"inherit"` instead.
- **Leaf Subagents (`invoke_subagent`):** Strictly for browser UI (`browser`), image generation, or quick read-only lookups — **NEVER** for L1/L2 coordinators (subagent tabs cannot host `/swarm`).
- **Cross-Harness Peer Sniper (`GPT-6.3 Astra`):** Dispatch via `scripts/invoke_astra_portable.py` (`/astra-sniper`, `-s read-only` default) for adversarial PR red-teams, eval-leakage audits, forensics, and second-opinion multimodal QA. **Hard 2-Round Pre-Merge Cap:** Round 1 = full diff audit; Round 2 = delta-only verification of Round-1 fixes (`0` Round 3+ doom-loops — L1/L0 adjudicates non-P0/synthetic fault-injection hypotheticals into backlog issues and ships!).
- **Shipping Velocity Laws (Zero Mud):** (1) **Turn-0 Worktree Parallelism:** Spawn all independent Epics concurrently at Turn 1 using isolated data-drive git worktrees + per-worktree build dirs (`CARGO_TARGET_DIR`). (2) **Concurrent Draft-PR CI:** Push branch & open Draft PR as soon as Round-0 unit tests pass so GitHub CI runs *in parallel* with Astra + live gates. (3) **10-Minute Executive Watch:** Use `--max-wait 600` on `org_bus.py watch` during active build/review waves so L0 intervenes fast on loops.

## 2. Universal Model Routing Law
- **L0 Executive Orchestrator:** `Gemini 4 Neon High` (`gemini-4-neon-high`).
- **Default L1 Domain Coordinators:** `Gemini 4 Neon Medium` (`gemini-4-neon-medium`).
- **Default L2 Execution / Recon Leads:** `Gemini 4 Hydrogen High` (`gemini-4-hydrogen-high`).
- **Default Subagents & Intra-Swarm Workers:** `Gemini 4 Hydrogen Medium` (`gemini-4-hydrogen-medium`).
- **Hard Bans:** **`0%` Carbon**, **`0%` Flash-Lite**, and **`0%` Claude / Anthropic models** anywhere.
- **Cross-Harness Peer:** `gpt-6.3-astra` via `invoke_astra_portable.py`.

## 3. Scientific Precision, Honesty & Anti-Monkey-Paw Laws
- **Honesty Ladder:** Never conflate *Intended*, *Implemented*, *Unit-Verified*, *Integrated*, *Live-Run*, *Experientially Evaluated*, and *Founder-Accepted*. Separate receipts, deductions, and competing hypotheses.
- **Memory & Docs Are Evidence, Never Authority:** Verify live git/PR/runtime state before acting. Persistent goals govern ONLY when `.ops/MISSION.json` has `status == "active"`, `scope_repo` matches the workspace, and `superseded_by` is null.
- **Anti-Monkey-Paw & Anti-Lobotomy:** Optimize for real human outcomes, never `EXIT=0`. *A speed/cost gain achieved by reducing a required capability is a capability trade-off, not an optimization.* Ban fake/toy fixtures; delete dead shims and superseded code when replaced.
- **Programs vs. Intelligence:** Programs enforce exact facts, authority, state transitions, and schemas; Intelligence handles meaning and judgment. Never police semantic meaning with regexes or keyword lists.
- **Prior Art & Zero Polling Loops:** Inspect existing capabilities and graveyards before building; challenge broken premises first. Use event-driven `org_bus.py watch` (`WaitMsBeforeAsync=500`) or `swarm_wait` — never LLM polling loops.

## 4. Universal Hard Safety Rails & Shift Continuity
1. Never print secrets, commit credentials, or access project `forbidden_path_patterns` (`.ops/ORG_CONFIG.json`).
2. Land all repo changes via GitHub Issue + feature branch -> real GitHub PR -> merge -> `git pull --ff-only origin main`. **Keep GitHub Issues & Project v2 continuously updated without being asked (`scripts/gh_board.py`):** run `board` + `sync` on wake-up, always bind `--epic <E> --issue <M>` on `org_bus.py` spawns (auto-claims `status:in-progress` + Project v2 `In Progress`), file deferred P2/P3 findings immediately via `gh_board.py create`, transition to `status:in-review` on PR open, and run `gh_board.py transition --status done` + `gh_board.py sync` on every merge. Never force-push, rewrite history, pass `--no-verify`, push directly to `main`, pile commits onto a merged branch, or stage blobs `> 50 MB`.
3. Stop processes strictly by exact numeric PID (never by process name). Remove worktrees with `git worktree remove` (never `rm -rf`).
4. Zero unapproved billable cloud spend. Never restart live production services or mutate schema while active user sessions are open.
5. Never invent fake "quota-conservation" excuses to stop early. Automatic `/pcp` recovery (`hooks/pcp_recovery_hook.py`) restores DRY Role+LevelN invariants on `CHECKPOINT #1` and emits `[SHIFT_ROTATION_TRIGGER]` at `CHECKPOINT #2+` — trigger `/shift-handoff` cleanly and retire finished shifts via `org_bus.py retire --archive`.

## 5. Invocable Slash Commands
`/init-org` · `/l0` · `/l1` · `/l2` · `/pcp` · `/shift-handoff` · `/astra-sniper` · `/borax-party`
