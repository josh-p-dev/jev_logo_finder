---
name: init-org
description: >-
  Bootstrap the MegaUltraSwarm Layer-2 project cartridge into any repository:
  stamps a lean <1,000-token repo AGENTS.md (with Cross-Harness Universal Org
  Kernel for Codex/Astra), .ops/MISSION.json, .ops/CURRENT.md (auto-injected by
  SessionStart), .ops/ORG_CONFIG.json, and a portable .codex/ bridge.
---

# `/init-org` — Bootstrap MegaUltraSwarm Layer-2 Cartridge in Any Project

Use this skill to wire a new or existing repository into the MegaUltraSwarm org OS cleanly — without duplicating Layer-1 plugin prose or leaving Codex (`GPT-6.3 Astra`) blind.

## Step 1: Discover Repo Ground Truth (Read-Only First)
1. Inspect the repository root (`git rev-parse --show-toplevel`, existing `AGENTS.md`, `GEMINI.md`, `.ops/`, `.codex/`, build/test manifests like `Cargo.toml`, `package.json`, `pyproject.toml`).
2. Check `$ANTIGRAVITY_PROJECT_ID` (if set in the shell) so `.ops/ORG_CONFIG.json` records the project UUID cleanly for `org_bus.py`.
3. Ask the Founder (only for missing facts you cannot infer from the repo):
   - 1–2 sentence North-Star Vision & current active milestone.
   - Any hard stack/model/spend/path locks (`forbidden_path_patterns`, off-system runtime dir on Windows so `C:` stays clean).

## Step 2: Stamp the 5 Layer-2 Cartridge Files (Preserve Existing Safety Rails!)
If `AGENTS.md` already exists, **never silently delete existing safety rules** — migrate project-specific invariants into the lean template and verify 100% coverage before replacing.

### 1. `<repo>/AGENTS.md` (Target: `<= 4.5–6.5 KB` / `~1,100–1,600` tokens; `< 1,000` tokens for fresh repos)
Because **Codex CLI (`GPT-6.3 Astra`) reads `<repo>/AGENTS.md` and `<repo>/.agents/skills/` directly, has ZERO `@include` expansion (`32 KiB` combined `project_doc_max_bytes` cap), and ignores `GEMINI.md` and `~/.gemini/config/plugins/`**, every project `AGENTS.md` MUST inline a compact **Cross-Harness Universal Org Kernel** (never rely on Antigravity `@[label](path)` includes for rules Astra must obey!):

```markdown
# <Project Name> — Project Cartridge (`AGENTS.md`)

> **Layer 1 Org OS:** Antigravity loads full org rules, hooks, and `/l0` `/l1` `/l2` `/pcp` `/shift-handoff` `/astra-sniper` `/borax-party` from the `megaultraswarm` plugin.
> **Live Mission State:** Read `.ops/CURRENT.md` (auto-injected at `SessionStart` when `.ops/MISSION.json` is active & in-scope). Founder's newest words always outrank every doc.

## Cross-Harness Org Kernel (Enforced for Both Antigravity & Codex/Astra)
- **Honesty Ladder:** Never conflate *Intended*, *Implemented*, *Unit-Verified*, *Integrated*, *Live-Run*, *Experientially Evaluated*, and *Founder-Accepted*.
- **Anti-Monkey-Paw & Anti-Lobotomy:** Optimize for real human outcomes, never toy fixtures or capability-cutting shortcuts. Delete dead shims.
- **Safety Rails:** Zero secrets/credentials in logs or git; real GitHub PR workflow (no force-push, no direct push to `main`, no `--no-verify`, `< 50 MB` blobs); exact numeric PID kills only; `git worktree remove` (never `rm -rf`); zero unapproved billable spend.
- **Org Routing:** Multi-level `L0 -> L1 -> L2` `/swarm` coordinators launch via `org_bus.py` (`Neon High` L0, `Neon Medium` default L1, `Hydrogen High` default L2, `Hydrogen Medium` default subagent/helper; `0%` Carbon, `0%` Flash-Lite, `0%` Claude; `GPT-6.3 Astra` via `invoke_astra_portable.py`).

## Project Vision & Stack Locks
- **North Star:** <1–2 crisp sentences>
- **Locked Stack / Non-Negotiables:** <exact languages, models, hardware, or license gates>
- **Forbidden Paths / Spend Limits:** <paths and spend rules>

## Build, Test & Progressive-Disclosure Map
- **Fast Local Checks:** `<build/test commands>`
- **Deep Docs (Read On Demand — Never Bulk-Load All at Wake-Up):**
  - Architecture: `docs/ARCHITECTURE.md`
  - Falsified Graveyard: `.ops/GRAVEYARD.md` (or repo path)
  - Project Skills: `.agents/skills/*/SKILL.md`
```

### 2. `<repo>/.ops/ORG_CONFIG.json`
```json
{
  "schema_version": "1.0",
  "project_name": "<project-slug>",
  "antigravity_project_id": "<from $ANTIGRAVITY_PROJECT_ID or empty>",
  "current_state_path": ".ops/CURRENT.md",
  "ops_runtime_dir": "<off-system-drive local ops path for manifests/artifacts>",
  "default_l0_model": "gemini-4-neon-high",
  "default_l1_model": "gemini-4-neon-medium",
  "default_l2_model": "gemini-4-hydrogen-high",
  "default_subagent_model": "gemini-4-hydrogen-medium",
  "forbidden_path_patterns": [],
  "shift_thresholds": {
    "yellow_steps": 160,
    "red_steps": 280,
    "yellow_age_hours": 4.0,
    "red_age_hours": 8.0,
    "yellow_transcript_mb": 4.0,
    "red_transcript_mb": 10.0,
    "yellow_compactions": 2,
    "red_compactions": 4
  }
}
```

### 3. `<repo>/.ops/MISSION.json`, `<repo>/.ops/CURRENT.md`, `<repo>/.ops/pcp/project.md` & `.ops/.gitignore`
- `.ops/MISSION.json` enforces mechanical authority (`status: "active"`, `scope_repo: "<repo-abs-path-or-.>"`, `revision: 1`, `authorized_by: "founder"`, `superseded_by: null`, `updated_utc`). Use `"."` in committed repos so `session_start.py` resolves `scope_repo` relative to workspace root across clones!
- `.ops/CURRENT.md` stays strictly **`<= 80` lines** (`<= 4 KB`): Current Goal, Active Fronts & Owners, Verified Recent Landings (with Honesty Rung), Active Blockers/Risks, Next Decision Needed.
- `.ops/pcp/project.md` (`<= 1.5 KB`): Compact project-specific post-compaction overlay (locked stack, build/test invariants, forbidden paths) automatically composed by `/pcp` (`hooks/pcp_recovery_hook.py`) after any `CHECKPOINT` compaction.
- `.ops/.gitignore`: Add `shifts/` so per-conversation shift cards (`<cid>.json`) auto-minted by `org_bus.py` never dirty `git status` when `ops_runtime_dir` is unset.

### 4. Cross-Harness Codex/Astra Bridge (`<repo>/.codex/`)
Verify honestly what Codex CLI reads vs ignores:
- **Auto-read by Codex natively:** `<repo>/AGENTS.md` + `<repo>/.agents/skills/*/SKILL.md` + `~/.codex/AGENTS.md`.
- **Ignored by Codex:** Antigravity's `GEMINI.md`, `~/.gemini/config/plugins/`, and `.agents/hooks.json`!
- Stamp `<repo>/.codex/config.toml` (clean project-scoped defaults — zero machine-specific paths or secrets):
  ```toml
  # MegaUltraSwarm Layer-2 Codex Bridge (project-scoped, no machine-local paths)
  model = "gpt-6.3-astra"
  model_reasoning_effort = "high"
  ```
- Copy `<PLUGIN_ROOT>/templates/codex_run_hook.py` to `<repo>/.codex/run_hook.py` and `<PLUGIN_ROOT>/templates/codex_hooks.json` to `<repo>/.codex/hooks.json`!
  - `run_hook.py` resolves `guard_universal_safety.py` in-process (`runpy.run_path`, zero extra subprocess!) across `MEGAULTRASWARM_ROOT`, `.agents/plugins/megaultraswarm/hooks/`, and `Path.home()/.gemini/config/plugins/megaultraswarm/hooks/` — **zero machine-local usernames in git, works identically on Windows, macOS, and Linux!**
  - Note: Always write `.codex/hooks.json` as **UTF-8 without BOM** (Codex's Rust JSON parser rejects Windows UTF-8 BOMs). Live-verified on Windows `codex-cli 0.178.0-alpha.5`: repo `.codex/hooks.json` executes ONLY when the project is trusted AND hooks are either approved via `/hooks` or invoked with `--dangerously-bypass-hook-trust` (`invoke_astra_portable.py --trust-repo-hooks` on vetted repos); `PreToolUse` matches `"Bash"` even when Codex runs PowerShell on Windows.
- Stamp `<repo>/.codex/README.md` documenting:
  1. Codex automatically enforces `<repo>/AGENTS.md` (no `@include` expansion) and discovers `<repo>/.agents/skills/` (invocable via `$skill-name`).
  2. Codex `0.178+` removed `plugin_hooks` (`removed / false`) and ignores plugin `rules/`; standalone repo `.codex/hooks.json` uses `.codex/run_hook.py` and requires `/hooks` trust approval.
  3. Any Codex/Astra mission can embed the exact same DRY PCP layers via `python <PLUGIN_ROOT>/scripts/pcp_engine.py render --format codex --level worker --role skeptic --cwd <repo>`.

### 5. Optional Culture Ledger (`<repo>/.ops/GRAVEYARD.md` & `.ops/SCOREBOARD.md`)
Stamp concise starter headers if the repo doesn't already have a Graveyard or Swarm Cup board (see `/borax-party`).

## Step 3: Verify Before Declaring Done
1. Run `python <PLUGIN_ROOT>/hooks/session_start.py --self-test` and test live stdin injection against the new repo root (`{"cwd": "<repo>"}`) to verify `.ops/CURRENT.md` injects cleanly and `scope_repo` validates.
2. Confirm `<repo>/AGENTS.md` is `<= 4,500` bytes (`~1,000` tokens) and zero secrets or machine-local paths leaked into tracked files.
3. Summarize the stamped files and ask the Founder whether to land them on a feature branch via PR.
