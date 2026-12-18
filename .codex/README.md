# Codex / GPT-6.3 Astra Bridge (`.codex/`)

This directory connects OpenAI Codex CLI (`gpt-6.3-astra`) to the repository-scoped MegaUltraSwarm Org OS in `.agents/plugins/megaultraswarm/` with zero machine-local paths or credentials.

## How Codex Reads This Repository
1. **Auto-loaded natively by Codex:** `<repo>/AGENTS.md` (which embeds the Cross-Harness Universal Org Kernel + all 9 Jev engineering rules; Codex has no `@include` expansion and respects a `32 KiB` `project_doc_max_bytes` cap) and project skills under `.agents/skills/` (if present).
2. **Ignored by Codex:** Antigravity's `GEMINI.md`, `~/.gemini/config/plugins/`, and `.agents/hooks.json`.
3. **Safety Hook Enforcement (`.codex/hooks.json` + `.codex/run_hook.py`):**
   - `hooks.json` is stored as **UTF-8 without BOM** (required by Codex's JSON parser) and dispatches `PreToolUse` (`Bash`, including PowerShell on Windows) through `.codex/run_hook.py` -> `.agents/plugins/megaultraswarm/hooks/guard_universal_safety.py` in-process from any nested directory.
   - On Codex `0.178+`, standalone repo `.codex/hooks.json` executes once the repo is trusted and hooks are approved via `/hooks` (or `--trust-repo-hooks` via `invoke_astra_portable.py` on vetted repos).
4. **DRY Post-Compaction Prompt (PCP) Injection for Astra Missions:**
   ```bash
   python .agents/plugins/megaultraswarm/scripts/pcp_engine.py render --format codex --level worker --role skeptic --cwd .
   ```
5. **Canonical Peer Audit Invocation:**
   ```bash
   python .agents/plugins/megaultraswarm/scripts/invoke_astra_portable.py --mode audit --cwd . --prompt-file <brief.md>
   ```
