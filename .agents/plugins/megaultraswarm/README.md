# MegaUltraSwarm Org OS — Portable Antigravity Plugin (Layer 1)

Reusable, project-agnostic multi-level agent organization bundle for Antigravity, with a Layer-2 cartridge and cross-harness Codex (`GPT-6.3 Astra`) bridge stamped per repository via `/init-org`.

## Install (Pick One)

1. **Global (Recommended — activates across every project on this machine):**
   Copy this folder to `~/.gemini/config/plugins/megaultraswarm/` (`%USERPROFILE%\.gemini\config\plugins\megaultraswarm\` on Windows).
2. **Per-Repository (Checked into VCS for a team):**
   Copy to `<repo>/.agents/plugins/megaultraswarm/`, or register its path in `<repo>/.agents/plugins.json`.

## Bootstrap Any Repository (Layer 2)

Open any project in Antigravity and invoke:

```text
/init-org
```

`/init-org` stamps:
- Lean `< 1,000-token` `<repo>/AGENTS.md` (with the embedded Cross-Harness Universal Org Kernel for Codex/Astra + project vision, stack locks, and build/test commands),
- `<repo>/.ops/MISSION.json` + `<repo>/.ops/CURRENT.md` (auto-injected by `SessionStart`),
- `<repo>/.ops/ORG_CONFIG.json` (project ID, off-system runtime dir, forbidden path patterns, shift thresholds),
- `<repo>/.ops/pcp/project.md` + `<repo>/.ops/.gitignore` (project PCP overlay + gitignored runtime shift cards),
- `<repo>/.codex/` bridge (`config.toml` + `hooks.json` + cross-OS `run_hook.py` + `README.md`) for Codex CLI (`GPT-6.3 Astra`).

## Included Slash Commands

| Command | Role / Purpose |
| :--- | :--- |
| `/init-org` | Stamp Layer-2 project cartridge, `.ops/` live board & PCP overlay, and Codex bridge |
| `/l0` | Executive Orchestrator & Founder Interface (Carbon High at L0 only) |
| `/l1` | Domain Coordinator / Shift Lead (Neon/Hydrogen, spawns L2 or `/swarm` workers) |
| `/l2` | Focused Execution / Deep Recon Lead (tight scope, evidence-first `DONE.json`) |
| `/pcp` | DRY Role + LevelN Post-Compaction Prompt engine (`init`/`pin`/`render`/`inspect`) |
| `/gh-board` | Jira-style GitHub Epics, native Sub-Issues, status labels & multi-swarm tracking |
| `/shift-handoff` | Staleness rubric + lossless `SHIFT_HANDOFF.md`/`.json` + 5-step handshake |
| `/astra-sniper` | Scoped cross-harness GPT-6.3 Astra red-team, eval audit & multimodal judge |
| `/borax-party` | Anti-slop Borax hunts, Prior-Art Pyramid, and celebratory Swarm Cup rituals |

## Cross-OS Hook Runtime Note

`hooks.json` invokes `python hooks/<script>.py` (resolved from `PLUGIN_ROOT`). On POSIX systems where only `python3` exists on `PATH`, create a `python` shim or adjust the command prefix to `python3`. All scripts are pure Python 3.10+ stdlib and support `--self-test`.
