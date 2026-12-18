---
name: pcp
description: >-
  Inspect, customize, pin breadcrumbs on, or render your DRY Role + LevelN
  Post-Compaction Prompt (PCP). Automatically injected on Antigravity CHECKPOINT
  compactions via PreInvocation (escalating to [SHIFT_ROTATION_TRIGGER] at
  Checkpoint #2+) and auto-minted by org_bus.py on every shift spawn.
---

# `/pcp` — DRY Role + LevelN Post-Compaction Prompt Engine

Never lose your role, level contract, hard constraints, or live mid-shift breadcrumbs when a conversation hits context compaction — and never force the Founder to set post-compaction prompts manually.

---

## 1. How the DRY Composable Stack Works

Every post-compaction prompt is compiled on the fly by `<PLUGIN_ROOT>/scripts/pcp_engine.py` from reusable layers:

1. **Universal Base (`<PLUGIN_ROOT>/pcp/base.md`):** Honesty Ladder, Founder supremacy, Box A + Box Z ambition, zero LLM polling loops, read-back verification, universal safety rails, model routing law.
2. **Level-N Contract (`<PLUGIN_ROOT>/pcp/levels/{l0,l1,l2,worker}.md`):**
   - `l0`: Board-facing executive; protect Founder SNR; spawn full `/swarm` L1 conversations via `org_bus.py` (never subagent tabs); Astra triangulation.
   - `l1`: Mission/domain coordinator; manage L2 constellation + `/swarm` `@skeptic` gate; maintain `l2_registry.json`; seal `SHIFT_HANDOFF.md` + `DONE.json`.
   - `l2`: Scoped investigator/builder/experimenter; verify on silicon/code with `file:line` receipts; write `deliverable.md` BEFORE `DONE.json`.
   - `worker`: Intra-conversation `/swarm` specialist or `@skeptic`; strict disjoint file ownership; anti-monkey-paw verification.
3. **Role Lens (`<PLUGIN_ROOT>/pcp/roles/{coordinator,researcher,builder,skeptic}.md`):** Reusable lens (plus optional repo additions under `<repo>/.ops/pcp/{levels,roles}/*.md`).
4. **Optional Project Overlay (`<repo>/.ops/pcp/project.md`):** Project-specific stack locks, compute/path rules, and domain quality bars stamped by `/init-org`.
5. **Live Shift Card + Dynamic Pins (`pcp_card.json`):** Auto-minted by `org_bus.py launch` / `launch-one` (indexed by `conversationId` under `<ops_runtime_dir>/shifts/<cid>.json` or `<repo>/.ops/shifts/<cid>.json`, with conversation-private overrides in `<artifactDirectoryPath>/scratch/pcp_card.json`). Manual interactive chats with no card cleanly default to `L0 / coordinator`.

---

## 2. Automatic Compaction Recovery (`hooks/pcp_recovery_hook.py`)

`megaultraswarm/hooks.json` registers `pcp_recovery_hook.py` on `PreInvocation` (running on EVERY model call, including mid-turn `invocationNum > 0` right after tool results!):

- **Normal calls (no new `SYSTEM` `CHECKPOINT` `status=="DONE"` in `transcript.jsonl`):** O(1) stat + incremental byte-offset check (`< 1 ms` in-process scan; `~105–135 ms` cold Windows Python subprocess spawn) -> returns `{}` (`0` injected tokens).
- **First call after `CHECKPOINT #1`:** Injects the compiled DRY PCP via strict protojson `PreInvocationHookResult` (`injectSteps -> systemMessage`), then immediately debounces to `{}` on the next call.
- **First call after `CHECKPOINT #2+` (configurable via `.ops/ORG_CONFIG.json`):** Injects the compiled DRY PCP **PLUS** `[SHIFT_ROTATION_TRIGGER]` (*"Excellent work. Your shift is over. The mission continues."*), prompting a clean `/shift-handoff`.

---

## 3. Agent & Founder CLI Commands (`pcp_engine.py`)

### Inspect Active Shift Card & Token Budget
```powershell
python -X utf8 "<PLUGIN_ROOT>/scripts/pcp_engine.py" inspect --cwd "<repo>" --conversation-id "<CID>"
```

### Pin a Live Mid-Shift Breadcrumb (Survives Compaction!)
```powershell
python -X utf8 "<PLUGIN_ROOT>/scripts/pcp_engine.py" pin "Waiting on L1-A and L1-E Shift 2; keep tracked repo 100% read-only" `
  --cwd "<repo>" --conversation-id "<CID>" --artifact-dir "<ARTIFACT_DIR>"
```
*(Pass `--remove 1` to drop a pin or `--clear` to reset pins.)*

### Initialize / Change Your Role or Level Mid-Session (e.g. Manual Chat)
```powershell
python -X utf8 "<PLUGIN_ROOT>/scripts/pcp_engine.py" init `
  --level L1 --role builder --slot "feature_sprint" `
  --conversation-id "<CID>" --artifact-dir "<ARTIFACT_DIR>" --cwd "<repo>" `
  --pin "PR branch feat/my-change; verify zero leaks before merge"
```

### Render DRY PCP Directly for Codex / GPT-6.3 Astra Briefs
```powershell
python -X utf8 "<PLUGIN_ROOT>/scripts/pcp_engine.py" render --format codex --level worker --role skeptic --cwd "<repo>"
```
Prepend or embed that compiled block in any `invoke_astra_portable.py` audit prompt so both Gemini and GPT-6.3 Astra share the exact same DRY org + project invariants!
