---
name: astra-sniper
description: >-
  Dispatch scoped cross-harness GPT-6.3 Astra missions via local Codex CLI
  (scripts/invoke_astra_portable.py) for adversarial PR red-teaming, eval/data
  leakage audits, gnarly root-cause forensics, and independent second-opinion
  native multimodal QA.
---

# `/astra-sniper` — Portable Cross-Harness GPT-6.3 Astra Specialist Protocol

Pair Antigravity Gemini (`L0`/`L1`/`L2` `/swarm` orchestration) with independent **GPT-6.3 Astra (`codex exec`)** specialist verification to catch blind spots, confirmation bias, and monkey's-paw shortcuts across model families.

---

## 1. When to Call Astra (Scoped Missions Only)
1. **Adversarial PR / Diff Red-Team (`--mode audit` or `--mode review`):** Catch races, silent fallbacks, capability-cutting shortcuts, schema mismatches, and untested error branches.
2. **Benchmark / Eval-Leakage & Graveyard Re-Audit (`--mode audit`):** Catch split overlap, target leakage, proxy metrics, and prematurely buried hypotheses.
3. **Second-Opinion Native Multimodal QA (`--mode audit` with `-i <image>` or video path):** Obtain an independent frontier model family's eyes/ears alongside Gemini's `read_file`.
4. **Competing Design Challenger (`--mode challenger`):** Strictly when testing an alternate implementation inside an isolated managed git worktree (`--worktree -s workspace-write`).

> **Scope Law:** Give Astra ONE falsifiable question, exact file/diff/artifact paths, and a `<= 60–80` line output budget. Never ask headless `codex exec` to orchestrate multi-wave campaigns.

---

## 2. Canonical Dispatch Recipes (`scripts/invoke_astra_portable.py`)

Always invoke through `invoke_astra_portable.py` (never hardcode `%LOCALAPPDATA%\OpenAI\Codex\bin\<hash>\codex.exe`):

### A. Read-Only Forensic / Custom-Rubric Diff Audit (`--mode audit`, default)
```powershell
python -X utf8 "<PLUGIN_ROOT>/scripts/invoke_astra_portable.py" `
  --mode audit `
  --effort high `
  --cwd "<repo_root>" `
  --prompt "Run git diff main...HEAD and audit for races, silent fallbacks, anti-lobotomy shortcuts, and missing tests. Lead with PASS/FAIL, numbered file:line receipts, strongest blind spot, and smallest fix (<= 60 lines)." `
  --output "<ops_runtime_dir>/astra_audit.md" `
  --meta-json "<ops_runtime_dir>/astra_audit.meta.json"
```

### B. Standard Branch/Commit Diff Review (`--mode review`)
`codex exec review` accepts **strictly ONE** mutually exclusive target selector (`--base`, `--commit`, `--uncommitted`, OR a custom prompt alone — never `--base` + `--prompt`):
```powershell
python -X utf8 "<PLUGIN_ROOT>/scripts/invoke_astra_portable.py" `
  --mode review `
  --effort high `
  --cwd "<repo_root>" `
  --base main `
  --title "Adversarial PR Red-Team" `
  --output "<ops_runtime_dir>/astra_review.md"
```

### C. Parallel Fan-Out & Zero Polling
- Run 2–3 independent audits concurrently via separate background `run_command` tasks (`WaitMsBeforeAsync=500`, `NotificationTimeoutSeconds=600`). Wait reactively for completion — never poll `~/.codex/`.

---

## 3. Hard Guardrails
1. **Preserve rollouts (`--ephemeral` OFF by default):** Skipping rollout persistence breaks Astra's internal child subagent context forking.
2. **Privacy & Forbidden Paths:** Never pass credentials, customer PII, or paths matching `.ops/ORG_CONFIG.json` `forbidden_path_patterns` (and remember media passed to remote video tools leaves the machine).
3. **Verify Every Citation & Enforce the Hard 2-Round Pre-Merge Cap (No Audit Doom-Loops!):**
   - Treat Astra like a sharp peer skeptic — verify every cited `file:line` and rerun targeted local tests before accepting or rejecting a finding.
   - **Round 1:** Broad adversarial diff audit (`--mode audit`). Fix all real, reproducible P0/P1 production defects.
   - **Round 2 (Delta-Only & FINAL):** Scope prompt strictly to verifying whether Round-1 fixes hold without regressions (*"Verify ONLY whether Round-1 items 1..K are resolved; raise a new blocker ONLY for an unconditional P0 crash/security/data-corruption bug reachable without synthetic fault-injection mocks"*).
   - **HARD STOP AT ROUND 2 (`0` Round 3+ loops!):** Never hand merge authority over to an unbounded adversarial loop. L1/L0 owns engineering adjudication: any synthetic fault-injection hypothetical or P2/P3 polish item surfaced in Round 2 is logged as a follow-up GitHub ticket via `gh_board.py create` and MUST NOT block shipping.
4. **Effort Tiering:** `--effort low` for quick lint/sanity checks, `--effort high` (default) for PR red-team & multimodal QA, `--effort xhigh` / `max` strictly for deep concurrency/math/eval forensics.
