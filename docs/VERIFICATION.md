---
title: "Epistemic Evidence, Calibration & Budget Contract"
status: "v1.3.0"
owners:
  - "l1-pr4-docs"
  - "l1-pr3"
  - "core-maintainers"
code_anchors:
  - "jev_finder/evidence.py:EPISTEMIC_STATUSES"
  - "jev_finder/evidence.py:LEGACY_EPISTEMIC_ALIASES"
  - "jev_finder/evidence.py:VerificationRecord"
  - "jev_finder/evidence.py:classify_epistemic_status"
  - "jev_finder/evidence.py:normalize_epistemic_status"
  - "jev_finder/evidence.py:normalize_evidence"
  - "jev_finder/evidence.py:is_truncated"
  - "jev_finder/evidence.py:resolve_cost_usd"
  - "jev_finder/evidence.py:compute_board_sha256"
  - "jev_finder/ranking.py:comparative_verify"
  - "jev_finder/ranking.py:decide"
  - "jev_finder/pyramid.py:SearchBudget"
  - "jev_finder/pyramid.py:_BudgetedClient"
  - "jev_finder/pyramid.py:_CancellableClient"
  - "jev_finder/jev.py:score_mad_confidence"
  - "jev_finder/jev.py:choice_probabilities"
  - "jev_finder/jev.py:estimate_cost_usd"
  - "jev_finder/jev.py:price_per_1m_input_tokens"
  - "jev_finder/jev.py:SearchCancelledError"
  - "jev_finder/jev_gate.py:evaluate_gate"
related:
  - "INDEX.md"
  - "ARCHITECTURE.md"
  - "PERFORMANCE.md"
  - "STUDIO_AND_REPLAYS.md"
  - "SWARM_PLAYBOOK.md"
  - "ROADMAP.md"
verified_by:
  - "python -m unittest discover -s tests -p test_evidence.py"
  - "python -m unittest discover -s tests -p test_rank.py"
  - "python -m unittest discover -s tests -p test_pyramid.py"
  - "python -m unittest discover -s tests -p test_jev.py"
  - "python -m unittest discover -s tests -p test_jev_gate.py"
  - "PR #133 & v1.3.0 (9866b2e) live jev-1.16.0 receipts"
---

# Epistemic Evidence, Calibration & Budget Contract (`docs/VERIFICATION.md`)

Governing specification for how `jev_logo_finder` converts raw TypeSafe Jev probabilities into honest, auditable outcomes without false alarms, rank fabrication, silent truncation, or stale pricing.

> [!IMPORTANT]
> **Why Read This / What Breaks If You Skip It:** Forced-choice models hallucinate matches on target-absent boards, bimodal scores hide impostors behind an average middle value, and parallel workers silently blow token/request budgets unless gated atomically. Every surface (CLI, Replay, Terminal TUI, Darkroom Studio) MUST consume `jev_finder/evidence.py:classify_epistemic_status` rather than inventing ad-hoc status classifiers.

## Unified 6-State `VerificationRecord` State Machine

`jev_finder/evidence.py` locks six canonical epistemic states (`EPISTEMIC_STATUSES`): `verified`, `proposal`, `ambiguous`, `no_match`, `partial`, and `failed`. Legacy archived JSON keys normalize deterministically via `LEGACY_EPISTEMIC_ALIASES` (`verified_match -> verified`, `abstained -> no_match`, `incomplete -> partial`).

```mermaid
stateDiagram-v2
    [*] --> Classify: Solver Result Mapping
    Classify --> failed: error / cancelled / failed status
    Classify --> OfflineCheck: no error or cancel

    OfflineCheck --> proposal: offline or proposal AND valid hit
    OfflineCheck --> no_match: offline or proposal AND no hit
    OfflineCheck --> TruncCheck: live run

    TruncCheck --> partial: is_truncated() top-level or any category
    TruncCheck --> AmbCheck: complete run

    AmbCheck --> ambiguous: decision in ambiguous_rank / ambiguous_match
    AmbCheck --> FoundCheck: unambiguous

    FoundCheck --> verified: status == found AND has_hit
    FoundCheck --> no_match: missing hit, uncertain, vetoed, or abstained
```

### Exact Precedence Table (`jev_finder/evidence.py:classify_epistemic_status`)

| Priority | Trigger Condition | Canonical State | Key Invariant |
|---:|---|---|---|
| 1 | `status` or `decision` in `{"failed", "error", "cancelled", "canceled"}`, or truthy `error` / `cancelled` / `canceled` | `failed` | Always wins — even when `offline=True` or partial hits exist |
| 2 | `status == "proposal"` or `offline` (`mode == "offline"`, `requested_mode == "offline"`, or `offline=True`) | `proposal` (if `has_hit` and not abstained) else `no_match` | Offline local proposals are **never** labeled `verified` (`verified == False`) |
| 3 | `is_truncated(result)` is `True` (checks top-level `truncated` **and** every `categories[*].truncated`) | `partial` | Category-level truncation is never masked by top-level `truncated: false` |
| 4 | `decision in {"ambiguous_rank", "ambiguous_match"}` or `status == "ambiguous"` | `ambiguous` | Explicit multi-target or tied-rank abstention |
| 5 | `status == "found"` **AND** `has_hit` (`box_xywh` non-null OR non-empty `matches` OR non-empty `categories[*]` hit) | `verified` | Bare `{"status": "found"}` with no valid box/match **never** promotes to `verified` (maps to `no_match`) |
| 6 | Fallback (empty `status` with legacy `epistemic_status` normalized, else default) | `no_match` | Missing hits, vetoes, and abstentions never masquerade as failures or matches |

`VerificationRecord.from_result()` exposes an immutable typed view (`verified_box_xywh` is populated **only** when `epistemic_status == "verified"`, alongside `matches`), while `normalize_evidence()` and `VerificationRecord.raw_summary["verified_matches"]` populate `verified_matches` only on `verified` or `partial`.

## The 5 Non-Negotiable Epistemic Laws

### Law 1 — Companion `noul` Presence & Abstention Law
Forced-choice (`choice`) and localization (`box`) primitives always return an option or rectangle even when the board contains zero targets (see [jev/primitives-and-confidence.md](jev/primitives-and-confidence.md)).
- **Rule:** Every `choice` or `box` call on a potentially target-absent input MUST include a companion `noul` presence question in the same shared-`state` request.
- **Enforcement:**
  - `finder.py:decide()` rejects the 4-pass grid whenever median `present` `noul <= 0.5` or winner vote share `<= 50%`.
  - `finder.py:hybrid()` enforces `ranking.AUTO_MIN_SCORE = 0.25` on Auto's 12-crop screen (`no_screen_support` / `no_winner_support`) so relative rank leaders on absent boards cannot slip through.
  - `pyramid.py` gates every coarse tile (`MIN_COARSE_SCORE = 0.2`) and every causal verification check on explicit `noul` scores.

### Law 2 — Order-Bias Control & Cyclic Tier-2A Comparative `choice`
Single-pass `choice` answers drift with slot order and option ordering. `jev_finder/ranking.py:comparative_verify()` resolves close stroke-valid finalists (`2+` candidates with `stroke_distance <= MAX_DISTANCE` (`4.0`) within `COMPARATIVE_TRIGGER_MARGIN = 0.25` Noul score) without option-order bias:
- **Fixed-Point-Free Cyclic Passes:** Uses 3 Latin-square rotations for `K = 3` finalists and 2 half-shifted rotations for `K = 2` or `K = 4` (`COMPARATIVE_MAX_FINALISTS = 4`), so **no** candidate remains stationary in any slot.
- **Bidirectional Option Order Per Pass:** Each pass asks both `pick_fwd` (`A..K, none`) and `pick_rev` (`none, K..A`) plus `any_exact` (`noul`) and `best_grade` (4-level `score`) over shared `state` in one call.
- **Exact Acceptance Bar (ALL must hold — any failure adds to `reasons` and vetoes):**
  - Complete choice probabilities present (`_has_complete_choice_probabilities`)
  - `p_best - p_none >= COMPARATIVE_MIN_MARGIN_NONE` (`0.15`)
  - `p_best / p_none >= COMPARATIVE_MIN_NONE_RATIO` (`1.5`) when `p_none > 0`
  - `p_best - p_second >= COMPARATIVE_MIN_MARGIN_SECOND` (`0.10`) when `p_second > 0`
  - `p_any_exact >= COMPARATIVE_MIN_ANY_EXACT` (`0.55`)
  - `grade_mean >= COMPARATIVE_MIN_GRADE` (`1.5`)
  - `min_mad_confidence >= COMPARATIVE_MIN_MAD_CONF` (`0.25`) whenever `best_grade` includes `probabilities` (`min_mad_conf is not None` at `ranking.py:519-532,558`)
  - `screen[best_idx]["score"] >= AUTO_MIN_SCORE` (`0.25`) and `stroke_distance <= MAX_DISTANCE` (`4.0`)
- **Live Receipt (`jev-1.16.0`, `v1.3.0` live `9866b2e` & PR `#133`, `live_run`):** On 8K `Find-Jev-1.png` (`8192x4608`), the `4/4` warm phase shifts separated cleanly at `p_best / p_none = 2.09x–3.27x` (`3.46x` on the cold `(0,0)` repeat; `min_mad_confidence = 0.60–0.65`, `IoU = 1.000`; PR `#133` run measured `2.33x–3.79x`), while the erased target-absent 8K control was vetoed cleanly in direct Tier-2A at **`1.08x < 1.50x`** (`margin_vs_none = +0.03`, `decision="comparative_veto"` -> canonical `no_match`, `exit 2`; PR `#133` run measured `1.21x`), and production Auto abstained in `1` request (`decision="ambiguous_rank"` -> canonical `ambiguous`, `exit 2`, `0` false alarms).
- **PR Gate Parity:** [jev_finder/jev_gate.py](../jev_finder/jev_gate.py) applies the same principle via `--verify-order`, cyclically rotating `verdict` criteria (`review_needed`, `block_cheating`, `approve`) and blocking choice-driven hard-blocks unless rotated confirmation agrees (see [jev-pr-gate.md](jev-pr-gate.md)).

### Law 3 — Causal Mask Deletion (Pure vs. Query Paths) & Rank Non-Fabrication
In open-vocabulary and pure-Jev searches ([jev_finder/pyramid.py](../jev_finder/pyramid.py)), Jev proves localization causally by comparing `show` (visible target) against `hide` (proposed box masked out), with two distinct code paths:
- **Pure Logo Path (`pyramid.py:verify()`):** Masks the proposed rectangle with black (`0`) inside a `1.75x` close-up and requires `score > 0.5`, `hidden <= 0.5`, `drop >= PURE_VERIFY_MIN_DROP` (`0.25`), and `overlap >= 0.25`.
- **Open-Vocabulary Query Path (`pyramid.py:verify_query()`):** Masks distinct peer siblings via `_mask_siblings()` and masks the proposed rectangle with neutral gray (`NEUTRAL_MASK_VALUE = 128`), enforcing `CAUSAL_MIN_SHOW = 0.50`, `CAUSAL_MAX_HIDE = 0.35`, `CAUSAL_MIN_DROP = 0.35` (plus corroborated `0.32 / 0.08 / 0.28`, strong causal `0.70 / 0.25 / 0.45`, and strong identity `0.70 / 0.12 / 0.58` gates).
- **Live Receipt (`jev-1.16.0`, `v1.3.0` live `9866b2e` & PR `#133`, `live_run`):** On `toys_spread.jpg`, isolated shared-state `verify_query()` packing measured octopus `show = 0.97 -> hide = 0.07` (`drop = 0.90`, `exact_match = 0.98`, `MAD conf = 0.51`; PR `#133` run measured `0.97 -> 0.06`) while cutting verification input tokens by **`2.02x`** (`2,904` vs `5,854` input tokens) compared to the `v1.2.3` verification request layout (which already masked siblings).
- **Strict Non-Fabrication Rule for Rank Checks:** Logo `rank` / `auto` searches verify via 1-wave `noul` + Hausdorff stroke distance + Tier-2A comparative odds — **not** pixel erasure. Downstream codecs (`jev_finder/tui/hunt_codec.py:lookup_hidden_from_checks`, `logo_rank_check_events`, `normalize_matches`) and Studio UI (`studio.js:hasExplicitCausalProof`, `isRankCheckOrItem`) MUST preserve `hidden=None, causal_drop=None` and NEVER synthesize `SHOW X% -> HIDE 0%` on rank checks.
- **Lossless Producer Relocation Schema:** Shifted-view relocation checks emitted by `pyramid.py` carry the exact 6-field schema `{"region", "proposal", "overlap", "show", "hide", "detail"}`. `evidence.py:_norm_relocations()` preserves all six fields losslessly (`RELOCATION_KEYS`), and [replay.py](../jev_finder/replay.py) renders them as structured `Shifted view #N` rows.

### Law 4 — MAD Bimodal `score` Veto (`jev_finder/jev.py:score_mad_confidence`)
An expected `score` mean hides split-pole disagreement (e.g., 45% weight on level `0` and 48% weight on level `3` averages to `1.55`, mimicking a moderate match). `jev.py:score_mad_confidence()` computes the official Mean Absolute Deviation confidence across `n` ordered levels (`0..n-1`):

$$\mathrm{MAD}_{\mathrm{unif}} = \frac{1}{n}\sum_{i=0}^{n-1}\left|i - \frac{n-1}{2}\right|, \qquad \mathrm{conf}(p) = \max\!\left(0,\; 1 - \frac{\max_{m \in \arg\max p}\sum_{i=0}^{n-1} p_i |i - m|}{\mathrm{MAD}_{\mathrm{unif}}}\right)$$

Tied modes break conservatively (taking maximum MAD / minimum confidence) so confidence is strictly symmetric under level reversal:

| 4-Level Distribution (`n=4`, `MAD_unif = 1.0`) | Mode `m` | Expected Score | `MAD` | `score_mad_confidence` | Outcome |
|---|---:|---:|---:|---:|---|
| `[0.00, 0.02, 0.10, 0.88]` (crisp match) | `3` | `2.86` | `0.14` | **`0.86`** | Pass (`>= 0.25` comparative / `>= 0.30` identity) |
| `[0.45, 0.03, 0.04, 0.48]` (split-pole bimodal) | `3` | `1.55` | `1.45` | **`0.00`** | **Vetoed** (`bimodal_grade` / `IDENTITY_MIN_SCORE_MAD_CONF = 0.30`) |

### Law 5 — Atomic `SearchBudget`, Cooperative Cancellation & Pricing Honesty
- **Atomic Budget Proxy (`pyramid.py:SearchBudget` & `_BudgetedClient`):** Wraps the Jev client with a lock-guarded reservation counter tracking logical `ask()` calls (`max_requests`), accumulated `max_tokens`, and `max_seconds` across concurrent worker threads. Logical request reservations increment **before** `self._client.ask()` so parallel waves do not overshoot `max_requests` on logical calls (note: HTTP `429`/transient retries inside a single `Jev.ask()` share that logical call while counting retry attempts toward future admissions at `pyramid.py:183-188`, and actual input tokens are added post-response so all concurrent in-flight requests can contribute tokens past `max_tokens`). Exhaustion raises `_BudgetExhausted`, setting `truncated=True` and deterministic `stop_reason` (propagated across both top-level results and per-category `categories[*]`, classifying as canonical `partial`).
- **Cooperative Cancellation (`jev.py:SearchCancelledError`, `pyramid.py:_CancellableClient`):** Threading `cancel_event` is checked before every wave, fallback, retry sleep (`cancel_event.wait(delay)`), and request dispatch (`finder.py`, `pyramid.py`, `jev.py`), preventing subsequent queued Jev dispatches (`unit_verified` in `tests/test_tui.py`). Because cancellation is cooperative rather than socket-aborting, an already-entered `session.send()` call (`jev.py:1006`) or a narrow race between the pre-send check and socket write completes its bounded request timeout before exiting.
- **Model & Date-Aware Pricing (`jev.py:price_per_1m_input_tokens`, `estimate_cost_usd`):**
  - Output tokens are **$0** on TypeSafe System One.
  - `jev-1.16*`: **`$0.021 / 1M` input tokens** through `2026-12-31 23:59:59 UTC` (`PROMO_END_UTC = 2027-01-01T00:00:00Z`), automatically switching to **`$0.042 / 1M`** from `2027-01-01 UTC` onward.
  - Pre-1.16 models (`jev-1.14.0`, etc.): **`$0.042 / 1M`** always.
  - `evidence.py:resolve_cost_usd()` preserves archived `metrics.cost_usd` when present and leaves unknown usage (`input_tokens=None`) as `cost_usd=None` instead of fabricating `$0.000000`.

## Related Nodes

| Node | Relationship | Jump When You Need... |
|---|---|---|
| [INDEX.md](INDEX.md) | Knowledge Hub | Subsystem routing table and Honesty Ladder ledger |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Core Spoke | Search routing decision tree and Jev wire/image bounds |
| [PERFORMANCE.md](PERFORMANCE.md) | Core Spoke | 8K/16K retrieval math, FH EDT Hausdorff, and falsified-approach graveyard |
| [STUDIO_AND_REPLAYS.md](STUDIO_AND_REPLAYS.md) | Core Spoke | How Studio & verifiable replays render the 6 states without rank fabrication |
| [SWARM_PLAYBOOK.md](SWARM_PLAYBOOK.md) | Core Spoke | Honesty Ladder discipline and live `jev_gate.py --verify-order` rules |
| [ROADMAP.md](ROADMAP.md) | Core Spoke | `v2.0.0` Split-CRC / Learn-Then-Test calibration spec (`#143`) |
| [jev-pr-gate.md](jev-pr-gate.md) | Gate Spec | Batched 8-question PR integrity gate & `--verify-order` policy |
| [jev/primitives-and-confidence.md](jev/primitives-and-confidence.md) | API Vault | Official `noul`, `choice`, `score`, and `box` confidence equations |
| [jev/rank.md](jev/rank.md) | API Vault | Rank route design and stroke-distance verification |
