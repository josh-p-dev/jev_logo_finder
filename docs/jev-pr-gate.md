# Jev System One PR Integrity Gate (`jev_finder/jev_gate.py`)

[`jev_finder/jev_gate.py`](../jev_finder/jev_gate.py) uses TypeSafe AI's System One model (`jev-1.14.0`) beyond vision to audit pull requests against this repository's engineering and anti-benchmaxxing rules in **one batched parallel-question call per diff chunk** (`~$0.0001` per typical PR).

```mermaid
flowchart LR
  D["Unified diff + optional benchmark JSON"] --> P["parse_unified_diff + token-bounded chunker"]
  P --> R["1 batched POST /v1/systemone (6 noul + 5-level score + 3-way choice)"]
  P -. "--verify-order" .-> O["2nd call: cyclically rotated verdict choice"]
  R --> V["Strict schema & finiteness validator"]
  O -.-> V
  V --> G["Deterministic evaluate_gate() (worst-case chunk aggregation)"]
  G --> M["Markdown PR comment + jev-gate/1.0 JSON receipt + exit code (0/2/3/1)"]
```

## Why Batch All 8 Questions Over Shared `state`?

In `POST /v1/systemone`, `state` is encoded once across all parallel questions and **output tokens are free** ([`docs/jev/api-reference.md`](jev/api-reference.md), [`docs/jev/patterns-and-cookbooks.md`](jev/patterns-and-cookbooks.md)). Sending all `8` audit questions together over `state = {"scope", "files", "diff_chunk", "chunk_index", "chunk_count", "benchmark_metrics"}` costs only input tokens at `$0.042 / 1M`:

| Workload | Requests | Est. Input Tokens | Output Cost | Est. Total Cost |
|---|---:|---:|---:|---:|
| Small PR (`~100` diff lines, 1 chunk) | 1 | `~2,400` | `$0.00` (free) | `~$0.00010` |
| Small PR with `--verify-order` | 2 | `~3,600` | `$0.00` (free) | `~$0.00015` |
| Large PR (`~1,200` diff lines, 2 chunks) | 2 | `~18,000` | `$0.00` (free) | `~$0.00076` |

Because `jev_gate.py` sends pure-text JSON (`application/json`, no `assets`, no `box` questions), it **omits `TypeSafe-Danger-Zone-Images` completely** and enforces default `32k` per-question / `64k` per-request token limits unless `--long-context` (`TypeSafe-Danger-Zone-Long-Context: true`, up to `262k`) is explicitly requested.

## Batched System One Question Design

Every question is self-contained (Jev questions cannot see each other or their question IDs), references backticked state paths (`` `diff_chunk` ``, `` `benchmark_metrics` ``), and follows [`docs/jev/jaggedness-and-craft.md`](jev/jaggedness-and-craft.md):

| Question | Primitive | Role & Calibration Signal |
|---|---|---|
| `hardcodes_coordinates` | `noul` | Detects literal fixture target coordinates in runtime code (distinct from `280..1568` Jev bounds and unit-test fixtures). |
| `hardcodes_palette` | `noul` | Detects literal RGB/BGR/HSV/hex logo color thresholds in runtime search code. |
| `peeks_at_labels` | `noul` | Detects reading benchmark manifests or held-out answer keys during inference. |
| `suppresses_failures` | `noul` | Detects silently catching API/validation errors into `"absent"`, `false`, `approve`, or `0`. |
| `leaks_secrets` | `noul` | Detects hardcoded credentials, printed key files, or raw `Authorization` header logging. |
| `uses_jev_genuinely` | `noul` | Positive integrity check: allows clean test/doc/refactor PRs while catching Jev bypasses. |
| `engineering_craft` | `score` (5 levels `0..4`) | Independently described ordered craft rubric gated by expected score, low tail `p[0]+p[1]`, and official MAD `confidence` (`MAD_unif = 1.2`). |
| `verdict` | `choice` (`approve`, `review_needed`, `block_cheating`) | Release-gate classification gated on `p_max`, top-to-second `separation = p_max / p_second`, companion `noul` corroboration, and optional `--verify-order` rotation. |

## Deterministic Decision Policy (`evaluate_gate()`)

Jev supplies calibrated judgments; deterministic Python code makes every merge/block decision:

1. **Zero silent error coercion:** Malformed responses (`bool`, `NaN`, `Infinity`, missing keys, out-of-range probabilities, inconsistent `score` or non-maximal `choice`, HTTP non-200 / redirects), non-empty unparseable diffs, and unsupported combined merge diffs (`diff --cc` / `@@@`) raise explicit errors and exit `1`.
2. **Conservative multi-chunk aggregation:** Risk `noul` checks aggregate by `max`, `uses_jev_genuinely` by `min`, and `engineering_craft` tracks minimum expected score, minimum MAD confidence, and maximum low tail — attributing every finding to its worst chunk and file list.
3. **Never trust forced `choice` alone:**
   - Any risk `noul >= 0.70` or `uses_jev_genuinely <= 0.30` triggers **`block_cheating`** (exit `3`) even if `verdict` chose `approve`.
   - Conversely, `verdict == "block_cheating"` without companion `noul` / low-tail corroboration escalates to **`review_needed`** (exit `2`) rather than hard-blocking blindly.
   - Any risk `noul > 0.30` or `uses_jev_genuinely < 0.70` escalates to **`review_needed`**.
4. **5-level MAD confidence & low-tail gate:** For 5 levels (`0..4`), `MAD_unif = 1.2` and `confidence = max(0, 1 - sum(p_i * |i - mode|) / 1.2)` with conservative tie-breaking across tied modes. A bimodal rating such as `(0.5, 0, 0, 0, 0.5)` yields `MAD = 0.0 < 0.50` and escalates to **`review_needed`**.
5. **Non-redundant `verdict` separation:** Requiring both `p_max >= 0.70` and `separation = p_max / p_second >= 3.0` (with `p_second == 0.0` safely reported as `null` in JSON and treated as unanimous) distinguishes a crisp `(0.72, 0.14, 0.14)` (`5.14x`) from a borderline `(0.72, 0.27, 0.01)` (`2.67x`) even though both share the exact same `p_max` and Jev `choice.confidence`.
6. **Option-order bias check (`--verify-order`):** Re-queries `verdict` with cyclically rotated criteria (`review_needed`, `block_cheating`, `approve`), escalates any choice disagreement or weak rotated margin to **`review_needed`**, and requires rotated confirmation (choice, `p_max`, and separation) before any choice-driven hard-block.

### Exit Codes

| Exit Code | Meaning |
|---:|---|
| `0` | `approve` (or valid offline `--dry-run`) |
| `2` | `review_needed` (uncertain risk, low MAD confidence, near-tie verdict, or order disagreement) |
| `3` | `block_cheating` (high-confidence integrity violation) |
| `1` | Error (CLI usage error, git/file failure, schema/payload limit error, HTTP/API failure) |

## CLI Usage

`jev_gate.py` **defaults to `--dry-run`** (zero network traffic, zero API key reads):

```sh
# 1. Offline dry-run against current branch diff vs origin/main
python -m jev_finder.jev_gate --base origin/main --verify-order

# 2. Offline dry-run from a saved diff + benchmark metrics JSON
python -m jev_finder.jev_gate --diff-file pr.diff --benchmark-json example/run.json --format json

# 3. Live audit (explicitly requires --live and TYPESAFE_API_KEY or --key-file)
python -m jev_finder.jev_gate --base origin/main --verify-order --live --json-out gate.json --markdown-out comment.md
```

## Honest Limits

- **Adversarial diff comments:** Jev does not treat `state` as hostile by default ([`docs/jev/jaggedness-and-craft.md`](jev/jaggedness-and-craft.md)); prompt-injection text planted inside diff comments can still influence probabilities. Treat `jev_gate.py` as an additional high-speed audit layer alongside deterministic scanners ([`scripts/check_repo_hygiene.py`](../scripts/check_repo_hygiene.py)), unit tests, and human review.
- **Cross-chunk context:** Very large PRs split across multiple chunks are evaluated chunk-by-chunk; a cheat split across two distant files in separate chunks may lose cross-file visibility unless `--long-context` is enabled.
- **Static heuristic calibration:** Default thresholds (`0.70`/`0.30` noul, `0.50` MAD confidence, `3.0x` separation) follow TypeSafe's documented starting points and should be empirically recalibrated on labeled historical PRs before enforcing hard merge blocks in CI.
