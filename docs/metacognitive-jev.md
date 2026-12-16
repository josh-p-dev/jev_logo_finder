# Beyond Image Processing: Multimodal Metacognitive Control, Semantic Search & Active Decoy Curation (`jev-metacog/1.0`)

[`jev_finder/jev_metacog.py`](../jev_finder/jev_metacog.py) demonstrates TypeSafe AI's **Jev (`jev-1.14.0`) System One** paradigm across three synergistic capabilities that go far beyond template matching or raw pixel processing:

1. **Module A — Multimodal Metacognitive Search Controller (`route_search` / `plan_search_strategy`)**: Fuses a board overview image, reference icon, and deterministic OpenCV telemetry (pre-bucketed into semantic labels) into **one shared-state call** to select the right search architecture, rotation setting, and budget before spending search calls.
2. **Module B — Zero-Reference & Hybrid Semantic Search (`build_semantic_query` / `semantic_search`)**: Searches arbitrary boards from **pure text descriptions** (zero reference PNG), a reference image alone, or a **hybrid image + semantic predicate** (for example, `"rotated sideways or partially occluded"`) across a two-wave overlapping-tile and `2.5x` zoom-refine pyramid.
3. **Module C — Active Adversarial Blind-Exam Decoy Curator (`generate_decoy_candidates` / `curate_hard_negatives`)**: Procedurally generates structural near-miss mutations (plus an explicit exact-copy control), packs reference + candidates **once** in shared `state` (50% visual token savings across 2 parallel questions per candidate), strictly rejects accidental duplicates (`is_identical > 0.15`), flags bimodal ratings (`MAD confidence < 0.50`), and ranks the hardest decoys for blind evaluation suites.

---

## Closed-Loop System One Architecture

```mermaid
flowchart TD
    Board["Board Image + Reference Logo"] --> Tel["Deterministic OpenCV Telemetry (Semantic Buckets)"]
    Board --> ModA["Module A: Multimodal Router (1 Shared-State Call)"]
    Tel --> ModA
    ModA --> Planner["Deterministic Search Planner (MAD + Separation + Companion Noul)"]

    Planner --> S1["early_abstain_verify (2 calls)"]
    Planner --> S2["single_call_clean (2 calls)"]
    Planner --> S3["fano7_ecc PG(2,2) (8 calls)"]
    Planner --> S4["singer13_ecc PG(2,3) (14 calls)"]
    Planner --> S5["pure_jev_fovea (Overlapping Tiles)"]
    Planner --> S6["multi_target_recursive_split (Quadrant Split + IOR)"]

    Query["Composable Query (text_only / reference_only / hybrid)"] --> ModB1["Module B Wave 1: Adaptive Overlapping Tiles (noul + box + score)"]
    ModB1 --> Gate1{"Companion Noul Gate"}
    Gate1 -- "Zero Survivors" --> Abs["Abstain Cleanly (status=absent, Skip Wave 2)"]
    Gate1 -- "Top-K Survivors" --> ModB2["Module B Wave 2: 2.5x Zoom Refine + unmap_box"]
    ModB2 --> Gate2{"Noul + MAD Confidence Gate"}
    Gate2 -- "Pass" --> Found["status=found (board box_xywh)"]
    Gate2 -- "Low MAD or Borderline" --> Unc["status=uncertain (box_xywh=null)"]

    Ref["Reference Logo"] --> Gen["Procedural Structural Mutations + Exact-Copy Control"]
    Gen --> ModC["Module C: Shared-State Batch (1x Image Packing, 2Q/Candidate)"]
    ModC --> Dup{"is_identical > 0.15?"}
    Dup -- "Yes" --> Rej["Rejected Duplicate (Never Enters Blind Exam)"]
    Dup -- "No" --> Mad{"MAD confidence < 0.50?"}
    Mad -- "Yes" --> Amb["Flagged Ambiguous (Not Auto-Promoted)"]
    Mad -- "No" --> TopK["Ranked Top-K Hard Negatives (Blind Exam Suite)"]
    TopK -. "Stress-Tests Search & Router" .-> Board
```

---

## Core Jev 1.14 Design Principles Enforced

| Principle | Implementation in [`jev_finder/jev_metacog.py`](../jev_finder/jev_metacog.py) |
| --- | --- |
| **Judgments from Jev, decisions in code** | Jev supplies calibrated probabilities (`noul`, `choice`, `score`, `box`); Python executes telemetry bucketing, MAD confidence math, separation ratios, tile geometry, coordinate unmapping, and tier selection. |
| **Shared-State Packing Law** | Module A puts `board_overview`, `reference`, and `cv_telemetry` once in `state` across 6–8 parallel questions (output tokens are free). Module C puts `reference` and all chunk candidates once in `state` across `2 * N` questions — encoding each candidate image once instead of twice (**50% visual token savings** and zero `2x` expanded-body multiplication). |
| **Companion `noul` hard gates** | Every `choice` (`multiplicity`) and `box` (`locate`) is paired with a companion `noul` in the same call. Module A never early-abstains on `multiplicity=none` alone; Module B never promotes a Wave-1 `box` or accepts a Wave-2 `box` without companion `present` + MAD confidence support. |
| **In-request option-order debiasing** | Module A optionally batches reversed-order duplicates (`scene_regime_rev`, `multiplicity_rev`) inside the **same single call** (zero extra round-trips, zero extra visual tokens), averages posteriors, and escalates for uncertainty if forward and reversed orders disagree. |
| **Strict wire & image physics** | Every image is EXIF-transposed upright, alpha-matted onto a contrasting background, bounded strictly to `[280, 1568]` px per side and `[78,400, 2,458,624]` pixels, encoded as still PNG (`compress_level=1`) or baseline JPEG (`IMWRITE_JPEG_PROGRESSIVE=0`, `quality=90`), validated against `<= 16 MiB` per file, `<= 32 MiB` wire/expanded body, depth `<= 64`, `allow_nan=False`, `64k/32k` token limits, and `TypeSafe-Danger-Zone-Images: true`. |
| **Strict error & type hygiene** | `validate_systemone_response` rejects `bool` masquerading as `int`, `NaN`/`Inf`, out-of-range probabilities, inverted boxes, missing keys, and type mismatches. API errors propagate explicitly and are never coerced into `"absent"`. |

---

## Exact Token & USD Cost Estimates (`jev-1.14.0`)

Estimates use TypeSafe's published `jev-1.14.0` pricing (**`$0.042 / 1M` input tokens; output tokens free**) and the empirical visual token calibration from [`example/run.json`](../example/run.json) (`VISUAL_PIXEL_DIVISOR = 306.25`: `280x280` = `256` tokens, `560x560` = `1,024` tokens).

### Module A — Metacognitive Router + Planned Search Budgets (`1671x941` Fixture)

| Planned Strategy | Trigger Regime | Est. Total Calls | Est. Input Tokens | Est. Cost (USD) |
| --- | --- | ---: | ---: | ---: |
| **Router call alone** | `896x505` overview + `280x280` ref + telemetry JSON (8 questions) | 1 | 3,181 | `$0.000134` |
| `early_abstain_verify` | `target_present <= 0.25` + `multiplicity=none` on legible board | 2 | ~4,830 | `$0.000203` |
| `single_call_clean` | Clean isolated icons, high CV reliability, low difficulty, high MAD | 2 | ~4,630 | `$0.000194` |
| `fano7_ecc` (`PG(2,2)`) | Moderate difficulty, rotated icons, or narrow CV margin | 8 | ~11,610 | `$0.000488` |
| `singer13_ecc` (`PG(2,3)`) | Dense/touching icons, high ambiguity, or uncertainty escalation | 14 | ~22,550 | `$0.000947` |
| `multi_target_recursive_split` | `target_present >= 0.50` + `multiplicity=several` | 9 | ~15,780 | `$0.000663` |
| `pure_jev_fovea` (`1671x941`) | Cluttered/gradient, extreme tiny scale, or unreliable CV | 11 | ~17,580 | `$0.000738` |

### Module B — Zero-Reference & Hybrid Semantic Search (`1671x941` Board, 8 Overlapping Tiles)

| Query Mode | Reference PNG? | Wave 1 Calls | Worst-Case Wave 2 (`top_k=3`) | Est. Wave 1 Tokens | Est. Worst-Case Tokens | Est. Cost (USD) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `text_only` | **None (0 PNGs)** | 8 | 3 | 10,272 | 14,547 | `$0.000611` |
| `reference_only` | Yes (`280x280`) | 8 | 3 | 12,216 | 17,223 | `$0.000723` |
| `hybrid` (image + predicate) | Yes (`280x280`) | 8 | 3 | 12,360 | 17,421 | `$0.000732` |

*(Token and cost estimates above — including `12,360` W1 / `17,421` max / `$0.000732` for `hybrid` — match the exact CLI commands printed below and vary slightly with `--query` / `--where` length. On target-absent boards, Wave 1's companion `noul` gate stops early and skips Wave 2 completely.)*

### Module C — Active Blind-Exam Decoy Curator (`280x280` Candidates, 2 Questions per Candidate)

| Candidates | Chunks (`<= 32k` per-Q / `<= 64k` per-Req) | Naive Instructions Visual Tokens | Shared-State Visual Tokens | Visual Tokens Saved | Est. Total Tokens | Est. Cost (USD) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 9 (default procedural suite) | 1 | 4,864 | 2,560 | **2,304 (47.4%)** | 5,846 | `$0.000246` |
| 40 | 1 | 20,736 | 10,496 | **10,240 (49.4%)** | ~24,500 | `$0.001029` |
| 120 (auto-chunked) | 2 | 61,696 | 31,232 | **30,464 (49.4%)** | ~73,500 | `$0.003087` |

---

## CLI Usage (`--dry-run` Default, Explicit `--live`)

All commands default to offline `--dry-run` (validating OpenAPI envelopes, image bounds, multipart layout, and token budgets without contacting the network or reading API keys). Pass `--live` explicitly with `TYPESAFE_API_KEY` (or `--key-file`) to execute against `https://api.typesafe.ai/v1/systemone`.

### Module A — Multimodal Metacognitive Search Controller

```bash
# Offline dry-run: extracts real OpenCV telemetry + validates Jev 1.14 request
python -m jev_finder.jev_metacog route assets/HZicDELakAAsa1W.jpg assets/typesafeLogo.png --dry-run

# Live run (explicit opt-in)
python -m jev_finder.jev_metacog route assets/HZicDELakAAsa1W.jpg assets/typesafeLogo.png --live --json-out route_plan.json
```

### Module B — Zero-Reference & Hybrid Semantic Search

```bash
# Pure text description (ZERO reference PNG!)
python -m jev_finder.jev_metacog semantic assets/HZicDELakAAsa1W.jpg \
  --query "two interlocking isometric hexagons forming an 8-hole vertical prism" \
  --dry-run

# Hybrid reference image + semantic predicate
python -m jev_finder.jev_metacog semantic assets/HZicDELakAAsa1W.jpg \
  --reference assets/typesafeLogo.png \
  --where "rotated sideways or partially occluded" \
  --dry-run

# Live run (explicit opt-in)
python -m jev_finder.jev_metacog semantic assets/HZicDELakAAsa1W.jpg \
  --query "two interlocking isometric hexagons forming an 8-hole vertical prism" \
  --live --json-out semantic_hit.json
```

### Module C — Active Adversarial Blind-Exam Decoy Curator

```bash
# Offline dry-run: generates 9 deterministic mutations (incl. exact-copy control) & verifies 1x packing
python -m jev_finder.jev_metacog curate assets/typesafeLogo.png --dry-run

# Curate external candidate directory (live opt-in)
python -m jev_finder.jev_metacog curate assets/typesafeLogo.png --candidates-dir ./decoy_pool --top-k 5 --live
```

---

## Honest Limits & Failure Modes

Following TypeSafe's [anti-benchmaxxing and jaggedness discipline](jev/jaggedness-and-craft.md):

1. **Overview visibility limit (Module A):** A tiny icon (`< 16 px`) or a symbol buried in dense background clutter can become illegible in an `896 px` overview. `plan_search_strategy` explicitly blocks `early_abstain_verify` whenever `scene_regime` is `"extreme_scale_or_tiny"` or `"noisy_gradient_or_cluttered"`, or `icon_scale_bucket == "tiny"`, escalating to `pure_jev_fovea` instead. Still, moderate-scale icons obscured by subtle local camouflage can fool overview presence estimates.
2. **Correlated errors across order permutations:** Reversing `choice` option order inside Module A catches pure positional bias and triggers `escalated_for_uncertainty`, but the same model reading the same image can still make correlated visual errors across both views.
3. **Pure text semantic ambiguity (Module B):** `text_only` search succeeds when the textual description uniquely specifies visible geometry. Underspecified prose (e.g., `"a geometric icon"`) will legitimately produce low `match_quality` MAD confidence or multiple competing tiles; use `hybrid` mode whenever a reference image exists.
4. **Shared-state attention dilution (Module C):** Putting dozens of candidates in one `state` saves ~50% visual tokens, yet very large candidate packs can still suffer context rot even below `32k` tokens. Inspect `ambiguous` (MAD `< 0.50`) rates on real batches and reduce chunk size if spread increases.
5. **Offline tests vs. live calibration:** [`tests/test_jev_metacog.py`](../tests/test_jev_metacog.py) verifies wire compliance, image physics, coordinate unmapping, mathematical gates, and mock-oracle behavior offline. Live thresholds (`0.15`, `0.50`, `0.70`) should always be checked on held-out blind boards before claiming production precision/recall.

## Related Documentation

- [`docs/jev/README.md`](jev/README.md) — Local Jev 1.14 engineering cheat sheet
- [`docs/jev/api-reference.md`](jev/api-reference.md) — Endpoint, headers, limits, and error codes
- [`docs/jev/primitives-and-confidence.md`](jev/primitives-and-confidence.md) — `noul`, `choice`, `score`, `box`, and exact MAD confidence math
- [`docs/jev/images-and-box.md`](jev/images-and-box.md) — Image bounds, multipart packing, and `unmap_box` rules
