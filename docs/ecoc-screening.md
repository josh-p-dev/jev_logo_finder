# Self-Correcting Projective-Plane Screening, 4-Level `score` Gate & E-Value Abstention

[`jev_finder/ecoc.py`](../jev_finder/ecoc.py) provides standalone, offline-tested building blocks for `#8` without altering the default `finder.py` fast path.

```mermaid
flowchart LR
  C["Candidate tiles (280x280)"] --> P["Cyclic PG(2,2) / PG(2,3) pools"]
  P --> W{"Shared-State Packing Law"}
  W -- "Q = 1 (noul only)" --> S["1 call: ref in state, pools in instructions"]
  W -- "Q >= 2 (box+choice+noul+score)" --> M["T concurrent calls: state={ref, pool_t}"]
  S --> D["Soft Noisy-OR + companion-noul-gated choice LBF"]
  M --> D
  M --> G["4-level score MAD confidence & p2+p3 gate"]
  D --> E["Vovk-Wang e-value average & Ramdas supermartingale"]
  G --> E
  E --> O["found / multi_found / absent"]
```

## 1. Shared-State Packing Law (`jev-1.14.0`)

Every image referenced inside `instructions` or `criteria` expands another full copy into billed input tokens and the `32 MiB` expanded request limit ([`docs/jev/images-and-box.md`](jev/images-and-box.md)), whereas an image in `state` is encoded once across all questions in that request.

For $T$ pool images (cost $V_p$ visual tokens each) compared against one reference ($V_{\text{ref}} = 256$ tok at `280x280`) with $Q$ questions per image, concurrent `state`-shared calls strictly beat single-call `instructions` packing whenever:

$$(T - 1)\,V_{\text{ref}} < T(Q - 1)\,V_p$$

- **$Q = 1$ (`noul_only`):** 1 single call (`PG(2,2)` = `5,632` visual tokens; `PG(2,3)` = `13,568` visual tokens — both well inside Jev's default `64k` per-request / `32k` per-question context caps).
- **$Q \ge 2$ (`core` / `full`):** $T$ concurrent calls (`PG(2,2)` = `7,168` visual tokens; `PG(2,3)` = `16,640` visual tokens across 13 calls, `~1,520` tokens per request), saving >2× visual tokens and unlocking the 4-level `score` rubric at **0 extra visual tokens** and free output tokens. `build_ecoc_requests()` enforces the `64k`/`32k` default context bounds unless `allow_long_context=True` is explicitly set.

## 2. Cyclic Projective-Plane Screening (`PG(2,2)` & `PG(2,3)`)

| Design | Difference Set | Items / Pools | Pool Size & Geometry | Weight / Overlap | Slot Balance | $d_{\min}$ / $d_0$ | Single-Target Errs (`d_min` / `d_0` noul-only) | `pair_min_d` | Dual-Target Errs |
|---|---|---:|---|---|---|---:|---:|---:|---:|
| `PG(2,2)` Fano-7 | `{0, 1, 3} mod 7` | 7 / 7 | 3 (`840x280` strip) | `w=3`, `lambda=1` | 100% cyclic Youden | `4` / `3` | 1 / 1 | `2` | 0 (exact 0-err) |
| `PG(2,3)` Singer-13 | `{0, 1, 3, 9} mod 13` | 13 / 13 | 4 (`560x560` 2×2) | `w=4`, `lambda=1` | 100% cyclic Youden | `6` / `4` | 2 / 1* | `4` | 1 |

*\*`PG(2,3)` has pairwise target distance `d_min = 6` (2-error separation between targets) and distance `d_0 = 4` from the all-zero absent codeword (so symmetric 2-of-4 `noul` false negatives tie the absent codeword under pure `noul` alone, and require companion `choice` log-Bayes-factor evidence on the 2 surviving positive pools to break the tie cleanly).*

`decode_ecoc()` combines Noisy-OR pool `noul` log-likelihood with an unbiased uniform-null `choice` log-Bayes-factor (`log(m * q)`), **strictly gated by companion `noul > presence_threshold` and `min_positive_pools >= 2`** so forced `choice` on negative pools can never manufacture a false positive.

## 3. 4-Level Ordered `score` Rubric & MAD Confidence Gate

`build_score_question()` emits an OpenAPI-verified 4-level `score` question (`0` unrelated, `1` similar outline / wrong topology, `2` exact match with blur/JPEG/occlusion, `3` crisp exact match). `evaluate_score_gate()` gates on official Jev MAD confidence $\max(0, 1 - \sum_i p_i |i - m|)$ and match tail $p_2 + p_3$:

- Crisp match `(0.00, 0.02, 0.10, 0.88)` → `score=2.86`, `MAD=0.86`, `p2+p3=0.98` → `accept`
- 15%-occluded match `(0.02, 0.08, 0.72, 0.18)` → `score=2.06`, `MAD=0.70`, `p2+p3=0.90` → `accept`
- Topological near-miss `(0.15, 0.75, 0.08, 0.02)` → `score=0.97`, `MAD=0.73`, `p2+p3=0.10` → `reject`
- Bimodal impostor `(0.45, 0.05, 0.05, 0.45)` → `score=1.50`, `MAD=0.00`, `p2+p3=0.50` → `escalate` (bimodal veto)

## 4. Dependence-Safe E-Value Abstention

- Conformal calibration `conformal_e_value()` computes $u(s) = (1 + \#\{s_j \ge s\}) / (M + 1)$ and $E(s) = 1 / (2\sqrt{u(s)})$ with $\mathbb{E}_{H_0}[E] \le 1$.
- `rlcd_e_value()` is an **uncalibrated bounded-odds heuristic** (`parametric_fallback=True`), not a valid null-calibrated e-value; formal null rejection (`reject_null=True`) is always disabled on `parametric_fallback=True` paths unless a verified null calibration bound is supplied.
- `vovk_wang_average()` averages e-values within a wave (valid under 100% vote correlation such as [`example/absent.json`](../example/absent.json)).
- `TestSupermartingale` reserves anytime-valid optional stopping (`wealth >= 1 / alpha`) strictly for conditionally calibrated waves ($\mathbb{E}[E_t \mid \mathcal{F}_{t-1}] \le 1$ with predictable betting fractions). Because running averages over unconditionally calibrated waves are **not** anytime-valid under optional stopping, unconditional averages only evaluate `reject_null` once at a prespecified `fixed_horizon` (`TestSupermartingale(fixed_horizon=H)` or `fixed_horizon_vovk_wang_test()`).

## Honest Limits

- Projective-plane pools are for full-resolution cropped candidates (`>= 280x280` per slot); shrinking whole boards into pool grids violates the Human Test.
- Full `Q=4` concurrent screening spends more input tokens than a clear-pair shortcut on clean boards and is intended for ambiguous shortlists or dedicated screening.
- `TestSupermartingale` optional stopping requires genuine conditional calibration ($\mathbb{E}[E_t \mid \mathcal{F}_{t-1}] \le 1$) on hard negatives surviving wave $t - 1$; unconditionally calibrated averages are valid only at a prespecified fixed horizon, and `rlcd_e_value()` is an uncalibrated heuristic that never emits `reject_null=True`.
