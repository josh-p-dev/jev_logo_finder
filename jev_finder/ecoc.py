"""Self-correcting projective-plane screening, 4-level score MAD gate, and e-value abstention.

Standalone offline primitives for `jev-1.16.0`:
- Shared-State Packing Law estimator and OpenAPI-compliant request builders.
- Cyclic projective-plane candidate pools (`PG(2,2)` Fano-7 and `PG(2,3)` Singer-13)
  with 100% cyclic Youden slot balance and soft Noisy-OR + uniform-null choice decoding.
- Canonical 4-level ordered structural `score` rubric and official Jev MAD confidence gate.
- Dependence-safe conformal e-values, Vovk-Wang within-wave averaging, and Ramdas
  test supermartingale multi-wave stopping.
"""

from __future__ import annotations

import itertools
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

MODEL = "jev-1.16.0"
MIN_SIDE = 280
MAX_SIDE = 1568
MIN_PIXELS = MIN_SIDE * MIN_SIDE
MAX_PIXELS = MAX_SIDE * MAX_SIDE
MAX_BODY_BYTES = 32 * 1024 * 1024
MAX_SINGLE_FILE_BYTES = 16 * 1024 * 1024
DEFAULT_PER_REQUEST_CONTEXT_TOKENS = 64_000
DEFAULT_PER_QUESTION_CONTEXT_TOKENS = 32_000
LONG_CONTEXT_TOKENS = 262_000

# Calibrated against recorded live `jev-1.14.0` telemetry (`example/run.json`):
# 280x280 ref -> 256 visual tokens, 560x560 grid -> 1,024 visual tokens.
VISUAL_PIXEL_DIVISOR = 306.25
DEFAULT_TEXT_TOKENS_PER_QUESTION = 60
INPUT_USD_PER_MILLION = 0.021  # Jev 1.16 50%-off intro rate ($0.042 standard from 2027-01-01 UTC)

SCORE_RUBRIC_LEVELS: tuple[str, str, str, str] = (
    "Unrelated symbol whose silhouette and interior strokes clearly do not match reference.",
    (
        "Similar outer outline to reference, but internal stroke layout, hole count, or "
        "junction geometry disagrees (topological near-miss decoy)."
    ),
    (
        "Exact structural match to reference across visible strokes and junctions, degraded "
        "by blur, JPEG compression, or partial occlusion."
    ),
    (
        "Crisp, unmistakable structural match to reference across both outer silhouette and "
        "all internal stroke junctions."
    ),
)


def validate_image_dimensions(width: int, height: int) -> None:
    """Validate Jev 1.14 per-side and total-pixel image limits."""
    if min(width, height) < MIN_SIDE or max(width, height) > MAX_SIDE:
        raise ValueError(
            f"Image dimensions {width}x{height} violate Jev [{MIN_SIDE}, {MAX_SIDE}] px side bounds."
        )
    pixels = width * height
    if pixels < MIN_PIXELS or pixels > MAX_PIXELS:
        raise ValueError(
            f"Image area {pixels} px violates Jev [{MIN_PIXELS}, {MAX_PIXELS}] pixel bounds."
        )


def estimate_visual_tokens(width: int, height: int) -> int:
    """Estimate billed Jev 1.14 visual input tokens for a valid image size."""
    validate_image_dimensions(width, height)
    return round((width * height) / VISUAL_PIXEL_DIVISOR)


@dataclass(frozen=True)
class PackingEstimate:
    """Comparison between single-call instructions fan-out and concurrent state sharing."""

    num_images: int
    questions_per_image: int
    ref_tokens: int
    image_tokens: int
    single_call_visual_tokens: int
    concurrent_visual_tokens: int
    recommended_mode: str
    per_request_tokens: int
    per_question_tokens: int
    within_default_context: bool
    single_call_cost_usd: float
    concurrent_cost_usd: float


def estimate_packing_plan(
    num_images: int,
    questions_per_image: int,
    *,
    ref_wh: tuple[int, int] = (280, 280),
    image_wh: tuple[int, int] = (560, 560),
    text_tokens_per_question: int = DEFAULT_TEXT_TOKENS_PER_QUESTION,
) -> PackingEstimate:
    """Apply the Shared-State Packing Law: (T - 1) * V_ref < T * (Q - 1) * V_p."""
    if num_images < 1:
        raise ValueError("num_images must be >= 1")
    if questions_per_image < 1:
        raise ValueError("questions_per_image must be >= 1")
    if text_tokens_per_question < 0:
        raise ValueError("text_tokens_per_question must be >= 0")

    ref_tokens = estimate_visual_tokens(*ref_wh)
    image_tokens = estimate_visual_tokens(*image_wh)
    single_vis = ref_tokens + num_images * questions_per_image * image_tokens
    concurrent_vis = num_images * (ref_tokens + image_tokens)
    concurrent_wins = (num_images - 1) * ref_tokens < (
        num_images * (questions_per_image - 1) * image_tokens
    )
    mode = "concurrent_state_shared" if concurrent_wins else "single_call_instructions"
    if mode == "concurrent_state_shared":
        per_req_tokens = (
            ref_tokens + image_tokens + questions_per_image * text_tokens_per_question
        )
    else:
        per_req_tokens = (
            single_vis + num_images * questions_per_image * text_tokens_per_question
        )
    per_q_tokens = ref_tokens + image_tokens + text_tokens_per_question
    within_default = (
        per_req_tokens <= DEFAULT_PER_REQUEST_CONTEXT_TOKENS
        and per_q_tokens <= DEFAULT_PER_QUESTION_CONTEXT_TOKENS
    )
    return PackingEstimate(
        num_images=num_images,
        questions_per_image=questions_per_image,
        ref_tokens=ref_tokens,
        image_tokens=image_tokens,
        single_call_visual_tokens=single_vis,
        concurrent_visual_tokens=concurrent_vis,
        recommended_mode=mode,
        per_request_tokens=per_req_tokens,
        per_question_tokens=per_q_tokens,
        within_default_context=within_default,
        single_call_cost_usd=single_vis * INPUT_USD_PER_MILLION / 1_000_000,
        concurrent_cost_usd=concurrent_vis * INPUT_USD_PER_MILLION / 1_000_000,
    )


@dataclass(frozen=True)
class PoolSpec:
    """One cyclic projective-plane pool and its ordered candidate indices."""

    pool_idx: int
    members: tuple[int, ...]
    slots: tuple[str, ...]

    def slot_of(self, candidate_idx: int) -> int | None:
        try:
            return self.members.index(candidate_idx)
        except ValueError:
            return None


@dataclass(frozen=True)
class ProjectiveDesign:
    """Cyclic projective-plane incidence design PG(2, q) for q in {2, 3}."""

    name: str
    order: int
    difference_set: tuple[int, ...]
    num_items: int
    pool_size: int
    slots: tuple[str, ...]
    layout: tuple[int, int]
    tile_side: int
    pools: tuple[PoolSpec, ...]

    @property
    def pool_wh(self) -> tuple[int, int]:
        rows, cols = self.layout
        return (cols * self.tile_side, rows * self.tile_side)

    def incidence_matrix(self) -> list[list[int]]:
        matrix = [[0] * self.num_items for _ in range(len(self.pools))]
        for pool in self.pools:
            for item in pool.members:
                matrix[pool.pool_idx][item] = 1
        return matrix

    def column_mask(self, candidate_idx: int) -> int:
        if not 0 <= candidate_idx < self.num_items:
            raise ValueError(f"candidate_idx out of range: {candidate_idx}")
        mask = 0
        for pool in self.pools:
            if candidate_idx in pool.members:
                mask |= 1 << pool.pool_idx
        return mask

    def metrics(self) -> dict[str, int | bool]:
        """Compute exact combinatorial weight, overlap, slot balance, distances, and disjunctness."""
        cols = [self.column_mask(i) for i in range(self.num_items)]
        weights = {mask.bit_count() for mask in cols}
        overlaps = {
            (cols[i] & cols[j]).bit_count()
            for i, j in itertools.combinations(range(self.num_items), 2)
        }
        d_min = min(
            (cols[i] ^ cols[j]).bit_count()
            for i, j in itertools.combinations(range(self.num_items), 2)
        )
        d_zero = min(mask.bit_count() for mask in cols)

        pairs = [
            cols[i] | cols[j]
            for i, j in itertools.combinations(range(self.num_items), 2)
        ]
        pair_min_d = min(
            (a ^ b).bit_count() for a, b in itertools.combinations(pairs, 2)
        )
        single_vs_pair_min_d = min(
            (s ^ p).bit_count() for s in cols for p in pairs
        )

        slot_counts = [
            [0] * self.pool_size for _ in range(self.num_items)
        ]
        for pool in self.pools:
            for slot_idx, item in enumerate(pool.members):
                slot_counts[item][slot_idx] += 1
        slot_balance_ok = all(
            count == 1 for row in slot_counts for count in row
        )

        disjunct_order = 0
        for d in range(1, self.pool_size + 1):
            is_d_disjunct = True
            for subset in itertools.combinations(range(self.num_items), d):
                union = 0
                for idx in subset:
                    union |= cols[idx]
                for other in range(self.num_items):
                    if other not in subset and (cols[other] & ~union) == 0:
                        is_d_disjunct = False
                        break
                if not is_d_disjunct:
                    break
            if is_d_disjunct:
                disjunct_order = d
            else:
                break

        return {
            "num_items": self.num_items,
            "num_pools": len(self.pools),
            "pool_size": self.pool_size,
            "weight": next(iter(weights)) if len(weights) == 1 else -1,
            "uniform_weight": len(weights) == 1,
            "max_overlap": max(overlaps),
            "min_overlap": min(overlaps),
            "slot_balance_ok": slot_balance_ok,
            "d_min": d_min,
            "d_zero": d_zero,
            "pair_min_d": pair_min_d,
            "single_vs_pair_min_d": single_vs_pair_min_d,
            "single_errors_corrected": (d_min - 1) // 2,
            "absent_noul_errors_corrected": (d_zero - 1) // 2,
            "pair_errors_corrected": (pair_min_d - 1) // 2,
            "disjunct_order": disjunct_order,
        }


def make_design(name: str, *, tile_side: int = MIN_SIDE) -> ProjectiveDesign:
    """Build PG(2,2) Fano-7 or PG(2,3) Singer-13 cyclic projective-plane design."""
    if tile_side < MIN_SIDE:
        raise ValueError(f"tile_side must be >= {MIN_SIDE} px for Jev legibility")
    key = name.strip().lower()
    if key in ("pg22", "pg(2,2)", "fano", "fano-7"):
        order = 2
        canonical = "PG(2,2)"
        diff_set: tuple[int, ...] = (0, 1, 3)
        slots: tuple[str, ...] = ("left", "center", "right")
        layout = (1, 3)
    elif key in ("pg23", "pg(2,3)", "singer", "singer-13"):
        order = 3
        canonical = "PG(2,3)"
        diff_set = (0, 1, 3, 9)
        slots = ("upper_left", "upper_right", "lower_left", "lower_right")
        layout = (2, 2)
    else:
        raise ValueError(f"Unsupported projective design: {name!r}")

    n_items = order * order + order + 1
    rows, cols = layout
    validate_image_dimensions(cols * tile_side, rows * tile_side)
    pools = tuple(
        PoolSpec(
            pool_idx=t,
            members=tuple((t + d) % n_items for d in diff_set),
            slots=slots,
        )
        for t in range(n_items)
    )
    return ProjectiveDesign(
        name=canonical,
        order=order,
        difference_set=diff_set,
        num_items=n_items,
        pool_size=len(diff_set),
        slots=slots,
        layout=layout,
        tile_side=tile_side,
        pools=pools,
    )


PG22 = make_design("PG(2,2)")
PG23 = make_design("PG(2,3)")


def compose_pool_image(
    tiles: Sequence[np.ndarray], design: ProjectiveDesign, pool_idx: int
) -> np.ndarray:
    """Assemble one full-resolution candidate pool strip or 2x2 grid obeying Jev bounds."""
    if not tiles:
        raise ValueError("At least one candidate tile is required")
    if len(tiles) > design.num_items:
        raise ValueError(
            f"Design {design.name} supports at most {design.num_items} candidates (got {len(tiles)})"
        )
    if not 0 <= pool_idx < len(design.pools):
        raise ValueError(f"pool_idx out of range: {pool_idx}")

    first = tiles[0]
    if first.ndim not in (2, 3) or first.shape[:2] != (design.tile_side, design.tile_side):
        raise ValueError(
            f"Each tile must be {design.tile_side}x{design.tile_side} (got {first.shape})"
        )
    for idx, tile in enumerate(tiles):
        if tile.shape != first.shape or tile.dtype != first.dtype:
            raise ValueError(f"Tile {idx} shape/dtype mismatch: {tile.shape} vs {first.shape}")

    blank = np.zeros_like(first)
    pool = design.pools[pool_idx]
    ordered = [tiles[m] if m < len(tiles) else blank for m in pool.members]
    rows, cols = design.layout
    grid_rows = [
        np.concatenate(ordered[r * cols : (r + 1) * cols], axis=1)
        for r in range(rows)
    ]
    composite = np.concatenate(grid_rows, axis=0)
    h, w = composite.shape[:2]
    validate_image_dimensions(w, h)
    return composite


def build_score_question(
    *,
    target_field: str = "pool",
    reference_field: str = "reference",
) -> dict[str, Any]:
    """Build the canonical Jev 1.14 4-level ordered structural similarity `score` question."""
    return {
        "type": "score",
        "instructions": (
            f"Rate how closely the best matching symbol in `{target_field}` matches "
            f"`{reference_field}` in structural silhouette and internal stroke junctions."
        ),
        "criteria": list(SCORE_RUBRIC_LEVELS),
    }


def _slot_description(slot: str) -> str:
    return slot.replace("_", " ") + " slot"


def _require_finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number (got {value!r})")
    return float(value)


def _iter_strings(obj: Any) -> list[str]:
    """Collect model-visible string values (matching `jev.py`, ignoring dict keys)."""
    out: list[str] = []
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, dict):
        for value in obj.values():
            out.extend(_iter_strings(value))
    elif isinstance(obj, list):
        for item in obj:
            out.extend(_iter_strings(item))
    return out


def _verify_expanded_budget(
    request_body: dict[str, Any], image_bytes: dict[str, int] | None
) -> int:
    payload = json.dumps(request_body, allow_nan=False, separators=(",", ":")).encode()
    assets = request_body.get("assets", {})
    placeholders = list(assets.keys())
    if any(a in b for a in placeholders for b in placeholders if a != b):
        raise ValueError("Overlapping image placeholders in request")

    visible_strings = _iter_strings(request_body.get("state")) + _iter_strings(
        request_body.get("questions")
    )
    uses_by_placeholder: dict[str, int] = {}
    for placeholder, asset_meta in assets.items():
        part_name = asset_meta["part"]
        if part_name == "request":
            raise ValueError("Multipart part name 'request' is reserved")
        uses = sum(text.count(placeholder) for text in visible_strings)
        if uses < 1:
            raise ValueError(f"Unused image placeholder {placeholder}")
        uses_by_placeholder[placeholder] = uses

    if image_bytes is None:
        return len(payload)

    missing = [p for p in placeholders if p not in image_bytes]
    if missing:
        raise ValueError(f"Missing image_bytes entries for assets: {missing}")

    expanded = len(payload)
    for placeholder in placeholders:
        size = image_bytes[placeholder]
        if not isinstance(size, int) or isinstance(size, bool) or size < 0:
            raise ValueError(f"Invalid byte size for {placeholder}: {size!r}")
        if size > MAX_SINGLE_FILE_BYTES:
            raise ValueError(f"Image {placeholder} exceeds 16 MiB single-file limit")
        expanded += uses_by_placeholder[placeholder] * size
    if expanded > MAX_BODY_BYTES:
        raise ValueError(f"Expanded request ({expanded} B) exceeds 32 MiB Jev limit")
    return expanded


def build_ecoc_requests(
    design: ProjectiveDesign,
    *,
    mode: str = "full",
    ref_wh: tuple[int, int] = (280, 280),
    image_bytes: dict[str, int] | None = None,
    allow_long_context: bool = False,
) -> tuple[list[dict[str, Any]], PackingEstimate]:
    """Build OpenAPI-compliant Jev 1.14 requests obeying the Shared-State Packing Law.

    - `mode="noul_only"` (Q=1): 1 single request with `reference` in `state` and each pool
      image referenced once inside its own `noul` question instructions.
    - `mode="core"` (Q=3: `present`, `pick`, `locate`) and `mode="full"` (Q=4: adds `quality`
      4-level `score` rubric): T concurrent requests with `state={"reference", "pool"}`.
    """
    validate_image_dimensions(*ref_wh)
    validate_image_dimensions(*design.pool_wh)

    mode_key = mode.strip().lower()
    if mode_key == "noul_only":
        q_count = 1
    elif mode_key == "core":
        q_count = 3
    elif mode_key == "full":
        q_count = 4
    else:
        raise ValueError(f"Unsupported wire mode: {mode!r}")

    plan = estimate_packing_plan(
        len(design.pools),
        q_count,
        ref_wh=ref_wh,
        image_wh=design.pool_wh,
    )
    if not allow_long_context and not plan.within_default_context:
        raise ValueError(
            f"Estimated per-request context ({plan.per_request_tokens} tok) or "
            f"per-question context ({plan.per_question_tokens} tok) exceeds Jev default "
            f"{DEFAULT_PER_REQUEST_CONTEXT_TOKENS}/{DEFAULT_PER_QUESTION_CONTEXT_TOKENS} "
            "limits without TypeSafe-Danger-Zone-Long-Context."
        )
    if plan.per_request_tokens > LONG_CONTEXT_TOKENS:
        raise ValueError(
            f"Estimated per-request context ({plan.per_request_tokens} tok) exceeds "
            f"Jev {LONG_CONTEXT_TOKENS} long-context cap."
        )

    ref_tag = "<img:ref>"
    if plan.recommended_mode == "single_call_instructions":
        assets: dict[str, dict[str, str]] = {
            ref_tag: {"type": "image", "part": "img_ref"}
        }
        questions: dict[str, dict[str, Any]] = {}
        for pool in design.pools:
            tag = f"<img:pool_{pool.pool_idx:02d}>"
            assets[tag] = {"type": "image", "part": f"img_pool_{pool.pool_idx:02d}"}
            questions[f"pool_{pool.pool_idx:02d}"] = {
                "type": "noul",
                "instructions": (
                    f"Does any symbol in candidate pool {tag} match `reference` in shape "
                    "and internal stroke junctions apart from blur or compression?"
                ),
                "criteria": {
                    "true": "At least one candidate slot matches `reference` structurally.",
                    "false": "All slots show different symbols, mirrored variants, or blank padding.",
                },
            }
        body = {
            "model": MODEL,
            "state": {"reference": ref_tag},
            "assets": assets,
            "questions": questions,
        }
        _verify_expanded_budget(body, image_bytes)
        return [body], plan

    requests_out: list[dict[str, Any]] = []
    for pool in design.pools:
        tag = f"<img:pool_{pool.pool_idx:02d}>"
        questions = {
            "present": {
                "type": "noul",
                "instructions": (
                    "Does any symbol in `pool` match `reference` in stroke layout "
                    "and internal junctions apart from blur or compression?"
                ),
                "criteria": {
                    "true": "At least one slot in `pool` is the same symbol as `reference`.",
                    "false": "Every slot in `pool` is an unrelated symbol, decoy, or empty padding.",
                },
            },
            "pick": {
                "type": "choice",
                "instructions": (
                    "Which slot of `pool` contains the symbol matching `reference`? "
                    "Compare stroke topology and internal gaps."
                ),
                "criteria": {s: _slot_description(s) for s in pool.slots},
            },
            "locate": {
                "type": "box",
                "instructions": (
                    "Bound the single symbol in `pool` matching `reference`. Ignore blur."
                ),
            },
        }
        if mode_key == "full":
            questions["quality"] = build_score_question(
                target_field="pool", reference_field="reference"
            )
        body = {
            "model": MODEL,
            "state": {"reference": ref_tag, "pool": tag},
            "assets": {
                ref_tag: {"type": "image", "part": "img_ref"},
                tag: {"type": "image", "part": f"img_pool_{pool.pool_idx:02d}"},
            },
            "questions": questions,
        }
        _verify_expanded_budget(body, image_bytes)
        requests_out.append(body)
    return requests_out, plan


@dataclass(frozen=True)
class PoolObservation:
    """Observed Jev answers for one projective-plane pool."""

    pool_idx: int
    noul: float
    choice_probs: dict[str, float] | None = None
    score_probs: Sequence[float] | None = None


@dataclass(frozen=True)
class DecodeResult:
    """Decoded candidate set, log-likelihood margins, and ECC syndrome telemetry."""

    status: str
    decoded_ids: tuple[int, ...]
    corrected_errors: int
    observed_syndrome: tuple[int, ...]
    expected_syndrome: tuple[int, ...]
    best_score: float
    absent_score: float
    margin_over_absent: float
    margin_over_runner_up: float
    noul_scores: dict[tuple[int, ...], float]
    total_scores: dict[tuple[int, ...], float]


def _clip_prob(value: float, eps: float) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
        raise ValueError(f"Invalid probability value: {value!r}")
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"Probability out of [0, 1]: {value!r}")
    return min(max(float(value), eps), 1.0 - eps)


def _validate_choice_probs(
    choice_probs: dict[str, float], slots: tuple[str, ...]
) -> dict[str, float]:
    if not isinstance(choice_probs, dict) or not choice_probs:
        raise ValueError("choice_probs must be a non-empty dict")
    allowed = set(slots)
    unknown = set(choice_probs.keys()) - allowed
    if unknown:
        raise ValueError(f"Unknown choice_probs slot keys: {sorted(unknown)}")
    validated: dict[str, float] = {}
    for slot, raw in choice_probs.items():
        val = _require_finite_number(raw, f"choice_probs[{slot!r}]")
        if not 0.0 <= val <= 1.0:
            raise ValueError(f"choice_probs[{slot!r}] out of [0, 1]: {val!r}")
        validated[slot] = val
    total = sum(validated.values())
    if total <= 0.0 or not math.isclose(total, 1.0, rel_tol=1e-2, abs_tol=1e-2):
        raise ValueError(f"choice_probs must sum to ~1.0 (got {total})")
    return validated


def decode_ecoc(
    design: ProjectiveDesign,
    observations: Sequence[PoolObservation],
    *,
    num_candidates: int | None = None,
    max_targets: int = 1,
    choice_weight: float = 1.0,
    min_absent_margin: float = 0.0,
    min_runner_up_margin: float = 1e-9,
    cardinality_penalty: float = 0.0,
    presence_threshold: float = 0.5,
    min_positive_pools: int = 2,
    eps: float = 1e-6,
) -> DecodeResult:
    """Decode pool `noul` + uniform-null `choice` log-Bayes-factors for k in {0..max_targets}.

    Noisy-OR pool log-likelihood:
        L_noul(S) = sum_t [ H_{t,S} log(p_t) + (1 - H_{t,S}) log(1 - p_t) ]
    Unbiased uniform-null choice log-Bayes-factor (zero when q = 1/m), strictly gated on
    companion `noul` > `presence_threshold` so forced choices on negative pools cannot
    manufacture positive evidence:
        BF_choice(i) = sum_{t: i in Pool_t, p_t > threshold}
                       p_t * log(m * max(q_{t, slot(t,i)}, eps))
    Every decoded candidate must also have at least `min_positive_pools` containing pools
    with `noul > presence_threshold`, and must strictly beat the runner-up hypothesis by
    at least `min_runner_up_margin` (abstaining on exact ties such as uniform-high `noul`).
    """
    if max_targets not in (1, 2):
        raise ValueError("max_targets must be 1 or 2")
    choice_w = _require_finite_number(choice_weight, "choice_weight")
    if choice_w < 0.0:
        raise ValueError("choice_weight must be >= 0")
    eps_val = _require_finite_number(eps, "eps")
    if not 0.0 < eps_val < 0.5:
        raise ValueError("eps must be in (0, 0.5)")
    min_abs = _require_finite_number(min_absent_margin, "min_absent_margin")
    min_run = _require_finite_number(min_runner_up_margin, "min_runner_up_margin")
    if min_run < 0.0:
        raise ValueError("min_runner_up_margin must be >= 0")
    card_pen = _require_finite_number(cardinality_penalty, "cardinality_penalty")
    if card_pen < 0.0:
        raise ValueError("cardinality_penalty must be >= 0")
    pres_thresh = _require_finite_number(presence_threshold, "presence_threshold")
    if not 0.0 <= pres_thresh < 1.0:
        raise ValueError("presence_threshold must be in [0, 1)")
    if isinstance(min_positive_pools, bool) or not 1 <= min_positive_pools <= design.pool_size:
        raise ValueError(f"min_positive_pools must be in [1, {design.pool_size}]")
    n_cands = design.num_items if num_candidates is None else num_candidates
    if isinstance(n_cands, bool) or not 1 <= n_cands <= design.num_items:
        raise ValueError(f"num_candidates must be in [1, {design.num_items}]")
    if len(observations) != len(design.pools):
        raise ValueError(
            f"Expected {len(design.pools)} pool observations, got {len(observations)}"
        )

    obs_by_pool: dict[int, PoolObservation] = {}
    validated_choice: dict[int, dict[str, float] | None] = {}
    for obs in observations:
        if isinstance(obs.pool_idx, bool) or not 0 <= obs.pool_idx < len(design.pools):
            raise ValueError(f"Observation pool_idx out of range: {obs.pool_idx}")
        if obs.pool_idx in obs_by_pool:
            raise ValueError(f"Duplicate observation for pool {obs.pool_idx}")
        obs_by_pool[obs.pool_idx] = obs
        pool = design.pools[obs.pool_idx]
        validated_choice[obs.pool_idx] = (
            _validate_choice_probs(obs.choice_probs, pool.slots)
            if obs.choice_probs is not None
            else None
        )

    clipped_p = [_clip_prob(obs_by_pool[t].noul, eps_val) for t in range(len(design.pools))]
    observed_syndrome = tuple(
        1 if obs_by_pool[t].noul > pres_thresh else 0
        for t in range(len(design.pools))
    )
    positive_pool_counts = [
        sum(
            1
            for pool in design.pools
            if i in pool.members and obs_by_pool[pool.pool_idx].noul > pres_thresh
        )
        for i in range(n_cands)
    ]

    hypotheses: list[tuple[int, ...]] = [()]
    hypotheses.extend((i,) for i in range(n_cands))
    if max_targets >= 2:
        hypotheses.extend(itertools.combinations(range(n_cands), 2))

    m = design.pool_size
    noul_scores: dict[tuple[int, ...], float] = {}
    total_scores: dict[tuple[int, ...], float] = {}

    for subset in hypotheses:
        ll_noul = 0.0
        bf_choice = 0.0
        for pool in design.pools:
            p_t = clipped_p[pool.pool_idx]
            active_slots = [
                pool.slots[slot_idx]
                for item in subset
                if (slot_idx := pool.slot_of(item)) is not None
            ]
            if active_slots:
                ll_noul += math.log(p_t)
                choice_probs = validated_choice[pool.pool_idx]
                if (
                    choice_probs is not None
                    and choice_w != 0.0
                    and obs_by_pool[pool.pool_idx].noul > pres_thresh
                ):
                    mass = sum(choice_probs.get(slot, 0.0) for slot in active_slots)
                    ratio = (m / len(active_slots)) * max(mass, eps_val)
                    bf_choice += p_t * math.log(ratio)
            else:
                ll_noul += math.log(1.0 - p_t)

        noul_scores[subset] = ll_noul
        penalty = card_pen * max(0, len(subset) - 1)
        total_scores[subset] = ll_noul + choice_w * bf_choice - penalty

    eligible_scores = {
        subset: score
        for subset, score in total_scores.items()
        if not subset
        or all(positive_pool_counts[item] >= min_positive_pools for item in subset)
    }
    ranked = sorted(
        eligible_scores.items(),
        key=lambda kv: (kv[1], -len(kv[0]), tuple(-x for x in kv[0])),
        reverse=True,
    )
    best_subset, best_score = ranked[0]
    absent_score = total_scores[()]
    margin_over_absent = best_score - absent_score
    runner_up_score = ranked[1][1] if len(ranked) > 1 else absent_score
    separation = best_score - runner_up_score

    if (
        best_subset
        and margin_over_absent >= min_abs
        and separation > 0.0
        and separation >= min_run
        and not math.isclose(best_score, runner_up_score, rel_tol=0.0, abs_tol=1e-9)
    ):
        decoded = best_subset
        margin_over_runner_up = separation
        status = "found" if len(decoded) == 1 else "multi_found"
    else:
        decoded = ()
        best_score = absent_score
        best_nonempty = next(
            (score for sub, score in ranked if sub),
            max((score for sub, score in total_scores.items() if sub), default=absent_score),
        )
        margin_over_absent = 0.0
        margin_over_runner_up = absent_score - best_nonempty
        status = "absent"

    expected_syndrome = tuple(
        1 if any(item in pool.members for item in decoded) else 0
        for pool in design.pools
    )
    corrected_errors = sum(
        obs_bit != exp_bit
        for obs_bit, exp_bit in zip(observed_syndrome, expected_syndrome, strict=True)
    )
    return DecodeResult(
        status=status,
        decoded_ids=decoded,
        corrected_errors=corrected_errors,
        observed_syndrome=observed_syndrome,
        expected_syndrome=expected_syndrome,
        best_score=best_score,
        absent_score=absent_score,
        margin_over_absent=margin_over_absent,
        margin_over_runner_up=margin_over_runner_up,
        noul_scores=noul_scores,
        total_scores=total_scores,
    )


@dataclass(frozen=True)
class ScoreGateResult:
    """Result of evaluating a 4-level Jev `score` answer with MAD confidence gating."""

    expected_score: float
    mad_confidence: float
    match_tail: float
    mode: int
    verdict: str
    accepted: bool
    bimodal_veto: bool


def _extract_score_probs(raw: Sequence[float] | dict[str, Any]) -> tuple[float, ...]:
    if isinstance(raw, dict):
        prob_map = raw.get("probabilities", raw)
        if not isinstance(prob_map, dict) or not prob_map:
            raise ValueError("Score answer dict missing 'probabilities' mapping")
        expected_keys = {str(i) for i in range(len(prob_map))}
        if set(prob_map.keys()) != expected_keys:
            raise ValueError(
                f"Score probabilities must have contiguous string keys 0..{len(prob_map) - 1}"
            )
        ordered = [
            _require_finite_number(prob_map[str(i)], f"probabilities[{i!r}]")
            for i in range(len(prob_map))
        ]
    else:
        ordered = [
            _require_finite_number(v, f"probabilities[{i}]")
            for i, v in enumerate(raw)
        ]
    if len(ordered) < 2:
        raise ValueError("Score probability distribution requires at least 2 levels")
    if any(p < 0.0 for p in ordered):
        raise ValueError(f"Invalid score probabilities: {ordered!r}")
    total = sum(ordered)
    if total <= 0.0 or not math.isclose(total, 1.0, rel_tol=1e-2, abs_tol=1e-2):
        raise ValueError(f"Score probabilities must sum to ~1.0 (got {total})")
    return tuple(p / total for p in ordered)


def score_mad_confidence(probabilities: Sequence[float] | dict[str, Any]) -> float:
    """Official Jev `score` MAD confidence: max(0, 1 - sum p_i |i - mode| / MAD_unif).

    Breaks exact modal ties conservatively (maximum MAD / minimum confidence across
    tied modes) so confidence is symmetric under level reversal.
    """
    probs = _extract_score_probs(probabilities)
    n = len(probs)
    center = (n - 1) / 2.0
    mad_unif = sum(abs(i - center) for i in range(n)) / n
    max_p = max(probs)
    tied_modes = [
        i for i, p in enumerate(probs) if math.isclose(p, max_p, rel_tol=0.0, abs_tol=1e-12)
    ]
    worst_mad = max(
        sum(probs[i] * abs(i - mode) for i in range(n)) for mode in tied_modes
    )
    return max(0.0, 1.0 - worst_mad / mad_unif)


def evaluate_score_gate(
    probabilities: Sequence[float] | dict[str, Any],
    *,
    min_mad_conf: float = 0.50,
    min_match_tail: float = 0.70,
    bimodal_veto_conf: float = 0.35,
    reject_tail_ceiling: float = 0.30,
) -> ScoreGateResult:
    """Gate a 4-level structural `score` distribution on MAD confidence and match tail p2+p3."""
    probs = _extract_score_probs(probabilities)
    if len(probs) != 4:
        raise ValueError(f"4-level rubric requires 4 probabilities (got {len(probs)})")
    expected_score = sum(i * p for i, p in enumerate(probs))
    mode = max(range(4), key=lambda i: probs[i])
    mad_conf = score_mad_confidence(probs)
    match_tail = probs[2] + probs[3]

    if mad_conf < bimodal_veto_conf:
        return ScoreGateResult(
            expected_score=expected_score,
            mad_confidence=mad_conf,
            match_tail=match_tail,
            mode=mode,
            verdict="escalate",
            accepted=False,
            bimodal_veto=True,
        )
    if match_tail >= min_match_tail and mad_conf >= min_mad_conf:
        return ScoreGateResult(
            expected_score=expected_score,
            mad_confidence=mad_conf,
            match_tail=match_tail,
            mode=mode,
            verdict="accept",
            accepted=True,
            bimodal_veto=False,
        )
    if match_tail <= reject_tail_ceiling and mad_conf >= min_mad_conf:
        return ScoreGateResult(
            expected_score=expected_score,
            mad_confidence=mad_conf,
            match_tail=match_tail,
            mode=mode,
            verdict="reject",
            accepted=False,
            bimodal_veto=False,
        )
    return ScoreGateResult(
        expected_score=expected_score,
        mad_confidence=mad_conf,
        match_tail=match_tail,
        mode=mode,
        verdict="escalate",
        accepted=False,
        bimodal_veto=False,
    )


@dataclass(frozen=True)
class EValueResult:
    """Single calibrated e-value with explicit calibration provenance."""

    e_value: float
    p_value: float | None
    calibration_basis: str
    parametric_fallback: bool


def conformal_p_value(score: float, calibration_negatives: Sequence[float]) -> float:
    """Finite-sample conformal p-value u(s) = (1 + #{s_j >= s}) / (M + 1)."""
    if not calibration_negatives:
        raise ValueError("calibration_negatives must be non-empty")
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
        raise ValueError(f"Non-finite score: {score!r}")
    if any(
        isinstance(neg, bool) or not isinstance(neg, (int, float)) or not math.isfinite(neg)
        for neg in calibration_negatives
    ):
        raise ValueError("calibration_negatives must contain finite numbers")
    exceedances = sum(1 for neg in calibration_negatives if neg >= score)
    return (1 + exceedances) / (len(calibration_negatives) + 1)


def conformal_e_value(score: float, calibration_negatives: Sequence[float]) -> EValueResult:
    """Conformal-to-e-value calibrator E(s) = 1 / (2 * sqrt(u(s))) with E_H0[E] <= 1."""
    u = conformal_p_value(score, calibration_negatives)
    return EValueResult(
        e_value=1.0 / (2.0 * math.sqrt(u)),
        p_value=u,
        calibration_basis="conformal",
        parametric_fallback=False,
    )


def rlcd_e_value(
    probability: float, *, eps: float = 1e-4, cap: float = 0.99, z0: float = 1.0
) -> EValueResult:
    """Uncalibrated bounded-odds heuristic (NOT a valid null-calibrated e-value).

    Explicitly tagged `parametric_fallback=True`. Formal null rejection is disabled
    for this heuristic path unless a verified null calibration bound is supplied.
    """
    prob = _require_finite_number(probability, "probability")
    if not 0.0 <= prob <= 1.0:
        raise ValueError(f"probability must be in [0, 1] (got {probability!r})")
    eps_val = _require_finite_number(eps, "eps")
    cap_val = _require_finite_number(cap, "cap")
    if not 0.0 < eps_val <= cap_val < 1.0:
        raise ValueError(f"Require 0 < eps <= cap < 1 (got eps={eps!r}, cap={cap!r})")
    z0_val = _require_finite_number(z0, "z0")
    if z0_val <= 0.0:
        raise ValueError("z0 must be positive and finite")
    p_clip = min(max(prob, eps_val), cap_val)
    e_val = (p_clip / (1.0 - p_clip)) / z0_val
    return EValueResult(
        e_value=e_val,
        p_value=None,
        calibration_basis="parametric_fallback",
        parametric_fallback=True,
    )


def score_to_e_value(
    score: float,
    calibration_negatives: Sequence[float] | None = None,
    *,
    z0: float = 1.0,
) -> EValueResult:
    """Convert a score to a conformal e-value when calibration data exist, else heuristic fallback."""
    if calibration_negatives:
        return conformal_e_value(score, calibration_negatives)
    return rlcd_e_value(score, z0=z0)


def vovk_wang_average(
    e_values: Sequence[float], weights: Sequence[float] | None = None
) -> float:
    """Vovk & Wang (2021, Thm 3.1) arithmetic average valid under arbitrary dependence."""
    if not e_values:
        raise ValueError("e_values must be non-empty")
    clean_e = [_require_finite_number(e, f"e_values[{i}]") for i, e in enumerate(e_values)]
    if any(e < 0.0 for e in clean_e):
        raise ValueError(f"e-values must be finite and non-negative (got {e_values!r})")
    if weights is None:
        return sum(clean_e) / len(clean_e)
    if len(weights) != len(clean_e):
        raise ValueError("weights must match e_values length")
    clean_w = [_require_finite_number(w, f"weights[{i}]") for i, w in enumerate(weights)]
    if any(w < 0.0 for w in clean_w):
        raise ValueError("weights must be finite and non-negative")
    total_w = sum(clean_w)
    if total_w <= 0.0:
        raise ValueError("weights must sum to a positive value")
    return sum(w * e for w, e in zip(clean_w, clean_e, strict=True)) / total_w


def cross_scale_safe_average(
    wave_e_values: Sequence[float], weights: Sequence[float] | None = None
) -> float:
    """Fixed-horizon Vovk-Wang cross-scale average (valid at a prespecified horizon only)."""
    return vovk_wang_average(wave_e_values, weights=weights)


@dataclass(frozen=True)
class SupermartingaleSnapshot:
    """Immutable snapshot of multi-wave statistical gate state."""

    waves: int
    wealth: float
    dependence_free_average: float
    alpha: float
    threshold: float
    reject_null: bool
    calibration_basis: str
    parametric_fallback: bool
    wave_e_values: tuple[float, ...]
    fixed_horizon: int | None = None


def fixed_horizon_vovk_wang_test(
    wave_e_values: Sequence[float],
    *,
    alpha: float = 0.05,
    weights: Sequence[float] | None = None,
    parametric_fallback: bool = False,
) -> SupermartingaleSnapshot:
    """Evaluate a prespecified fixed-horizon Vovk-Wang average (not anytime-valid).

    Formal null rejection (`reject_null=True`) is enabled only when `parametric_fallback=False`
    (verified null calibration) and evaluated once at the prespecified horizon.
    """
    alpha_val = _require_finite_number(alpha, "alpha")
    if not 0.0 < alpha_val < 1.0:
        raise ValueError(f"alpha must be in (0, 1) (got {alpha!r})")
    avg = cross_scale_safe_average(wave_e_values, weights=weights)
    threshold = 1.0 / alpha_val
    basis = "parametric_fallback" if parametric_fallback else "fixed_horizon_vovk_wang"
    return SupermartingaleSnapshot(
        waves=len(wave_e_values),
        wealth=1.0,
        dependence_free_average=avg,
        alpha=alpha_val,
        threshold=threshold,
        reject_null=(not parametric_fallback) and avg >= threshold,
        calibration_basis=basis,
        parametric_fallback=parametric_fallback,
        wave_e_values=tuple(float(e) for e in wave_e_values),
        fixed_horizon=len(wave_e_values),
    )


class TestSupermartingale:
    """Ramdas et al. (2023) anytime-valid test supermartingale across search waves.

    M_0 = 1, M_t = prod_{tau=1}^t ((1 - lambda_tau) + lambda_tau * E_bar^{(tau)}).

    Statistical validity contract:
    - Anytime-valid optional stopping (`reject_null = wealth >= 1 / alpha`) applies ONLY
      when every wave satisfies conditional calibration (`conditionally_calibrated=True`,
      E[E_t | F_{t-1}] <= 1 with predictable betting fractions) and `parametric_fallback=False`.
    - When waves are unconditionally calibrated (`conditionally_calibrated=False`), running
      averages are NOT anytime-valid under optional stopping; formal rejection is allowed
      ONLY at a prespecified `fixed_horizon` (`waves == fixed_horizon`), and stays `False`
      at all intermediate steps (or whenever `fixed_horizon is None`).
    - When `parametric_fallback=True` (uncalibrated heuristic such as `rlcd_e_value`),
      formal rejection is ALWAYS disabled (`reject_null=False`).
    """

    def __init__(self, *, alpha: float = 0.05, fixed_horizon: int | None = None) -> None:
        alpha_val = _require_finite_number(alpha, "alpha")
        if not 0.0 < alpha_val < 1.0:
            raise ValueError(f"alpha must be in (0, 1) (got {alpha!r})")
        if fixed_horizon is not None and (
            isinstance(fixed_horizon, bool)
            or not isinstance(fixed_horizon, int)
            or fixed_horizon < 1
        ):
            raise ValueError("fixed_horizon must be a positive int or None")
        self.alpha = alpha_val
        self.fixed_horizon = fixed_horizon
        self.wealth = 1.0
        self._wave_e_values: list[float] = []
        self._all_conditional = True
        self._any_parametric = False

    def update(
        self,
        wave_e_value: float,
        *,
        betting_fraction: float = 0.5,
        conditionally_calibrated: bool = False,
        parametric_fallback: bool = False,
    ) -> SupermartingaleSnapshot:
        e_val = _require_finite_number(wave_e_value, "wave_e_value")
        if e_val < 0.0:
            raise ValueError(f"wave_e_value must be >= 0 (got {wave_e_value!r})")
        lam = _require_finite_number(betting_fraction, "betting_fraction")
        if not 0.0 <= lam <= 1.0:
            raise ValueError("betting_fraction must be in [0, 1]")
        if (
            self.fixed_horizon is not None
            and len(self._wave_e_values) >= self.fixed_horizon
        ):
            raise ValueError(
                f"Cannot update beyond prespecified fixed_horizon={self.fixed_horizon}"
            )

        self.wealth *= (1.0 - lam) + lam * e_val
        self._wave_e_values.append(e_val)
        self._all_conditional &= bool(conditionally_calibrated)
        self._any_parametric |= bool(parametric_fallback)
        return self.snapshot()

    def snapshot(self) -> SupermartingaleSnapshot:
        threshold = 1.0 / self.alpha
        n_waves = len(self._wave_e_values)
        safe_avg = (
            cross_scale_safe_average(self._wave_e_values)
            if self._wave_e_values
            else 1.0
        )
        if self._any_parametric:
            basis = "parametric_fallback"
            reject = False
        elif self._all_conditional and n_waves > 0:
            basis = "conditional_supermartingale"
            reject = self.wealth >= threshold
        elif self.fixed_horizon is not None and n_waves == self.fixed_horizon:
            basis = "fixed_horizon_vovk_wang"
            reject = safe_avg >= threshold
        else:
            basis = "unconditional_no_optional_stopping"
            reject = False
        return SupermartingaleSnapshot(
            waves=n_waves,
            wealth=self.wealth,
            dependence_free_average=safe_avg,
            alpha=self.alpha,
            threshold=threshold,
            reject_null=reject,
            calibration_basis=basis,
            parametric_fallback=self._any_parametric,
            wave_e_values=tuple(self._wave_e_values),
            fixed_horizon=self.fixed_horizon,
        )
