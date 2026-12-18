"""Unified epistemic verification record and evidence normalization.

Provides a single honest contract mapping every solver result into one of six
canonical epistemic states (``verified``, ``proposal``, ``ambiguous``,
``no_match``, ``partial``, ``failed``), normalizing PR #112 and PR #126
audit telemetry losslessly, and resolving model/date-aware USD cost via
``jev.estimate_cost_usd`` while preserving archived ``metrics.cost_usd``.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from jev_finder import jev
from jev_finder.imaging import read_image

EPISTEMIC_STATUSES: tuple[str, ...] = (
    "verified",
    "proposal",
    "ambiguous",
    "no_match",
    "partial",
    "failed",
)
EPISTEMIC_STATES = EPISTEMIC_STATUSES
LEGACY_EPISTEMIC_ALIASES: dict[str, str] = {
    "verified_match": "verified",
    "abstained": "no_match",
    "incomplete": "partial",
}

AUDIT_ROW_KEYS: tuple[str, ...] = (
    "match_kind",
    "identity_choice",
    "centered_identity_choice",
    "identity_exact_prob",
    "identity_score",
    "identity_score_mad_conf",
    "identity_subject",
    "identity_literal",
    "identity_pattern",
    "identity_passed",
    "verification_method",
    "relocations",
    "rejection_reasons",
    "source_scores",
    "tight_box",
    "global_pass",
)

SCREEN_RANK_KEYS: tuple[str, ...] = (
    "rank",
    "stroke_distance",
    "eligible_score",
    "visual_context_score",
    "position_score",
    "position",
    "board_position",
    "context_box_xywh",
)

COMPARATIVE_KEYS: tuple[str, ...] = (
    "accepted",
    "selected_index",
    "top_index",
    "finalist_indices",
    "passes",
    "candidate_probs",
    "p_best",
    "p_second",
    "p_none",
    "margin_vs_none",
    "none_ratio",
    "margin_vs_second",
    "p_any_exact",
    "grade_mean",
    "min_mad_confidence",
    "reasons",
)

WHERE_ROUTING_KEYS: tuple[str, ...] = (
    "needs_visual",
    "needs_position",
    "active_gates",
)

BOARD_POSITION_KEYS: tuple[str, ...] = (
    "quadrant",
    "horizontal_half",
    "vertical_half",
    "region",
    "x_pct",
    "y_pct",
)

RELOCATION_KEYS: tuple[str, ...] = (
    "view",
    "region",
    "detail",
    "show",
    "hide",
    "score",
    "hidden",
    "drop",
    "causal_drop",
    "box_xywh",
    "proposal",
    "estimate",
    "overlap",
    "passed",
    "accepted",
)

_FAILED_STATUSES = frozenset({"failed", "error", "cancelled", "canceled"})
_AMBIGUOUS_DECISIONS = frozenset({"ambiguous_rank", "ambiguous_match"})
_RANK_DECISIONS = frozenset(
    {"verified_rank", "verified_comparative", "ambiguous_rank", "comparative_veto", "clear_pair"}
)
_RANK_MATCH_KINDS = frozenset({"rank", "logo_rank"})


def _is_rank_decision(result: Mapping[str, Any]) -> bool:
    mode = str(result.get("mode") or "").strip().lower()
    decision = str(result.get("decision") or "").strip().lower()
    match_kind = str(result.get("match_kind") or "").strip().lower()
    verif = str(result.get("verification_method") or "").strip().lower()
    if decision.startswith("causal_"):
        return False
    return (
        mode == "rank"
        or decision in _RANK_DECISIONS
        or match_kind in _RANK_MATCH_KINDS
        or verif == "logo_rank"
    )


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _norm_box(value: Any) -> list[int] | None:
    if (
        isinstance(value, (list, tuple))
        and len(value) == 4
        and all(_is_finite_number(v) for v in value)
    ):
        return [round(v) for v in value]
    return None


def _norm_xy(value: Any) -> list[int] | None:
    if (
        isinstance(value, (list, tuple))
        and len(value) == 2
        and all(_is_finite_number(v) for v in value)
    ):
        return [round(v) for v in value]
    return None


def causal_check_rank_key(check: Mapping[str, Any]) -> tuple[float, float]:
    """Return canonical `(drop, score)` rank key matching `pyramid.search` / `find_anything`."""
    raw_score = check.get("score")
    raw_hidden = check.get("hidden")
    raw_drop = check.get("causal_drop")
    score = float(raw_score) if _is_finite_number(raw_score) else float("-inf")
    hidden = float(raw_hidden) if _is_finite_number(raw_hidden) else None
    causal_drop = float(raw_drop) if _is_finite_number(raw_drop) else None
    if math.isfinite(score) and hidden is not None:
        drop = round(score - hidden, 6)
    elif causal_drop is not None:
        drop = round(causal_drop, 6)
    else:
        drop = float("-inf")
    return (drop, score)


def select_winning_check(
    checks: Sequence[Any] | None,
    target_box: Any,
    *,
    presence: Any = None,
    hidden: Any = None,
    causal_drop: Any = None,
    category_index: Any = None,
    require_hidden: bool = False,
    allow_unaccepted_none: bool = False,
) -> dict[str, Any] | None:
    """Select the canonical winning check matching `target_box` across all views."""
    norm_target = _norm_box(target_box)
    if norm_target is None or not isinstance(checks, Sequence) or isinstance(checks, (str, bytes)):
        return None

    valid: list[dict[str, Any]] = []
    for c in checks:
        if not isinstance(c, dict):
            continue
        if c.get("accepted") is False:
            continue
        if (
            category_index is not None
            and c.get("category_index") is not None
            and c.get("category_index") != category_index
        ):
            continue
        if require_hidden and not _is_finite_number(c.get("hidden")):
            continue
        valid.append(c)

    if not valid:
        return None

    tiers: list[list[dict[str, Any]]] = [
        [c for c in valid if c.get("accepted") is True and _norm_box(c.get("estimate")) == norm_target],
        [
            c
            for c in valid
            if c.get("accepted") is True
            and c.get("estimate") is None
            and _norm_box(c.get("proposal") or c.get("box_xywh")) == norm_target
        ],
        [
            c
            for c in valid
            if c.get("accepted") is True
            and _norm_box(c.get("estimate") or c.get("proposal") or c.get("box_xywh")) == norm_target
        ],
    ]
    if allow_unaccepted_none:
        tiers.append(
            [
                c
                for c in valid
                if c.get("accepted") is None
                and _norm_box(c.get("estimate") or c.get("proposal") or c.get("box_xywh")) == norm_target
            ]
        )

    chosen_tier: list[dict[str, Any]] | None = None
    for group in tiers:
        if group:
            chosen_tier = group
            break
    if not chosen_tier:
        return None

    t_pres = float(presence) if _is_finite_number(presence) else None
    t_hid = float(hidden) if _is_finite_number(hidden) else None
    t_drop = float(causal_drop) if _is_finite_number(causal_drop) else None

    def _rank_key(c: dict[str, Any]) -> tuple[int, int, float, float]:
        explicit_win = 1 if c.get("winner") is True else 0
        drop, score = causal_check_rank_key(c)
        c_hid = float(c["hidden"]) if _is_finite_number(c.get("hidden")) else None
        metric_match = 0
        if t_pres is not None and math.isfinite(score):
            score_matches = abs(score - t_pres) <= 1e-6
            if t_hid is not None:
                if score_matches and c_hid is not None and abs(c_hid - t_hid) <= 1e-6:
                    metric_match = 2
            elif t_drop is not None:
                if score_matches and math.isfinite(drop) and abs(drop - t_drop) <= 1e-4:
                    metric_match = 2
                elif score_matches:
                    metric_match = 1
            elif score_matches:
                metric_match = 1
        return (explicit_win, metric_match, drop, score)

    return max(chosen_tier, key=_rank_key)


def _norm_relocations(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        return []
    out: list[dict[str, Any]] = []
    for entry in raw:
        if not isinstance(entry, Mapping):
            continue
        item: dict[str, Any] = {}
        for key in RELOCATION_KEYS:
            if key not in entry:
                continue
            val = entry[key]
            if key in ("region", "box_xywh", "proposal", "estimate"):
                norm = _norm_box(val)
                item[key] = norm if norm is not None else val
            else:
                item[key] = val
        if item:
            out.append(item)
    return out


def _norm_board_position(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, Mapping):
        return None
    out = {k: raw[k] for k in BOARD_POSITION_KEYS if k in raw}
    return out or None


def normalize_comparative(raw: Any) -> dict[str, Any] | None:
    """Copy a Tier-2A comparative verification record without private fields."""
    if not isinstance(raw, Mapping):
        return None
    out: dict[str, Any] = {}
    for key in COMPARATIVE_KEYS:
        if key not in raw:
            continue
        val = raw[key]
        if key == "candidate_probs" and isinstance(val, Mapping):
            out[key] = {str(k): float(v) for k, v in val.items() if _is_finite_number(v)}
        elif key == "finalist_indices" and isinstance(val, (list, tuple)):
            out[key] = [int(v) for v in val if _is_finite_number(v)]
        elif key == "reasons" and isinstance(val, (list, tuple)):
            out[key] = [str(v) for v in val]
        else:
            out[key] = val
    return out or None


def normalize_where_routing(raw: Any) -> dict[str, Any] | None:
    """Copy structured `--where` routing probabilities and active gates."""
    if not isinstance(raw, Mapping):
        return None
    out: dict[str, Any] = {}
    for key in WHERE_ROUTING_KEYS:
        if key not in raw:
            continue
        val = raw[key]
        if key == "active_gates" and isinstance(val, (list, tuple)):
            out[key] = [str(v) for v in val]
        else:
            out[key] = val
    return out or None


def copy_audit_fields(row: Mapping[str, Any], target: dict[str, Any]) -> None:
    """Copy PR #112 / PR #126 audit fields present in `row` into `target`."""
    for key in AUDIT_ROW_KEYS:
        if key not in row:
            continue
        val = row[key]
        if key == "relocations":
            target[key] = _norm_relocations(val)
        elif key == "rejection_reasons":
            target[key] = (
                [str(v) for v in val]
                if isinstance(val, (list, tuple))
                else ([] if val is None else [str(val)])
            )
        elif key == "source_scores":
            target[key] = (
                [float(v) for v in val if _is_finite_number(v)]
                if isinstance(val, (list, tuple))
                else []
            )
        elif key == "tight_box":
            target[key] = _norm_box(val)
        else:
            target[key] = val


def copy_screen_rank_fields(recorded: Mapping[str, Any], target: dict[str, Any]) -> None:
    """Copy rank/context fields present in a `screen` row into `target`."""
    for key in SCREEN_RANK_KEYS:
        if key not in recorded:
            continue
        val = recorded[key]
        if key == "board_position":
            norm_pos = _norm_board_position(val)
            if norm_pos is not None:
                target[key] = norm_pos
        elif key == "context_box_xywh":
            norm_box = _norm_box(val)
            target[key] = norm_box if norm_box is not None else val
        else:
            target[key] = val


def is_truncated(result: Mapping[str, Any]) -> bool:
    """Return True when a search or any of its categories stopped early."""
    if bool(result.get("truncated")):
        return True
    categories = result.get("categories")
    if isinstance(categories, Sequence) and not isinstance(categories, (str, bytes)):
        for cat in categories:
            if isinstance(cat, Mapping) and bool(cat.get("truncated")):
                return True
    return False


def normalize_epistemic_status(value: Any, *, default: str = "no_match") -> str:
    """Normalize a canonical or legacy epistemic status string."""
    raw = str(value).strip().lower() if value is not None else ""
    if raw in EPISTEMIC_STATUSES:
        return raw
    if raw in LEGACY_EPISTEMIC_ALIASES:
        return LEGACY_EPISTEMIC_ALIASES[raw]
    return default


def classify_epistemic_status(
    result: Mapping[str, Any],
    *,
    offline: bool | None = None,
) -> str:
    """Map any solver result into one of the six canonical epistemic states.

    States:
      - ``"failed"``: error or cancellation (always takes precedence)
      - ``"proposal"``: offline local proposal with hit(s) (never live-verified)
      - ``"partial"``: ``truncated == True`` at top-level or any category
      - ``"ambiguous"``: ``decision`` in ``("ambiguous_rank", "ambiguous_match")``
        or ``status == "ambiguous"``
      - ``"verified"``: live ``status == "found"`` with hit(s) and without truncation
      - ``"no_match"``: ``status`` in ``("uncertain", "no_candidates", "no_match")``
        or no recorded match
    """
    if not isinstance(result, Mapping):
        raise TypeError("Expected a mapping for solver result")

    status = str(result.get("status") or "").strip().lower()
    decision = str(result.get("decision") or "").strip().lower()
    mode = str(result.get("mode") or "").strip().lower()
    requested_mode = str(result.get("requested_mode") or "").strip().lower()

    if (
        status in _FAILED_STATUSES
        or decision in _FAILED_STATUSES
        or bool(result.get("error"))
        or bool(result.get("cancelled"))
        or bool(result.get("canceled"))
    ):
        return "failed"

    has_box = result.get("box_xywh") is not None
    raw_matches = result.get("matches")
    has_matches = (
        isinstance(raw_matches, Sequence)
        and not isinstance(raw_matches, (str, bytes))
        and len(raw_matches) > 0
    )
    has_category_matches = False
    categories = result.get("categories")
    if isinstance(categories, Sequence) and not isinstance(categories, (str, bytes)):
        for cat in categories:
            if not isinstance(cat, Mapping):
                continue
            if cat.get("box_xywh") is not None:
                has_category_matches = True
                break
            cat_matches = cat.get("matches")
            if (
                isinstance(cat_matches, Sequence)
                and not isinstance(cat_matches, (str, bytes))
                and len(cat_matches) > 0
            ):
                has_category_matches = True
                break
    has_hit = has_box or has_matches or has_category_matches

    is_offline = (
        bool(offline)
        if offline is not None
        else (mode == "offline" or requested_mode == "offline" or bool(result.get("offline")))
    )
    if status == "proposal" or is_offline:
        if has_hit and status not in ("uncertain", "no_candidates", "no_match", "abstained"):
            return "proposal"
        return "no_match"

    if is_truncated(result):
        return "partial"

    if decision in _AMBIGUOUS_DECISIONS or status == "ambiguous":
        return "ambiguous"

    if status == "found" and has_hit:
        return "verified"

    raw_epi = str(result.get("epistemic_status") or "").strip()
    if not status and raw_epi:
        return normalize_epistemic_status(raw_epi)

    return "no_match"


epistemic_status = classify_epistemic_status


def _infer_input_tokens_from_calls(result: Mapping[str, Any]) -> int | None:
    first = result.get("fallback_from")
    if isinstance(first, Mapping):
        return None
    if result.get("individual_presence") or result.get("screen"):
        return None
    calls = result.get("calls")
    if not isinstance(calls, Sequence) or isinstance(calls, (str, bytes)) or not calls:
        return None
    tokens: list[int] = []
    for row in calls:
        if not isinstance(row, Mapping) or "order" not in row:
            continue
        usage = row.get("usage")
        if not isinstance(usage, Mapping):
            return None
        val = usage.get("input_tokens")
        if type(val) is not int or val < 0:
            return None
        tokens.append(val)
    return sum(tokens) if tokens else None


def resolve_cost_usd(
    result: Mapping[str, Any],
    *,
    as_of: datetime | None = None,
) -> float | None:
    """Resolve USD cost, preserving archived ``metrics.cost_usd`` when present.

    Falls back to ``jev.estimate_cost_usd(input_tokens, model=model, as_of=as_of)``
    so model-specific and date-aware pricing stays centralized in ``jev.py``.
    """
    metrics = result.get("metrics")
    metrics_map = metrics if isinstance(metrics, Mapping) else {}

    for candidate in (
        metrics_map.get("cost_usd"),
        metrics_map.get("cost_usd_est"),
        result.get("cost_usd"),
    ):
        if _is_finite_number(candidate):
            return float(candidate)

    in_tok = metrics_map.get("input_tokens")
    if in_tok is None:
        in_tok = _infer_input_tokens_from_calls(result)
    if type(in_tok) is int and in_tok >= 0:
        model = result.get("model")
        return jev.estimate_cost_usd(
            in_tok,
            model=str(model) if model is not None else None,
            as_of=as_of,
        )
    return None


def compute_board_sha256(board: np.ndarray | bytes | bytearray | Path | str) -> str:
    """Compute a deterministic SHA-256 hex digest from original board pixels/bytes."""
    if isinstance(board, (bytes, bytearray)):
        return hashlib.sha256(board).hexdigest()
    pixels = board if isinstance(board, np.ndarray) else read_image(board)
    arr = np.ascontiguousarray(pixels)
    header = f"{arr.shape}:{arr.dtype.str}\0".encode("ascii")
    hasher = hashlib.sha256(header)
    hasher.update(memoryview(arr).cast("B"))
    return hasher.hexdigest()


def _normalize_match_row(row: Mapping[str, Any], *, is_rank: bool = False) -> dict[str, Any]:
    base_keys = (
        "box_xywh",
        "center_xy",
        "score",
        "hidden",
        "causal_drop",
        "overlap",
        "support",
        "category",
        "category_index",
        "category_rank",
    )
    out: dict[str, Any] = {}
    for key in base_keys:
        val = row.get(key)
        if key == "box_xywh":
            norm = _norm_box(val)
            out[key] = norm if norm is not None else val
        elif key == "center_xy":
            norm_xy = _norm_xy(val)
            out[key] = norm_xy if norm_xy is not None else val
        else:
            out[key] = val
    copy_audit_fields(row, out)
    row_kind = str(out.get("match_kind") or "").strip().lower()
    row_verif = str(out.get("verification_method") or "").strip().lower()
    if is_rank or row_kind in _RANK_MATCH_KINDS or row_verif == "logo_rank":
        out["hidden"] = None
        out["causal_drop"] = None
        out["match_kind"] = row_kind if row_kind in _RANK_MATCH_KINDS else "rank"
    return out


def _normalize_check_row(row: Mapping[str, Any], *, is_rank: bool = False) -> dict[str, Any]:
    base_keys = (
        "box_xywh",
        "score",
        "proposal",
        "correlation",
        "coarse",
        "hidden",
        "causal_drop",
        "overlap",
        "accepted",
        "estimate",
        "category",
        "category_index",
    )
    out: dict[str, Any] = {}
    for key in base_keys:
        val = row.get(key)
        if key in ("box_xywh", "proposal", "coarse", "estimate"):
            norm = _norm_box(val)
            out[key] = norm if norm is not None else val
        else:
            out[key] = val
    for extra in ("causal_passed", "geometry_passed", "support"):
        if extra in row:
            out[extra] = row[extra]
    if row.get("winner") is True:
        out["winner"] = True
    copy_audit_fields(row, out)
    row_kind = str(out.get("match_kind") or "").strip().lower()
    row_verif = str(out.get("verification_method") or "").strip().lower()
    if is_rank or row_kind in _RANK_MATCH_KINDS or row_verif == "logo_rank":
        out["hidden"] = None
        out["causal_drop"] = None
        out["match_kind"] = row_kind if row_kind in _RANK_MATCH_KINDS else "rank"
    return out


def _primary_audit_source(
    result: Mapping[str, Any],
    matches: list[dict[str, Any]],
    checks: list[dict[str, Any]],
) -> Mapping[str, Any] | None:
    box = _norm_box(result.get("box_xywh"))
    if box is not None:
        same_box_matches = [
            (idx, row) for idx, row in enumerate(matches) if row.get("box_xywh") == box
        ]
        if same_box_matches:
            t_pres = result.get("presence") if result.get("presence") is not None else result.get("score")
            t_pres_f = float(t_pres) if _is_finite_number(t_pres) else None
            t_hid_f = float(result["hidden"]) if _is_finite_number(result.get("hidden")) else None
            t_drop_f = float(result["causal_drop"]) if _is_finite_number(result.get("causal_drop")) else None

            def _match_rank(pair: tuple[int, dict[str, Any]]) -> tuple[int, float, float, int]:
                idx, row = pair
                drop, score = causal_check_rank_key(row)
                r_hid = float(row["hidden"]) if _is_finite_number(row.get("hidden")) else None
                mm = 0
                if t_pres_f is not None and math.isfinite(score):
                    sc_ok = abs(score - t_pres_f) <= 1e-6
                    if t_hid_f is not None:
                        if sc_ok and r_hid is not None and abs(r_hid - t_hid_f) <= 1e-6:
                            mm = 2
                    elif t_drop_f is not None:
                        if sc_ok and math.isfinite(drop) and abs(drop - t_drop_f) <= 1e-4:
                            mm = 2
                        elif sc_ok:
                            mm = 1
                    elif sc_ok:
                        mm = 1
                return (mm, drop, score, -idx)

            return max(same_box_matches, key=_match_rank)[1]
        winner = select_winning_check(
            checks,
            box,
            presence=result.get("presence"),
            hidden=result.get("hidden"),
            causal_drop=result.get("causal_drop"),
        )
        if winner is not None:
            return winner
    if matches:
        return matches[0]
    accepted = [c for c in checks if c.get("accepted")]
    if accepted:
        return max(
            accepted,
            key=lambda c: (1 if c.get("winner") is True else 0, *causal_check_rank_key(c)),
        )
    return checks[0] if checks else None


def normalize_evidence(
    result: Mapping[str, Any],
    *,
    board_sha256: str | None = None,
    as_of: datetime | None = None,
    offline: bool | None = None,
) -> dict[str, Any]:
    """Return a typed, loss-free epistemic evidence summary for any solver result."""
    if not isinstance(result, Mapping):
        raise TypeError("Expected a solver result mapping")

    epi = classify_epistemic_status(result, offline=offline)
    truncated = is_truncated(result)
    stop_reason = result.get("stop_reason")
    if stop_reason is None and truncated:
        categories = result.get("categories") or []
        for cat in categories:
            if isinstance(cat, Mapping) and cat.get("stop_reason"):
                stop_reason = cat["stop_reason"]
                break

    is_rank_res = _is_rank_decision(result)
    raw_matches = [
        _normalize_match_row(r, is_rank=is_rank_res)
        for r in (result.get("matches") or [])
        if isinstance(r, Mapping)
    ]
    raw_checks = [
        _normalize_check_row(r, is_rank=is_rank_res)
        for r in (result.get("checks") or [])
        if isinstance(r, Mapping)
    ]

    metrics_raw = result.get("metrics")
    metrics_map = metrics_raw if isinstance(metrics_raw, Mapping) else {}
    in_tok = metrics_map.get("input_tokens")
    if in_tok is None:
        in_tok = _infer_input_tokens_from_calls(result)
    cost_usd = resolve_cost_usd(result, as_of=as_of)

    metrics = {
        "requests": metrics_map.get("requests"),
        "retries": metrics_map.get("retries"),
        "input_tokens": in_tok,
        "upload_bytes": metrics_map.get("upload_bytes"),
        "waves": (
            metrics_map.get("waves")
            if metrics_map.get("waves") is not None
            else result.get("waves")
        ),
        "cost_usd": cost_usd,
    }

    primary = _primary_audit_source(result, raw_matches, raw_checks)

    def _lift(key: str) -> Any:
        if key in result and result[key] is not None:
            return result[key]
        if primary is not None and key in primary:
            return primary[key]
        return None

    relocations_raw = _lift("relocations")
    relocations = _norm_relocations(relocations_raw) if relocations_raw is not None else []
    rejection_raw = _lift("rejection_reasons")
    rejection_reasons = (
        [str(r) for r in rejection_raw]
        if isinstance(rejection_raw, (list, tuple))
        else ([] if rejection_raw is None else [str(rejection_raw)])
    )

    box = _norm_box(result.get("box_xywh"))
    center = _norm_xy(result.get("center_xy"))
    verified = epi == "verified"
    verified_box = box if verified else None
    verified_matches = raw_matches if epi in ("verified", "partial") else []

    size_wh_raw = result.get("size_wh")
    size_wh = (
        [int(size_wh_raw[0]), int(size_wh_raw[1])]
        if isinstance(size_wh_raw, (list, tuple))
        and len(size_wh_raw) == 2
        and all(_is_finite_number(v) for v in size_wh_raw)
        else None
    )

    lifted_match_kind = _lift("match_kind")
    if is_rank_res and str(lifted_match_kind or "").strip().lower() not in _RANK_MATCH_KINDS:
        lifted_match_kind = "rank"
    strip_top_causal = (
        is_rank_res or str(lifted_match_kind or "").strip().lower() in _RANK_MATCH_KINDS
    )

    return {
        "mode": result.get("mode"),
        "requested_mode": result.get("requested_mode"),
        "status": result.get("status"),
        "epistemic_status": epi,
        "verified": verified,
        "decision": result.get("decision"),
        "model": result.get("model"),
        "size_wh": size_wh,
        "board_sha256": board_sha256 or result.get("board_sha256"),
        "box_xywh": box,
        "verified_box_xywh": verified_box,
        "center_xy": center,
        "matches": raw_matches,
        "verified_matches": verified_matches,
        "checks": raw_checks,
        "find_query": result.get("find_query"),
        "find_all": bool(result.get("find_all", False)),
        "match_count": result.get("match_count"),
        "total_count": result.get("total_count"),
        "category_counts": (
            dict(result["category_counts"])
            if isinstance(result.get("category_counts"), Mapping)
            else None
        ),
        "presence": result.get("presence"),
        "hidden": None if strip_top_causal else result.get("hidden"),
        "causal_drop": None if strip_top_causal else result.get("causal_drop"),
        "comparative": normalize_comparative(result.get("comparative")),
        "truncated": truncated,
        "stop_reason": stop_reason,
        "where": result.get("where"),
        "where_routing": normalize_where_routing(result.get("where_routing")),
        "context_mode": result.get("context_mode"),
        "eligible_count": result.get("eligible_count"),
        "verified_visual_count": result.get("verified_visual_count"),
        "match_kind": lifted_match_kind,
        "verification_method": _lift("verification_method"),
        "identity_choice": _lift("identity_choice"),
        "centered_identity_choice": _lift("centered_identity_choice"),
        "relocations": relocations,
        "rejection_reasons": rejection_reasons,
        "search_ms": result.get("search_ms"),
        "local_ms": result.get("local_ms"),
        "proposals": result.get("proposals"),
        "metrics": metrics,
        "cost_usd": cost_usd,
    }


@dataclass(frozen=True)
class VerificationRecord:
    """Immutable typed view of a normalized solver verification outcome."""

    mode: str | None
    requested_mode: str | None
    status: str | None
    epistemic_status: str
    verified: bool
    decision: str | None
    model: str | None
    box_xywh: tuple[int, int, int, int] | None
    verified_box_xywh: tuple[int, int, int, int] | None
    matches: tuple[dict[str, Any], ...]
    comparative: dict[str, Any] | None
    truncated: bool
    stop_reason: str | None
    where_routing: dict[str, Any] | None
    centered_identity_choice: str | None
    relocations: tuple[dict[str, Any], ...]
    rejection_reasons: tuple[str, ...]
    cost_usd: float | None
    board_sha256: str | None
    raw_summary: dict[str, Any]

    @classmethod
    def from_result(
        cls,
        result: Mapping[str, Any],
        *,
        board_sha256: str | None = None,
        as_of: datetime | None = None,
        offline: bool | None = None,
    ) -> VerificationRecord:
        summary = normalize_evidence(
            result,
            board_sha256=board_sha256,
            as_of=as_of,
            offline=offline,
        )
        box = summary["box_xywh"]
        vbox = summary["verified_box_xywh"]
        return cls(
            mode=summary["mode"],
            requested_mode=summary["requested_mode"],
            status=summary["status"],
            epistemic_status=summary["epistemic_status"],
            verified=summary["verified"],
            decision=summary["decision"],
            model=summary["model"],
            box_xywh=tuple(box) if box is not None else None,  # type: ignore[arg-type]
            verified_box_xywh=tuple(vbox) if vbox is not None else None,  # type: ignore[arg-type]
            matches=tuple(summary["matches"]),
            comparative=summary["comparative"],
            truncated=summary["truncated"],
            stop_reason=summary["stop_reason"],
            where_routing=summary["where_routing"],
            centered_identity_choice=summary["centered_identity_choice"],
            relocations=tuple(summary["relocations"]),
            rejection_reasons=tuple(summary["rejection_reasons"]),
            cost_usd=summary["cost_usd"],
            board_sha256=summary["board_sha256"],
            raw_summary=summary,
        )

    def to_dict(self) -> dict[str, Any]:
        return dict(self.raw_summary)
