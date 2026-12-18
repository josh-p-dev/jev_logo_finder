"""Serialization, epistemic classification, and metrics codec for Studio hunts."""

from __future__ import annotations

import base64
import json
import mimetypes
import re
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from jev_finder import jev
from jev_finder.evidence import (
    EPISTEMIC_STATUSES,
    classify_epistemic_status,
    normalize_epistemic_status,
)
from jev_finder.imaging import decode_image_bytes

__all__ = [
    "EPISTEMIC_STATUSES",
    "classify_epistemic_status",
    "decode_data_url",
    "decode_data_url_bytes",
    "decode_image_bgr",
    "enrich_metrics",
    "epistemic_status",
    "extract_result_evidence",
    "logo_rank_check_events",
    "logo_screen",
    "lookup_hidden_from_checks",
    "match_audit",
    "normalize_categories_and_matches",
    "normalize_epistemic_status",
    "normalize_matches",
    "sanitize_hunt_event",
    "scrub_error_message",
    "scrub_secret",
]

_WIN_PATH_RE = re.compile(r"[A-Za-z]:\\[^\s'\"<>|]+")
_POSIX_PATH_RE = re.compile(
    r"(?:/(?:Users|home|tmp|var|etc|opt|srv|private|Volumes|mnt|root|proc)/[^\s'\"<>|]+)"
)
_TRACEBACK_FILE_RE = re.compile(r'File\s+"[^"]+",\s+line\s+\d+')

_AUDIT_FIELDS: tuple[tuple[str, Any], ...] = (
    ("identity_choice", str),
    ("centered_identity_choice", str),
    ("identity_exact_prob", float),
    ("identity_score", float),
    ("identity_score_mad_conf", float),
    ("identity_subject", float),
    ("identity_literal", float),
    ("identity_pattern", float),
    ("identity_passed", bool),
    ("causal_passed", bool),
    ("rejection_reasons", list),
    ("verification_method", str),
    ("relocations", list),
    ("rank", int),
    ("stroke_distance", float),
    ("eligible_score", float),
    ("visual_context_score", float),
    ("position_score", float),
    ("position", str),
)

_COMPARATIVE_KEYS = (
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


def decode_image_bgr(raw: bytes, *, suffix: str = "") -> np.ndarray:
    """Use the same alpha-aware and EXIF-aware decoder as file-based searches."""
    try:
        return decode_image_bytes(raw, suffix=suffix)
    except Exception as exc:
        raise ValueError("Could not decode uploaded image.") from exc


def decode_data_url_bytes(data_url: str, fallback_ext: str = ".jpg") -> tuple[bytes, str, str]:
    """Decode a browser FileReader data URL into `(raw_bytes, ext, content_type)`."""
    header, b64 = data_url.split(",", 1) if "," in data_url else ("", data_url)
    ext = fallback_ext
    ctype = "image/jpeg"
    if "image/png" in header:
        ext = ".png"
        ctype = "image/png"
    elif "image/jpeg" in header or "image/jpg" in header:
        ext = ".jpg"
        ctype = "image/jpeg"
    elif "image/webp" in header:
        ext = ".webp"
        ctype = "image/webp"
    elif "image/gif" in header:
        ext = ".gif"
        ctype = "image/gif"
    else:
        guessed = mimetypes.guess_type(f"upload{ext}")[0]
        if guessed:
            ctype = guessed
    try:
        raw = base64.b64decode(b64, validate=False)
    except (ValueError, TypeError) as exc:
        raise ValueError("Uploaded image payload is not valid base64.") from exc
    if not raw:
        raise ValueError("Uploaded image payload is empty.")
    return raw, ext, ctype


def decode_data_url(data_url: str, fallback_ext: str, dst_dir: Path, stem: str) -> Path:
    """Decode a browser FileReader data URL safely into a temp file."""
    raw, ext, _ = decode_data_url_bytes(data_url, fallback_ext)
    out = dst_dir / f"{stem}{ext}"
    out.write_bytes(raw)
    return out


def scrub_secret(text: str, secret: str) -> str:
    """Ensure API key material can never leak into SSE/JSON error responses."""
    if secret and len(secret) >= 4:
        return text.replace(secret, "[REDACTED]")
    return text


def scrub_error_message(
    exc: Exception,
    secret: str = "",
    *,
    fallback: str = "Search failed due to a local processing error.",
) -> str:
    """Return a clean user-facing error message with zero secrets, tracebacks, or host paths."""
    if isinstance(exc, json.JSONDecodeError):
        return "Invalid JSON request body."
    if isinstance(exc, cv2.error):
        return "Could not process image pixels."
    if isinstance(exc, ValueError):
        msg = scrub_secret(str(exc), secret)
        msg = _TRACEBACK_FILE_RE.sub("[internal]", msg)
        msg = _WIN_PATH_RE.sub("[path]", msg)
        msg = _POSIX_PATH_RE.sub("[path]", msg)
        msg = " ".join(msg.splitlines()).strip()
        if msg and len(msg) <= 240:
            return msg
        return "Invalid request parameters."
    if isinstance(exc, TypeError):
        return "Invalid request payload structure."
    return fallback


def _sanitize_value(value: Any, secret: str) -> Any:
    if isinstance(value, str):
        return scrub_secret(value, secret)
    if isinstance(value, dict):
        return sanitize_hunt_event(value, secret)
    if isinstance(value, list):
        return [_sanitize_value(item, secret) for item in value]
    if isinstance(value, tuple):
        return [_sanitize_value(item, secret) for item in value]
    return value


def sanitize_hunt_event(event: Mapping[str, Any], secret: str = "") -> dict[str, Any]:
    """Return a JSON-safe copy of a hunt event with zero secret fields or leaked key bytes."""
    out: dict[str, Any] = {}
    for k, v in event.items():
        lk = str(k).lower()
        if "key" in lk or "secret" in lk or "authorization" in lk:
            continue
        out[str(k)] = _sanitize_value(v, secret)
    return out


def epistemic_status(result: Mapping[str, Any], *, offline: bool = False) -> str:
    """Map any solver result into one of 6 canonical epistemic states via `jev_finder.evidence`."""
    return classify_epistemic_status(result, offline=True if offline else None)


def enrich_metrics(
    metrics: dict[str, Any] | None,
    *,
    model: str | None = None,
    as_of: datetime | None = None,
) -> dict[str, Any]:
    """Return canonical metrics dict with requests, input_tokens, and model-aware cost_usd.

    Preserves explicit archived `cost_usd` values and keeps unknown usage (`input_tokens`
    absent/None) as `cost_usd=None` instead of fabricating `$0.000000`.
    """
    m = dict(metrics) if isinstance(metrics, dict) else {}
    reqs = int(m.get("requests") or 0)
    raw_toks = m.get("input_tokens")
    toks: int | None = int(raw_toks) if raw_toks is not None else None
    cost: float | None
    if m.get("cost_usd") is not None:
        cost = float(m["cost_usd"])
    elif toks is not None:
        estimated = jev.estimate_cost_usd(toks, model=model or jev.MODEL, as_of=as_of)
        cost = round(float(estimated), 6) if estimated is not None else None
    else:
        cost = None
    m["requests"] = reqs
    m["input_tokens"] = toks
    m["cost_usd"] = cost
    return m


def _box_eq(raw: Any, target: list[int]) -> bool:
    return (
        isinstance(raw, (list, tuple))
        and len(raw) == 4
        and [int(v) for v in raw] == target
    )


def _check_rank_key(ck: Mapping[str, Any]) -> tuple[float, float]:
    """Match pyramid.search winner ordering: highest causal drop (score - hidden), then score."""
    raw_sc = ck.get("score")
    raw_hi = ck.get("hidden")
    raw_dr = ck.get("causal_drop")
    sc = float(raw_sc) if isinstance(raw_sc, (int, float)) and not isinstance(raw_sc, bool) else float("-inf")
    if isinstance(raw_dr, (int, float)) and not isinstance(raw_dr, bool):
        drop = float(raw_dr)
    elif (
        isinstance(raw_sc, (int, float))
        and not isinstance(raw_sc, bool)
        and isinstance(raw_hi, (int, float))
        and not isinstance(raw_hi, bool)
    ):
        drop = float(raw_sc) - float(raw_hi)
    else:
        drop = float("-inf")
    return (drop, sc)


def _find_matching_check(
    box: list[int],
    checks: list[Any],
    *,
    require_hidden: bool = False,
) -> dict[str, Any] | None:
    """Find the best non-rejected check matching `box`, prioritizing max-drop accepted estimates."""
    valid = [
        ck
        for ck in checks
        if isinstance(ck, dict)
        and ck.get("accepted") is not False
        and (not require_hidden or ck.get("hidden") is not None)
    ]
    tiers = (
        [ck for ck in valid if ck.get("accepted") is True and _box_eq(ck.get("estimate"), box)],
        [
            ck
            for ck in valid
            if ck.get("accepted") is True and ck.get("estimate") is None and _box_eq(ck.get("box_xywh"), box)
        ],
        [
            ck
            for ck in valid
            if ck.get("accepted") is True and _box_eq(ck.get("estimate") or ck.get("box_xywh"), box)
        ],
        [
            ck
            for ck in valid
            if ck.get("accepted") is None and _box_eq(ck.get("estimate") or ck.get("box_xywh"), box)
        ],
    )
    for group in tiers:
        if group:
            return max(group, key=_check_rank_key)
    return None


def lookup_hidden_from_checks(
    box: list[int],
    checks: list[Any],
    *,
    score: float | None,
    causal_drop: float | None,
) -> float | None:
    """Recover real causal `hidden` score from non-rejected box-matching checks, else None."""
    matched = _find_matching_check(box, checks, require_hidden=True)
    if matched is not None and matched.get("hidden") is not None:
        return float(matched["hidden"])
    if causal_drop is not None and score is not None:
        return max(0.0, round(float(score) - float(causal_drop), 4))
    return None


def match_audit(match: Mapping[str, Any], check: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Keep verification method and full PR #112/#126 audit evidence together for playback."""
    audit: dict[str, Any] = {}
    for key, cast in _AUDIT_FIELDS:
        value = match.get(key)
        if value is None and check is not None:
            value = check.get(key)
        if value is not None:
            audit[key] = cast(value)
    return audit


def logo_screen(result: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Show the verified crop first, then Jev rank, without changing proposal order on disk."""
    raw_box = result.get("box_xywh")
    box = (
        [int(v) for v in raw_box]
        if isinstance(raw_box, (list, tuple)) and len(raw_box) == 4
        else []
    )
    rank = result.get("selected_rank")
    rows = [
        row
        for row in result.get("screen") or []
        if isinstance(row, dict)
        and isinstance(row.get("box_xywh"), (list, tuple))
        and len(row["box_xywh"]) == 4
    ]

    def order(row: dict[str, Any]) -> tuple[bool, Any]:
        selected = [int(v) for v in row["box_xywh"]] == box and (rank is None or row.get("rank") == rank)
        return (not selected, row.get("rank", 0))

    return sorted(rows, key=order)


def logo_rank_check_events(
    result: Mapping[str, Any],
    *,
    logo_query: str,
    matched_box: list[int] | None,
) -> list[dict[str, Any]]:
    """Build honest Rank/Auto check events with real stroke, where, and comparative metadata."""
    max_dist = result.get("max_distance")
    elig_thr = float(result.get("eligible_threshold", 0.5))
    decision = str(result.get("decision") or "")
    events: list[dict[str, Any]] = []
    for idx, sc in enumerate(logo_screen(result)[:4]):
        sc_box = [int(v) for v in sc["box_xywh"]]
        accepted = idx == 0 and matched_box is not None and sc_box == matched_box
        ev: dict[str, Any] = {
            "type": "causal_check",
            "wave": 3,
            "index": idx,
            "category": logo_query,
            "category_index": 0,
            "region_xywh": sc_box,
            "box_xywh": sc_box,
            "score": float(sc["score"]) if sc.get("score") is not None else None,
            "hidden": None,
            "causal_drop": None,
            "accepted": accepted,
            "match_kind": "rank",
            "verification_method": "logo_rank",
        }
        for key in (
            "rank",
            "stroke_distance",
            "eligible_score",
            "visual_context_score",
            "position_score",
            "position",
        ):
            if sc.get(key) is not None:
                ev[key] = sc[key]
        if max_dist is not None:
            ev["max_distance"] = float(max_dist)
        if not accepted:
            reasons: list[str] = []
            stroke_val = sc.get("stroke_distance")
            if stroke_val is not None and max_dist is not None and float(stroke_val) > float(max_dist):
                reasons.append("stroke_distance")
            elig_val = sc.get("eligible_score")
            if elig_val is not None and float(elig_val) <= elig_thr:
                reasons.append("where_filter")
            if decision == "comparative_veto":
                reasons.append("comparative_veto")
            elif decision == "ambiguous_rank":
                reasons.append("ambiguous_rank")
            if reasons:
                ev["rejection_reasons"] = reasons
        events.append(ev)
    return events


def extract_result_evidence(result: Mapping[str, Any]) -> dict[str, Any]:
    """Extract top-level PR #112/#126 evidence fields cleanly for SSE events and saved runs."""
    out: dict[str, Any] = {}
    if result.get("model"):
        out["model"] = str(result["model"])
    if result.get("truncated") is not None:
        out["truncated"] = bool(result["truncated"])
    if result.get("stop_reason") is not None:
        out["stop_reason"] = str(result["stop_reason"])
    if result.get("where"):
        out["where"] = str(result["where"])
    where_routing = result.get("where_routing")
    if isinstance(where_routing, Mapping):
        out["where_routing"] = {
            "needs_visual": where_routing.get("needs_visual"),
            "needs_position": where_routing.get("needs_position"),
            "active_gates": list(where_routing.get("active_gates") or []),
        }
    comp = result.get("comparative")
    if isinstance(comp, Mapping):
        out["comparative"] = {k: comp[k] for k in _COMPARATIVE_KEYS if k in comp}
    if result.get("max_distance") is not None:
        out["max_distance"] = float(result["max_distance"])
    if result.get("selected_rank") is not None:
        out["selected_rank"] = int(result["selected_rank"])
    if result.get("eligible_count") is not None:
        out["eligible_count"] = int(result["eligible_count"])
    if result.get("verified_visual_count") is not None:
        out["verified_visual_count"] = int(result["verified_visual_count"])
    if result.get("rejection_reasons") is not None:
        out["rejection_reasons"] = list(result["rejection_reasons"])
    return out


def normalize_matches(
    result: dict[str, Any],
    *,
    default_category: str | None = None,
    default_category_index: int = 0,
) -> list[dict[str, Any]]:
    """Normalize single-target, multi-target (`--all`), or multi-category result dicts."""
    checks = result.get("checks") or []
    check_list = checks if isinstance(checks, list) else []
    res_mode = str(result.get("mode") or "").strip().lower()
    req_mode = str(result.get("requested_mode") or "").strip().lower()
    res_status = str(result.get("status") or "").strip().lower()
    res_decision = str(result.get("decision") or "").strip().lower()
    res_verif = str(result.get("verification_method") or "").strip().lower()
    rank_decisions = (
        "verified_rank",
        "verified_comparative",
        "clear_pair",
        "ambiguous_rank",
        "comparative_veto",
    )
    res_is_rank = (
        res_mode == "rank"
        or res_verif == "logo_rank"
        or res_decision in rank_decisions
        or (not check_list and req_mode == "rank")
    )
    res_is_proposal = res_mode == "offline" or res_status == "proposal"
    raw_matches = result.get("matches")
    if isinstance(raw_matches, list) and raw_matches:
        out: list[dict[str, Any]] = []
        for idx, m in enumerate(raw_matches, start=1):
            if not isinstance(m, dict):
                continue
            box = m.get("box_xywh") or m.get("estimate")
            if isinstance(box, (list, tuple)) and len(box) == 4:
                bx, by, bw, bh = (int(v) for v in box)
                box_i = [bx, by, bw, bh]
                raw_sc = m.get("score")
                sc = float(raw_sc) if raw_sc is not None else None
                raw_drop = m.get("causal_drop")
                raw_hidden = m.get("hidden")
                raw_kind = str(m.get("match_kind") or result.get("match_kind") or "").strip().lower()
                raw_m_verif = str(m.get("verification_method") or res_verif or "").strip().lower()
                is_rank_entry = raw_kind in ("rank", "logo_rank") or raw_m_verif == "logo_rank" or res_is_rank
                is_proposal_entry = raw_kind in ("proposal", "offline_proposal") or res_is_proposal
                if is_rank_entry:
                    hi: float | None = None
                    drop: float | None = None
                elif is_proposal_entry:
                    hi = None
                    drop = None
                else:
                    if raw_hidden is not None:
                        hi = float(raw_hidden)
                    else:
                        hi = lookup_hidden_from_checks(
                            box_i,
                            check_list,
                            score=sc,
                            causal_drop=float(raw_drop) if raw_drop is not None else None,
                        )
                    if raw_drop is not None:
                        drop = float(raw_drop)
                    elif sc is not None and hi is not None:
                        drop = round(sc - hi, 4)
                    else:
                        drop = None
                entry: dict[str, Any] = {
                    "box_xywh": box_i,
                    "center_xy": [bx + bw // 2, by + bh // 2],
                    "score": sc,
                    "hidden": hi,
                    "causal_drop": drop,
                    "category": str(m.get("category") or default_category or ""),
                    "category_index": int(m.get("category_index", default_category_index)),
                    "category_rank": int(m.get("category_rank", idx)),
                }
                if m.get("support") is not None:
                    entry["support"] = int(m["support"])
                if is_rank_entry:
                    entry["match_kind"] = raw_kind if raw_kind in ("rank", "logo_rank") else "rank"
                elif m.get("match_kind"):
                    entry["match_kind"] = str(m["match_kind"])
                elif is_proposal_entry:
                    entry["match_kind"] = raw_kind if raw_kind in ("proposal", "offline_proposal") else "proposal"
                elif hi is not None and drop is not None:
                    entry["match_kind"] = "causal"
                entry.update(match_audit(m))
                if isinstance(m.get("tight_box"), (list, tuple)) and len(m["tight_box"]) == 4:
                    entry["tight_box"] = [int(v) for v in m["tight_box"]]
                out.append(entry)
        if out:
            return out

    box = result.get("box_xywh")
    if isinstance(box, (list, tuple)) and len(box) == 4:
        bx, by, bw, bh = (int(v) for v in box)
        box_i = [bx, by, bw, bh]
        screen_list = logo_screen(result)
        box_matched_check = _find_matching_check(box_i, check_list)
        screen_top = next(
            (
                s
                for s in screen_list
                if isinstance(s.get("box_xywh"), (list, tuple))
                and len(s["box_xywh"]) == 4
                and [int(v) for v in s["box_xywh"]] == box_i
            ),
            None,
        )
        top: dict[str, Any] | None = box_matched_check if box_matched_check is not None else screen_top
        raw_sc = result.get("presence")
        if raw_sc is None:
            raw_sc = result.get("score")
        if raw_sc is None and isinstance(top, dict):
            raw_sc = top.get("score")
        sc = float(raw_sc) if raw_sc is not None else None
        is_proposal_res = res_is_proposal
        is_rank_res = (not check_list and bool(screen_list)) or res_is_rank
        single: dict[str, Any] = {
            "box_xywh": box_i,
            "center_xy": [bx + bw // 2, by + bh // 2],
            "score": sc,
            "hidden": None,
            "causal_drop": None,
            "category": str(default_category or ""),
            "category_index": int(default_category_index),
            "category_rank": 1,
        }
        if is_proposal_res:
            single["match_kind"] = str(result.get("match_kind") or "proposal")
        elif is_rank_res:
            single["match_kind"] = "logo_rank" if screen_list else "rank"
            if isinstance(screen_top, dict):
                if screen_top.get("score") is not None and "rank" in screen_top:
                    single["score"] = float(screen_top["score"])
                    single["rank"] = int(screen_top["rank"])
                if screen_top.get("stroke_distance") is not None:
                    single["stroke_distance"] = float(screen_top["stroke_distance"])
                for opt_k in ("eligible_score", "visual_context_score", "position_score", "position"):
                    if screen_top.get(opt_k) is not None:
                        single[opt_k] = screen_top[opt_k]
            runner_scores = [
                float(s["score"])
                for s in screen_list
                if isinstance(s.get("box_xywh"), (list, tuple))
                and len(s["box_xywh"]) == 4
                and [int(v) for v in s["box_xywh"]] != box_i
                and s.get("score") is not None
            ]
            if runner_scores:
                single["runner_up"] = round(max(runner_scores), 4)
        else:
            raw_drop = result.get(
                "causal_drop",
                box_matched_check.get("causal_drop") if isinstance(box_matched_check, dict) else None,
            )
            if result.get("hidden") is not None:
                hi = float(result["hidden"])
            elif isinstance(box_matched_check, dict) and box_matched_check.get("hidden") is not None:
                hi = float(box_matched_check["hidden"])
            else:
                hi = lookup_hidden_from_checks(
                    box_i,
                    check_list,
                    score=sc,
                    causal_drop=float(raw_drop) if raw_drop is not None else None,
                )
            if raw_drop is not None:
                drop = float(raw_drop)
            elif sc is not None and hi is not None:
                drop = round(sc - hi, 4)
            else:
                drop = None
            single["hidden"] = hi
            single["causal_drop"] = drop
            if result.get("match_kind"):
                single["match_kind"] = str(result["match_kind"])
            elif hi is not None and drop is not None:
                single["match_kind"] = "causal"
        single.update(match_audit(result, top if isinstance(top, dict) else None))
        return [single]
    return []


def normalize_categories_and_matches(
    result: dict[str, Any],
    queries: list[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    """Build canonical `(categories, flattened_matches, category_counts)` for any search result."""
    raw_cats = result.get("categories")
    if isinstance(raw_cats, list) and raw_cats:
        categories: list[dict[str, Any]] = []
        flat_matches: list[dict[str, Any]] = []
        counts: dict[str, int] = {}
        for idx, cat in enumerate(raw_cats):
            if not isinstance(cat, dict):
                continue
            q = str(cat.get("query") or (queries[idx] if idx < len(queries) else f"category {idx + 1}"))
            cat_idx = int(cat.get("index", idx))
            cat_matches = normalize_matches(cat, default_category=q, default_category_index=cat_idx)
            for rank, m in enumerate(cat_matches, start=1):
                m["category"] = q
                m["category_index"] = cat_idx
                m["category_rank"] = rank
            cat_entry: dict[str, Any] = {
                "index": cat_idx,
                "query": q,
                "status": "found" if cat_matches else "uncertain",
                "decision": str(cat.get("decision") or ("causal_verified" if cat_matches else "no_verified_match")),
                "count": len(cat_matches),
                "peak_visible": float(
                    cat.get(
                        "peak_visible",
                        max((float(m["score"]) for m in cat_matches if m.get("score") is not None), default=0.0),
                    )
                ),
                "matches": cat_matches,
            }
            if cat.get("truncated") is not None:
                cat_entry["truncated"] = bool(cat["truncated"])
            if cat.get("stop_reason") is not None:
                cat_entry["stop_reason"] = str(cat["stop_reason"])
            categories.append(cat_entry)
            counts[q] = len(cat_matches)
            flat_matches.extend(cat_matches)
        if categories:
            return categories, flat_matches, counts

    cat_name = queries[0] if queries else str(result.get("query") or "matches")
    matches = normalize_matches(result, default_category=cat_name, default_category_index=0)
    for rank, m in enumerate(matches, start=1):
        m["category"] = m.get("category") or cat_name
        m["category_index"] = int(m.get("category_index", 0))
        m["category_rank"] = rank
    cat_entry = {
        "index": 0,
        "query": cat_name,
        "status": "found" if matches else "uncertain",
        "decision": str(result.get("decision") or ("causal_verified" if matches else "no_verified_match")),
        "count": len(matches),
        "peak_visible": float(
            result.get(
                "peak_visible",
                max((float(m["score"]) for m in matches if m.get("score") is not None), default=0.0),
            )
        ),
        "matches": matches,
    }
    if result.get("truncated") is not None:
        cat_entry["truncated"] = bool(result["truncated"])
    if result.get("stop_reason") is not None:
        cat_entry["stop_reason"] = str(result["stop_reason"])
    return [cat_entry], matches, {cat_name: len(matches)}
