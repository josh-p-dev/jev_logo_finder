"""Serialization, epistemic classification, and metrics codec for Studio hunts."""

from __future__ import annotations

import base64
import json
import mimetypes
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from jev_finder import jev
from jev_finder.imaging import decode_image_bytes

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
    """Map any solver result into one of 6 honest canonical epistemic states."""
    status = str(result.get("status") or "").strip().lower()
    decision = str(result.get("decision") or "").strip().lower()
    has_hit = bool(result.get("box_xywh") or result.get("matches"))
    if offline or status == "proposal":
        return "proposal" if has_hit else "abstained"
    if status in ("error", "cancelled") or decision == "cancelled":
        return "failed"
    if bool(result.get("truncated")):
        return "incomplete"
    if decision in ("ambiguous_rank", "ambiguous_match"):
        return "ambiguous"
    if status == "found" and has_hit:
        return "verified_match"
    return "abstained"


def enrich_metrics(
    metrics: dict[str, Any] | None,
    *,
    model: str | None = None,
) -> dict[str, Any]:
    """Return canonical metrics dict with requests, input_tokens, and model-aware cost_usd.

    Preserves explicit archived `cost_usd` values; otherwise delegates to
    `jev.estimate_cost_usd(input_tokens, model=model)` so archived `jev-1.14.0`
    receipts keep their historical `$0.042/1M` rate (e.g. `$0.119531` on
    `toys_batch.json`) while live `jev-1.16.0` runs use the live promo pricing.
    """
    m = dict(metrics) if isinstance(metrics, dict) else {}
    reqs = int(m.get("requests") or 0)
    toks = int(m.get("input_tokens") or 0)
    if m.get("cost_usd") is not None:
        cost = float(m["cost_usd"])
    else:
        estimated = jev.estimate_cost_usd(toks, model=model or jev.MODEL)
        cost = round(float(estimated or 0.0), 6)
    m["requests"] = reqs
    m["input_tokens"] = toks
    m["cost_usd"] = cost
    return m


def lookup_hidden_from_checks(
    box: list[int],
    checks: list[Any],
    *,
    score: float,
    causal_drop: float | None,
) -> float:
    """Recover real causal `hidden` score from checks when omitted on a match entry."""
    for ck in checks:
        if not isinstance(ck, dict):
            continue
        cbox = ck.get("estimate") or ck.get("box_xywh")
        if (
            isinstance(cbox, (list, tuple))
            and len(cbox) == 4
            and [int(v) for v in cbox] == box
            and ck.get("hidden") is not None
        ):
            return float(ck["hidden"])
    accepted = [ck for ck in checks if isinstance(ck, dict) and ck.get("accepted") and ck.get("hidden") is not None]
    if accepted:
        return float(accepted[0]["hidden"])
    if causal_drop is not None:
        return max(0.0, round(score - float(causal_drop), 4))
    return 0.0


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
    box = list(result.get("box_xywh") or [])
    rank = result.get("selected_rank")
    rows = [
        row
        for row in result.get("screen") or []
        if isinstance(row, dict)
        and isinstance(row.get("box_xywh"), (list, tuple))
        and len(row["box_xywh"]) == 4
    ]

    def order(row: dict[str, Any]) -> tuple[bool, Any]:
        selected = list(row["box_xywh"]) == box and (rank is None or row.get("rank") == rank)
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
            "score": float(sc.get("score", 0.0)),
            "accepted": accepted,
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
                sc = float(m.get("score", 0.0))
                raw_drop = m.get("causal_drop")
                if m.get("hidden") is not None:
                    hi = float(m["hidden"])
                else:
                    hi = lookup_hidden_from_checks(
                        box_i,
                        checks if isinstance(checks, list) else [],
                        score=sc,
                        causal_drop=float(raw_drop) if raw_drop is not None else None,
                    )
                drop = float(raw_drop) if raw_drop is not None else round(sc - hi, 4)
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
                if m.get("match_kind"):
                    entry["match_kind"] = str(m["match_kind"])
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
        check_list = checks if isinstance(checks, list) else []
        screen_list = logo_screen(result)
        pool = check_list or screen_list
        accepted = [c for c in check_list if isinstance(c, dict) and c.get("accepted")]
        top = next(
            (c for c in accepted if list(c.get("estimate") or c.get("box_xywh") or []) == box_i),
            accepted[0] if accepted else pool[0] if pool else {},
        )
        sc = float(result.get("presence", top.get("score", 0.90) if isinstance(top, dict) else 0.90))
        single: dict[str, Any] = {
            "box_xywh": box_i,
            "center_xy": [bx + bw // 2, by + bh // 2],
            "score": sc,
            "category": str(default_category or ""),
            "category_index": int(default_category_index),
            "category_rank": 1,
        }
        if not check_list and screen_list:
            single["match_kind"] = "logo_rank"
            if isinstance(top, dict):
                if "score" in top and "rank" in top:
                    single["score"] = float(top["score"])
                    single["rank"] = int(top["rank"])
                if "stroke_distance" in top:
                    single["stroke_distance"] = float(top["stroke_distance"])
                for opt_k in ("eligible_score", "visual_context_score", "position_score", "position"):
                    if top.get(opt_k) is not None:
                        single[opt_k] = top[opt_k]
            runner_scores = [
                float(s.get("score", 0.0)) for s in screen_list if list(s["box_xywh"]) != box_i
            ]
            if runner_scores:
                single["runner_up"] = round(max(runner_scores), 4)
        else:
            raw_drop = result.get("causal_drop", top.get("causal_drop") if isinstance(top, dict) else None)
            if result.get("hidden") is not None:
                hi = float(result["hidden"])
            elif isinstance(top, dict) and top.get("hidden") is not None:
                hi = float(top["hidden"])
            else:
                hi = lookup_hidden_from_checks(
                    box_i,
                    check_list,
                    score=sc,
                    causal_drop=float(raw_drop) if raw_drop is not None else None,
                )
            single["hidden"] = hi
            single["causal_drop"] = float(raw_drop) if raw_drop is not None else round(sc - hi, 4)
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
                "peak_visible": float(cat.get("peak_visible", max((m["score"] for m in cat_matches), default=0.0))),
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
        "peak_visible": float(result.get("peak_visible", max((m["score"] for m in matches), default=0.0))),
        "matches": matches,
    }
    if result.get("truncated") is not None:
        cat_entry["truncated"] = bool(result["truncated"])
    if result.get("stop_reason") is not None:
        cat_entry["stop_reason"] = str(result["stop_reason"])
    return [cat_entry], matches, {cat_name: len(matches)}
