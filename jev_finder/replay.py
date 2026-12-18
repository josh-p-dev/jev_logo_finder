"""Generate a portable replay from a recorded Jev search. No key or server needed."""

import argparse
import base64
import hashlib
import json
import math
from pathlib import Path

import cv2 as cv
import numpy as np

from jev_finder import jev
from jev_finder.evidence import (
    classify_epistemic_status,
    compute_board_sha256,
    copy_audit_fields,
    copy_screen_rank_fields,
    is_truncated,
    normalize_comparative,
    normalize_where_routing,
)
from jev_finder.imaging import read_image

SMALL_BOARD_MAX_SIDE = 2048
DEFAULT_MAX_OVERVIEW_SIDE = 3840
MIN_OVERVIEW_SIDE = 320
DEFAULT_OVERVIEW_JPEG_QUALITY = 90
MIN_OVERVIEW_JPEG_QUALITY = 90
DEFAULT_MAX_OVERVIEW_BYTES = 1_550_000  # ~2.07 MB base64 -> total replay strictly < 3.0 MB
DEFAULT_MAX_REF_BYTES = 180_000  # bound high-entropy references inside < 3.0 MB HTML budget
DEFAULT_MAX_REF_SIDE = 512
MIN_REF_SIDE = 64
MAX_REPLAY_HTML_BYTES = 2_950_000  # hard total HTML budget (< 3,000,000 bytes)
MAX_NATIVE_CROPS = 12
MAX_NATIVE_CROP_SIDE = 512


def _blank_png():
    return b64(cv.imencode(".png", np.zeros((1, 1, 3), dtype=np.uint8))[1])


def b64(data):
    return base64.b64encode(data).decode("ascii")


def _encode_picture(
    pixels,
    *,
    max_overview_side=DEFAULT_MAX_OVERVIEW_SIDE,
    overview_jpeg_quality=DEFAULT_OVERVIEW_JPEG_QUALITY,
    max_overview_bytes=DEFAULT_MAX_OVERVIEW_BYTES,
):
    """Encode board pixels as PNG (<=2048 px) or sharp <=max_overview_side baseline JPEG."""
    if type(max_overview_side) is not int or max_overview_side < 1:
        raise ValueError("max_overview_side must be a positive integer")
    if type(overview_jpeg_quality) is not int or not (1 <= overview_jpeg_quality <= 100):
        raise ValueError("overview_jpeg_quality must be an integer in 1..100")
    orig_h, orig_w = pixels.shape[:2]
    orig_dims = [int(orig_w), int(orig_h)]
    if max(orig_w, orig_h) <= SMALL_BOARD_MAX_SIDE:
        ok, encoded = cv.imencode(".png", pixels)
        if not ok:
            raise ValueError("Failed to encode PNG board overview")
        return b64(encoded), orig_dims, "image/png", orig_dims

    # Never drop JPEG overview quality below Q=90; adaptively scale dimensions instead.
    effective_quality = max(MIN_OVERVIEW_JPEG_QUALITY, overview_jpeg_quality)

    def _encode_jpeg_at(side_cap, quality):
        if max(orig_w, orig_h) > side_cap:
            scale = side_cap / max(orig_w, orig_h)
            ov_w = max(1, round(orig_w * scale))
            ov_h = max(1, round(orig_h * scale))
            overview = cv.resize(pixels, (ov_w, ov_h), interpolation=cv.INTER_AREA)
        else:
            ov_w, ov_h = orig_w, orig_h
            overview = pixels
        ok, buf = cv.imencode(
            ".jpg",
            overview,
            [
                cv.IMWRITE_JPEG_QUALITY,
                quality,
                cv.IMWRITE_JPEG_PROGRESSIVE,
                0,
            ],
        )
        if not ok:
            raise ValueError("Failed to encode JPEG board overview")
        return buf, [int(ov_w), int(ov_h)]

    side_cap = min(max_overview_side, max(orig_w, orig_h))
    encoded, ov_dims = _encode_jpeg_at(side_cap, effective_quality)
    if max_overview_bytes is not None and encoded.nbytes > max_overview_bytes:
        # High-entropy 8K scenes scale overview dimensions cleanly while holding Q>=90,
        # leaving headroom for native 1:1 lossless PNG crops within the <3.0 MB HTML budget.
        for _ in range(10):
            if encoded.nbytes <= max_overview_bytes or side_cap <= MIN_OVERVIEW_SIDE:
                break
            ratio = math.sqrt(max_overview_bytes / max(1, encoded.nbytes)) * 0.92
            next_side = max(
                MIN_OVERVIEW_SIDE,
                min(int(side_cap * 0.85), round(side_cap * ratio)),
            )
            if next_side >= side_cap:
                next_side = max(MIN_OVERVIEW_SIDE, side_cap - 128)
            cand_buf, cand_dims = _encode_jpeg_at(next_side, effective_quality)
            side_cap = next_side
            if cand_buf.nbytes < encoded.nbytes:
                encoded, ov_dims = cand_buf, cand_dims
    return b64(encoded), orig_dims, "image/jpeg", ov_dims


def _encode_reference(
    pixels,
    *,
    max_ref_bytes=DEFAULT_MAX_REF_BYTES,
    max_ref_side=DEFAULT_MAX_REF_SIDE,
    jpeg_quality=DEFAULT_OVERVIEW_JPEG_QUALITY,
):
    """Encode reference image as lossless PNG when compact, else Q>=90 baseline JPEG."""
    orig_h, orig_w = pixels.shape[:2]
    if max(orig_w, orig_h) <= SMALL_BOARD_MAX_SIDE:
        ok, png_buf = cv.imencode(".png", pixels, [cv.IMWRITE_PNG_COMPRESSION, 9])
        if ok and (max_ref_bytes is None or png_buf.nbytes <= max_ref_bytes):
            return b64(png_buf), "image/png"

    effective_quality = max(MIN_OVERVIEW_JPEG_QUALITY, jpeg_quality)

    def _encode_ref_jpeg(side_cap):
        if max(orig_w, orig_h) > side_cap:
            scale = side_cap / max(orig_w, orig_h)
            rw = max(1, round(orig_w * scale))
            rh = max(1, round(orig_h * scale))
            resized = cv.resize(pixels, (rw, rh), interpolation=cv.INTER_AREA)
        else:
            resized = pixels
        ok, buf = cv.imencode(
            ".jpg",
            resized,
            [
                cv.IMWRITE_JPEG_QUALITY,
                effective_quality,
                cv.IMWRITE_JPEG_PROGRESSIVE,
                0,
            ],
        )
        if not ok:
            raise ValueError("Failed to encode JPEG reference image")
        return buf

    side_cap = min(max_ref_side, max(orig_w, orig_h))
    encoded = _encode_ref_jpeg(side_cap)
    if max_ref_bytes is not None and encoded.nbytes > max_ref_bytes:
        for _ in range(10):
            if encoded.nbytes <= max_ref_bytes or side_cap <= MIN_REF_SIDE:
                break
            ratio = math.sqrt(max_ref_bytes / max(1, encoded.nbytes)) * 0.90
            next_side = max(
                MIN_REF_SIDE,
                min(int(side_cap * 0.85), round(side_cap * ratio)),
            )
            if next_side >= side_cap:
                next_side = max(MIN_REF_SIDE, side_cap - 32)
            cand_buf = _encode_ref_jpeg(next_side)
            side_cap = next_side
            if cand_buf.nbytes < encoded.nbytes:
                encoded = cand_buf
    return b64(encoded), "image/jpeg"


def picture(
    path,
    size=None,
    *,
    max_overview_side=DEFAULT_MAX_OVERVIEW_SIDE,
    overview_jpeg_quality=DEFAULT_OVERVIEW_JPEG_QUALITY,
):
    pixels = path if isinstance(path, np.ndarray) else read_image(path)
    if size != list(pixels.shape[1::-1]) and size is not None:
        raise ValueError("Board dimensions do not match the search record")
    # Embed decoded pixels without paths or EXIF metadata (lossless PNG for <=2048 px,
    # sharp baseline JPEG overview for >2048 px boards while preserving original size_wh).
    encoded, dims, _, _ = _encode_picture(
        pixels,
        max_overview_side=max_overview_side,
        overview_jpeg_quality=overview_jpeg_quality,
    )
    return encoded, dims


def _valid_box(box):
    return (
        isinstance(box, (list, tuple))
        and len(box) == 4
        and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in box)
        and box[2] > 0
        and box[3] > 0
    )


def _encode_crop_patch(pixels, bx, by, bw, bh, *, pad, min_side=64):
    orig_h, orig_w = pixels.shape[:2]
    crop_w = min(orig_w, MAX_NATIVE_CROP_SIDE, max(bw + 2 * pad, min_side))
    crop_h = min(orig_h, MAX_NATIVE_CROP_SIDE, max(bh + 2 * pad, min_side))
    cx = bx + bw / 2.0
    cy = by + bh / 2.0
    x0 = max(0, min(orig_w - crop_w, round(cx - crop_w / 2.0)))
    y0 = max(0, min(orig_h - crop_h, round(cy - crop_h / 2.0)))
    x1 = min(orig_w, x0 + crop_w)
    y1 = min(orig_h, y0 + crop_h)
    patch = pixels[y0:y1, x0:x1]
    if patch.size == 0:
        return None
    ok, encoded = cv.imencode(".png", patch, [cv.IMWRITE_PNG_COMPRESSION, 9])
    if not ok:
        return None
    uri = "data:image/png;base64," + b64(encoded)
    rect = [int(x0), int(y0), int(x1 - x0), int(y1 - y0)]
    return uri, rect


def _extract_native_crops(
    pixels,
    data,
    *,
    max_crops=MAX_NATIVE_CROPS,
    max_total_b64_bytes=None,
):
    """Extract prioritized native 1:1 lossless PNG crops within an optional byte budget."""
    orig_h, orig_w = pixels.shape[:2]
    targets = []
    if _valid_box(data.get("box_xywh")):
        targets.append(data["box_xywh"])
    for row in data.get("matches") or ():
        if _valid_box(row.get("box_xywh")):
            targets.append(row["box_xywh"])
    checks = data.get("checks") or ()
    for group in (
        (r for r in checks if r.get("accepted")),
        (r for r in checks if not r.get("accepted")),
    ):
        for row in group:
            focus = row.get("estimate") or row.get("proposal")
            if _valid_box(focus):
                targets.append(focus)
            if _valid_box(row.get("box_xywh")):
                targets.append(row["box_xywh"])
    for row in data.get("screen") or ():
        if _valid_box(row.get("box_xywh")):
            targets.append(row["box_xywh"])
    for row in data.get("candidates") or ():
        if _valid_box(row.get("box_xywh")):
            targets.append(row["box_xywh"])
    for row in data.get("regions") or ():
        if _valid_box(row.get("proposal")):
            targets.append(row["proposal"])

    crops = {}
    crop_boxes = {}
    recorded_rects = []
    used_bytes = 0
    for raw_box in targets:
        if len(crops) >= max_crops:
            break
        bx, by, bw, bh = (round(v) for v in raw_box)
        bx = max(0, min(orig_w - 1, bx))
        by = max(0, min(orig_h - 1, by))
        bw = max(1, min(orig_w - bx, bw))
        bh = max(1, min(orig_h - by, bh))

        # Skip if an already embedded 1:1 crop covers this target cleanly.
        if any(
            rx <= bx
            and ry <= by
            and rx + rw >= bx + bw
            and ry + rh >= by + bh
            for rx, ry, rw, rh in recorded_rects
        ):
            continue

        pad = max(16, round(max(bw, bh) * 0.45))
        encoded_crop = _encode_crop_patch(pixels, bx, by, bw, bh, pad=pad, min_side=64)
        if encoded_crop is None:
            continue
        uri, rect = encoded_crop
        entry_cost = len(uri) + 64

        if max_total_b64_bytes is not None and used_bytes + entry_cost > max_total_b64_bytes:
            # Try tighter 1:1 native padding around the target before dropping.
            fitted = False
            for tight_pad, tight_min in ((8, 32), (0, 1)):
                if tight_pad >= pad:
                    continue
                tight = _encode_crop_patch(
                    pixels, bx, by, bw, bh, pad=tight_pad, min_side=tight_min
                )
                if tight is None:
                    continue
                t_uri, t_rect = tight
                t_cost = len(t_uri) + 64
                if used_bytes + t_cost <= max_total_b64_bytes or not crops:
                    uri, rect, entry_cost = t_uri, t_rect, t_cost
                    if used_bytes + t_cost <= max_total_b64_bytes:
                        fitted = True
                        break
            if not fitted and crops:
                if max_total_b64_bytes - used_bytes < 4096:
                    break
                continue

        key = str(len(crops))
        crops[key] = uri
        crop_boxes[key] = rect
        recorded_rects.append(rect)
        used_bytes += entry_cost
    return crops, crop_boxes


def _remap_comparative_indices(comparative, index_map):
    """Remap comparative indices after sorting `screen` rows by rank."""
    for key in ("selected_index", "top_index"):
        val = comparative.get(key)
        if isinstance(val, int) and not isinstance(val, bool) and val in index_map:
            comparative[key] = index_map[val]
    finalists = comparative.get("finalist_indices")
    if isinstance(finalists, list):
        comparative["finalist_indices"] = [
            index_map.get(idx, idx)
            if isinstance(idx, int) and not isinstance(idx, bool)
            else idx
            for idx in finalists
        ]
    probs = comparative.get("candidate_probs")
    if isinstance(probs, dict):
        remapped = {}
        for k, v in probs.items():
            try:
                orig_idx = int(k)
            except (TypeError, ValueError):
                remapped[str(k)] = v
            else:
                remapped[str(index_map.get(orig_idx, orig_idx))] = v
        comparative["candidate_probs"] = remapped


def evidence(result, *, include_where=False):
    """Export only the geometry and measurements used in the replay."""
    if not isinstance(result, dict) or "box_xywh" not in result:
        raise ValueError("Choose one search result JSON, such as example/auto.json")
    fields = (
        "size_wh",
        "mode",
        "requested_mode",
        "decision",
        "model",
        "search_ms",
        "local_ms",
        "proposals",
        "status",
        "box_xywh",
        "center_xy",
        "presence",
        "hidden",
        "causal_drop",
        "find_all",
        "match_count",
        "total_count",
        "category_counts",
        "votes",
        "individual_presence",
    )
    data = {k: result.get(k) for k in fields}
    data["epistemic_status"] = classify_epistemic_status(result)
    truncated = is_truncated(result)
    stop_reason = result.get("stop_reason")
    if stop_reason is None and truncated:
        for cat in result.get("categories") or ():
            if isinstance(cat, dict) and cat.get("stop_reason"):
                stop_reason = cat["stop_reason"]
                break
    data["truncated"] = truncated
    data["stop_reason"] = stop_reason
    if "board_sha256" in result:
        raw_sha = result["board_sha256"]
        data["board_sha256"] = (
            raw_sha.strip().lower()
            if isinstance(raw_sha, str) and raw_sha.strip()
            else raw_sha
        )
    if result.get("match_kind") is not None:
        data["match_kind"] = str(result["match_kind"])
    res_mode_low = str(result.get("mode") or "").strip().lower()
    res_dec_low = str(result.get("decision") or "").strip().lower()
    res_mk_low = str(result.get("match_kind") or "").strip().lower()
    _non_causal_decisions = (
        "verified_rank",
        "verified_comparative",
        "ambiguous_rank",
        "comparative_veto",
        "clear_pair",
    )
    is_rank_res = (
        not res_dec_low.startswith("causal_")
        and (
            res_mode_low == "rank"
            or res_dec_low in _non_causal_decisions
            or res_mk_low in ("rank", "logo_rank")
        )
    )
    if is_rank_res:
        data["hidden"] = None
        data["causal_drop"] = None

    comp = normalize_comparative(result.get("comparative"))
    if comp is not None:
        data["comparative"] = comp

    where_routing = normalize_where_routing(result.get("where_routing"))
    if where_routing is not None:
        data["where_routing"] = where_routing
    for key in ("context_mode", "eligible_count", "verified_visual_count"):
        if key in result and result[key] is not None:
            data[key] = result[key]
    if include_where and result.get("where"):
        data["where"] = str(result["where"])

    if result.get("mode") == "find" and result.get("find_query"):
        data["find_query"] = str(result["find_query"])

    matches = []
    for row in result.get("matches") or []:
        item = {
            k: row.get(k)
            for k in (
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
        }
        copy_audit_fields(row, item)
        row_mk = str(item.get("match_kind") or "").strip().lower()
        if is_rank_res or row_mk in ("rank", "logo_rank"):
            item["hidden"] = None
            item["causal_drop"] = None
            item["match_kind"] = row_mk if row_mk in ("rank", "logo_rank") else "rank"
        matches.append(item)
    data["matches"] = matches

    categories = []
    for row in result.get("categories") or []:
        cat = {
            "index": row.get("index"),
            "query": row.get("query"),
            "status": row.get("status"),
            "decision": row.get("decision"),
            "count": row.get("count"),
            "peak_visible": row.get("peak_visible"),
        }
        if "truncated" in row:
            cat["truncated"] = bool(row["truncated"])
        if "stop_reason" in row:
            cat["stop_reason"] = row["stop_reason"]
        categories.append(cat)
    data["categories"] = categories

    first = result.get("fallback_from") or result
    data["fallback"] = first is not result
    first_mode_low = str(first.get("mode") or "").strip().lower()
    first_dec_low = str(first.get("decision") or "").strip().lower()
    first_is_rank = (
        not first_dec_low.startswith("causal_")
        and (first_mode_low == "rank" or first_dec_low in _non_causal_decisions)
    )
    for key in ("local_ms", "proposals", "votes", "individual_presence"):
        data[key] = first.get(key)
    for group in ("initial_pair", "screen", "candidates", "regions", "checks"):
        source = first if group in ("initial_pair", "screen", "candidates") else result
        rows = []
        for row in source.get(group) or []:
            item = {
                k: row.get(k)
                for k in (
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
            }
            if group == "checks":
                for extra in ("causal_passed", "geometry_passed", "support"):
                    if extra in row:
                        item[extra] = row[extra]
                if row.get("winner") is True:
                    item["winner"] = True
                copy_audit_fields(row, item)
                row_mk = str(item.get("match_kind") or "").strip().lower()
                if is_rank_res or row_mk in ("rank", "logo_rank"):
                    item["hidden"] = None
                    item["causal_drop"] = None
                    item["match_kind"] = row_mk if row_mk in ("rank", "logo_rank") else "rank"
            elif group in ("screen", "initial_pair"):
                row_mk = str(row.get("match_kind") or "").strip().lower()
                if row_mk:
                    item["match_kind"] = row["match_kind"]
                if is_rank_res or first_is_rank or row_mk in ("rank", "logo_rank"):
                    item["hidden"] = None
                    item["causal_drop"] = None
                    item["match_kind"] = row_mk if row_mk in ("rank", "logo_rank") else "rank"
            elif "match_kind" in row and row["match_kind"] is not None:
                item["match_kind"] = row["match_kind"]
            rows.append(item)
        data[group] = rows

    if data["mode"] == "rank":
        for key in ("shortlist_size", "max_distance", "selected_rank"):
            data[key] = result.get(key)
        recorded_screen = first.get("screen") or []
        for row, recorded in zip(data["screen"], recorded_screen, strict=True):
            copy_screen_rank_fields(recorded, row)
        if data["screen"] and all(
            isinstance(row.get("rank"), (int, float))
            and not isinstance(row.get("rank"), bool)
            for row in data["screen"]
        ):
            indexed = list(enumerate(data["screen"]))
            indexed.sort(key=lambda pair: pair[1]["rank"])
            data["screen"] = [row for _, row in indexed]
            index_map = {
                orig_idx: new_idx for new_idx, (orig_idx, _) in enumerate(indexed)
            }
            if isinstance(data.get("comparative"), dict):
                _remap_comparative_indices(data["comparative"], index_map)

    metrics = result.get("metrics") or {}
    data["metrics"] = {
        k: metrics.get(k)
        for k in ("requests", "input_tokens", "upload_bytes", "waves", "cost_usd")
    }
    if data["metrics"]["waves"] is None:
        data["metrics"]["waves"] = result.get("waves")
    if data["metrics"]["cost_usd"] is None and metrics.get("cost_usd_est") is not None:
        data["metrics"]["cost_usd"] = metrics.get("cost_usd_est")
    calls = first.get("calls") or []
    data["calls"] = [
        {
            "order": row["order"],
            "box": row["box_vote"],
            "choice": row["choice_vote"],
            "ms": row.get("elapsed_ms"),
        }
        for row in calls
        if "order" in row
    ]
    # A partial token count for a screen or tie-break would misstate the total.
    if (
        calls
        and not data["fallback"]
        and not data["individual_presence"]
        and not data["screen"]
    ):
        tokens = [(r.get("usage") or {}).get("input_tokens") for r in calls]
        if None not in tokens and data["metrics"]["input_tokens"] is None:
            data["metrics"]["input_tokens"] = sum(tokens)
        if data["metrics"]["requests"] is None:
            data["metrics"]["requests"] = len(calls)

    if (
        data["metrics"]["cost_usd"] is None
        and data["metrics"]["input_tokens"] is not None
    ):
        data["metrics"]["cost_usd"] = jev.estimate_cost_usd(
            data["metrics"]["input_tokens"],
            model=data.get("model"),
        )
    return data


def render(
    board,
    reference,
    report,
    *,
    include_where=False,
    max_overview_side=DEFAULT_MAX_OVERVIEW_SIDE,
    overview_jpeg_quality=DEFAULT_OVERVIEW_JPEG_QUALITY,
):
    data = evidence(report, include_where=include_where)
    pixels = board if isinstance(board, np.ndarray) else read_image(board)
    orig_dims = list(pixels.shape[1::-1])
    if data["size_wh"] != orig_dims and data["size_wh"] is not None:
        raise ValueError("Board dimensions do not match the search record")
    actual_sha256 = compute_board_sha256(pixels)
    if "board_sha256" in report:
        recorded_raw = report["board_sha256"]
        if not isinstance(recorded_raw, str) or not recorded_raw.strip():
            raise ValueError("Board SHA-256 is missing or empty in the search record")
        recorded_sha256 = recorded_raw.strip().lower()
        if recorded_sha256 != actual_sha256:
            raise ValueError("Board SHA-256 does not match the search record")
        data["board_sha256"] = actual_sha256
        data["board_sha256_verified"] = True
    else:
        data["board_sha256"] = None
        data["observed_board_sha256"] = actual_sha256
        data["board_sha256_verified"] = False

    ref_pixels = None
    if reference is not None:
        ref_pixels = (
            reference if isinstance(reference, np.ndarray) else read_image(reference)
        )
        ref_b64, ref_mime = _encode_reference(
            ref_pixels,
            max_ref_bytes=DEFAULT_MAX_REF_BYTES,
            max_ref_side=min(DEFAULT_MAX_REF_SIDE, max_overview_side),
            jpeg_quality=overview_jpeg_quality,
        )
    else:
        ref_b64, ref_mime = _blank_png(), "image/png"

    def _assemble_html(cur_data, cur_source, cur_board_mime, cur_ref_b64, cur_ref_mime):
        payload = json.dumps(cur_data, ensure_ascii=True, allow_nan=False).replace(
            "<", "\\u003c"
        )
        code = "'use strict';\nconst data=" + payload + ";\n" + SCRIPT
        hashes = [b64(hashlib.sha256(s.encode()).digest()) for s in (STYLE, code)]
        return (
            PAGE.replace("%CSS_HASH%", hashes[0])
            .replace("%JS_HASH%", hashes[1])
            .replace("%CSS%", STYLE)
            .replace("%BOARD_MIME%", cur_board_mime)
            .replace("%SOURCE%", cur_source)
            .replace("%REF_MIME%", cur_ref_mime)
            .replace("%REF%", cur_ref_b64)
            .replace("%JS%", code)
        )

    base_payload = json.dumps(data, ensure_ascii=True, allow_nan=False)
    base_overhead = (
        len(PAGE)
        + len(STYLE)
        + len(SCRIPT)
        + len(ref_b64)
        + len(base_payload)
        + 1024
    )
    overview_budget = min(
        DEFAULT_MAX_OVERVIEW_BYTES,
        max(120_000, int((MAX_REPLAY_HTML_BYTES - base_overhead - 350_000) * 3 / 4)),
    )
    source, dims, board_mime, overview_dims = _encode_picture(
        pixels,
        max_overview_side=max_overview_side,
        overview_jpeg_quality=overview_jpeg_quality,
        max_overview_bytes=overview_budget,
    )
    data["size_wh"] = dims
    data["board_mime"] = board_mime
    data["overview_wh"] = overview_dims
    if board_mime == "image/jpeg":
        crop_budget = max(
            0,
            MAX_REPLAY_HTML_BYTES - base_overhead - len(source) - 4_096,
        )
        crops, crop_boxes = _extract_native_crops(
            pixels,
            data,
            max_total_b64_bytes=crop_budget,
        )
        if crops:
            data["crops"] = crops
            data["crop_boxes"] = crop_boxes

    html = _assemble_html(data, source, board_mime, ref_b64, ref_mime)
    if len(html.encode("utf-8")) > MAX_REPLAY_HTML_BYTES:
        if board_mime == "image/jpeg":
            # Scale overview dimensions down (keeping Q>=90) so total HTML stays < 3.0 MB.
            crop_bytes = len(
                json.dumps(
                    {
                        "crops": data.get("crops") or {},
                        "crop_boxes": data.get("crop_boxes") or {},
                    },
                    ensure_ascii=True,
                )
            )
            tight_overview_raw = max(
                40_000,
                int((MAX_REPLAY_HTML_BYTES - base_overhead - crop_bytes - 8_192) * 3 / 4),
            )
            source, dims, board_mime, overview_dims = _encode_picture(
                pixels,
                max_overview_side=max_overview_side,
                overview_jpeg_quality=overview_jpeg_quality,
                max_overview_bytes=tight_overview_raw,
            )
            data["overview_wh"] = overview_dims
            html = _assemble_html(data, source, board_mime, ref_b64, ref_mime)

        if ref_pixels is not None and len(html.encode("utf-8")) > MAX_REPLAY_HTML_BYTES:
            over = len(html.encode("utf-8")) - MAX_REPLAY_HTML_BYTES
            target_ref_b64 = max(12_000, len(ref_b64) - over - 8_192)
            ref_b64, ref_mime = _encode_reference(
                ref_pixels,
                max_ref_bytes=max(8_000, int(target_ref_b64 * 3 / 4)),
                max_ref_side=min(256, max_overview_side),
                jpeg_quality=overview_jpeg_quality,
            )
            html = _assemble_html(data, source, board_mime, ref_b64, ref_mime)

        if (
            board_mime == "image/jpeg"
            and len(html.encode("utf-8")) > MAX_REPLAY_HTML_BYTES
            and isinstance(data.get("crops"), dict)
            and len(data["crops"]) > 1
        ):
            crops = dict(data["crops"])
            crop_boxes = dict(data.get("crop_boxes") or {})
            for key in sorted(crops.keys(), key=int, reverse=True):
                if key == "0" or len(html.encode("utf-8")) <= MAX_REPLAY_HTML_BYTES:
                    break
                crops.pop(key, None)
                crop_boxes.pop(key, None)
                data["crops"] = crops
                data["crop_boxes"] = crop_boxes
                html = _assemble_html(data, source, board_mime, ref_b64, ref_mime)
    return html


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; base-uri 'none'; form-action 'none'; img-src data:; style-src 'sha256-%CSS_HASH%'; script-src 'sha256-%JS_HASH%'">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>*typesafe logo finder · Search replay</title><style>%CSS%</style></head><body>
<header><strong><svg viewBox="0 0 32 32" width="28" height="28" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="2.5">
<path d="M3 11V3H11M21 3H29V11M29 21V29H21M11 29H3V21"/><circle cx="16" cy="16" r="6"/></svg>
*typesafe <span>/ Search replay</span></strong><small id="model"></small></header>
<main><div class="title"><h1 id="headline"></h1><div id="metrics"></div></div>
<div id="banner" class="banner" hidden role="status"></div>
<nav aria-label="Search stages"><div id="steps"></div>
<div class="shortcuts"><button id="prev" aria-label="Previous stage">←</button>
<button id="next" aria-label="Next stage">→</button></div></nav>
<div id="catbar" hidden aria-label="Category filter"></div>
<section><div class="map">
<div class="frame"><img id="source" alt="Original search board" src="data:%BOARD_MIME%;base64,%SOURCE%">
<svg id="overlay" xmlns="http://www.w3.org/2000/svg" aria-label="Source coordinates"></svg></div>
<div class="caption"><span id="dimensions"></span><span id="cursor">Select a point to inspect</span></div></div>
<aside><small id="stage"></small>
<div class="pair"><figure><img id="ref" alt="Reference symbol" src="data:%REF_MIME%;base64,%REF%"><figcaption>Reference</figcaption></figure>
<figure><canvas id="zoom" width="384" height="384"></canvas><figcaption id="zoomLabel"></figcaption></figure></div>
<div id="detail" aria-live="polite"></div>
<button id="hide" hidden aria-pressed="false"></button>
<p id="explain"></p><div id="receipts"></div></aside>
</section><div id="strip" aria-label="Recorded regions"></div>
<footer><span id="footerNote">Offline replay · Original pixels</span><span>← → stages &nbsp; / &nbsp; ↑ ↓ regions</span></footer>
</main><script>%JS%</script></body></html>"""

STYLE = """
:root{--paper:#f4f2e8;--mint:#79efbf;--amber:#ffb84d;--ink:#0e1213;--line:#303939;--soft:#aab6b3;
--mono:ui-monospace,'Cascadia Mono',Consolas,monospace;color-scheme:dark}
*{box-sizing:border-box}body{margin:0;background:var(--ink);color:var(--paper);font:16px 'Segoe UI',Arial,sans-serif}
main,header{max-width:1500px;margin:auto;padding:0 clamp(16px,4vw,68px)}
header,.title,nav,.caption,footer,#detail,.receipt{display:flex;align-items:center;justify-content:space-between;gap:12px}
header{padding-block:24px}strong,#steps,#metrics,.shortcuts{display:flex;align-items:center;gap:10px}
strong{font-size:20px;letter-spacing:-.7px}strong span{color:var(--soft);font-weight:400}
strong svg,h1 span,#cursor,#stage,.vote{color:var(--mint)}
.title{padding:22px 0 34px;border-top:1px solid var(--line);flex-wrap:wrap}
.banner{margin:-14px 0 18px;padding:12px 16px;border:1px solid var(--amber);border-radius:7px;background:#261c0c;color:#ffe2b3;font:600 13px/1.45 var(--mono)}
.banner[hidden]{display:none}
h1{font-weight:550;font-size:clamp(34px,3.8vw,65px);letter-spacing:-.055em;margin:0}
#metrics{gap:clamp(14px,2vw,36px);flex-wrap:wrap;font:20px var(--mono)}
small,figcaption,footer,.caption,#explain{color:var(--soft)}
small{display:block;font:11px var(--mono);text-transform:uppercase;letter-spacing:1.2px;line-height:1.9}
button{color:var(--soft);font:inherit;background:transparent;border:1px solid transparent;cursor:pointer;padding:8px;border-radius:5px}
button:hover,button:focus-visible{color:var(--mint);background:#1e302b}
button:focus-visible{outline:2px solid var(--mint);outline-offset:-2px}
nav{margin-bottom:16px;border-bottom:1px solid var(--line)}
#steps{overflow:auto;gap:0}#steps button{padding:12px 18px 14px;border-radius:0;white-space:nowrap;font-weight:550}
#steps span{font:12px var(--mono);margin-right:8px;opacity:.7}
#steps [aria-pressed=true]{border-bottom:2px solid var(--mint);color:var(--mint)}
.shortcuts{gap:4px}.shortcuts button{font-size:20px;padding:1px 10px;border-color:var(--line)}
#catbar{display:flex;flex-wrap:wrap;gap:8px;margin:-4px 0 14px}#catbar[hidden]{display:none}
#catbar button{display:inline-flex;align-items:center;gap:8px;padding:6px 12px;border:1px solid var(--line);border-radius:999px;font:12px var(--mono);color:var(--paper);background:#161c1d}
#catbar button[aria-pressed=true]{border-color:var(--mint);background:#192e27;color:var(--mint)}
.swatch{width:10px;height:10px;border-radius:50%;display:inline-block}
section{display:grid;grid-template-columns:minmax(0,1fr) clamp(300px,26%,400px);gap:16px;align-items:start}
.map,aside{background:#161c1d;border:1px solid var(--line);border-radius:9px;overflow:hidden}
.map{background:#050808}.frame{position:relative;width:fit-content;margin:auto}
#source{display:block;max-width:100%;max-height:72vh}
#overlay{position:absolute;inset:0;height:100%;width:100%;cursor:crosshair}
.caption,footer{font:12px var(--mono);padding:14px;flex-wrap:wrap}
.caption{border-top:1px solid var(--line);background:#161c1d}
aside{padding:18px}.pair{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin:12px 0 16px}
figure{margin:0}figure>*:first-child{display:block;aspect-ratio:1;width:100%;object-fit:contain;background:#050808;border-radius:5px}
.query-card{display:flex!important;align-items:center;justify-content:center;padding:12px;text-align:center;
font:600 13px/1.4 var(--mono);color:var(--mint);border:1px solid var(--line);word-break:break-word}
figcaption{font-size:13px;margin-top:6px}#detail,.receipt{font:14px var(--mono)}
#explain{font-size:14px;line-height:1.5;margin:10px 0 0}.receipt{border-top:1px solid var(--line);padding-top:10px;margin-top:10px;font-size:12px}
#strip{display:flex;gap:10px;overflow-x:auto;margin-top:14px;padding-bottom:6px}
#strip button{flex:1 0 134px;text-align:left;border-color:var(--line);display:flex;align-items:center;gap:10px;font:14px var(--mono)}
#strip [aria-pressed=true]{color:var(--mint);background:#192e27;border-color:var(--mint)}
#strip canvas{width:48px;height:48px;border-radius:3px}
#hide{width:100%;margin-top:12px;border-color:var(--mint);font-weight:600;font-size:14px;color:var(--mint)}
#hide[aria-pressed=true]{background:var(--mint);color:var(--ink)}
.receipt.selected{color:var(--mint);font-weight:700}
meter{width:40%;height:15px}meter::-webkit-meter-optimum-value{background:var(--mint)}
footer{padding:16px 0;font-size:11px}
@media(max-width:850px){section{grid-template-columns:1fr}#metrics{font-size:16px}#model{font-size:10px}
#steps button{padding:10px;font-size:14px}.shortcuts{display:none}.title{padding:16px 0}
.pair{max-width:320px}#strip{margin-top:10px}#steps span{display:none}strong{font-size:16px}header{padding-block:14px}}
"""

SCRIPT = """
const $ = id => document.getElementById(id), board = $('source'), svg = $('overlay');
const [W,H] = data.size_wh, final = data.box_xywh, calls = data.calls;
const fmt = n => (typeof n === 'number' && Number.isFinite(n)) ? n.toLocaleString('en-US',{maximumFractionDigits:3}) : '—';
const fmtCost = n => (typeof n !== 'number' || !Number.isFinite(n)) ? '—' : (n===0?'$0.00':(n<0.01?'$'+n.toFixed(6):'$'+n.toFixed(4)));
const pair = (x,y) => '('+x+', '+y+')';
const isFiniteNum = v => typeof v === 'number' && Number.isFinite(v);
const sameBox = (a, b) => Array.isArray(a) && Array.isArray(b) && a.length === 4 && b.length === 4 && a.every((v, idx) => isFiniteNum(v) && isFiniteNum(b[idx]) && Math.round(v) === Math.round(b[idx]));
function pickWinningCheck(checks, targetBox, targetScore, targetHidden, targetDrop, categoryIndex) {
    if (!Array.isArray(checks) || !Array.isArray(targetBox) || targetBox.length !== 4 || !targetBox.every(isFiniteNum)) return null;
    const valid = checks.filter(c => c && typeof c === 'object' && c.accepted === true && (categoryIndex == null || c.category_index == null || c.category_index === categoryIndex));
    if (!valid.length) return null;
    const tiers = [
        valid.filter(c => sameBox(c.estimate, targetBox)),
        valid.filter(c => c.estimate == null && sameBox(c.proposal || c.box_xywh, targetBox)),
        valid.filter(c => sameBox(c.estimate || c.proposal || c.box_xywh, targetBox)),
    ];
    const group = tiers.find(t => t.length > 0);
    if (!group) return null;
    const tPres = isFiniteNum(targetScore) ? targetScore : null;
    const tHid = isFiniteNum(targetHidden) ? targetHidden : null;
    const tDrop = isFiniteNum(targetDrop) ? targetDrop : null;
    const rankKey = c => {
        const explicitWinner = c.winner === true ? 1 : 0;
        const score = isFiniteNum(c.score) ? c.score : -Infinity;
        const drop = (isFiniteNum(c.score) && isFiniteNum(c.hidden))
            ? Math.round((c.score - c.hidden) * 1e6) / 1e6
            : (isFiniteNum(c.causal_drop) ? Math.round(c.causal_drop * 1e6) / 1e6 : -Infinity);
        let metricMatch = 0;
        if (tPres !== null && Number.isFinite(score)) {
            const scoreMatches = Math.abs(score - tPres) <= 1e-6;
            if (tHid !== null) {
                if (scoreMatches && isFiniteNum(c.hidden) && Math.abs(c.hidden - tHid) <= 1e-6) metricMatch = 2;
            } else if (tDrop !== null) {
                if (scoreMatches && Number.isFinite(drop) && Math.abs(drop - tDrop) <= 1e-4) metricMatch = 2;
                else if (scoreMatches) metricMatch = 1;
            } else if (scoreMatches) {
                metricMatch = 1;
            }
        }
        return [explicitWinner, metricMatch, drop, score];
    };
    const betterKey = (a, b) => {
        for (let idx = 0; idx < a.length; idx++) {
            if (a[idx] !== b[idx]) return a[idx] > b[idx];
        }
        return false;
    };
    let best = null, bestKey = null;
    for (const c of group) {
        const k = rankKey(c);
        if (best === null || betterKey(k, bestKey)) {
            best = c;
            bestKey = k;
        }
    }
    return best;
}
const chosen = pickWinningCheck(data.checks, final, data.presence, data.hidden, data.causal_drop, null);
const size = (w,h) => w+' × '+h+' px';
const center = ([x,y,w,h]) => [x+Math.floor(w/2), y+Math.floor(h/2)];
let started = false, redrawQueued = false;
function queueRedraw() {
    if(!started || redrawQueued) return;
    redrawQueued = true;
    const raf = window.requestAnimationFrame || (fn => setTimeout(fn, 0));
    raf(() => {
        redrawQueued = false;
        const keep = active;
        show(step);
        if(keep && keep < currentRows().length) select(keep);
    });
}
const cropEntries = Object.entries(data.crops || {}).map(([id, uri]) => {
    const box = (data.crop_boxes || {})[id];
    if(!box || !uri) return null;
    const img = new Image();
    img.onload = queueRedraw;
    img.src = uri;
    return {id, box, img};
}).filter(Boolean);
const stages = [{title:'Source',rows:[],note:'Pick a point on the board for a closer look. Coordinates start at the top left.'}];
function stage(title,rows,note) {if(rows.length) stages.push({title,rows,note})}
stage('Pair',data.initial_pair,'The first two crops did not settle the decision. The search widened.');
const ranked = data.mode==='rank';
const winner = ranked && data.screen.find(r=>String(r.box_xywh)===String(final) &&
    (data.selected_rank==null || r.rank===data.selected_rank));
const rankNote = 'Jev ranks crops by similarity. '+
    (data.screen.some(r=>r.eligible_score!=null)?'A separate location score controls eligibility. ':'')+
    (data.shortlist_size!=null?'The top '+data.shortlist_size+' eligible crops face a stroke check on a 64 × 64 canvas.':'Eligible crops face a stroke check on a 64 × 64 canvas.');
stage('Screen',data.screen,ranked?rankNote:'Jev assessed each crop separately. Select a crop to inspect its location.');
if(!data.screen.length || calls.length) stage('Finalists',data.candidates,'The score is the local shape correlation. Each crop shows the source pixels in their original orientation.');
stage('Regions',data.regions,'Tile shading follows Jev’s presence score. The smaller frame shows the predicted symbol.');
stage('Close-ups',data.checks,'Each close-up records a second look. The smaller frame shows the refined location.');
const epistemic = data.epistemic_status || (data.status==='proposal'?'proposal':final?'verified':'no_match');
const partial = Boolean(data.truncated) || epistemic==='partial';
const uncertain = !final || epistemic==='no_match' || epistemic==='ambiguous' || epistemic==='failed';
const proposal = epistemic==='proposal' || data.status==='proposal';
const DECISION_LABELS = {
    verified_rank:'Verified match',no_verified_match:'No verified match',ambiguous_rank:'Verified crops tied',
    verified_comparative:'Comparative verification passed',comparative_veto:'Comparative verification vetoed',
    no_winner_support:'Winner below minimum support',conflicting_crop:'Grid and crop checks conflicted',
    decoy_veto:'Identity decoy vetoed',no_candidates:'No local candidates found',
    causal_verified:'Causal deletion verified',causal_verified_all:'All matches causally verified',
    causal_verified_batch:'All categories causally verified',
    causal_veto:'Causal deletion vetoed',overlap_veto:'Geometric overlap vetoed',
    no_coarse_match:'No coarse tile match',ambiguous_match:'Multiple distinct targets',
    clear_pair:'Two-crop check',isolated_match:'One strong match',two_retrievers_and_jev:'Both searches + Jev',no_screen_support:'No strong match'
};
const multiMatches = Array.isArray(data.matches) && data.matches.length > 0;
const hasCategories = Array.isArray(data.categories) && data.categories.length >= 2;
const CAT_COLORS = ['#00f0ff','#ff1e8a','#ccff00','#ffb800','#b366ff','#ff5e5b'];
const catColor = idx => CAT_COLORS[Math.abs(idx||0)%CAT_COLORS.length];
let activeCat = -1;
stages.push({title:'Result', rows:multiMatches?data.matches:final?[winner||{box_xywh:final}]:[], note:ranked&&data.screen.length?rankNote:uncertain?
    (data.checks.some(c=>c.accepted)||epistemic==='ambiguous'?'Several distinct locations passed verification. The search requires a unique match.':
    'The search returned no location. Earlier stages show the available evidence.'):
    hasCategories?'Verified '+data.matches.length+' matches across '+data.categories.length+' categories. Filter by category pill above or click any match.':
    multiMatches&&data.matches.length>1?'All '+data.matches.length+' matches passed causal deletion verification. Select any numbered match to inspect its show -> hide proof.':
    proposal?'Local proposal only. No Jev decision was requested.':
    calls.length&&!data.fallback?'Box and Choice votes are mapped back to the original board.':
    'The outline shows the returned location in the original image.'});
let step = stages.length-1, active = 0;

function element(tag,parent,text,cls) {
    const el = document.createElement(tag);
    if(text!=null) el.textContent=text;
    if(cls) el.className=cls;
    parent.appendChild(el);
    return el;
}
function stat(label,val) {
    if(val==null) return;
    const metric=element('div',$('metrics'));
    element('small',metric,label); metric.append(val);
}
function receipt(label,value) {
    const row=element('div',$('receipts'),null,'receipt');
    element('span',row,label); element('span',row,value,'vote');
}
function overlappingCrops(box) {
    if(!box || !cropEntries.length) return [];
    const [x,y,w,h] = box;
    return cropEntries.filter(entry => {
        if(!entry.img.complete || !entry.img.naturalWidth) return false;
        const [cx,cy,cw,ch] = entry.box;
        return cx < x+w && cx+cw > x && cy < y+h && cy+ch > y;
    }).sort((a,b) => (b.box[2]*b.box[3]) - (a.box[2]*a.box[3]));
}
function draw(canvas,box,mask,exact=false) {
    const ctx=canvas.getContext('2d'), s=canvas.width;
    const [x,y,w,h]=box||[0,0,W,H], k=s/(Math.max(w,h)*(box&&!exact?1.32:1));
    ctx.clearRect(0,0,s,s);
    ctx.imageSmoothingEnabled=k<3;
    const dx=s/2-(x+w/2)*k,dy=s/2-(y+h/2)*k;
    const sx=(board.naturalWidth||W)/W, sy=(board.naturalHeight||H)/H;
    const hits = box ? overlappingCrops(box) : [];
    ctx.save();
    if(exact) {
        ctx.beginPath();
        ctx.rect(dx+x*k,dy+y*k,w*k,h*k);
        ctx.clip();
        ctx.drawImage(board,x*sx,y*sy,w*sx,h*sy,dx+x*k,dy+y*k,w*k,h*k);
    } else {
        ctx.drawImage(board,dx,dy,W*k,H*k);
    }
    for(const entry of hits) {
        const [cx,cy,cw,ch] = entry.box;
        ctx.drawImage(entry.img,dx+cx*k,dy+cy*k,cw*k,ch*k);
    }
    ctx.restore();
    if(mask) {
        const [l,t,a,b]=mask;
        ctx.fillStyle=data.mode==='find'?'#808080':'#000'; ctx.fillRect(dx+l*k,dy+t*k,a*k,b*k);
    }
}
function renderAuditReceipts(row) {
    if(!row) return;
    if(row.verification_method) receipt('Verification method',({
        relocated:'Relocated shifted proof',
        context_confirmed:'Context confirmed',
        context_retry:'Context retry',
        causal_erase:'Causal deletion'
    })[row.verification_method]||row.verification_method);
    if(row.identity_choice) receipt('Identity choice',row.identity_choice);
    if(row.centered_identity_choice && row.centered_identity_choice!==row.identity_choice)
        receipt('Centered choice',row.centered_identity_choice);
    if(row.identity_exact_prob!=null) receipt('Exact match prob',fmt(row.identity_exact_prob));
    if(row.identity_score!=null) receipt('Identity rubric',fmt(row.identity_score)+' / 3');
    if(row.identity_score_mad_conf!=null) receipt('Rubric MAD conf',fmt(row.identity_score_mad_conf));
    if(row.identity_subject!=null) receipt('Subject check',fmt(row.identity_subject));
    if(row.identity_literal!=null) receipt('Attribute check',fmt(row.identity_literal));
    if(row.identity_pattern!=null) receipt('Pattern check',fmt(row.identity_pattern));
    if(Array.isArray(row.relocations) && row.relocations.length) {
        row.relocations.forEach((r, idx) => {
            if(!r || typeof r !== 'object') return;
            const parts = [];
            if(Array.isArray(r.region) && r.region.length === 4) parts.push('['+r.region.join(',')+']');
            if(r.show!=null && r.hide!=null) parts.push('show '+fmt(r.show)+' -> hide '+fmt(r.hide));
            else if(r.show!=null) parts.push('show '+fmt(r.show));
            else if(r.hide!=null) parts.push('hide '+fmt(r.hide));
            if(r.detail!=null) parts.push('detail '+fmt(r.detail));
            if(r.overlap!=null) parts.push('IoU '+fmt(r.overlap));
            if(parts.length) receipt('Shifted view #'+(idx+1), parts.join(' · '));
        });
    }
    if(Array.isArray(row.source_scores) && row.source_scores.length)
        receipt('Source scores',row.source_scores.map(fmt).join(', '));
    if(Array.isArray(row.rejection_reasons) && row.rejection_reasons.length)
        receipt('Rejection reasons',row.rejection_reasons.join(', '));
    if(row.global_pass!=null) receipt('Global pass','#'+row.global_pass);
}
function comparison(check,last) {
    const button=$('hide'), charts=[];
    button.hidden=false;
    button.disabled=false;
    for(const [label,n] of [['Visible',check.score],['Hidden',check.hidden]]) {
        const row=element('div',$('receipts'),null,'receipt');
        element('span',row,label);
        const meter=element('meter',row); meter.value=(typeof n==='number'&&Number.isFinite(n))?n:0; meter.setAttribute('aria-label',label);
        element('span',row,fmt(n));
        charts.push(row);
    }
    if(check.causal_drop!=null) receipt('Causal drop (show - hide)',fmt(check.causal_drop));
    if(check.overlap!=null) receipt(check.verification_method==='relocated'?'Relocated overlap':'Coarse vs. refined IoU',fmt(check.overlap));
    renderAuditReceipts(check);
    if(!last) receipt('Check',check.accepted?'Passed':'Rejected');
    function mask(on) {
        button.setAttribute('aria-pressed',on);
        button.textContent=on?'Restore source pixels':'Hide the predicted region';
        charts.forEach((c,i)=>c.classList.toggle('selected',i===Number(on)));
        const [l,t,w,h]=check.coarse;
        const fillColor=data.mode==='find'?'#808080':'black';
        if(on) {
            shape('rect',{id:'mask',x:l,y:t,width:w,height:h,fill:fillColor,stroke:'#79efbf','stroke-dasharray':'3 2'});
            draw($('zoom'),check.box_xywh,check.coarse,true);
            $('zoomLabel').textContent='Masked control';
        } else {
            $('mask')?.remove();
            draw($('zoom'),check.box_xywh,null,true);
            $('zoomLabel').textContent='Source context';
        }
        $('explain').textContent='Jev scored the same close-up twice. The second view hid the first prediction behind a '+(data.mode==='find'?'neutral gray':'black')+' rectangle.';
    }
    button.onclick=()=>mask(button.getAttribute('aria-pressed')!=='true');
    mask(false);
}
function shape(tag,attrs) {
    const el=document.createElementNS(svg.namespaceURI,tag);
    for (const [a,v] of Object.entries(attrs)) el.setAttribute(a,v);
    el.setAttribute('vector-effect','non-scaling-stroke');
    svg.appendChild(el);
}
function mark(box,selected,score,badge,accent) {
    const [x,y,width,height]=box, rect={x,y,width,height};
    const mint=accent||'#79efbf';
    const ink=selected?mint:(accent||'#fff9e5');
    shape('rect',{...rect,fill:'none',stroke:'#030605','stroke-width':selected?5:3,'stroke-opacity':.75});
    shape('rect',{...rect,fill:mint,'fill-opacity':score==null?0:.32*Math.max(0,score),
                  stroke:ink,'stroke-opacity':selected?1:(accent?.85:.68),'stroke-width':selected?2.5:(accent?1.8:1)});
    if(selected && Math.max(width/W,height/H)<.08) {
        const r=Math.max(Math.hypot(width,height)*.8,Math.min(W,H)*.037);
        const circle={cx:x+width/2,cy:y+height/2,r,fill:'none'};
        shape('circle',{...circle,stroke:'#020808','stroke-width':6});
        shape('circle',{...circle,stroke:mint,'stroke-width':3});
    }
    if(badge) {
        const fs=Math.max(12,Math.round(Math.min(W,H)*0.018));
        const ty=y-4>fs?y-4:Math.min(H-4,y+fs+2);
        const t=document.createElementNS(svg.namespaceURI,'text');
        t.setAttribute('x',Math.max(2,x)); t.setAttribute('y',ty);
        t.setAttribute('fill',ink); t.setAttribute('stroke','#030605');
        t.setAttribute('stroke-width',Math.max(2,Math.round(fs*0.22)));
        t.setAttribute('paint-order','stroke');
        t.setAttribute('font-family','ui-monospace,Consolas,monospace');
        t.setAttribute('font-size',fs); t.setAttribute('font-weight','700');
        t.textContent=badge;
        svg.appendChild(t);
    }
}
function inspect(box,title,location) {
    draw($('zoom'),box);
    $('zoomLabel').textContent=title;
    $('detail').replaceChildren();
    if(box) {
        element('span',$('detail'),pair(...(location||center(box))));
        element('span',$('detail'),size(...box.slice(2)));
    } else $('detail').textContent=size(W,H);
}
function highlight(nodes,index) {
    Array.from(nodes.children).forEach((n,i)=>n.setAttribute('aria-pressed',i===index));
    const on=nodes.children[index];
    if(on) nodes.scrollLeft=on.offsetLeft-nodes.children[0].offsetLeft;
}
function currentRows() {
    const last=step===stages.length-1, rows=stages[step].rows;
    if(last && hasCategories && activeCat>=0)
        return rows.filter(r=>r.category_index===activeCat);
    return rows;
}
function matchBadge(row,idx) {
    if(hasCategories && row && row.category_index!=null)
        return 'C'+(row.category_index+1)+' #'+(row.category_rank||(idx+1));
    return '#'+(idx+1);
}
function select(i) {
    const {title,note}=stages[step], last=step===stages.length-1, rows=currentRows();
    const activeCategory=last && hasCategories && activeCat>=0
        ? (data.categories.find(c=>c.index===activeCat)||null)
        : null;
    active=i;
    highlight($('strip'),i);
    svg.replaceChildren();
    $('receipts').replaceChildren();
    const hideBtn=$('hide');
    hideBtn.hidden=true;
    hideBtn.disabled=true;
    hideBtn.onclick=null;
    hideBtn.textContent='';
    hideBtn.setAttribute('aria-pressed','false');
    $('stage').textContent=title+(rows.length>1?' / '+(i+1)+' of '+rows.length:'');
    $('explain').textContent=rows.length||!hasCategories||activeCat<0?note:'No verified matches for this category.';
    const numbered = last && multiMatches && (rows.length > 1 || hasCategories);
    for(const [j,row] of rows.entries()) if(j!==i)
        mark(row.box_xywh,false,row.score,numbered?matchBadge(row,j):null,hasCategories?catColor(row.category_index):null);
    const row=rows[i], area=row?.box_xywh, focus=row?.proposal||area;
    if(row?.proposal) mark(area,false,row.score);
    if(focus) mark(focus,true,null,numbered?matchBadge(row,i):null,hasCategories?catColor(row.category_index):null);
    const singleResultView = last && !hasCategories && !multiMatches;
    inspect(focus,focus?(numbered?'Match '+matchBadge(row,i):'Source crop'):'Full board',last?(row?.center_xy||(singleResultView?data.center_xy:null)):null);
    if(!step) {
        if(data.proposals!=null) receipt('Local proposals',fmt(data.proposals));
        if(data.local_ms!=null) receipt('Local search',fmt(data.local_ms)+' ms');
        if(data.board_sha256_verified && data.board_sha256)
            receipt('Board SHA-256',data.board_sha256.slice(0,16)+'… (verified)');
        else if(data.board_sha256_verified===false)
            receipt('Board SHA-256','Unverified legacy receipt (no recorded board SHA-256)'+(data.observed_board_sha256?' · observed '+data.observed_board_sha256.slice(0,16)+'…':''));
        else if(data.board_sha256)
            receipt('Board SHA-256',data.board_sha256.slice(0,16)+'…');
    }
    if(row?.category) receipt('Category',row.category);
    const matchCheck = last && multiMatches && row ? pickWinningCheck(data.checks, row.box_xywh, row.score, row.hidden, row.causal_drop, row.category_index) : null;
    const check=last?(matchCheck||(singleResultView?chosen:null)):row;
    let auditCheck=(check && row && check!==row)
        ? {...row,...check,relocations:(Array.isArray(check.relocations)&&check.relocations.length)?check.relocations:row.relocations}
        : (check ? {...check} : null);
    if(last && auditCheck) {
        if(multiMatches && matchCheck && row) {
            if(isFiniteNum(row.score)) auditCheck.score = row.score;
            if(isFiniteNum(row.hidden)) auditCheck.hidden = row.hidden;
            if(isFiniteNum(row.causal_drop)) auditCheck.causal_drop = row.causal_drop;
        } else if(singleResultView && chosen) {
            if(isFiniteNum(data.presence)) auditCheck.score = data.presence;
            if(isFiniteNum(data.hidden)) auditCheck.hidden = data.hidden;
            if(isFiniteNum(data.causal_drop)) auditCheck.causal_drop = data.causal_drop;
        }
    }
    const isNonCausalDecision = data.decision === 'clear_pair' || data.decision === 'verified_rank' || data.decision === 'verified_comparative';
    const isRankRow = ranked || isNonCausalDecision || auditCheck?.match_kind === 'rank' || auditCheck?.match_kind === 'logo_rank';
    const hasMask=Boolean(!isRankRow && auditCheck?.coarse && auditCheck.hidden!=null);
    if(hasMask) comparison(auditCheck,last);
    else if(row?.rank!=null) {
        receipt('Jev rank','#'+row.rank+' of '+data.screen.length);
        receipt('Similarity (Noul)',fmt(row.score));
        if(row.eligible_score!=null) receipt('Location eligibility',fmt(row.eligible_score));
        if(row.visual_context_score!=null) receipt('Visual context',fmt(row.visual_context_score));
        if(row.position_score!=null) receipt('Position score',fmt(row.position_score));
        if(row.position) receipt('Board position',row.position);
        if(row.stroke_distance!=null) {
            const maxTxt = data.max_distance!=null ? ' · max '+fmt(data.max_distance) : '';
            receipt('Stroke mismatch',fmt(row.stroke_distance)+' px'+maxTxt);
        }
    } else if(row?.score!=null) {
        receipt('Presence',fmt(row.score));
        if(row.hidden!=null) receipt('Hidden',fmt(row.hidden));
        if(row.causal_drop!=null) receipt('Causal drop (show - hide)',fmt(row.causal_drop));
        if(row.overlap!=null) receipt(row.verification_method==='relocated'?'Relocated overlap':'Coarse vs. refined IoU',fmt(row.overlap));
        renderAuditReceipts(row);
    }
    if(row?.correlation!=null) {
        receipt('Correlation',fmt(row.correlation));
        if(data.votes && title==='Finalists') receipt(data.fallback?'Pre-zoom votes':'Grid votes',data.votes[i]);
    }
    if(last) {
        if(activeCategory) {
            if(!row?.category && activeCategory.query) receipt('Category',activeCategory.query);
            const catStatus=String(activeCategory.status||'').toLowerCase();
            const catDecision=String(activeCategory.decision||'').toLowerCase();
            const catEpi=(catStatus==='failed'||catStatus==='error'||catStatus==='cancelled'||catStatus==='canceled')?'failed'
                :(activeCategory.truncated?'partial'
                :((catDecision==='ambiguous_rank'||catDecision==='ambiguous_match'||catStatus==='ambiguous')?'ambiguous'
                :((rows.length>0 && catStatus==='found')?'verified':'no_match')));
            receipt('Epistemic state',catEpi);
            if(activeCategory.decision) receipt('Decision',DECISION_LABELS[activeCategory.decision]||activeCategory.decision);
            if(!rows.length) {
                receipt('Matches','0');
                if(activeCategory.peak_visible!=null) receipt('Peak presence',fmt(activeCategory.peak_visible));
            }
            if(activeCategory.truncated) receipt('Truncated',activeCategory.stop_reason||'partial');
        } else {
            if(data.epistemic_status) receipt('Epistemic state',data.epistemic_status);
            if(data.decision) receipt('Decision',DECISION_LABELS[data.decision]||data.decision);
            if(partial) receipt('Truncated',data.stop_reason||'partial');
            if(data.where_routing && Array.isArray(data.where_routing.active_gates))
                receipt('Location gates',data.where_routing.active_gates.join(' + ')||'none');
            if(data.comparative && !hasCategories) {
                const comp=data.comparative;
                if(comp.margin_vs_none!=null) receipt('Comparative margin vs. none',fmt(comp.margin_vs_none));
                if(comp.none_ratio!=null) receipt('Comparative none ratio',fmt(comp.none_ratio)+'x');
                if(comp.p_any_exact!=null) receipt('Comparative exact presence',fmt(comp.p_any_exact));
                if(comp.grade_mean!=null) receipt('Comparative grade',fmt(comp.grade_mean)+' / 3');
                if(Array.isArray(comp.reasons) && comp.reasons.length)
                    receipt('Comparative veto',comp.reasons.join(', '));
            }
            if(singleResultView && data.causal_drop!=null && !hasMask && !(row && row.causal_drop!=null)) receipt('Causal drop (show - hide)',fmt(data.causal_drop));
            if(singleResultView && !ranked && !hasMask && !(row && row.score!=null) && data.presence!=null) receipt(data.checks.length?'Peak presence':'Presence',fmt(data.presence));
            if(data.fallback) receipt('Decision stage','Tile search');
        }
    }
    if((last&&!data.fallback&&!hasCategories)||(title==='Finalists'&&data.fallback)) {
        const win=last?data.candidates.findIndex(c=>String(c.box_xywh)===String(final)):-1;
        if(win>=0 && calls.length && data.votes)
            receipt('Grid votes',data.votes[win]+' / '+(2*calls.length));
        if(win>=0 && data.individual_presence)
            receipt('Individual check',fmt(data.individual_presence[win]));
        calls.forEach((c,k)=>{
            const label=v=>v==null||v>=data.candidates.length?'blank':'#'+(v+1);
            receipt('Grid '+(k+1)+(c.ms==null?'':' · '+c.ms+' ms'),
                    'Box '+label(c.box)+'   Choice '+label(c.choice));
        });
    }
}
function renderCatBar() {
    const bar=$('catbar');
    if(!hasCategories || step!==stages.length-1) { bar.hidden=true; return; }
    bar.hidden=false;
    bar.replaceChildren();
    const mk=(label,idx,color)=>{
        const b=element('button',bar);
        b.setAttribute('aria-pressed',activeCat===idx);
        if(color) { const s=element('span',b,null,'swatch'); s.style.background=color; }
        b.append(label);
        b.onclick=()=>{ activeCat=idx; show(step); };
    };
    mk('ALL · '+data.matches.length,-1,null);
    data.categories.forEach(c=>mk(c.query+' · '+c.count,c.index,catColor(c.index)));
}
function show(index) {
    step=(index+stages.length)%stages.length;
    highlight($('steps'),step);
    renderCatBar();
    $('strip').replaceChildren();
    const rows=currentRows();
    if(step!==stages.length-1 || rows.length>1 || (hasCategories && rows.length>0)) rows.forEach((r,i)=>{
        const b=element('button',$('strip')), preview=element('canvas',b);
        preview.width=preview.height=104;
        draw(preview,r.proposal||r.box_xywh);
        const label=element('div',b), n=r.score??r.correlation;
        element('small',label,hasCategories&&r.category_index!=null?matchBadge(r,i):'#'+(r.rank??(i+1)));
        label.append(n==null?'View':fmt(n));
        b.onclick=()=>select(i);
    });
    select(0);
}
function point(e) {
    const b=svg.getBoundingClientRect();
    return [Math.min(W-1,Math.max(0,Math.floor((e.clientX-b.left)/b.width*W))),
            Math.min(H-1,Math.max(0,Math.floor((e.clientY-b.top)/b.height*H)))];
}
svg.onpointermove=e=>$('cursor').textContent=pair(...point(e));
svg.onpointerleave=()=>$('cursor').textContent='Select a point to inspect';
svg.onclick=e=>{
    const [x,y]=point(e), rows=currentRows();
    const nearest=rows.map((r,i)=>{
        const [l,t,w,h]=r.box_xywh;
        const inside=x>=l&&x<l+w&&y>=t&&y<t+h;
        return {i,d:inside?Math.hypot(x-l-w/2,y-t-h/2):Infinity};
    }).sort((a,b)=>a.d-b.d)[0];
    if(nearest && Number.isFinite(nearest.d)) return select(nearest.i);
    if(step!==0) show(0);
    const s=Math.max(1,Math.ceil(Math.min(W,H)/30));
    const crop=[Math.max(0,x-s),Math.max(0,y-s)];
    crop.push(Math.min(W,x+s+1)-crop[0],Math.min(H,y+s+1)-crop[1]);
    svg.replaceChildren(); mark(crop,true);
    inspect(crop,'Point inspection',[x,y]);
};
function start() {
    started = true;
    if(data.find_query) {
        const refImg=$('ref'), fig=refImg.parentElement;
        const card=document.createElement('div');
        card.className='query-card';
        card.textContent='"'+data.find_query+'"';
        refImg.replaceWith(card);
        fig.querySelector('figcaption').textContent='Target query';
    }
    const banners=[];
    if(partial) {
        banners.push('Incomplete search (truncated'+(data.stop_reason?': '+data.stop_reason:'')+') — results shown may be partial.');
    }
    if(data.board_sha256_verified===false) {
        banners.push('Unverified legacy receipt (no recorded board SHA-256)');
    }
    if(banners.length) {
        const b=$('banner');
        b.hidden=false;
        b.textContent=banners.join(' · ');
    }
    if(data.board_mime==='image/jpeg') {
        const n=cropEntries.length;
        $('footerNote').textContent='Offline replay · Compact overview'+(n?' + '+n+' native 1:1 PNG crops':'');
    }
    $('model').textContent=data.model||data.mode;
    $('dimensions').textContent=size(W,H);
    if(hasCategories && multiMatches) {
        $('headline').textContent=(partial?'Partial: ':'Found ');
        element('span',$('headline'),data.matches.length+(data.matches.length===1?' match':' matches')+' · '+data.categories.length+' categories');
    } else if(data.find_all && multiMatches) {
        $('headline').textContent=(partial?'Partial: ':'Found ');
        element('span',$('headline'),data.matches.length+(data.matches.length===1?' match':' matches'));
    } else {
        $('headline').textContent=uncertain?(epistemic==='ambiguous'?'Ambiguous match':epistemic==='failed'?'Search failed':'No confirmed match'):proposal?'Proposal at ':(partial?'Partial match at ':'Found at ');
        if(final) element('span',$('headline'),pair(...(data.center_xy||center(final))));
    }
    const m=data.metrics;
    if(data.find_all && data.match_count!=null) stat('Matches',fmt(data.match_count));
    if(hasCategories) stat('Categories',fmt(data.categories.length));
    if(data.search_ms!=null) stat('Search time',fmt(data.search_ms)+' ms');
    if(m.requests!=null) stat('Requests',fmt(m.requests));
    if(m.input_tokens!=null) stat('Input tokens',fmt(m.input_tokens));
    if(m.upload_bytes!=null) stat('Upload',fmt(Math.round(m.upload_bytes/1024))+' KiB');
    if(m.cost_usd!=null) stat('Cost',fmtCost(m.cost_usd));
    if(m.waves!=null) stat('Waves',fmt(m.waves));
    svg.setAttribute('viewBox','0 0 '+W+' '+H);
    stages.forEach((s,i)=>{
        const b=element('button',$('steps'));
        element('span',b,'0'+(i+1)); b.append(s.title);
        b.onclick=()=>show(i);
    });
    $('prev').onclick=()=>show(step-1); $('next').onclick=()=>show(step+1);
    document.addEventListener('keydown',e=>{
        if(e.altKey||e.ctrlKey||e.metaKey) return;
        const n=currentRows().length;
        if(e.key==='ArrowLeft'||e.key==='ArrowRight') show(step+(e.key==='ArrowLeft'?-1:1));
        else if(n>1&&(e.key==='ArrowUp'||e.key==='ArrowDown'))
            select((active+n+(e.key==='ArrowUp'?-1:1))%n);
        else return;
        e.preventDefault();
    });
    show(step);
}
if(board.complete) start(); else board.onload=start;
"""


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("board", "reference", "report", "output"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    if args.output.suffix.lower() != ".html":
        cli.error("Output must be an .html file")
    ref_arg = None if str(args.reference) == "-" else args.reference
    inputs = [p for p in (args.board, ref_arg, args.report) if p is not None]
    if args.output.resolve() in (p.resolve() for p in inputs):
        cli.error("Refusing to overwrite an input")
    try:
        result = json.loads(args.report.read_text(encoding="utf-8"))
        args.output.write_text(
            render(args.board, ref_arg, result), encoding="utf-8", newline="\n"
        )
    except (ValueError, KeyError, OSError, TypeError) as exc:
        cli.error(str(exc))
