"""Jev-only localization. Pixel operations here are crops, resizes and a deletion control."""

from __future__ import annotations

import logging
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2 as cv
import numpy as np

from jev_finder.jev import (
    SearchCancelledError,
    choice_probabilities,
    encode,
    score_mad_confidence,
)

REF = "img-reference"
MAX_TILES = 12
MAX_TILES_ALL = 36
MAX_SCREEN_TILES = 36
SCREEN_CHUNK_SIZE = 4
REFINE_CHUNK_SIZE = 6
VERIFY_CHUNK_SIZE = 4
MAX_WORKERS_PARALLEL = 12
MIN_SCREEN_SCORE = 0.12
MIN_SCREEN_SCORE_ALL = 0.08
MIN_COARSE_SCORE = 0.2
SUBDIVIDE_MIN_SCREEN_SCORE = 0.12
SUBDIVIDE_MIN_TILE_SIDE = 420
SUBDIVIDE_WEAK_CONF = 0.25
SUBDIVIDE_WEAK_SCORE = 0.45
SUBDIVIDE_HOT_SCORE_ALL = 0.15
SUBDIVIDE_MAX_TILES = 12
SUBDIVIDE_MAX_LOCATE = 12
SUBDIVIDE_MAX_LOCATE_ALL = 48
MAX_BATCH_CATEGORIES = 12
MAX_REFERENCE_IMAGES = 6
_EMPTY_REF_ASSETS = ({}, {}, False)
IOR_MIN_SCORE = 0.35
IOR_PROBE_ONE_MIN_SCORE = 0.45
IOR_MAX_PER_TILE = 8
GLOBAL_MASK_PAD_PX = 4
MAX_GLOBAL_PASSES = 2
CAUSAL_MIN_SHOW = 0.5
CAUSAL_MAX_HIDE = 0.35
CAUSAL_MIN_DROP = 0.35
CORROBORATED_MIN_SHOW = 0.32
CORROBORATED_MAX_HIDE = 0.08
CORROBORATED_MIN_DROP = 0.28
STRONG_CAUSAL_MIN_SHOW = 0.7
STRONG_CAUSAL_MAX_HIDE = 0.25
STRONG_CAUSAL_MIN_DROP = 0.45
STRONG_CAUSAL_MAX_AREA_FRAC = 0.6
IDENTITY_MIN_EXACT_PROB = 0.52
IDENTITY_MIN_SCORE = 2.0
IDENTITY_MIN_SCORE_MAD_CONF = 0.30
IDENTITY_MIN_SUBJECT_PROB = 0.58
IDENTITY_MIN_LITERAL_PROB = 0.5
IDENTITY_MIN_PATTERN_PROB = 0.58
PURE_VERIFY_MIN_DROP = 0.25
NOUL_NEGATIVE = 0.30
STRONG_IDENTITY_MIN_EXACT_PROB = 0.70
STRONG_IDENTITY_MIN_SCORE = 1.45
STRONG_IDENTITY_MIN_SHOW = 0.70
STRONG_IDENTITY_MAX_HIDE = 0.12
STRONG_IDENTITY_MIN_DROP = 0.58
MAX_ASPECT_CHANGE = 4.6
TIGHT_BOX_MARGIN_FRAC = 0.05
DOMINANCE_MIN_SHOW_GAP = 0.2
DOMINANCE_MIN_DROP_GAP = 0.2
NEUTRAL_MASK_VALUE = 128

_ID_CHOICE_CRITERIA_FWD = {
    "wrong_object": (
        "The subject is unrelated, indistinguishable from the background, "
        "or only an unrecognizable fragment."
    ),
    "similar_decoy": (
        "The subject resembles `target` but has the wrong structure, lacks a "
        "requested attribute, or does not show the requested relationship."
    ),
    "exact_match": (
        "Distinctive visible features identify `target`, including any requested "
        "attributes and relationships. A recognizable depiction or miniature counts "
        "unless the description excludes it. Partial occlusion is fine."
    ),
}
_ID_CHOICE_CRITERIA_REV = {
    opt: _ID_CHOICE_CRITERIA_FWD[opt]
    for opt in ("exact_match", "similar_decoy", "wrong_object")
}


@dataclass(frozen=True)
class SearchBudget:
    """Optional request, input-token, and wall-clock caps for bounded searches."""

    max_requests: int | None = None
    max_tokens: int | None = None
    max_seconds: float | None = None

    def exhausted(self, client, start_t: float) -> bool:
        """Return True when any configured request, token, or time limit is reached."""
        if (
            self.max_seconds is not None
            and (time.monotonic() - start_t) >= self.max_seconds
        ):
            return True
        if self.max_requests is None and self.max_tokens is None:
            return False
        metrics_fn = getattr(client, "metrics", None)
        metrics = metrics_fn() if callable(metrics_fn) else {}
        if not isinstance(metrics, dict):
            metrics = {}
        if self.max_requests is not None:
            req_val = metrics.get("requests")
            if isinstance(req_val, bool) or not isinstance(req_val, (int, float)):
                req_val = getattr(client, "requests", None)
            if (
                not isinstance(req_val, bool)
                and isinstance(req_val, (int, float))
                and req_val >= self.max_requests
            ):
                return True
        if self.max_tokens is not None:
            tok_val = metrics.get("input_tokens")
            if isinstance(tok_val, bool) or not isinstance(tok_val, (int, float)):
                tok_val = getattr(client, "input_tokens", None)
            if (
                not isinstance(tok_val, bool)
                and isinstance(tok_val, (int, float))
                and tok_val >= self.max_tokens
            ):
                return True
        return False


class _BudgetExhausted(Exception):
    """Internal control-flow signal raised atomically when a SearchBudget is hit."""


def _read_client_counts(client) -> tuple[int, int]:
    """Read (requests, input_tokens) safely from a Jev client or test mock."""
    metrics_fn = getattr(client, "metrics", None)
    metrics = metrics_fn() if callable(metrics_fn) else {}
    if not isinstance(metrics, dict):
        metrics = {}
    req_val = metrics.get("requests")
    if isinstance(req_val, bool) or not isinstance(req_val, (int, float)):
        req_val = getattr(client, "requests", 0)
    if isinstance(req_val, bool) or not isinstance(req_val, (int, float)):
        req_val = 0
    tok_val = metrics.get("input_tokens")
    if isinstance(tok_val, bool) or not isinstance(tok_val, (int, float)):
        tok_val = getattr(client, "input_tokens", 0)
    if isinstance(tok_val, bool) or not isinstance(tok_val, (int, float)):
        tok_val = 0
    return int(req_val), int(tok_val)


class _BudgetedClient:
    """Thread-safe per-search proxy enforcing SearchBudget atomically across waves."""

    def __init__(self, client, budget: SearchBudget, *, start_t: float | None = None):
        self._client = client
        self._budget = budget
        self._lock = threading.Lock()
        self._start_t = time.perf_counter() if start_t is None else start_t
        self._base_requests, self._base_tokens = _read_client_counts(client)
        self._reserved_requests = 0
        self._hit = False

    @property
    def hit(self) -> bool:
        with self._lock:
            return self._hit

    def _delta_counts_locked(self) -> tuple[int, int]:
        cur_req, cur_tok = _read_client_counts(self._client)
        # Account for both in-flight reservations and any client-level retries.
        req_used = max(self._reserved_requests, cur_req - self._base_requests)
        tok_used = max(0, cur_tok - self._base_tokens)
        return req_used, tok_used

    def exhausted(self) -> bool:
        with self._lock:
            if self._hit:
                return True
            if (
                self._budget.max_seconds is not None
                and (time.perf_counter() - self._start_t) >= self._budget.max_seconds
            ):
                self._hit = True
                return True
            req_used, tok_used = self._delta_counts_locked()
            if (
                self._budget.max_requests is not None
                and req_used >= self._budget.max_requests
            ):
                self._hit = True
                return True
            if (
                self._budget.max_tokens is not None
                and tok_used >= self._budget.max_tokens
            ):
                self._hit = True
                return True
            return False

    def ask(self, state, questions, images, **kwargs):
        _check_cancelled(self._client)
        with self._lock:
            if self._hit:
                raise _BudgetExhausted("search budget exhausted")
            if (
                self._budget.max_seconds is not None
                and (time.perf_counter() - self._start_t) >= self._budget.max_seconds
            ):
                self._hit = True
                raise _BudgetExhausted("search time budget exhausted")
            req_used, tok_used = self._delta_counts_locked()
            if (
                self._budget.max_tokens is not None
                and tok_used >= self._budget.max_tokens
            ):
                self._hit = True
                raise _BudgetExhausted("search token budget exhausted")
            if (
                self._budget.max_requests is not None
                and req_used + 1 > self._budget.max_requests
            ):
                self._hit = True
                raise _BudgetExhausted("search request budget exhausted")
            self._reserved_requests = req_used + 1
        return self._client.ask(state, questions, images, **kwargs)

    def metrics(self, *args, **kwargs):
        return self._client.metrics(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._client, name)


def _check_cancelled(client, cancel_event=None) -> None:
    """Raise SearchCancelledError immediately if cancellation has been requested."""
    ev = cancel_event
    if ev is None:
        raw = getattr(client, "_cancel_event", None)
        if isinstance(raw, threading.Event):
            ev = raw
    if ev is not None and ev.is_set() is True:
        raise SearchCancelledError("Search cancelled")


class _CancellableClient:
    """Thin proxy enforcing cooperative cancel_event before every client.ask() dispatch."""

    def __init__(self, client, cancel_event: threading.Event):
        self._client = client
        self._cancel_event = cancel_event

    def ask(self, state, questions, images, **kwargs):
        if self._cancel_event.is_set():
            raise SearchCancelledError("Search cancelled")
        return self._client.ask(state, questions, images, **kwargs)

    def metrics(self, *args, **kwargs):
        return self._client.metrics(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._client, name)


def _wrap_budget_client(client, budget, cancel_event=None):
    if cancel_event is not None and getattr(client, "_cancel_event", None) is not cancel_event:
        client = _CancellableClient(client, cancel_event)
    if budget is None or isinstance(client, _BudgetedClient):
        return client
    return _BudgetedClient(client, budget)


def _budget_exhausted(budget, client, start_t) -> bool:
    if isinstance(client, _BudgetedClient):
        return client.exhausted()
    return budget is not None and start_t is not None and budget.exhausted(client, start_t)


def _box_contains(box, cx: float, cy: float) -> bool:
    x, y, w, h = box
    return x <= cx < x + w and y <= cy < y + h


def _select_top_spatially(items, cap: int, shape):
    """Select up to `cap` (box, score) pairs, stratifying equal-score ties across all 4 quadrants."""
    if cap <= 0:
        return [], bool(items)
    if len(items) <= cap:
        return sorted(items, key=lambda p: -p[1]), False
    bh, bw = shape[:2]
    half_x, half_y = bw / 2.0, bh / 2.0
    grouped: dict[float, list] = {}
    for box, score in items:
        key = round(float(score), 6)
        grouped.setdefault(key, []).append((box, score))
    selected = []
    for key in sorted(grouped, reverse=True):
        group = grouped[key]
        remaining = cap - len(selected)
        if remaining <= 0:
            break
        if len(group) <= remaining:
            selected.extend(group)
            continue
        buckets = [[], [], [], []]
        for box, score in group:
            cx = box[0] + box[2] / 2.0
            cy = box[1] + box[3] / 2.0
            q_idx = (0 if cy < half_y else 2) + (0 if cx < half_x else 1)
            buckets[q_idx].append((box, score))
        for bucket in buckets:
            bucket.sort(
                key=lambda p: (
                    p[0][0] + p[0][2] / 2.0,
                    p[0][1] + p[0][3] / 2.0,
                    p[0][0],
                    p[0][1],
                )
            )
        quotas = [0, 0, 0, 0]
        left = remaining
        while left > 0:
            progressed = False
            for q_idx in range(4):
                if left <= 0:
                    break
                if quotas[q_idx] < len(buckets[q_idx]):
                    quotas[q_idx] += 1
                    left -= 1
                    progressed = True
            if not progressed:
                break
        for q_idx, k in enumerate(quotas):
            if k <= 0:
                continue
            bucket = buckets[q_idx]
            n = len(bucket)
            if k == 1:
                selected.append(bucket[n // 2])
            elif k >= n:
                selected.extend(bucket)
            else:
                for i in range(k):
                    selected.append(bucket[(i * (n - 1)) // (k - 1)])
        break
    return selected, True


def _composite_bgra_to_bgr(arr):
    """Alpha-composite 4-channel BGRA onto a contrasting solid matte (matching imaging.py)."""
    color = arr[:, :, :3]
    alpha = arr[:, :, 3]
    if int(alpha.min()) == 255:
        return color.copy()
    gray = cv.cvtColor(color, cv.COLOR_BGR2GRAY)
    weight = alpha.astype(np.uint16)
    dark = int((weight * gray).sum(dtype=np.uint64)) < 128 * int(
        weight.sum(dtype=np.uint64)
    )
    matte = 255 if dark else 0
    opacity = weight[:, :, None]
    return ((color.astype(np.uint16) * opacity + matte * (255 - opacity) + 127) // 255).astype(
        np.uint8
    )


def _extract_valid_reference_arrays(reference_images):
    """Return up to MAX_REFERENCE_IMAGES non-empty BGR uint8 arrays."""
    if reference_images is None:
        return []
    candidates = (
        [reference_images]
        if isinstance(reference_images, np.ndarray)
        else list(reference_images)
    )
    valid = []
    for item in candidates:
        if not isinstance(item, np.ndarray) or item.size == 0 or item.ndim < 2:
            continue
        if item.shape[0] <= 0 or item.shape[1] <= 0:
            continue
        arr = item
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        if arr.ndim == 2:
            arr = cv.cvtColor(arr, cv.COLOR_GRAY2BGR)
        elif arr.ndim == 3 and arr.shape[2] == 3:
            pass
        elif arr.ndim == 3 and arr.shape[2] == 4:
            arr = _composite_bgra_to_bgr(arr)
        elif arr.ndim == 3 and arr.shape[2] == 1:
            arr = cv.cvtColor(arr, cv.COLOR_GRAY2BGR)
        else:
            continue
        valid.append(arr)
        if len(valid) >= MAX_REFERENCE_IMAGES:
            break
    return valid


def _prepare_reference_assets(reference_images):
    """Encode up to 6 non-empty reference images once via frame(ref, 280).

    Returns (ref_state_fields, ref_images_dict, has_refs):
      - 0 refs: ({}, {}, False)
      - 1 ref:  ({"reference_image": "img-ref-0"}, {"img-ref-0": Image}, True)
      - >1 refs: ({"reference_images": ["img-ref-0", ...]}, {"img-ref-0": Image, ...}, True)
    """
    valid = _extract_valid_reference_arrays(reference_images)
    if not valid:
        return {}, {}, False
    ref_images = {}
    tags = []
    for i, ref in enumerate(valid):
        tag = f"img-ref-{i}"
        encoded, _ = frame(ref, 280)
        ref_images[tag] = encoded
        tags.append(tag)
    if len(tags) == 1:
        return {"reference_image": tags[0]}, ref_images, True
    return {"reference_images": tags}, ref_images, True


def _resolve_ref_assets(ref_assets=None, reference_images=None):
    """Use pre-encoded ref_assets when provided, otherwise encode reference_images once."""
    if ref_assets is not None:
        return ref_assets
    if reference_images is not None:
        return _prepare_reference_assets(reference_images)
    return _EMPTY_REF_ASSETS


def _ref_state_key(ref_state):
    if "reference_images" in ref_state:
        return "reference_images"
    if "reference_image" in ref_state:
        return "reference_image"
    return None


def _default_ref_query(ref_state):
    if "reference_images" in ref_state:
        return "the subject shown in reference_images"
    return "the subject shown in reference_image"


def _ref_match_clause(ref_key, *, mismatch=False):
    # A match needs one relevant example. A visual mismatch must rule out all of them.
    if ref_key == "reference_images":
        quantifier = "every" if mismatch else "any"
        return f"{quantifier} relevant example in `reference_images`"
    return "`reference_image`"


def _ref_guidance(ref_key):
    if ref_key == "reference_images":
        return (
            "One matching example is sufficient. Ignore examples for other targets. "
            "Allow scale, pose, lighting, or background variation while preserving exact identity."
        )
    return (
        "Match using BOTH the text description in `target` and the visual example in "
        "`reference_image` (allow scale, pose, lighting, or background variation "
        "while preserving exact identity)."
    )


def _id_choice_criteria_for_ref(ref_key):
    example = _ref_match_clause(ref_key)
    all_examples = _ref_match_clause(ref_key, mismatch=True)
    fwd = {
        "wrong_object": (
            f"Completely wrong category of person, creature, symbol, or object compared "
            f"to `target` and {all_examples}, background clutter, an unrelated prop or "
            f"accessory, or a tiny unidentifiable fragment."
        ),
        "similar_decoy": (
            f"A lookalike decoy that contradicts `target` or differs in identity, key "
            f"shape, or distinguishing visual features from {all_examples}, or a "
            f"disembodied limb/scrap without a recognizable subject."
        ),
        "exact_match": (
            f"Recognizable centered subject faithfully matching BOTH `target` and the "
            f"visual identity shown in {example} (scale, pose, lighting, background "
            f"variation, small scale, minor blur, or partial foreground occlusion is fine)."
        ),
    }
    rev = {opt: fwd[opt] for opt in ("exact_match", "similar_decoy", "wrong_object")}
    return fwd, rev


_CLAUSE_PREFIXES = (
    "and ",
    "or ",
    "but ",
    "with ",
    "without ",
    "wearing ",
    "holding ",
    "carrying ",
    "standing ",
    "sitting ",
    "near ",
    "next to ",
    "in ",
    "on ",
    "under ",
    "who ",
    "that ",
    "which ",
)


def parse_find_queries(raw):
    """Split a comma-separated --find string into unique trimmed categories in order.

    Preserves single descriptive sentences that use commas for Oxford-comma attribute
    lists or modifier clauses (e.g. 'a figure in a striped shirt, hat, and glasses')
    instead of splitting them into broken fragment categories like 'and glasses'.
    """
    if not isinstance(raw, str):
        return []
    stripped = raw.strip()
    if not stripped:
        return []
    parts = [part.strip() for part in stripped.split(",") if part.strip()]
    if not parts:
        return []
    if len(parts) >= 2 and any(
        p.lower().startswith(_CLAUSE_PREFIXES) for p in parts[1:]
    ):
        return [stripped]
    seen = set()
    queries = []
    for cleaned in parts:
        key = cleaned.lower()
        if key in seen:
            continue
        seen.add(key)
        queries.append(cleaned)
    return queries


def iou(a, b):
    x, y, w, h = a
    u, v, s, t = b
    overlap = max(0, min(x + w, u + s) - max(x, u)) * max(
        0, min(y + h, v + t) - max(y, v)
    )
    return overlap / (w * h + s * t - overlap)


def spans(length, count):
    """Cover the axis end-to-end with 25% overlap, allowing a partial pixel."""
    width = math.ceil(length / (1 + 0.75 * (count - 1)))
    return [
        (round(i * (length - width) / max(1, count - 1)), width) for i in range(count)
    ]


def split(region, max_side=520):
    x, y, w, h = region

    def count(n):
        return max(1, math.ceil((n / max_side - 0.25) / 0.75))

    return [
        (x + a, y + b, s, t)
        for b, t in spans(h, count(h))
        for a, s in spans(w, count(w))
    ]


def frame(image, side, *, jpeg=False):
    h, w = image.shape[:2]
    scale = side / max(w, h)
    a, b = max(1, round(w * scale)), max(1, round(h * scale))
    pixels = cv.resize(
        image, (a, b), interpolation=cv.INTER_AREA if scale < 1 else cv.INTER_LINEAR
    )
    dx, dy = max(0, 280 - a), max(0, 280 - b)
    pixels = cv.copyMakeBorder(
        pixels, dy // 2, dy - dy // 2, dx // 2, dx - dx // 2, cv.BORDER_CONSTANT
    )
    return encode(pixels, jpeg=jpeg), (dx // 2, dy // 2, a, b)


def unmap(box, transform, region):
    """Clip the prediction to actual image content, then round once in source pixels."""
    x, y, w, h = region
    ox, oy, a, b = transform

    def axis(lo, hi, offset, size, extent):
        def edge(v):
            return round(extent * min(1, max(0, (v * max(280, size) - offset) / size)))

        return edge(lo), edge(hi)

    x0, x1 = axis(box["left"], box["right"], ox, a, w)
    y0, y1 = axis(box["top"], box["bottom"], oy, b, h)
    if x1 <= x0 or y1 <= y0:
        return None
    return (x + x0, y + y0, x1 - x0, y1 - y0)


def zoom(box, shape, scale):
    x, y, w, h = box
    side = round(scale * max(w, h))
    height, width = shape[:2]
    left = max(0, min(width - side, round(x + (w - side) / 2)))
    top = max(0, min(height - side, round(y + (h - side) / 2)))
    return (left, top, min(side, width), min(side, height))


def cut(board, region):
    x, y, w, h = region
    return board[y : y + h, x : x + w]


def locate(client, board, reference, region):
    image, trans = frame(
        cut(board, region), min(1568, max(560, round(1.5 * max(region[2:])))), jpeg=True
    )
    questions = {
        "locate": {
            "type": "box",
            "instructions": "Bound the exact symbol in `tile` matching `reference`. Ignore blur and background clutter.",
        },
        "present": {
            "type": "noul",
            "instructions": "Does `tile` contain the exact symbol shown in `reference`?",
            "criteria": {
                "true": "The exact symbol from `reference` is present inside `tile`.",
                "false": "Only other symbols, decoys, or background clutter appear in `tile`.",
            },
        },
    }
    ans = client.ask(
        {"reference": REF, "tile": "img-tile"},
        questions,
        {REF: reference, "img-tile": image},
    )["answers"]
    return {
        "box_xywh": region,
        "score": ans["present"]["noul"],
        "confidence": ans["locate"].get("confidence"),
        "proposal": unmap(ans["locate"]["box"], trans, region),
    }


def fuse(boxes, weights=None):
    """Average edges together so rounding cannot push a box off the board."""
    edges = [(x, y, x + w, y + h) for x, y, w, h in boxes]
    x, y, r, b = map(round, np.average(edges, axis=0, weights=weights).tolist())
    return x, y, max(1, r - x), max(1, b - y)


def cluster(regions, iou_threshold=0.3):
    """Fuse agreeing views in board space before spending close-ups on them."""

    def strength(r):
        conf = r["confidence"]
        weight = max(0.25, conf) if conf is not None else 0.5
        return r["score"] * weight

    groups = []
    for r in sorted(regions, key=strength, reverse=True):
        if not r["proposal"]:
            continue
        for group in groups:
            if iou(group[0]["proposal"], r["proposal"]) >= iou_threshold:
                group.append(r)
                break
        else:
            groups.append([r])
    for g in sorted(groups, key=lambda g: sum(map(strength, g)), reverse=True):
        merged = fuse(
            [r["proposal"] for r in g],
            weights=[max(0.001, strength(r)) for r in g],
        )
        yield merged, len(g)


def verify(client, board, reference, candidates):
    """One request for every close-up, each paired with a masked control."""
    questions, images, checks = {}, {REF: reference}, []
    for i, (box, support) in enumerate(candidates):
        region = zoom(box, board.shape, 1.75)
        pixels = cut(board, region)
        name, control = f"img-view-{i}", f"img-hide-{i}"
        images[name], trans = frame(pixels, 448, jpeg=True)
        masked = pixels.copy()
        x, y, w, h = box
        left, top = x - region[0], y - region[1]
        masked[top : top + h, left : left + w] = 0
        images[control], _ = frame(masked, 448, jpeg=True)
        for kind, tag in (("show", name), ("hide", control)):
            questions[f"{kind}{i}"] = {
                "type": "noul",
                "instructions": {
                    "question": "Does the center of `closeup` contain the same complete symbol as `reference`?",
                    "closeup": tag,
                    "ignore": "blur, color, and inverted contrast",
                    "reject": "fragments, altered strokes or different junctions",
                },
            }
        questions[f"box{i}"] = {
            "type": "box",
            "instructions": {
                "task": "Tightly bound the central symbol in `closeup` matching `reference`.",
                "closeup": name,
            },
        }
        checks.append(
            {"box_xywh": region, "coarse": box, "support": support, "transform": trans}
        )
    answers = client.ask({"reference": REF}, questions, images)["answers"]
    for i, c in enumerate(checks):
        box = unmap(answers[f"box{i}"]["box"], c.pop("transform"), c["box_xywh"])
        score = answers[f"show{i}"]["noul"]
        hidden = answers[f"hide{i}"]["noul"]
        drop = round(score - hidden, 4)
        agreement = iou(box, c["coarse"]) if box else 0
        c.update(
            proposal=box,
            score=score,
            hidden=hidden,
            causal_drop=drop,
            overlap=agreement,
            accepted=(
                score > 0.5
                and hidden <= 0.5
                and drop >= PURE_VERIFY_MIN_DROP
                and agreement >= 0.25
            ),
        )
        if c["accepted"]:
            c["estimate"] = midpoint(c["coarse"], box, board.shape)
    return checks


def midpoint(coarse, fine, shape):
    """Blend centers and sizes, guarding against a collapsed or runaway extent."""
    dims, origins = [], []
    for axis, boundary in enumerate(shape[1::-1]):
        a, b = coarse[axis + 2], fine[axis + 2]
        length = round((a + b) / 2) if 0.5 * a <= b <= 2 * a else a
        center = (coarse[axis] + a / 2 + fine[axis] + b / 2) / 2
        origins.append(min(boundary - length, max(0, round(center - length / 2))))
        dims.append(length)
    return tuple(origins + dims)


def frontier(client, board, reference):
    """For very large inputs, prune a coarse pyramid with batched region questions."""
    _check_cancelled(client)
    h, w = board.shape[:2]
    beam = [((0, 0, w, h), 1.0)]
    levels = []
    while True:
        _check_cancelled(client)
        # Preserve small details on dense boards within the concurrency budget.
        for side in (280, 384, 520):
            tiles = [b for region, _ in beam for b in split(region, side)]
            if len(tiles) <= MAX_TILES:
                return tiles, levels
        nodes = []
        for (x, y, a, b), prior in beam:
            for left, width in spans(a, 2 if a > 520 else 1):
                for top, height in spans(b, 2 if b > 520 else 1):
                    nodes.append(((x + left, y + top, width, height), prior))
        questions, images = {}, {REF: reference}
        for i, (region, _) in enumerate(nodes):
            tag = f"img-region-{i}"
            images[tag], _ = frame(cut(board, region), 672, jpeg=True)
            questions[str(i)] = {
                "type": "noul",
                "instructions": f"Could a small copy of `reference` appear anywhere in {tag}? Allow blur and color reversal.",
            }
        ans = client.ask({"reference": REF}, questions, images)["answers"]
        beam = [
            (b, prior * max(0.001, ans[str(i)]["noul"]))
            for i, (b, prior) in enumerate(nodes)
        ]
        levels.append(
            [
                {"box_xywh": b, "score": ans[str(i)]["noul"]}
                for i, (b, _) in enumerate(nodes)
            ]
        )
        beam = sorted(beam, key=lambda p: -p[1])[:2]


def search(client, board, reference, *, cancel_event=None):
    client = _wrap_budget_client(client, None, cancel_event=cancel_event)
    _check_cancelled(client, cancel_event)
    ref, _ = frame(reference, 280)
    tiles, levels = frontier(client, board, ref)
    _check_cancelled(client, cancel_event)
    with ThreadPoolExecutor(len(tiles)) as pool:
        regions = list(
            pool.map(lambda region: locate(client, board, ref, region), tiles)
        )
    _check_cancelled(client, cancel_event)
    candidates = list(cluster(regions))[:6]
    checks = verify(client, board, ref, candidates) if candidates else []
    hits = [c for c in checks if c["accepted"]]
    waves = len(levels) + 1 + bool(checks)
    # Identity passed but geometry did not. Re-center once, still requiring
    # both the deletion control and agreement with the new close-up.
    if not hits:
        retry = [
            (fuse([c["coarse"], c["proposal"]]), c["support"])
            for c in checks
            if (c["score"] > 0.5 or c["support"] >= 2)
            and c["hidden"] <= 0.5
            and c["overlap"] > 0
        ]
        if retry:
            _check_cancelled(client, cancel_event)
            again = verify(client, board, ref, retry)
            for c in again:
                c["recentered"] = True
            checks.extend(again)
            hits = [c for c in again if c["accepted"]]
            waves += 1
    hits.sort(
        key=lambda c: (round(c["score"] - c["hidden"], 6), c["score"]),
        reverse=True,
    )
    unique = hits and all(
        iou(c["proposal"], hits[0]["proposal"]) > 0.3 for c in hits[1:]
    )
    if unique:
        hits[0]["winner"] = True
    box = hits[0]["estimate"] if unique else None
    return {
        "mode": "pure",
        "status": "found" if box else "uncertain",
        "box_xywh": box,
        "presence": hits[0]["score"] if unique else None,
        "hidden": hits[0]["hidden"] if unique else None,
        "causal_drop": (
            round(hits[0]["score"] - hits[0]["hidden"], 4)
            if unique
            and hits[0].get("score") is not None
            and hits[0].get("hidden") is not None
            else None
        ),
        "peak_visible": max((c["score"] for c in checks), default=0),
        "waves": waves,
        "levels": levels,
        "regions": regions,
        "checks": checks,
    }


_LOG = logging.getLogger(__name__)


def _make_emitter(on_event):
    """Build a thread-safe, fault-isolated callback for real-time search events."""
    if on_event is None:
        return lambda _payload: None
    lock = threading.Lock()

    def emit(payload):
        try:
            with lock:
                on_event(payload)
        except Exception:  # noqa: BLE001 - user listener errors must never abort search
            _LOG.debug("on_event listener raised during search", exc_info=True)

    return emit


def _screen_query_tiles(
    client,
    board,
    query,
    tiles,
    *,
    emit=None,
    masked=False,
    wave=0,
    ref_assets=None,
    reference_images=None,
    budget=None,
    start_t=None,
):
    """Score overlapping tiles in parallel batches of <= SCREEN_CHUNK_SIZE."""
    if _budget_exhausted(budget, client, start_t):
        return []
    ref_state, ref_images, has_refs = _resolve_ref_assets(ref_assets, reference_images)
    ref_key = _ref_state_key(ref_state) if has_refs else None
    example = _ref_match_clause(ref_key) if has_refs else None
    chunks = [
        tiles[i : i + SCREEN_CHUNK_SIZE]
        for i in range(0, len(tiles), SCREEN_CHUNK_SIZE)
    ]
    total = len(tiles)
    progress = {"done": 0}
    progress_lock = threading.Lock()
    if has_refs:
        guide = _ref_guidance(ref_key)
        if masked:
            q_text = (
                f"Ignoring any solid gray masked-out boxes, is ANY OTHER unmasked instance "
                f"matching `target` and {example} visible anywhere inside `tile`? "
                f"{guide} Answer yes even if the subject is small or partially occluded."
            )
            c_true = (
                f"At least one unmasked visual match for `target` and {example} "
                f"still appears inside `tile`."
            )
            c_false = (
                "Only unrelated people, objects, background, or already-masked solid gray "
                "boxes appear in `tile`."
            )
        else:
            q_text = (
                f"Is a subject matching `target` and {example} visible anywhere inside "
                f"`tile`? {guide} Answer yes even if the subject is small or partially occluded."
            )
            c_true = (
                f"A plausible visual match for `target` and {example} appears inside `tile`."
            )
            c_false = "Only unrelated people, objects, symbols, or background appear in `tile`."
    elif masked:
        q_text = (
            "Ignoring any solid gray masked-out boxes, is ANY OTHER unmasked instance "
            "of `target` visible anywhere inside `tile`? "
            "Answer yes even if the subject is small or partially occluded."
        )
        c_true = (
            "At least one unmasked visual match for `target` still appears inside `tile`."
        )
        c_false = (
            "Only unrelated people, objects, background, or already-masked solid gray "
            "boxes appear in `tile`."
        )
    else:
        q_text = (
            "Is `target` visible anywhere inside `tile`? "
            "Answer yes even if the subject is small or partially occluded."
        )
        c_true = "A plausible visual match for `target` appears inside `tile`."
        c_false = "Only unrelated people, objects, symbols, or background appear in `tile`."

    def run_chunk(chunk):
        _check_cancelled(client)
        if _budget_exhausted(budget, client, start_t):
            return []
        questions, images = {}, dict(ref_images)
        for i, region in enumerate(chunk):
            tag = f"img-region-{i}"
            # Keep 2K-5K tiles at 1:1 native detail (capped at 1024 px) so tiny targets stay sharp.
            side = min(1024, max(560, max(region[2:])))
            images[tag], _ = frame(cut(board, region), side, jpeg=True)
            questions[str(i)] = {
                "type": "noul",
                "instructions": {"question": q_text, "tile": tag},
                "criteria": {"true": c_true, "false": c_false},
            }
        state = {"target": query, **ref_state} if has_refs else {"target": query}
        try:
            ans = client.ask(state, questions, images)["answers"]
        except _BudgetExhausted:
            return []
        results = []
        for i, region in enumerate(chunk):
            score = ans[str(i)]["noul"]
            results.append((region, score))
            if emit is not None:
                with progress_lock:
                    progress["done"] += 1
                    done = progress["done"]
                emit(
                    {
                        "type": "screen_tile",
                        "wave": wave,
                        "box_xywh": list(region),
                        "score": score,
                        "done": done,
                        "total": total,
                    }
                )
        return results

    if len(chunks) == 1:
        return run_chunk(chunks[0])
    with ThreadPoolExecutor(min(MAX_WORKERS_PARALLEL, len(chunks))) as pool:
        return [item for part in pool.map(run_chunk, chunks) for item in part]


def _select_screen_tiles(shape):
    """Return Wave-0 screen tiles iff the board enters the single-wave screening regime."""
    h, w = shape[:2]
    full = (0, 0, w, h)
    for side in (384, 520, 672):
        if len(split(full, side)) <= MAX_TILES:
            return None
    for side in (520, 672, 840, 960):
        tiles = split(full, side)
        if len(tiles) <= MAX_SCREEN_TILES:
            return tiles
    return None


def _screen_tiles_multi_category(
    client,
    board,
    queries,
    tiles,
    *,
    emit=None,
    ref_assets=None,
    budget=None,
    start_t=None,
):
    """Screen all C categories over each shared tile in `state` ONCE (C× fewer uploads)."""
    ref_state, ref_images, has_refs = _resolve_ref_assets(ref_assets)
    ref_key = _ref_state_key(ref_state) if has_refs else None
    example = _ref_match_clause(ref_key) if has_refs else None
    if has_refs:
        guide = _ref_guidance(ref_key)
        q_text = (
            f"Is a subject matching `target` and {example} visible anywhere inside "
            f"`tile`? {guide} Answer yes even if the subject is small or partially occluded."
        )
        c_true = (
            f"A plausible visual match for `target` and {example} appears inside `tile`."
        )
        c_false = "Only unrelated people, objects, symbols, or background appear in `tile`."
    else:
        q_text = (
            "Is `target` visible anywhere inside `tile`? "
            "Answer yes even if the subject is small or partially occluded."
        )
        c_true = "A plausible visual match for `target` appears inside `tile`."
        c_false = "Only unrelated people, objects, symbols, or background appear in `tile`."

    questions = {
        f"cat_{cat_idx}": {
            "type": "noul",
            "instructions": {"target": cat_query, "question": q_text},
            "criteria": {"true": c_true, "false": c_false},
        }
        for cat_idx, cat_query in enumerate(queries)
    }
    total = len(tiles)
    progress = {"done": 0}
    progress_lock = threading.Lock()
    budget_hit = {"value": False}

    def run_tile(region):
        _check_cancelled(client)
        if _budget_exhausted(budget, client, start_t):
            budget_hit["value"] = True
            return None
        side = min(1024, max(560, max(region[2:])))
        tile_img, _ = frame(cut(board, region), side, jpeg=True)
        state = {"tile": "img-tile", **ref_state} if has_refs else {"tile": "img-tile"}
        images = {**ref_images, "img-tile": tile_img} if has_refs else {"img-tile": tile_img}
        try:
            ans = client.ask(state, questions, images)["answers"]
        except _BudgetExhausted:
            budget_hit["value"] = True
            return None
        scores = [ans[f"cat_{cat_idx}"]["noul"] for cat_idx in range(len(queries))]
        if emit is not None:
            with progress_lock:
                progress["done"] += 1
                done = progress["done"]
            for cat_idx, (cat_query, score) in enumerate(
                zip(queries, scores, strict=True)
            ):
                emit(
                    {
                        "type": "screen_tile",
                        "wave": 0,
                        "box_xywh": list(region),
                        "score": score,
                        "done": done,
                        "total": total,
                        "category": cat_query,
                        "category_index": cat_idx,
                    }
                )
        return (region, scores)

    if len(tiles) == 1:
        tile_results = [run_tile(tiles[0])]
    else:
        with ThreadPoolExecutor(min(MAX_WORKERS_PARALLEL, len(tiles))) as pool:
            tile_results = list(pool.map(run_tile, tiles))

    hot_cap = min(MAX_SCREEN_TILES, max(MAX_TILES, MAX_TILES_ALL))
    frontiers = {}
    capped_cats = {}
    for cat_idx in range(len(queries)):
        scored = [
            (item[0], item[1][cat_idx]) for item in tile_results if item is not None
        ]
        cat_level = [{"box_xywh": list(b), "score": s} for b, s in scored]
        hot_candidates = [(b, s) for b, s in scored if s >= MIN_SCREEN_SCORE_ALL]
        chosen, was_capped = _select_top_spatially(hot_candidates, hot_cap, board.shape)
        frontiers[cat_idx] = (
            [b for b, _ in chosen],
            [cat_level] if cat_level else [],
        )
        capped_cats[cat_idx] = was_capped
    return frontiers, budget_hit["value"], capped_cats


def frontier_query(
    client,
    board,
    query,
    *,
    max_hot_tiles=MAX_TILES,
    min_screen_score=MIN_SCREEN_SCORE,
    find_all=False,
    emit=None,
    ref_assets=None,
    reference_images=None,
    budget=None,
    start_t=None,
    _stats=None,
):
    """Prune or screen a coarse overlapping pyramid for reference-free or multimodal search.

    Standard boards (<= 1920x1080) tile directly into <= MAX_TILES (12) tiles.
    Large 2K-5K boards (e.g. 2560x1595, 3840x2160 spreads) screen all overlapping
    native-res tiles (<= MAX_SCREEN_TILES = 36, preferring 520 px tiles when they
    fit <= 36) in one parallel batched wave so tiny 30-60 px subjects stay sharp.
    Boards larger than 5K prune coarse 2x2 quadrants at 1024 px first; when
    ``find_all=True``, all quadrants >= ``min_screen_score`` (up to ``hot_cap``)
    are kept with spatially-stratified tie-breaking rather than truncating to ``[:2]``.
    """
    resolved_refs = _resolve_ref_assets(ref_assets, reference_images)
    h, w = board.shape[:2]
    beam = [((0, 0, w, h), 1.0)]
    levels = []
    hot_cap = min(MAX_SCREEN_TILES, max(MAX_TILES, max_hot_tiles))
    while True:
        for side in (384, 520, 672):
            tiles = [b for region, _ in beam for b in split(region, side)]
            if len(tiles) <= MAX_TILES:
                return tiles, levels
        if _budget_exhausted(budget, client, start_t):
            return [], levels
        for side in (520, 672, 840, 960):
            tiles = [b for region, _ in beam for b in split(region, side)]
            if len(tiles) <= MAX_SCREEN_TILES:
                scored = _screen_query_tiles(
                    client,
                    board,
                    query,
                    tiles,
                    emit=emit,
                    ref_assets=resolved_refs,
                    budget=budget,
                    start_t=start_t,
                )
                if scored:
                    levels.append(
                        [{"box_xywh": list(b), "score": s} for b, s in scored]
                    )
                hot_candidates = [(b, s) for b, s in scored if s >= min_screen_score]
                chosen, was_capped = _select_top_spatially(
                    hot_candidates, hot_cap, board.shape
                )
                if was_capped and _stats is not None:
                    _stats["frontier_capped"] = True
                return [b for b, _ in chosen], levels
        nodes = []
        for (x, y, a, b), prior in beam:
            for left, width in spans(a, 2 if a > 960 else 1):
                for top, height in spans(b, 2 if b > 960 else 1):
                    nodes.append(((x + left, y + top, width, height), prior))
        scored_nodes = _screen_query_tiles(
            client,
            board,
            query,
            [b for b, _ in nodes],
            emit=emit,
            ref_assets=resolved_refs,
            budget=budget,
            start_t=start_t,
        )
        if not scored_nodes:
            return [], levels
        levels.append([{"box_xywh": list(b), "score": s} for b, s in scored_nodes])
        prior_by_box = {b: prior for b, prior in nodes}
        if find_all:
            kept = [
                (b, prior_by_box.get(b, 1.0) * max(0.001, s))
                for b, s in scored_nodes
                if s >= min_screen_score
            ]
            beam, was_capped = _select_top_spatially(kept, hot_cap, board.shape)
            if was_capped and _stats is not None:
                _stats["frontier_capped"] = True
            if not beam:
                return [], levels
        else:
            beam = [
                (b, prior_by_box.get(b, 1.0) * max(0.001, s))
                for b, s in scored_nodes
            ]
            beam = sorted(beam, key=lambda p: -p[1])[:2]


def _expand_box(box, shape, *, frac=TIGHT_BOX_MARGIN_FRAC, min_pad=1):
    """Expand a box symmetrically outward by frac of width/height, clamped to board bounds."""
    x, y, w, h = box
    bh, bw = shape[:2]
    px = max(min_pad, round(w * frac)) if w > 0 else 0
    py = max(min_pad, round(h * frac)) if h > 0 else 0
    x0 = max(0, x - px)
    y0 = max(0, y - py)
    x1 = min(bw, x + w + px)
    y1 = min(bh, y + h + py)
    return (x0, y0, max(1, x1 - x0), max(1, y1 - y0))


def _mask_board_boxes(board, boxes, *, pad=GLOBAL_MASK_PAD_PX):
    """Paint solid neutral gray over verified hit boxes on a copy of board."""
    masked = board.copy()
    bh, bw = masked.shape[:2]
    for bx, by, bw_box, bh_box in boxes:
        x0 = max(0, bx - pad)
        y0 = max(0, by - pad)
        x1 = min(bw, bx + bw_box + pad)
        y1 = min(bh, by + bh_box + pad)
        if x1 > x0 and y1 > y0:
            masked[y0:y1, x0:x1] = NEUTRAL_MASK_VALUE
    return masked


def locate_query(
    client,
    board,
    query,
    region,
    *,
    detect_multi=False,
    mask_boxes=None,
    masked_hint=False,
    ref_assets=None,
    reference_images=None,
):
    """Score one overlapping tile for presence (Noul), location (Box), and optional multiplicity."""
    ref_state, ref_images, has_refs = _resolve_ref_assets(ref_assets, reference_images)
    ref_key = _ref_state_key(ref_state) if has_refs else None
    example = _ref_match_clause(ref_key) if has_refs else None
    pixels = cut(board, region)
    if mask_boxes:
        pixels = pixels.copy()
        rx, ry, rw, rh = region
        for bx, by, bw, bh in mask_boxes:
            pad = min(6, max(1, round(0.05 * min(bw, bh))))
            lx0 = max(0, bx - pad - rx)
            ly0 = max(0, by - pad - ry)
            lx1 = min(rw, bx + bw + pad - rx)
            ly1 = min(rh, by + bh + pad - ry)
            if lx1 > lx0 and ly1 > ly0:
                pixels[ly0:ly1, lx0:lx1] = NEUTRAL_MASK_VALUE
    image, trans = frame(
        pixels,
        min(1568, max(560, round(1.5 * max(region[2:])))),
        jpeg=True,
    )
    is_masked = bool(mask_boxes) or masked_hint
    if has_refs:
        guide = _ref_guidance(ref_key)
        if is_masked:
            questions = {
                "locate": {
                    "type": "box",
                    "instructions": (
                        f"Tightly bound another unmasked instance matching `target` and "
                        f"{example} inside `tile`, ignoring any solid gray masked-out "
                        f"rectangles. {guide}"
                    ),
                },
                "present": {
                    "type": "noul",
                    "instructions": (
                        f"Is another unmasked instance matching `target` and {example} "
                        f"clearly visible anywhere inside `tile` (ignoring solid gray "
                        f"masked-out rectangles)? {guide}"
                    ),
                    "criteria": {
                        "true": (
                            f"Another distinct unmasked visual match for `target` and "
                            f"{example} appears inside `tile`."
                        ),
                        "false": (
                            "Only unrelated people, objects, background, or already-masked gray rectangles "
                            "appear in `tile`."
                        ),
                    },
                },
            }
        else:
            questions = {
                "locate": {
                    "type": "box",
                    "instructions": (
                        f"Tightly bound the subject matching `target` and {example} "
                        f"inside `tile`. {guide}"
                    ),
                },
                "present": {
                    "type": "noul",
                    "instructions": (
                        f"Is a subject matching `target` and {example} clearly visible "
                        f"anywhere inside `tile`? {guide}"
                    ),
                    "criteria": {
                        "true": (
                            f"A clear visual match for `target` and {example} appears "
                            f"inside `tile`."
                        ),
                        "false": "Only unrelated people, objects, symbols, or background appear in `tile`.",
                    },
                },
            }
        if detect_multi:
            multi_inst = (
                f"How many distinct unmasked instances matching `target` and {example} "
                f"are visible in `tile`? {guide}"
                if is_masked
                else f"How many distinct instances matching `target` and {example} "
                f"are visible in `tile`? {guide}"
            )
            multi_criteria = {
                "none": (
                    f"No clear unmasked instance matching `target` and {example} "
                    f"is visible in `tile`."
                ),
                "one": (
                    f"Exactly one distinct unmasked instance matching `target` and "
                    f"{example} is visible in `tile`."
                ),
                "several": (
                    f"Two or more separate distinct unmasked instances matching "
                    f"`target` and {example} are visible in `tile`."
                ),
            }
            questions["multi"] = {
                "type": "choice",
                "instructions": multi_inst,
                "criteria": multi_criteria,
            }
            questions["multi_rev"] = {
                "type": "choice",
                "instructions": multi_inst,
                "criteria": {
                    opt: multi_criteria[opt] for opt in ("several", "one", "none")
                },
            }
    else:
        if is_masked:
            questions = {
                "locate": {
                    "type": "box",
                    "instructions": (
                        "Tightly bound another unmasked instance of `target` inside `tile`, "
                        "ignoring any solid gray masked-out rectangles."
                    ),
                },
                "present": {
                    "type": "noul",
                    "instructions": (
                        "Is another unmasked instance of `target` clearly visible anywhere inside `tile` "
                        "(ignoring solid gray masked-out rectangles)?"
                    ),
                    "criteria": {
                        "true": "Another distinct unmasked visual match for `target` appears inside `tile`.",
                        "false": (
                            "Only unrelated people, objects, background, or already-masked gray rectangles "
                            "appear in `tile`."
                        ),
                    },
                },
            }
        else:
            questions = {
                "locate": {
                    "type": "box",
                    "instructions": "Tightly bound `target` inside `tile`.",
                },
                "present": {
                    "type": "noul",
                    "instructions": "Is `target` clearly visible anywhere inside `tile`?",
                    "criteria": {
                        "true": "A clear visual match for `target` appears inside `tile`.",
                        "false": "Only unrelated people, objects, symbols, or background appear in `tile`.",
                    },
                },
            }
        if detect_multi:
            multi_inst = (
                "How many distinct unmasked instances of `target` are visible in `tile`?"
                if is_masked
                else "How many distinct instances of `target` are visible in `tile`?"
            )
            multi_criteria = {
                "none": "No clear unmasked instance of `target` is visible in `tile`.",
                "one": "Exactly one distinct unmasked instance of `target` is visible in `tile`.",
                "several": "Two or more separate distinct unmasked instances of `target` are visible in `tile`.",
            }
            questions["multi"] = {
                "type": "choice",
                "instructions": multi_inst,
                "criteria": multi_criteria,
            }
            questions["multi_rev"] = {
                "type": "choice",
                "instructions": multi_inst,
                "criteria": {
                    opt: multi_criteria[opt] for opt in ("several", "one", "none")
                },
            }
    state = (
        {"target": query, **ref_state, "tile": "img-tile"}
        if has_refs
        else {"target": query, "tile": "img-tile"}
    )
    images = {**ref_images, "img-tile": image} if has_refs else {"img-tile": image}
    ans = client.ask(state, questions, images)["answers"]
    prop = unmap(ans["locate"]["box"], trans, region)
    out = {
        "box_xywh": list(region),
        "score": ans["present"]["noul"],
        "confidence": ans["locate"].get("confidence"),
        "proposal": list(prop) if prop is not None else None,
    }
    if detect_multi:
        multi_opts = ("none", "one", "several")
        multi_ans = ans.get("multi")
        multi_rev_ans = ans.get("multi_rev")
        if isinstance(multi_ans, dict) and isinstance(multi_rev_ans, dict):
            fwd_p = choice_probabilities(multi_ans, multi_opts)
            rev_p = choice_probabilities(multi_rev_ans, multi_opts)
            avg_p = {opt: 0.5 * (fwd_p[opt] + rev_p[opt]) for opt in multi_opts}
            out["multi"] = max(avg_p, key=lambda opt: (avg_p[opt], multi_opts.index(opt)))
            out["multi_probabilities"] = {
                opt: round(avg_p[opt], 4) for opt in multi_opts
            }
        elif isinstance(multi_ans, dict):
            out["multi"] = multi_ans.get("choice")
        elif isinstance(multi_rev_ans, dict):
            out["multi"] = multi_rev_ans.get("choice")
        else:
            out["multi"] = None
    return out


def _locate_tile_with_ior(
    client,
    board,
    query,
    region,
    *,
    find_all=False,
    max_per_tile=IOR_MAX_PER_TILE,
    masked_hint=False,
    emit=None,
    ref_assets=None,
    reference_images=None,
    budget=None,
    start_t=None,
):
    """Locate target(s) in one tile, optionally running neutral-gray masked IOR."""
    _check_cancelled(client)
    if _budget_exhausted(budget, client, start_t):
        return []
    resolved_refs = _resolve_ref_assets(ref_assets, reference_images)
    try:
        first = locate_query(
            client,
            board,
            query,
            region,
            detect_multi=find_all,
            masked_hint=masked_hint,
            ref_assets=resolved_refs,
        )
    except _BudgetExhausted:
        return []
    if emit is not None:
        emit(
            {
                "type": "locate_tile",
                "wave": 1,
                "box_xywh": first["box_xywh"],
                "score": first["score"],
                "proposal": first["proposal"],
                "multi": first.get("multi"),
            }
        )
    detections = [first]
    if not find_all or first["score"] <= IOR_MIN_SCORE or first["proposal"] is None:
        return detections
    multi = first.get("multi")
    if multi == "none":
        return detections
    if multi != "several" and first["score"] < IOR_PROBE_ONE_MIN_SCORE:
        return detections

    masked_boxes = [tuple(first["proposal"])]
    max_rounds = (max_per_tile - 1) if multi == "several" else 1
    round_idx = 0
    consecutive_repeats = 0
    total_repeats = 0
    budget_stopped = False
    while round_idx < max_rounds and len(detections) < max_per_tile:
        _check_cancelled(client)
        if _budget_exhausted(budget, client, start_t):
            budget_stopped = True
            break
        round_idx += 1
        try:
            nxt = locate_query(
                client,
                board,
                query,
                region,
                detect_multi=True,
                mask_boxes=masked_boxes,
                masked_hint=True,
                ref_assets=resolved_refs,
            )
        except _BudgetExhausted:
            budget_stopped = True
            break
        nxt["ior_round"] = round_idx
        if emit is not None:
            emit(
                {
                    "type": "ior_mask",
                    "wave": 1,
                    "tile_xywh": list(region),
                    "masked_boxes": [list(b) for b in masked_boxes],
                    "round": round_idx,
                    "score": nxt["score"],
                    "proposal": nxt["proposal"],
                    "multi": nxt.get("multi"),
                }
            )
        if nxt["score"] <= IOR_MIN_SCORE or nxt["proposal"] is None:
            break
        prop_t = tuple(nxt["proposal"])
        if any(iou(prop_t, mb) > 0.35 for mb in masked_boxes):
            if consecutive_repeats >= 1 or total_repeats >= 2:
                break
            consecutive_repeats += 1
            total_repeats += 1
            masked_boxes.append(_expand_box(prop_t, board.shape, frac=0.12, min_pad=4))
            if round_idx >= max_rounds:
                max_rounds = min(max_per_tile - 1 + total_repeats, round_idx + 1)
            continue
        consecutive_repeats = 0
        detections.append(nxt)
        masked_boxes.append(prop_t)
        if nxt.get("multi") == "none":
            break
        # If an exploratory single-probe uncovered a genuine 2nd target, unlock remaining rounds.
        if nxt.get("multi") == "several" or round_idx == max_rounds:
            max_rounds = max_per_tile - 1 + total_repeats
    if (
        not budget_stopped
        and len(detections) >= max_per_tile
        and detections[-1].get("multi") != "none"
    ):
        detections[-1]["ior_capped"] = True
    return detections


def refine_query(
    client,
    board,
    query,
    candidates,
    *,
    single_instance=False,
    sibling_boxes=None,
    emit=None,
    ref_assets=None,
    reference_images=None,
):
    """Wave 2: zoom into padded windows around coarse boxes (1 shared-state call per candidate)."""
    if not candidates:
        return []
    ref_state, ref_images, has_refs = _resolve_ref_assets(ref_assets, reference_images)
    ref_key = _ref_state_key(ref_state) if has_refs else None
    example = _ref_match_clause(ref_key) if has_refs else None
    all_peer_boxes = [tuple(box) for box, _ in candidates]
    if sibling_boxes:
        all_peer_boxes.extend(tuple(b) for b in sibling_boxes)
    indexed = list(enumerate(candidates))
    zoom_scale = 1.85 if single_instance else 3.0

    def run_one(item):
        _check_cancelled(client)
        global_i, (box, support) = item
        if single_instance:
            bw, bh = box[2], box[3]
            if max(bw, bh) < 38 or min(bw, bh) < 20:
                side = min(
                    max(board.shape[:2]), max(92, round(zoom_scale * max(bw, bh)))
                )
                cx, cy = box[0] + bw / 2, box[1] + bh / 2
                left = max(0, min(board.shape[1] - side, round(cx - side / 2)))
                top = max(0, min(board.shape[0] - side, round(cy - side / 2)))
                region = (left, top, min(side, board.shape[1]), min(side, board.shape[0]))
            else:
                region = zoom(box, board.shape, zoom_scale)
        else:
            region = zoom(box, board.shape, zoom_scale)
        pixels = cut(board, region)
        if single_instance and len(all_peer_boxes) > 1:
            max_dim = max(1, max(box[2], box[3]))
            siblings = [
                other
                for other in all_peer_boxes
                if _is_distinct_sibling(box, other, max_dim)
            ]
            pixels = _mask_siblings(pixels, region, box, siblings)
        tag = "img-zoom-0"
        images = dict(ref_images)
        images[tag], trans = frame(pixels, 560, jpeg=True)
        if has_refs:
            guide = _ref_guidance(ref_key)
            if single_instance:
                q_text = (
                    f"Is a recognizable instance matching `target` and {example} "
                    f"clearly visible near the center of `crop`? {guide}"
                )
                c_true = (
                    f"A recognizable instance matching `target` and {example} "
                    f"is clearly visible in `crop`."
                )
                c_false = (
                    f"No instance matching `target` and {example} appears in `crop` "
                    f"(only unrelated objects, solid gray masked boxes, or weak lookalikes)."
                )
                b_task = (
                    f"Bound one complete instance matching `target` and {example} "
                    f"near the center of `crop`. Include participants in a requested "
                    f"interaction. Ignore solid gray masks. {guide}"
                )
            else:
                q_text = (
                    f"Is a subject matching `target` and {example} clearly visible "
                    f"inside `crop`? {guide}"
                )
                c_true = (
                    f"The requested subject matching `target` and {example} "
                    f"is clearly visible inside `crop`."
                )
                c_false = (
                    f"No subject matching `target` and {example} appears in `crop`, "
                    f"or only a weak lookalike appears."
                )
                b_task = (
                    f"Bound one complete instance matching `target` and {example} "
                    f"inside `crop`. Include participants in a requested interaction "
                    f"and exclude bystanders. {guide}"
                )
        elif single_instance:
            q_text = "Is a recognizable instance of `target` clearly visible near the center of `crop`?"
            c_true = "A recognizable instance of `target` is clearly visible in `crop`."
            c_false = (
                "No instance of `target` appears in `crop` "
                "(only unrelated objects, solid gray masked boxes, or weak lookalikes)."
            )
            b_task = (
                "Bound one complete instance of `target` near the center of `crop`. "
                "Include the participants in a requested interaction. Exclude "
                "unrelated neighbors and ignore solid gray masks."
            )
        else:
            q_text = "Is `target` clearly visible inside `crop`?"
            c_true = "The requested `target` is clearly visible inside `crop`."
            c_false = "The requested `target` is absent from `crop` or only a weak lookalike appears."
            b_task = (
                "Bound one complete instance of `target` in `crop`. Include "
                "participants in a requested interaction and exclude bystanders."
            )
        questions = {
            "present0": {
                "type": "noul",
                "instructions": {"question": q_text},
                "criteria": {"true": c_true, "false": c_false},
            },
            "box0": {
                "type": "box",
                "instructions": {"task": b_task},
            },
        }
        state = (
            {"target": query, "crop": tag, **ref_state}
            if has_refs
            else {"target": query, "crop": tag}
        )
        try:
            ans = client.ask(state, questions, images)["answers"]
        except _BudgetExhausted:
            return None
        prop = unmap(ans["box0"]["box"], trans, region)
        entry = {
            "box_xywh": list(region),
            "coarse": list(box),
            "support": support,
            "score": ans["present0"]["noul"],
            "confidence": ans["box0"].get("confidence"),
            "proposal": list(prop) if prop is not None else None,
        }
        if emit is not None:
            emit(
                {
                    "type": "refine_candidate",
                    "wave": 2,
                    "index": global_i,
                    "box_xywh": entry["box_xywh"],
                    "coarse": entry["coarse"],
                    "proposal": entry["proposal"],
                    "score": entry["score"],
                }
            )
        return entry

    if len(indexed) == 1:
        res = run_one(indexed[0])
        return [res] if res is not None else []
    with ThreadPoolExecutor(min(MAX_WORKERS_PARALLEL, len(indexed))) as pool:
        return [entry for entry in pool.map(run_one, indexed) if entry is not None]


def _tight_crop_region(box, shape, pad_frac=0.16):
    """Aspect-preserving focused specimen crop (~1.32x) isolating one subject with minimal bleed."""
    x, y, w, h = box
    bh, bw = shape[:2]
    px = max(4, round(w * pad_frac))
    py = max(4, round(h * pad_frac))
    y0 = max(0, y - py)
    y1 = min(bh, y + h + py)
    x0 = max(0, x - px)
    x1 = min(bw, x + w + px)
    return (x0, y0, max(1, x1 - x0), max(1, y1 - y0))


def _is_distinct_sibling(box, other, max_dim):
    """True when other is a non-self sibling peer rather than an overlapping box for box."""
    if iou(other, box) >= 0.08:
        return False
    ow, oh = other[2], other[3]
    if ow <= 0 or oh <= 0 or box[2] <= 0 or box[3] <= 0:
        return False
    if max(ow, oh) > 2.5 * max_dim or max(ow, oh) / max(1, min(ow, oh)) > 6:
        return False
    ix = max(0, min(box[0] + box[2], other[0] + ow) - max(box[0], other[0]))
    iy = max(0, min(box[1] + box[3], other[1] + oh) - max(box[1], other[1]))
    inter = ix * iy
    if inter <= 0:
        return True
    min_area = min(box[2] * box[3], ow * oh)
    return (inter / max(1, min_area)) < 0.08


def _mask_siblings(pixels, region, box, siblings):
    """Pre-mask distinct sibling candidate boxes in neutral gray while preserving box."""
    if not siblings:
        return pixels
    out = pixels.copy()
    rx, ry, rw, rh = region
    x, y, w, h = box
    left, top = x - rx, y - ry
    saved = out[top : top + h, left : left + w].copy()
    for sx, sy, sw, sh in siblings:
        lx0 = max(0, sx - rx)
        ly0 = max(0, sy - ry)
        lx1 = min(rw, sx + sw - rx)
        ly1 = min(rh, sy + sh - ry)
        if lx1 > lx0 and ly1 > ly0:
            out[ly0:ly1, lx0:lx1] = NEUTRAL_MASK_VALUE
    out[top : top + h, left : left + w] = saved
    return out


def _choice_prob_map(choice_ans):
    """Extract calibrated option probabilities across the 3 identity choice labels."""
    return choice_probabilities(
        choice_ans, ("wrong_object", "similar_decoy", "exact_match")
    )


def _has_mask_contrast(score, hidden, drop):
    """Minimum contrast worth investigating, never enough to accept a match."""
    return (
        score >= CORROBORATED_MIN_SHOW
        and hidden <= CORROBORATED_MAX_HIDE
        and drop >= CORROBORATED_MIN_DROP
        and score >= 4.0 * max(hidden, 0.01)
    )


def _consistent_aspect(anchor, box):
    """Limit changes to the aspect ratio equally after a quarter turn."""
    a, b = anchor[2] * box[3], anchor[3] * box[2]
    return min(a, b) > 0 and max(a, b) <= MAX_ASPECT_CHANGE * min(a, b)


def _aligned_subject(anchor, box, *, same_extent=False):
    """Allow different extents of one subject, never two unrelated fragments."""
    if not anchor or not box or not _consistent_aspect(anchor, box):
        return False
    x, y, w, h = anchor
    bx, by, bw, bh = box
    smaller = min(w * h, bw * bh)
    if max(w * h, bw * bh) >= 9 * smaller:
        return False
    iw = max(0, min(x + w, bx + bw) - max(x, bx))
    ih = max(0, min(y + h, by + bh) - max(y, by))
    required_area = max(w * h, bw * bh) if same_extent else smaller
    return iw * ih >= 0.65 * required_area


def _anchored_context_box(anchor, box, region):
    """Reject both a sliver and the entire context window."""
    return (
        _aligned_subject(anchor, box)
        and 0.45 * anchor[2] * anchor[3]
        <= box[2] * box[3]
        <= STRONG_CAUSAL_MAX_AREA_FRAC * region[2] * region[3]
    )


def _emit_check(emit, index, check):
    if emit is None:
        return
    emit(
        {
            "type": "causal_check",
            "wave": 3,
            "index": index,
            "region_xywh": check["box_xywh"],
            "box_xywh": check.get("estimate") or check["coarse"],
            **{
                key: check[key]
                for key in (
                    "coarse",
                    "proposal",
                    "tight_box",
                    "score",
                    "hidden",
                    "causal_drop",
                    "causal_passed",
                    "identity_choice",
                    "centered_identity_choice",
                    "identity_exact_prob",
                    "identity_score",
                    "identity_score_mad_conf",
                    "identity_subject",
                    "identity_literal",
                    "identity_pattern",
                    "identity_passed",
                    "overlap",
                    "geometry_passed",
                    "rejection_reasons",
                    "accepted",
                    "verification_method",
                    "source_scores",
                    "relocations",
                    "first_check",
                    "context_check",
                )
                if key in check
            },
        }
    )


def verify_query(
    client,
    board,
    query,
    candidates,
    *,
    center_focus=False,
    context_review=False,
    sibling_boxes=None,
    emit=None,
    index_offset=0,
    ref_assets=None,
    reference_images=None,
    _allow_partial=False,
):
    """Wave 3: 4-primitive shared-state verification with isolated causal hide controls.

    For each candidate, Request A evaluates all unmasked questions over shared `state`
    (paying `closeup` and `specimen` 1x each). In parallel, Request B batches isolated
    masked deletion controls (`hide*`) with ZERO unmasked closeup/specimen images in `state`.
    """
    if not candidates:
        return []
    ref_state, ref_images, has_refs = _resolve_ref_assets(ref_assets, reference_images)
    ref_key = _ref_state_key(ref_state) if has_refs else None
    if has_refs:
        example = _ref_match_clause(ref_key)
        all_examples = _ref_match_clause(ref_key, mismatch=True)
        identity = (
            f"the identity shown in {all_examples}"
            if ref_key == "reference_images"
            else "`reference_image`'s identity"
        )
        choice_criteria_fwd, choice_criteria_rev = _id_choice_criteria_for_ref(ref_key)
    else:
        choice_criteria_fwd, choice_criteria_rev = (
            _ID_CHOICE_CRITERIA_FWD,
            _ID_CHOICE_CRITERIA_REV,
        )
    all_peer_boxes = [tuple(box) for box, _ in candidates]
    if sibling_boxes:
        all_peer_boxes.extend(tuple(b) for b in sibling_boxes)
    indexed = list(enumerate(candidates))
    zoom_scale = 1.38 if center_focus else 2.0

    prepared = []
    for global_i, (box, support) in indexed:
        bw_box, bh_box = box[2], box[3]
        max_dim = max(1, max(bw_box, bh_box))
        eff_scale = zoom_scale
        if not center_focus or context_review:
            min_ctx = min(120, min(board.shape[:2]))
            if max_dim * eff_scale < min_ctx:
                eff_scale = min(4.0, min_ctx / max_dim)
        if context_review:
            # Keep the deletion mask fixed. Look beyond the original specimen
            # for object boundaries and other participants in an interaction.
            eff_scale = max(3.0, eff_scale * 1.5)
        region = zoom(box, board.shape, eff_scale)
        siblings = (
            [
                other
                for other in all_peer_boxes
                if _is_distinct_sibling(box, other, max_dim)
            ]
            if len(all_peer_boxes) > 1
            else []
        )
        pixels = _mask_siblings(cut(board, region), region, box, siblings)
        x, y, w, h = box
        left, top = x - region[0], y - region[1]
        name = "img-view-0"
        tight_tag = "img-tight-0"
        images_unmasked = dict(ref_images)
        images_unmasked[name], trans = frame(pixels, 448, jpeg=True)
        masked = pixels.copy()
        masked[top : top + h, left : left + w] = NEUTRAL_MASK_VALUE
        hide_img, _ = frame(masked, 448, jpeg=True)

        if context_review:
            # Every identity question needs the relationship in frame. Do
            # not let the same clipped silhouette decide the retry again, and
            # avoid duplicating `name` in state under both `closeup` and `specimen`.
            tight_region, tight_trans = region, trans
            state_unmasked = (
                {"target": query, "closeup": name, **ref_state}
                if has_refs
                else {"target": query, "closeup": name}
            )
            spec_ref = "`closeup`"
        else:
            tight_region = _tight_crop_region(box, board.shape, pad_frac=0.16)
            tight_pixels = _mask_siblings(
                cut(board, tight_region), tight_region, box, siblings
            )
            images_unmasked[tight_tag], tight_trans = frame(tight_pixels, 384, jpeg=True)
            state_unmasked = (
                {"target": query, "closeup": name, "specimen": tight_tag, **ref_state}
                if has_refs
                else {"target": query, "closeup": name, "specimen": tight_tag}
            )
            spec_ref = "`specimen`"

        cx_rel = (left + w * 0.5) / max(1, region[2])
        cy_rel = (top + h * 0.5) / max(1, region[3])
        use_center_prompt = (center_focus or context_review) and (
            0.28 <= cx_rel <= 0.72 and 0.28 <= cy_rel <= 0.72
        )
        guide = _ref_guidance(ref_key) if has_refs else ""
        if has_refs:
            if use_center_prompt:
                q_text = (
                    f"Is an instance matching `target` and {example} clearly "
                    f"visible at the center of `closeup`? {guide}"
                )
                crit_true = (
                    f"A clear instance matching `target` and {example} is "
                    f"visible right at the center of `closeup`."
                )
                crit_false = (
                    f"The center of `closeup` is erased, masked out with gray, or "
                    f"does not contain an instance matching `target` and {example} "
                    f"(ignore other copies near the borders)."
                )
            else:
                q_text = (
                    f"Is a subject matching `target` and {example} clearly "
                    f"visible in `closeup`? {guide}"
                )
                crit_true = (
                    f"A subject matching `target` and {example} is clearly "
                    f"visible and recognizable in `closeup`."
                )
                crit_false = (
                    f"No subject matching `target` and {example} is visible in "
                    f"`closeup` (missing, erased, masked out, or unrelated)."
                )
        elif use_center_prompt:
            q_text = "Is an instance of `target` clearly visible at the center of `closeup`?"
            crit_true = "A clear instance of `target` is visible right at the center of `closeup`."
            crit_false = (
                "The center of `closeup` is erased, masked out with gray, or does not "
                "contain an instance of `target` (ignore other copies near the borders)."
            )
        else:
            q_text = "Is `target` clearly visible in `closeup`?"
            crit_true = "The requested `target` is clearly visible and recognizable in `closeup`."
            crit_false = "The requested `target` is missing, erased, masked out, or not present in `closeup`."

        questions_unmasked = {
            "show0": {
                "type": "noul",
                "instructions": {"question": q_text},
                "criteria": {"true": crit_true, "false": crit_false},
            },
        }
        focus = "the central instance" if use_center_prompt else "one instance"
        required = f"`target` and {example}" if has_refs else "`target`"
        box_task = (
            f"Tightly bound {focus} matching {required} inside `closeup`. Include "
            "the full visible extent and any participants needed to show a "
            f"requested relationship. Exclude unrelated neighbors. {guide}"
        ).rstrip()
        questions_unmasked["box0"] = {
            "type": "box",
            "instructions": {"task": box_task},
        }
        # Order-bias-balanced contrastive Choice (AGENTS.md Rule #5): both forward and reverse
        # option orders share the same Wave-3 state call ($0 extra output tokens) and average P(exact_match).
        if has_refs:
            id_choice_inst = {
                "question": (
                    f"Does {focus} in `closeup` match BOTH `target` and the visual "
                    f"identity shown in {example}? Include any requested interaction "
                    f"and ignore unrelated bystanders. {guide}"
                ),
            }
        else:
            id_choice_inst = {
                "question": (
                    "Which description best fits the evidence for `target` in "
                    "`closeup`? Consider the depicted scene when a relationship "
                    "is requested. Ignore unrelated bystanders."
                ),
            }
        questions_unmasked["id_choice_fwd0"] = {
            "type": "choice",
            "instructions": id_choice_inst,
            "criteria": choice_criteria_fwd,
        }
        questions_unmasked["id_choice_rev0"] = {
            "type": "choice",
            "instructions": id_choice_inst,
            "criteria": choice_criteria_rev,
        }
        # Four-level score for the description in its surrounding scene.
        if has_refs:
            id_score_q = (
                f"Rate how clearly the depicted instance inside `closeup` "
                f"matches BOTH `target` and the visual identity in {example}. {guide}"
            )
            id_score_criteria = [
                (
                    f"Wrong category, background surface, unrelated prop/accessory, or "
                    f"tiny unidentifiable fragment unlike `target` and {all_examples}."
                ),
                (
                    f"Superficial lookalike decoy that contradicts `target` or has a "
                    f"different identity, structure, or key visual features from {all_examples}."
                ),
                (
                    "Ambiguous match. Visible attributes do not clearly establish "
                    f"a match to `target` and {example}."
                    if ref_key == "reference_images"
                    else "Ambiguous or questionable match where visible unoccluded attributes "
                    f"conflict with or fail to confirm `target` and {example}."
                ),
                (
                    f"Clear faithful match of a recognizable subject matching BOTH `target` "
                    f"and the visual identity in {example} (scale, pose, lighting, "
                    f"background variation, small scale, or partial foreground occlusion is fine)."
                ),
            ]
        else:
            id_score_q = (
                "How clearly does `closeup` show an instance of `target`? "
                "Judge only what the description requests."
            )
            id_score_criteria = [
                (
                    "Wrong category, unrelated background, empty space, or "
                    "unidentifiable fragment that does not match `target`."
                ),
                (
                    "Only a superficial resemblance, a detached part, an incorrect "
                    "attribute or a missing participant in the requested scene."
                ),
                (
                    "Partial or ambiguous match where visible unoccluded details "
                    "leave genuine doubt whether it satisfies `target`."
                ),
                (
                    "A recognizable match, including all requested attributes and "
                    "relationships. It may be small, partly hidden, illustrated or "
                    "represented in miniature unless `target` requires otherwise."
                ),
            ]
        questions_unmasked["id_score0"] = {
            "type": "score",
            "instructions": {"question": id_score_q},
            "criteria": id_score_criteria,
        }
        # Separate recognition, description fidelity and pattern binding.
        if has_refs:
            questions_unmasked["id_subject0"] = {
                "type": "noul",
                "instructions": {
                    "question": (
                        f"Does {spec_ref} show the distinctive structure of the "
                        f"subject requested in `target` and shown in {example}? {guide}"
                    ),
                },
                "criteria": {
                    "true": (
                        f"The subject of `target` is recognizable and matches {example}, "
                        f"even if partly hidden."
                    ),
                    "false": (
                        "Specimen shows only a detached fragment/limb, an unrelated "
                        "object or bystander, or clutter."
                    ),
                },
            }
            questions_unmasked["id_literal0"] = {
                "type": "noul",
                "instructions": {
                    "question": (
                        f"Ignoring unrelated clutter, does {focus} in `closeup` faithfully match "
                        f"the distinguishing visual features in {example} and the requested "
                        f"attributes and relationships in `target`?"
                    ),
                },
                "criteria": {
                    "true": (
                        f"The subject matches the visual identity in {example} and "
                        f"the requested attributes and interactions in `target`."
                    ),
                    "false": (
                        f"The subject contradicts {identity} or lacks an attribute "
                        f"or interaction requested by `target`."
                    ),
                },
            }
        else:
            questions_unmasked["id_subject0"] = {
                "type": "noul",
                "instructions": {
                    "question": (
                        f"Does {spec_ref} show recognizable structure identifying the "
                        "subject of `target`? A drawing or miniature can depict it."
                    ),
                },
                "criteria": {
                    "true": "Distinctive parts form a recognizable subject, even if partly hidden.",
                    "false": "Only texture, an outline, a loose part, or an unrelated object is visible.",
                },
            }
            questions_unmasked["id_literal0"] = {
                "type": "noul",
                "instructions": {
                    "question": (
                        "Does the instance in `closeup` satisfy the description in "
                        "`target`, including any requested relationship or action?"
                    ),
                },
                "criteria": {
                    "true": "The subject and any specified attributes or interaction are visible.",
                    "false": (
                        "A required detail is wrong or missing, or nearby objects "
                        "do not participate in the requested interaction."
                    ),
                },
            }
        questions_unmasked["id_pattern0"] = {
            "type": "noul",
            "instructions": {
                "question": (
                    f"Does {spec_ref} satisfy any repeating pattern required by `target`? "
                    "If no repeating pattern is requested, answer true."
                ),
            },
            "criteria": {
                "true": (
                    "No repeating pattern is requested, or the named pattern repeats "
                    "on the specified item itself using the requested colors."
                ),
                "false": (
                    "A requested pattern is missing or the colors are wrong. "
                    "A single band, trim or colors on separate items do not count."
                ),
            },
        }
        if not context_review:
            tight_task = (
                f"Tightly bound one complete visible instance matching {required} in "
                f"`specimen`. Include participants in the requested interaction and "
                f"exclude bystanders. {guide}"
            ).rstrip()
            questions_unmasked["tight_box0"] = {
                "type": "box",
                "instructions": {"task": tight_task},
            }

        prepared.append(
            {
                "global_i": global_i,
                "box": box,
                "support": support,
                "region": region,
                "trans": trans,
                "tight_region": tight_region,
                "tight_trans": tight_trans,
                "state_unmasked": state_unmasked,
                "questions_unmasked": questions_unmasked,
                "images_unmasked": images_unmasked,
                "hide_img": hide_img,
                "hide_question": q_text,
                "hide_criteria": {"true": crit_true, "false": crit_false},
            }
        )

    hide_chunks = [
        prepared[i : i + VERIFY_CHUNK_SIZE]
        for i in range(0, len(prepared), VERIFY_CHUNK_SIZE)
    ]

    def run_unmasked(spec):
        _check_cancelled(client)
        try:
            return client.ask(
                spec["state_unmasked"],
                spec["questions_unmasked"],
                spec["images_unmasked"],
            )["answers"]
        except _BudgetExhausted:
            return None

    def run_hide_chunk(chunk):
        _check_cancelled(client)
        hide_state = {"target": query, **ref_state} if has_refs else {"target": query}
        hide_images = dict(ref_images)
        hide_questions = {}
        for local_i, spec in enumerate(chunk):
            control = f"img-hide-{local_i}"
            hide_images[control] = spec["hide_img"]
            hide_questions[f"hide{local_i}"] = {
                "type": "noul",
                "instructions": {
                    "question": spec["hide_question"],
                    "closeup": control,
                },
                "criteria": spec["hide_criteria"],
            }
        try:
            ans = client.ask(hide_state, hide_questions, hide_images)["answers"]
        except _BudgetExhausted:
            return {}
        return {
            spec["global_i"]: ans[f"hide{local_i}"]
            for local_i, spec in enumerate(chunk)
        }

    workers = min(MAX_WORKERS_PARALLEL, len(prepared) + len(hide_chunks))
    with ThreadPoolExecutor(workers) as pool:
        unmasked_futs = [pool.submit(run_unmasked, spec) for spec in prepared]
        hide_futs = [pool.submit(run_hide_chunk, chunk) for chunk in hide_chunks]
        unmasked_results = [fut.result() for fut in unmasked_futs]
        hide_results = {}
        for fut in hide_futs:
            hide_results.update(fut.result())

    out_checks = []
    for spec, answers in zip(prepared, unmasked_results, strict=True):
        global_i = spec["global_i"]
        hide_ans = hide_results.get(global_i)
        if answers is None or hide_ans is None:
            if _allow_partial:
                out_checks.append(None)
            continue
        box = spec["box"]
        support = spec["support"]
        region = spec["region"]
        trans = spec["trans"]
        tight_region = spec["tight_region"]
        tight_trans = spec["tight_trans"]
        coarse = tuple(box)
        c = {
            "box_xywh": list(region),
            "coarse": list(box),
            "support": support,
        }
        pred_box = unmap(answers["box0"]["box"], trans, region)
        raw_tight_box = (
            None
            if context_review
            else unmap(answers["tight_box0"]["box"], tight_trans, tight_region)
        )
        tight_box = (
            _expand_box(
                raw_tight_box,
                board.shape,
                frac=TIGHT_BOX_MARGIN_FRAC,
                min_pad=1,
            )
            if raw_tight_box is not None
            else None
        )
        score = answers["show0"]["noul"]
        hidden = hide_ans["noul"]
        drop = round(score - hidden, 4)
        agreement_box = iou(pred_box, coarse) if pred_box else 0.0
        agreement_tight = iou(tight_box, coarse) if tight_box else 0.0
        agreement = max(agreement_box, agreement_tight)
        area_frac = (coarse[2] * coarse[3]) / max(1, region[2] * region[3])
        strong_causal = (
            score >= STRONG_CAUSAL_MIN_SHOW
            and hidden <= STRONG_CAUSAL_MAX_HIDE
            and drop >= STRONG_CAUSAL_MIN_DROP
            and area_frac <= STRONG_CAUSAL_MAX_AREA_FRAC
        )
        geom_ok = (
            _anchored_context_box(coarse, pred_box, region)
            if context_review
            else agreement >= 0.2 or strong_causal
        )

        fwd_probs = _choice_prob_map(answers["id_choice_fwd0"])
        rev_probs = _choice_prob_map(answers["id_choice_rev0"])
        avg_probs = {
            opt: 0.5 * (fwd_probs[opt] + rev_probs[opt])
            for opt in ("wrong_object", "similar_decoy", "exact_match")
        }
        id_choice = max(
            avg_probs, key=lambda opt: (avg_probs[opt], opt != "exact_match")
        )
        exact_prob = round(avg_probs["exact_match"], 4)
        id_score_ans = answers["id_score0"]
        id_score = round(float(id_score_ans["score"]), 4)
        id_score_probs = id_score_ans.get("probabilities")
        id_score_mad_conf = (
            round(score_mad_confidence(id_score_probs), 4)
            if id_score_probs
            else None
        )
        id_subject = round(float(answers["id_subject0"]["noul"]), 4)
        id_literal = round(float(answers["id_literal0"]["noul"]), 4)
        id_pattern = round(float(answers["id_pattern0"]["noul"]), 4)
        reasons = []
        if id_choice != "exact_match":
            reasons.append("choice")
        if not id_subject >= IDENTITY_MIN_SUBJECT_PROB:
            reasons.append("subject")
        if not id_literal >= IDENTITY_MIN_LITERAL_PROB:
            reasons.append("attributes")
        if not id_pattern >= IDENTITY_MIN_PATTERN_PROB:
            reasons.append("pattern")
        if (
            id_score_mad_conf is not None
            and id_score_mad_conf < IDENTITY_MIN_SCORE_MAD_CONF
        ):
            reasons.append("bimodal score")
        identity_evidence_ok = not reasons
        identity_ok = (
            identity_evidence_ok
            and exact_prob >= IDENTITY_MIN_EXACT_PROB
            and id_score >= IDENTITY_MIN_SCORE
        )
        # Only strong deletion and balanced choice can offset a lower rubric score.
        strong_identity_ok = (
            exact_prob >= STRONG_IDENTITY_MIN_EXACT_PROB
            and id_score >= STRONG_IDENTITY_MIN_SCORE
            and score >= STRONG_IDENTITY_MIN_SHOW
            and hidden <= STRONG_IDENTITY_MAX_HIDE
            and drop >= STRONG_IDENTITY_MIN_DROP
        )
        effective_identity_ok = identity_ok or (
            identity_evidence_ok and strong_identity_ok
        )
        if exact_prob < IDENTITY_MIN_EXACT_PROB:
            reasons.append("exact probability")
        if id_score < IDENTITY_MIN_SCORE and not strong_identity_ok:
            reasons.append("identity score")
        corroborated_causal = (
            identity_ok
            and exact_prob >= 0.65
            and agreement >= 0.25
            and _has_mask_contrast(score, hidden, drop)
        )
        causal_ok = (
            _paired_deletion(score, hidden)
            or (score >= 0.45 and hidden <= 0.12 and drop >= 0.38)
            or corroborated_causal
        )

        if not causal_ok:
            if score < CAUSAL_MIN_SHOW:
                reasons.append("visibility")
            if hidden > CAUSAL_MAX_HIDE:
                reasons.append("mask")
            if drop < CAUSAL_MIN_DROP:
                reasons.append("drop")
        if not geom_ok:
            reasons.append("location" if context_review else "geometry")
        accepted = causal_ok and geom_ok and effective_identity_ok
        c.update(
            proposal=list(pred_box) if pred_box is not None else None,
            tight_box=list(tight_box) if tight_box is not None else None,
            score=score,
            hidden=hidden,
            causal_drop=drop,
            overlap=agreement,
            geometry_passed=geom_ok,
            causal_passed=causal_ok,
            identity_choice=id_choice,
            identity_exact_prob=exact_prob,
            identity_exact_prob_fwd=round(fwd_probs["exact_match"], 4),
            identity_exact_prob_rev=round(rev_probs["exact_match"], 4),
            identity_score=id_score,
            identity_score_mad_conf=id_score_mad_conf,
            identity_subject=id_subject,
            identity_literal=id_literal,
            identity_pattern=id_pattern,
            identity_passed=effective_identity_ok,
            rejection_reasons=reasons,
            accepted=accepted,
        )
        if accepted:
            if context_review:
                base_est = _expand_box(pred_box, board.shape)
            elif agreement_box >= 0.2 and pred_box is not None:
                base_est = midpoint(coarse, pred_box, board.shape)
            elif center_focus and agreement_tight >= 0.2 and tight_box is not None:
                base_est = midpoint(coarse, tight_box, board.shape)
            else:
                # Overwhelming causal deletion proved the masked coarse box directly.
                base_est = coarse
                c["causal_override"] = True
            # Tighten final box to the unclipped specimen silhouette when tight_box is well-formed.
            if tight_box is not None and tight_box[2] >= 6 and tight_box[3] >= 6:
                t_area = tight_box[2] * tight_box[3]
                c_area = max(1, coarse[2] * coarse[3])
                ix = max(
                    0,
                    min(tight_box[0] + tight_box[2], coarse[0] + coarse[2])
                    - max(tight_box[0], coarse[0]),
                )
                iy = max(
                    0,
                    min(tight_box[1] + tight_box[3], coarse[1] + coarse[3])
                    - max(tight_box[1], coarse[1]),
                )
                tight_ioa = (ix * iy) / max(1, t_area)
                tight_size_ok = _consistent_aspect(coarse, tight_box) and (
                    t_area >= 0.45 * c_area or max(coarse[2:]) >= 68
                )
                tight_ok = tight_size_ok and (
                    (
                        t_area >= 0.15 * c_area
                        and max(iou(tight_box, base_est), iou(tight_box, coarse))
                        >= 0.25
                    )
                    or (
                        center_focus
                        and tight_ioa >= 0.65
                        and t_area >= 0.12 * c_area
                    )
                )
            else:
                tight_ok = False
            est = list(tight_box) if tight_ok else list(base_est)
            if not _consistent_aspect(coarse, est):
                c["accepted"] = False
                reasons.append("aspect")
            else:
                c["estimate"] = est
        _emit_check(emit, index_offset + global_i, c)
        out_checks.append(c)
    return out_checks


def _stabilize_refined(entry, board_shape):
    """Guard multi-tile Wave 1 consensus against low-confidence Wave 2 box stretch."""
    coarse = tuple(entry["coarse"])
    prop = entry["proposal"]
    conf = entry.get("confidence")
    if prop is None:
        return list(coarse)
    prop_t = tuple(prop)
    if conf is not None and conf < 0.5 and iou(prop_t, coarse) < 0.45:
        if entry.get("support", 1) >= 2 or iou(prop_t, coarse) <= 0:
            return list(coarse)
        return list(midpoint(coarse, prop_t, board_shape))
    return list(prop_t)


def _select_dominant_hit(hits):
    """Accept a single causal hit, agreeing hits, or a leader clearly dominating runners-up."""
    if not hits:
        return None
    leader = hits[0]
    leader_box = tuple(leader["estimate"])
    distinct = [
        c for c in hits[1:] if not _same_hit_box(tuple(c["estimate"]), leader_box)
    ]
    if not distinct:
        return leader

    def dominates(other):
        if (
            round(leader["causal_drop"] - other["causal_drop"], 4)
            < DOMINANCE_MIN_DROP_GAP
        ):
            return False
        if round(leader["score"] - other["score"], 4) >= DOMINANCE_MIN_SHOW_GAP:
            return True
        # Centered views can both score highly on clutter. Break a near tie
        # only if the wider searches and source tiles independently favor
        # the same leader by the normal margin.
        if not all(
            h.get("relocations") and h.get("source_scores") for h in (leader, other)
        ):
            return False
        return (
            leader["score"] > other["score"]
            and round(leader["source_scores"][0] - other["source_scores"][0], 4)
            >= DOMINANCE_MIN_SHOW_GAP
            and round(
                min(v["detail"] for v in leader["relocations"])
                - min(v["detail"] for v in other["relocations"]),
                4,
            )
            >= DOMINANCE_MIN_SHOW_GAP
        )

    if all(dominates(r) for r in distinct):
        return leader
    return None


def _same_hit_box(a, b):
    """True when two estimates bound the same subject (IoU or high overlap on skinny boxes)."""
    if iou(a, b) > 0.3:
        return True
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    if inter <= 0:
        return False
    area_a, area_b = aw * ah, bw * bh
    min_area = min(area_a, area_b)
    if min_area <= 0:
        return False
    min_ioa = inter / min_area
    scale_ratio = max(area_a, area_b) / min_area
    return (min_ioa >= 0.48 and scale_ratio <= 2.5) or (
        min_ioa >= 0.38 and scale_ratio <= 1.5
    )


def _dedupe_hits(hits, max_matches):
    """Greedily deduplicate accepted causal hits by IoU > 0.3 or shared skinny subject overlap."""
    kept = []
    for hit in hits:
        est = tuple(hit["estimate"])
        if any(_same_hit_box(est, tuple(k["estimate"])) for k in kept):
            continue
        kept.append(hit)
        if len(kept) >= max_matches:
            break
    return kept


def _format_match(hit, *, category=None, category_index=None, category_rank=None):
    est = list(hit["estimate"])
    x, y, w, h = est
    out = {
        "box_xywh": est,
        "center_xy": [x + w // 2, y + h // 2],
        "score": hit["score"],
        "hidden": hit["hidden"],
        "causal_drop": hit["causal_drop"],
        "overlap": hit["overlap"],
        "support": hit["support"],
    }
    for key in (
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
        "source_scores",
        "relocations",
        "tight_box",
        "global_pass",
    ):
        if key in hit:
            out[key] = hit[key]
    if category is not None:
        out["category"] = category
    if category_index is not None:
        out["category_index"] = category_index
    if category_rank is not None:
        out["category_rank"] = category_rank
    return out


def _subdivide_and_locate_tiles(
    client,
    board,
    query,
    regions,
    levels,
    *,
    find_all=False,
    masked_hint=False,
    emit=None,
    ref_assets=None,
    reference_images=None,
    budget=None,
    start_t=None,
    _stats=None,
):
    """Run overlapping 2x2 micro-subdivision on weak or crowded hot tiles."""
    if _budget_exhausted(budget, client, start_t):
        return [], [], 0
    resolved_refs = _resolve_ref_assets(ref_assets, reference_images)
    screen_scores = (
        {tuple(n["box_xywh"]): n["score"] for n in levels[-1]} if levels else {}
    )
    if not find_all:
        if not levels:
            return [], [], 0
        has_confident_hit = any(
            r["score"] >= 0.7 and (r.get("confidence") or 0.0) >= 0.6 for r in regions
        )
        if has_confident_hit:
            return [], [], 0
        candidates = []
        for r in regions:
            if r.get("ior_round"):
                continue
            t = tuple(r["box_xywh"])
            s_score = screen_scores.get(t, 0.0)
            conf = r.get("confidence")
            if (
                s_score >= SUBDIVIDE_MIN_SCREEN_SCORE
                and max(t[2:]) >= SUBDIVIDE_MIN_TILE_SIDE
                and (
                    conf is None
                    or conf < SUBDIVIDE_WEAK_CONF
                    or r["score"] < SUBDIVIDE_WEAK_SCORE
                )
            ):
                candidates.append((s_score, t))
        candidates.sort(key=lambda item: -item[0])
        selected = candidates[:SUBDIVIDE_MAX_TILES]
    else:
        grouped = {}
        for r in regions:
            grouped.setdefault(tuple(r["box_xywh"]), []).append(r)
        candidates = []
        for t, dets in grouped.items():
            if max(t[2:]) < SUBDIVIDE_MIN_TILE_SIDE:
                continue
            first = dets[0]
            s_score = screen_scores.get(t, first["score"])
            is_crowded_hot = (
                first.get("multi") == "several"
                or len(dets) >= 2
                or first["score"] >= SUBDIVIDE_WEAK_SCORE
            )
            if is_crowded_hot:
                candidates.append((max(s_score, first["score"]), t))
        candidates.sort(key=lambda item: -item[0])
        selected = candidates

    sub_tiles = []
    seen_sub = set()
    for _, tile_box in selected:
        max_side = max(tile_box[2:])
        if max_side <= 520:
            sub_side = 320
        elif max_side <= 672:
            sub_side = 384
        else:
            sub_side = max(384, math.ceil(max_side / 1.75))
        for sub in split(tile_box, sub_side):
            if sub not in seen_sub:
                seen_sub.add(sub)
                sub_tiles.append(sub)
    if not sub_tiles:
        return [], [], 0

    extra_levels = []
    extra_waves = 0
    if find_all or len(sub_tiles) > 4:
        sub_scored = _screen_query_tiles(
            client,
            board,
            query,
            sub_tiles,
            emit=emit,
            masked=masked_hint,
            ref_assets=resolved_refs,
            budget=budget,
            start_t=start_t,
        )
        if sub_scored:
            extra_levels.append(
                [{"box_xywh": list(b), "score": s} for b, s in sub_scored]
            )
            extra_waves += 1
        min_sub_score = SUBDIVIDE_HOT_SCORE_ALL if find_all else MIN_COARSE_SCORE
        sub_cap = SUBDIVIDE_MAX_LOCATE_ALL if find_all else SUBDIVIDE_MAX_LOCATE
        hot_subs = [(b, s) for b, s in sub_scored if s >= min_sub_score]
        chosen_subs, was_capped = _select_top_spatially(hot_subs, sub_cap, board.shape)
        if was_capped and _stats is not None:
            _stats["subdivision_capped"] = True
        sub_tiles = [b for b, _ in chosen_subs]

    extra_regions = []
    if sub_tiles and not _budget_exhausted(budget, client, start_t):
        with ThreadPoolExecutor(min(MAX_WORKERS_PARALLEL, len(sub_tiles))) as pool:
            sub_nested = list(
                pool.map(
                    lambda region: _locate_tile_with_ior(
                        client,
                        board,
                        query,
                        region,
                        find_all=find_all,
                        masked_hint=masked_hint,
                        emit=emit,
                        ref_assets=resolved_refs,
                        budget=budget,
                        start_t=start_t,
                    ),
                    sub_tiles,
                )
            )
        for group in sub_nested:
            for det in group:
                det["subdivided"] = True
                extra_regions.append(det)
        if extra_regions:
            extra_waves += 1
    return extra_regions, extra_levels, extra_waves


def _relocate_query(client, board, query, anchor, siblings):
    """Search off-center crops in parallel with isolated masked deletion controls."""
    x, y, w, h = anchor
    extent = max(w, h)
    others = [b for b in siblings if _is_distinct_sibling(anchor, b, extent)]
    view_specs = []
    for scale, offset in ((4, -0.2), (6, 0.2)):
        side = max(180, extent * scale)
        shifted = (x + side * offset, y - side * offset, w, h)
        region = zoom(shifted, board.shape, side / extent)
        if any(r == region for r, _, _, _ in view_specs):
            continue
        pixels = _mask_siblings(cut(board, region), region, anchor, others)
        erased = pixels.copy()
        left, top = x - region[0], y - region[1]
        erased[top : top + h, left : left + w] = NEUTRAL_MASK_VALUE
        view_img, trans = frame(pixels, 560, jpeg=True)
        mask_img, _ = frame(erased, 560, jpeg=True)
        view_specs.append((region, trans, view_img, mask_img))
    if len(view_specs) < 2:
        return []

    show_question = (
        "Is a recognizable instance of `target` visible anywhere in `view`? "
        "Include depictions, printed graphics and miniatures when allowed by the description. "
        "Ignore gray masks."
    )
    show_criteria = {
        "true": "An identifiable instance with the requested features or interaction is visible.",
        "false": "Only unrelated objects, a coincidental resemblance, or background.",
    }

    def run_unmasked_view(spec):
        region, trans, view_img, _ = spec
        tag = "img-view-0"
        images = {tag: view_img}
        state = {"target": query, "view": tag}
        questions = {
            "show0": {
                "type": "noul",
                "instructions": {"question": show_question},
                "criteria": show_criteria,
            },
            "detail0": {
                "type": "noul",
                "instructions": {
                    "question": (
                        "If you had to mark `target` in `view`, could you point to distinctive "
                        "connected parts with confidence? Check for accidental shapes in the background."
                    ),
                },
                "criteria": {
                    "true": "Specific coherent features identify the requested instance or depiction.",
                    "false": "The apparent resemblance is ambiguous, incidental texture or overlapping unrelated objects.",
                },
            },
            "box0": {
                "type": "box",
                "instructions": {
                    "task": (
                        "Tightly locate one instance of `target` in `view`, including a depiction or miniature. "
                        "Enclose the visible subject of the description. Ignore gray masks."
                    ),
                },
            },
        }
        answers = client.ask(state, questions, images)["answers"]
        box = unmap(answers["box0"]["box"], trans, region)
        return {
            "region": region,
            "proposal": box,
            "overlap": iou(box, anchor) if box else 0,
            "show": answers["show0"]["noul"],
            "detail": answers["detail0"]["noul"],
        }

    def run_isolated_masks():
        hide_images = {}
        hide_questions = {}
        for k, (_, _, _, mask_img) in enumerate(view_specs):
            mask_tag = f"img-mask-{k}"
            hide_images[mask_tag] = mask_img
            hide_questions[f"hide{k}"] = {
                "type": "noul",
                "instructions": {
                    "view": mask_tag,
                    "question": show_question,
                },
                "criteria": show_criteria,
            }
        return client.ask({"target": query}, hide_questions, hide_images)["answers"]

    with ThreadPoolExecutor(len(view_specs) + 1) as pool:
        view_futs = [pool.submit(run_unmasked_view, spec) for spec in view_specs]
        hide_fut = pool.submit(run_isolated_masks)
        unmasked_views = [fut.result() for fut in view_futs]
        hide_answers = hide_fut.result()

    return [
        dict(view, hide=hide_answers[f"hide{k}"]["noul"])
        for k, view in enumerate(unmasked_views)
    ]


def _source_scores(anchor, regions, refinements):
    """One presence vote per source tile, capping inherited parent-scene votes to one."""
    inherited_origins = []
    cx, cy = anchor[0] + anchor[2] / 2, anchor[1] + anchor[3] / 2
    for entry in refinements:
        # A large proposal may refine down to a tiny subject. Don't transfer
        # votes from a rejected refinement or a neighbor touching one edge,
        # and never let indirect parent-scene origins supply multiple votes.
        x, y, w, h = entry["coarse"]
        if (
            entry["score"] >= MIN_COARSE_SCORE
            and entry["proposal"]
            and iou(anchor, entry["proposal"]) >= 0.30
            and x <= cx < x + w
            and y <= cy < y + h
        ):
            inherited_origins.append(entry["coarse"])
    direct_tiles = {}
    inherited_tiles = {}
    for r in regions:
        if not (r["proposal"] and r.get("box_xywh")):
            continue
        tile = tuple(r["box_xywh"])
        if iou(r["proposal"], anchor) >= 0.30 and iou(tile, anchor) > 0:
            direct_tiles[tile] = max(direct_tiles.get(tile, 0), r["score"])
        elif (
            inherited_origins
            and _box_contains(tile, cx, cy)
            and _box_contains(r["proposal"], cx, cy)
            and any(iou(r["proposal"], b) >= 0.30 for b in inherited_origins)
        ):
            inherited_tiles[tile] = max(inherited_tiles.get(tile, 0), r["score"])
    inherited = sorted(
        (s for t, s in inherited_tiles.items() if t not in direct_tiles),
        reverse=True,
    )[:1]
    return sorted([*direct_tiles.values(), *inherited], reverse=True)


def _paired_deletion(show, hide):
    """The same view must supply presence and absence evidence."""
    return (
        show >= CAUSAL_MIN_SHOW
        and hide <= CAUSAL_MAX_HIDE
        and round(show - hide, 4) >= CAUSAL_MIN_DROP
    )


def _clear_identity(check):
    return (
        check["identity_exact_prob"] >= STRONG_IDENTITY_MIN_EXACT_PROB
        and check["identity_subject"] >= IDENTITY_MIN_SUBJECT_PROB
    )


def _shifted_subject_agrees(check, other, views):
    """Allow nested boxes only when shifted views locate the erased subject."""
    anchor, box = check["coarse"], check["proposal"]
    a, b = (v["proposal"] for v in views)
    aligned = [
        v
        for v in views
        if _aligned_subject(anchor, v["proposal"])
        and _aligned_subject(box, v["proposal"])
    ]
    paired = [
        v
        for v in aligned
        if _paired_deletion(v["show"], v["hide"]) and v["detail"] >= CAUSAL_MIN_SHOW
    ]
    # The shifted deletion must localize the subject or the erased area.
    # In the latter case the other view still needs to find the subject.
    if not any(max(v["overlap"], iou(box, v["proposal"])) >= 0.5 for v in paired):
        return False
    if not any(iou(box, v["proposal"]) >= 0.5 for v in aligned):
        return False

    both_strong = all(v["show"] >= STRONG_CAUSAL_MIN_SHOW for v in views)
    if len(aligned) < 2:
        # A neighbor may stay visible after erasure. Discard that view's
        # box and require agreement between the three remaining locations.
        return bool(
            both_strong
            and check["accepted"]
            and other["proposal"]
            and iou(box, other["proposal"]) >= 0.5
            and any(v["hide"] >= CAUSAL_MIN_SHOW for v in views if v not in aligned)
            and any(
                v["detail"] >= STRONG_CAUSAL_MIN_SHOW and iou(box, v["proposal"]) >= 0.5
                for v in paired
            )
        )

    strong_detail = any(v["detail"] >= STRONG_CAUSAL_MIN_SHOW for v in paired)
    if both_strong:
        return _aligned_subject(a, b) and (
            len(paired) == 2
            or (check["identity_score"] >= IDENTITY_MIN_SCORE and strong_detail)
        )
    # With only one strong presence, require two clean erasures and
    # agreement on the same subject's location and extent.
    return (
        len(paired) == 2
        and _aligned_subject(a, b, same_extent=True)
        and all(iou(box, v["proposal"]) >= 0.5 for v in paired)
        and (strong_detail or all(v["overlap"] >= 0.5 for v in paired))
    )


def _has_bimodal_veto(check):
    if "bimodal score" in check.get("rejection_reasons", ()):
        return True
    mad_conf = check.get("identity_score_mad_conf")
    return mad_conf is not None and mad_conf < IDENTITY_MIN_SCORE_MAD_CONF


def _subject_proof(first, wide, views):
    """Find the same participant even when one crop contains the whole scene."""
    if _has_bimodal_veto(first) and _has_bimodal_veto(wide):
        return None
    x, y, w, h = first["coarse"]
    if not (
        first["source_scores"][0] >= CAUSAL_MIN_SHOW
        and all(v["show"] >= CAUSAL_MIN_SHOW for v in views)
        and any(v["show"] >= STRONG_CAUSAL_MIN_SHOW for v in views)
        and all(
            c["identity_pattern"] >= IDENTITY_MIN_PATTERN_PROB for c in (first, wide)
        )
    ):
        return None
    for check, other in ((wide, first), (first, wide)):
        box = check["proposal"]
        if (
            box
            and check["causal_passed"]
            and _clear_identity(check)
            and x <= box[0] + box[2] / 2 < x + w
            and y <= box[1] + box[3] / 2 < y + h
            and _shifted_subject_agrees(check, other, views)
        ):
            return check
    return None


def _relocation_proof(first, wide, views, pair_overlap):
    """Find a real masking pair when the centered identity test was inconclusive."""
    if _has_bimodal_veto(first) and _has_bimodal_veto(wide):
        return None
    sources = first["source_scores"]
    centered = (first, wide)
    if not all(c["identity_pattern"] >= IDENTITY_MIN_PATTERN_PROB for c in centered):
        return None
    # At least one identity check must recognize the subject. A forced
    # location alone cannot override two unrelated objects or wrong attributes.
    if not any(c["identity_subject"] >= IDENTITY_MIN_SUBJECT_PROB for c in centered):
        return None
    strengths = [min(v["show"], v["detail"]) for v in views]
    shifted_pairs = [v for v in views if _paired_deletion(v["show"], v["hide"])]
    # When both centered views explicitly deny the requested attributes,
    # a forced choice and a nearby instance cannot establish this match.
    if not shifted_pairs and all(c["identity_literal"] < NOUL_NEGATIVE for c in centered):
        return None
    # A tight crop can lose the very feature that identifies the subject.
    # Override an ambiguous attribute only with two strong source tiles,
    # two clear shifted views and a deletion on one of those wider views.
    full_context = (
        len(sources) >= 2
        and sources[1] >= STRONG_CAUSAL_MIN_SHOW
        and min(strengths) >= STRONG_CAUSAL_MIN_SHOW
        and all(c["identity_choice"] != "wrong_object" for c in centered)
        and bool(shifted_pairs)
    )
    if not full_context and not any(
        c["identity_choice"] == "exact_match"
        or (
            c["identity_choice"] != "wrong_object"
            and c["identity_literal"] >= IDENTITY_MIN_LITERAL_PROB
        )
        for c in centered
    ):
        return None

    # Strong independent recognition, or agreement on a tightly located
    # subject across multiple distinct source tiles and both shifted views.
    clear_identity = any(_clear_identity(c) for c in centered)
    strong_source = sources[0] >= STRONG_CAUSAL_MIN_SHOW
    recognized = (
        sources[0] >= CAUSAL_MIN_SHOW
        and min(strengths) >= STRONG_CAUSAL_MIN_SHOW
        and (strong_source or clear_identity)
    ) or (
        strong_source
        and clear_identity
        and max(strengths) >= STRONG_CAUSAL_MIN_SHOW
        and min(strengths) >= NOUL_NEGATIVE
        and all(v["show"] >= CAUSAL_MIN_SHOW for v in views)
        and bool(shifted_pairs)
    )
    corroborated = (
        len(sources) >= 2
        and sources[1] >= STRONG_CAUSAL_MIN_SHOW
        and pair_overlap >= 0.50
        and min(strengths) >= CAUSAL_MIN_SHOW
        and sum(strengths) >= 2 * STRONG_CAUSAL_MIN_SHOW
    )
    # The screen also proposes boxes with a negative presence score. A
    # third such box only helps with tight geometry or two agreeing choices.
    repeated = (
        len(sources) >= 3
        and sources[2] >= MIN_COARSE_SCORE
        and (
            min(pair_overlap, *(v["overlap"] for v in views)) >= 0.75
            or (
                (
                    sources[2] >= NOUL_NEGATIVE
                    or all(c["identity_choice"] == "exact_match" for c in centered)
                )
                and max(sources[0], *strengths) >= STRONG_CAUSAL_MIN_SHOW
                and _aligned_subject(views[0]["proposal"], views[1]["proposal"])
                and all(_aligned_subject(first["coarse"], v["proposal"]) for v in views)
            )
        )
        and min(v["detail"] for v in views) >= CAUSAL_MIN_SHOW
        and all(
            v["show"] >= CORROBORATED_MIN_SHOW and v["show"] > v["hide"] for v in views
        )
    )
    if not (recognized or corroborated or repeated):
        return None

    evidence = [c for c in centered if c["causal_passed"] and c["overlap"] >= 0.25]
    for v in shifted_pairs:
        evidence.append(
            {
                "score": v["show"],
                "hidden": v["hide"],
                "causal_drop": round(v["show"] - v["hide"], 4),
                "box_xywh": v["region"],
            }
        )
    return max(evidence, key=lambda c: c["causal_drop"], default=None)


def _resolve_relocation(first, wide, result, views, shape):
    """Require the shifted searches to find the same subject in board space."""
    if len(views) != 2:
        return result
    sources = first["source_scores"]
    result = dict(result, relocations=views, source_scores=sources)
    a, b = (v["proposal"] for v in views)
    pair_overlap = iou(a, b) if a and b else 0
    stable = pair_overlap >= 0.25 and all(v["overlap"] >= 0.25 for v in views)
    # Box is forced, even for an absent target. A negative companion pair
    # must be checked before *any* centered or source-based shortcut.
    contradicted = any(max(v["show"], v["detail"]) < NOUL_NEGATIVE for v in views)
    proof = None
    # A visible neighbor can keep both shifted scores high after erasure.
    # In that case weak source tiles cannot identify the erased object.
    persistent = all(v["hide"] >= CAUSAL_MIN_SHOW for v in views)
    if (
        stable
        and not contradicted
        and (not persistent or sources[0] >= STRONG_CAUSAL_MIN_SHOW)
    ):
        if result["accepted"]:
            # A small subject can lose detail off center. Two clear centered
            # views still need a shifted mask response and a box that agrees
            # with both of them, even when the second view is inconclusive.
            centered = all(
                c["accepted"] and min(c["score"], c["identity_exact_prob"]) >= 0.80
                for c in (first, wide)
            )
            positive = [
                v for v in views if min(v["show"], v["detail"]) >= CAUSAL_MIN_SHOW
            ]
            if (
                centered
                and any(_paired_deletion(v["show"], v["hide"]) for v in views)
                and any(
                    all(
                        c["proposal"] and iou(c["proposal"], v["proposal"]) >= 0.5
                        for c in (first, wide)
                    )
                    for v in views
                )
            ):
                return result
            if sources[0] >= STRONG_CAUSAL_MIN_SHOW and any(
                _paired_deletion(v["show"], v["hide"]) for v in positive
            ):
                return result

        # Apply the same alternate proof to disputed positives and rejections.
        proof = _relocation_proof(first, wide, views, pair_overlap)
    target = first["coarse"]
    if proof is None and not contradicted:
        proof = _subject_proof(first, wide, views)
        if proof is not None:
            # Report and deduplicate the corroborated subject. Retain the
            # original mask in coarse so the evidence remains reproducible.
            target = proof["proposal"]
    if proof is not None:
        if result["accepted"]:
            return result
        centered_choice = result.get("identity_choice")
        relocated = dict(
            result,
            verification_method="relocated",
            first_check=first,
            context_check=wide,
            accepted=True,
            rejection_reasons=[],
            causal_passed=True,
            geometry_passed=True,
            identity_passed=True,
            centered_identity_choice=centered_choice,
            score=proof["score"],
            hidden=proof["hidden"],
            causal_drop=proof["causal_drop"],
            box_xywh=proof["box_xywh"],
            proposal=target,
            overlap=min(
                iou(target, v["proposal"]) if v["proposal"] else 0 for v in views
            ),
            estimate=list(_expand_box(target, shape)),
        )
        if centered_choice != "exact_match":
            relocated["identity_choice"] = "relocated_match"
        return relocated
    if result["accepted"]:
        result.update(accepted=False, first_check=first, context_check=wide)
        result.pop("estimate")
        result["rejection_reasons"] = [
            "weak corroboration" if stable else "unstable location"
        ]
        if contradicted:
            result["rejection_reasons"].append("negative shifted view")
        result["identity_passed" if stable else "geometry_passed"] = False
    return result


def _combine_context_check(first, wide, shape):
    """Use new evidence to resolve a conflict without counting either view twice."""
    # A partial mask can leave much of a larger object visible. If both
    # views agree on identity and location, keep the original masking evidence.
    if (
        first["accepted"]
        and first["identity_score"] >= IDENTITY_MIN_SCORE
        and wide["geometry_passed"]
        and wide["identity_passed"]
        and (wide["score"] >= CAUSAL_MIN_SHOW or wide["causal_passed"])
    ):
        result = dict(
            first, verification_method="context_confirmed", context_check=wide
        )
        expanded = _expand_box(wide["proposal"], shape)
        if expanded[2] * expanded[3] > first["estimate"][2] * first["estimate"][3]:
            result["estimate"] = list(expanded)
        return result
    # Two sub-standard grades cannot validate each other. In particular,
    # a strong deletion of a lookalike is insufficient to rescue a reject.
    wide = dict(wide, rejection_reasons=list(wide["rejection_reasons"]))
    if wide["accepted"] and wide["identity_score"] < IDENTITY_MIN_SCORE:
        wide.update(accepted=False, identity_passed=False)
        wide.pop("estimate")
        wide["rejection_reasons"].append("identity score")
    if not wide["accepted"]:
        wide["rejection_reasons"].append("context")
    wide.update(verification_method="context_retry", first_check=first)
    return wide


def _needs_context_confirmation(check):
    return bool(
        check.get("accepted")
        and (
            check["identity_score"] < 2.5
            or check["identity_exact_prob"] < STRONG_IDENTITY_MIN_EXACT_PROB
        )
    )


def _fail_closed_unconfirmed(check):
    check["accepted"] = False
    check["identity_passed"] = False
    check.pop("estimate", None)
    reasons = list(check.get("rejection_reasons") or [])
    if "budget_unconfirmed" not in reasons:
        reasons.append("budget_unconfirmed")
    check["rejection_reasons"] = reasons


def _review_in_context(
    client,
    board,
    query,
    checks,
    *,
    find_all,
    sibling_boxes,
    ref_assets,
    budget=None,
    start_t=None,
    _stats=None,
):
    """Revisit conflicts in one parallel wave, preserving the original mask and peers."""
    # A text-only search cannot verify correspondence to a reference.
    allow_relocation = not _resolve_ref_assets(ref_assets)[2]
    # The score is an expectation on 0..3. A score closer to "ambiguous" (2)
    # than "clear" (3) needs another view before we count it in a crowd.
    confirmations = [
        i for i, c in enumerate(checks) if _needs_context_confirmation(c)
    ]
    confirmation_set = set(confirmations)
    conflicts = [
        i
        for i, c in enumerate(checks)
        if not c["accepted"]
        and not (c["identity_passed"] and c["causal_passed"])
        and (
            c["causal_passed"]
            or _has_mask_contrast(c["score"], c["hidden"], c["causal_drop"])
            or (
                allow_relocation
                and c["source_scores"]
                and c["source_scores"][0] >= CAUSAL_MIN_SHOW
                and c["hidden"] <= CAUSAL_MAX_HIDE
                and c["overlap"] >= 0.25
            )
        )
    ]
    conflicts.sort(key=lambda i: checks[i]["causal_drop"], reverse=True)
    selected = confirmations + conflicts[: 16 if find_all else 4]
    if not selected:
        return 0
    if _budget_exhausted(budget, client, start_t):
        if _stats is not None:
            _stats["budget_hit"] = True
        for i in confirmation_set:
            _fail_closed_unconfirmed(checks[i])
        return 0

    peers = [tuple(c["coarse"]) for c in checks]
    selected_set = set(selected)
    other_peers = [box for i, box in enumerate(peers) if i not in selected_set]
    probes = [i for i in selected if allow_relocation and checks[i]["source_scores"]]
    siblings = peers + list(sibling_boxes or ())
    with ThreadPoolExecutor(max_workers=MAX_WORKERS_PARALLEL) as pool:
        tasks = {
            i: pool.submit(_relocate_query, client, board, query, peers[i], siblings)
            for i in probes[: 16 if find_all else 4]
        }
        reviewed = verify_query(
            client,
            board,
            query,
            [(peers[i], checks[i]["support"]) for i in selected],
            center_focus=find_all,
            context_review=True,
            sibling_boxes=other_peers + list(sibling_boxes or ()),
            ref_assets=ref_assets,
            _allow_partial=True,
        )
        for i, wide in zip(selected, reviewed, strict=True):
            first = checks[i]
            if wide is None:
                if _stats is not None:
                    _stats["budget_hit"] = True
                if i in tasks:
                    try:
                        tasks[i].result()
                    except _BudgetExhausted:
                        pass
                if i in confirmation_set or first.get("accepted"):
                    _fail_closed_unconfirmed(first)
                continue
            result = _combine_context_check(first, wide, board.shape)
            if i in tasks:
                try:
                    views = tasks[i].result()
                except _BudgetExhausted:
                    if _stats is not None:
                        _stats["budget_hit"] = True
                    if i in confirmation_set or result.get("accepted"):
                        _fail_closed_unconfirmed(result)
                    checks[i] = result
                    continue
                result = _resolve_relocation(
                    first, wide, result, views, board.shape
                )
            checks[i] = result
    return 1


def _detail_retry(check, refinements):
    """Propose a tighter mask only when another view locates the same detail."""
    first = check.get("first_check", check)
    detail = first["proposal"]
    anchor = first["coarse"]
    # The recorded overlap can be from tight_box. Compare the actual
    # contextual proposal to the original mask before scheduling a retry.
    if (
        check["accepted"]
        or not detail
        or detail[2] * detail[3] >= anchor[2] * anchor[3]
        or not 0 < iou(detail, anchor) < 0.25
    ):
        return None

    def agrees(view):
        return view["proposal"] and iou(view["proposal"], detail) >= 0.30

    if first["causal_passed"] and any(map(agrees, check.get("relocations", ()))):
        return tuple(detail)
    if (
        first["source_scores"]
        and first["source_scores"][0] >= CAUSAL_MIN_SHOW
        and max(first["identity_exact_prob"], first["identity_subject"])
        >= STRONG_IDENTITY_MIN_EXACT_PROB
        and any(e["score"] >= MIN_COARSE_SCORE and agrees(e) for e in refinements)
    ):
        return tuple(detail)
    return None


def _run_refine_and_verify_wave(
    client,
    board,
    query,
    hot_regions,
    *,
    find_all,
    max_matches,
    sibling_boxes=None,
    emit=None,
    check_index_offset=0,
    ref_assets=None,
    reference_images=None,
    budget=None,
    start_t=None,
    _stats=None,
):
    """Run Wave 2 refinement + Wave 3 causal/identity verification + recenter retry."""
    _check_cancelled(client)
    if _budget_exhausted(budget, client, start_t):
        if _stats is not None:
            _stats["budget_hit"] = True
        return [], [], [], 0
    resolved_refs = _resolve_ref_assets(ref_assets, reference_images)
    cluster_iou = 0.35 if find_all else 0.3
    coarse_limit = min(max(96, round(max_matches * 1.5)), 240) if find_all else 4
    all_coarse = list(cluster(hot_regions, iou_threshold=cluster_iou))
    if len(all_coarse) > coarse_limit and _stats is not None:
        _stats["beam_capped"] = True
    coarse_beam = all_coarse[:coarse_limit]
    refinements = (
        refine_query(
            client,
            board,
            query,
            coarse_beam,
            single_instance=find_all,
            sibling_boxes=sibling_boxes,
            emit=emit,
            ref_assets=resolved_refs,
        )
        if coarse_beam
        else []
    )
    waves_spent = int(bool(refinements))
    _check_cancelled(client)
    if _budget_exhausted(budget, client, start_t):
        if _stats is not None:
            _stats["budget_hit"] = True
        return refinements, [], [], waves_spent

    stable_refined = [
        {**entry, "proposal": _stabilize_refined(entry, board.shape)}
        for entry in refinements
        if entry["score"] >= MIN_COARSE_SCORE
    ]
    verify_pool = []
    all_refined = list(cluster(stable_refined, iou_threshold=cluster_iou))
    if len(all_refined) > coarse_limit and _stats is not None:
        _stats["beam_capped"] = True
    for box, sup in all_refined[:coarse_limit]:
        # Preserve multi-tile Wave 1 support across clustered refinements.
        best_sup = max(
            (
                e["support"]
                for e in stable_refined
                if e["proposal"] and iou(tuple(e["proposal"]), box) >= cluster_iou
            ),
            default=sup,
        )
        verify_pool.append((box, max(sup, best_sup)))
    if not verify_pool and coarse_beam:
        verify_pool = coarse_beam[: (max_matches if find_all else 2)]
    if sibling_boxes and verify_pool:
        sib_tuples = [tuple(b) for b in sibling_boxes]
        verify_pool = [
            (box, sup)
            for box, sup in verify_pool
            if not any(iou(box, sb) > 0.35 for sb in sib_tuples)
        ]

    def verify_candidates(candidates, peers, offset, parent_scores=None):
        """Apply the same review policy to initial and recentered proposals."""
        if not candidates or _budget_exhausted(budget, client, start_t):
            if candidates and _stats is not None:
                _stats["budget_hit"] = True
            return [], 0
        checked = verify_query(
            client,
            board,
            query,
            candidates,
            center_focus=find_all,
            sibling_boxes=peers,
            ref_assets=resolved_refs,
        )
        for check in checked:
            check["source_scores"] = _source_scores(
                check["coarse"], hot_regions, refinements
            )
            # A smaller retry can no longer overlap the original tile's
            # proposal enough to inherit its votes. Keep at most one lead
            # from the parent scene, never a new set of independent votes.
            if parent_scores and not check["source_scores"]:
                check["source_scores"] = parent_scores.get(tuple(check["coarse"]), [])
        reviews = _review_in_context(
            client,
            board,
            query,
            checked,
            find_all=find_all,
            sibling_boxes=peers,
            ref_assets=resolved_refs,
            budget=budget,
            start_t=start_t,
            _stats=_stats,
        )
        # One final event per proposal, including the evidence behind a retry.
        for index, check in enumerate(checked, offset):
            _emit_check(emit, index, check)
        return checked, int(bool(checked)) + reviews

    checks, spent = verify_candidates(verify_pool, sibling_boxes, check_index_offset)
    waves_spent += spent
    hits = [c for c in checks if c["accepted"]]
    need_retry = ((not hits) or find_all) and not _budget_exhausted(
        budget, client, start_t
    )
    if need_retry:
        retry_limit = 16 if find_all else 4
        retry = [
            (fuse([tuple(c["coarse"]), tuple(c["proposal"])]), c["support"])
            for c in checks
            if not c["accepted"]
            and "first_check" not in c
            and "relocations" not in c
            and c.get("causal_passed")
            and c.get("identity_passed")
            and c["proposal"] is not None
            and c["overlap"] > 0
        ][:retry_limit]
        parent_scores = {}
        # If independent views put the same detail inside an oversized
        # proposal, run a fresh mask there. The scene mask can fail even
        # when the refinement and verification agree on the subject.
        for c in checks:
            if resolved_refs[2] or len(retry) >= retry_limit:
                break
            detail = _detail_retry(c, refinements)
            if not detail or any(_same_hit_box(detail, h["estimate"]) for h in hits):
                continue
            if any(_same_hit_box(detail, box) for box, _ in retry):
                continue
            first = c.get("first_check", c)
            parent_scores[detail] = first["source_scores"][:1]
            retry.append((detail, first["support"]))
        if retry and not _budget_exhausted(budget, client, start_t):
            peer_boxes = None
            if find_all:
                peer_boxes = [tuple(c["estimate"]) for c in hits]
                if sibling_boxes:
                    peer_boxes.extend(tuple(b) for b in sibling_boxes)
            again, spent = verify_candidates(
                retry, peer_boxes, check_index_offset + len(checks), parent_scores
            )
            for c in again:
                c["recentered"] = True
            checks.extend(again)
            hits.extend(c for c in again if c["accepted"])
            waves_spent += spent
    return refinements, checks, hits, waves_spent


_STOP_REASON_PRIORITY = (
    "budget_exhausted",
    "max_matches",
    "frontier_cap",
    "subdivision_cap",
    "beam_cap",
    "tile_ior_cap",
    "global_pass_cap",
)


def _pick_stop_reason(reasons):
    found = {r for r in reasons if r is not None}
    for reason in _STOP_REASON_PRIORITY:
        if reason in found:
            return reason
    return None


def _search_single_query(
    client,
    board,
    query,
    *,
    find_all=False,
    max_matches=64,
    emit=None,
    emit_lifecycle=True,
    category_index=0,
    ref_assets=None,
    reference_images=None,
    budget=None,
    _start_t=None,
    precomputed_frontier=None,
    _precomputed_budget_hit=False,
    _precomputed_frontier_capped=False,
    cancel_event=None,
):
    """Run reference-free or multimodal search for one normalized query string."""
    client = _wrap_budget_client(client, budget, cancel_event=cancel_event)
    _check_cancelled(client, cancel_event)
    start_t = time.monotonic() if _start_t is None else _start_t
    resolved_refs = _resolve_ref_assets(ref_assets, reference_images)
    _, ref_images, has_refs = resolved_refs
    emit = emit or (lambda _payload: None)
    h, w = board.shape[:2]
    budget_hit = bool(_precomputed_budget_hit)
    max_matches_hit = False
    global_pass_capped = False
    capped_small_tiles = set()
    search_stats = {
        "frontier_capped": bool(_precomputed_frontier_capped),
        "subdivision_capped": False,
        "beam_capped": False,
        "budget_hit": False,
    }

    def _sync_budget_hit():
        nonlocal budget_hit
        if (
            search_stats["budget_hit"]
            or (isinstance(client, _BudgetedClient) and client.hit)
            or _budget_exhausted(budget, client, start_t)
        ):
            budget_hit = True
        return budget_hit

    def _track_small_tile_caps(dets, *, pass_num=1):
        if not find_all:
            return
        by_tile = {}
        for det in dets:
            t_raw = det.get("box_xywh")
            if not t_raw:
                continue
            t = tuple(t_raw)
            if max(t[2:]) < SUBDIVIDE_MIN_TILE_SIDE:
                by_tile.setdefault(t, []).append(det)
        for t, t_dets in by_tile.items():
            if any(d.get("ior_capped") for d in t_dets):
                capped_small_tiles.add(t)
            elif pass_num >= 2 and all(
                d["score"] <= IOR_MIN_SCORE or d["proposal"] is None for d in t_dets
            ):
                capped_small_tiles.discard(t)

    if emit_lifecycle:
        emit(
            {
                "type": "init",
                "mode": "find_all" if find_all else "find",
                "query": query,
                "size_wh": [w, h],
                "stage_label": (
                    "Scanning overlapping tiles for all matches..."
                    if find_all
                    else "Scanning overlapping tiles..."
                ),
            }
        )

    def _finish(result):
        _sync_budget_hit()
        if has_refs:
            result["reference_count"] = len(ref_images)
        if find_all:
            stop_reason = _pick_stop_reason(
                [
                    "budget_exhausted" if budget_hit else None,
                    "max_matches" if max_matches_hit else None,
                    "frontier_cap" if search_stats["frontier_capped"] else None,
                    "subdivision_cap" if search_stats["subdivision_capped"] else None,
                    "beam_cap" if search_stats["beam_capped"] else None,
                    "tile_ior_cap" if capped_small_tiles else None,
                    "global_pass_cap" if global_pass_capped else None,
                ]
            )
            truncated = stop_reason is not None
            result["truncated"] = truncated
            result["stop_reason"] = stop_reason
            matches = result.get("matches") or []
            cat_entry = {
                "index": category_index,
                "query": query,
                "status": result["status"],
                "decision": result["decision"],
                "count": len(matches),
                "peak_visible": result["peak_visible"],
                "matches": matches,
                "truncated": truncated,
                "stop_reason": stop_reason,
            }
            result.setdefault("categories", [cat_entry])
            result.setdefault("category_counts", {query: len(matches)})
            result.setdefault("total_count", len(matches))
            emitted_matches = matches
        else:
            if budget_hit:
                result["truncated"] = True
                result["stop_reason"] = "budget_exhausted"
            if result["box_xywh"] is not None:
                emitted_matches = [
                    {
                        "box_xywh": list(result["box_xywh"]),
                        "center_xy": [
                            result["box_xywh"][0] + result["box_xywh"][2] // 2,
                            result["box_xywh"][1] + result["box_xywh"][3] // 2,
                        ],
                        "score": result["presence"],
                        "hidden": result.get("hidden"),
                        "causal_drop": result["causal_drop"],
                        "identity_choice": result.get("identity_choice"),
                        "identity_exact_prob": result.get("identity_exact_prob"),
                        "identity_score": result.get("identity_score"),
                        **{
                            k: result[k]
                            for k in ("verification_method", "relocations")
                            if k in result
                        },
                    }
                ]
            else:
                emitted_matches = []
        if emit_lifecycle:
            payload = {
                "type": "complete",
                "status": result["status"],
                "decision": result["decision"],
                "match_count": len(emitted_matches),
                "matches": emitted_matches,
            }
            if find_all:
                payload.update(
                    total_count=result["total_count"],
                    categories=result["categories"],
                    category_counts=result["category_counts"],
                    truncated=result["truncated"],
                    stop_reason=result["stop_reason"],
                )
            emit(payload)
        return result

    hot_tile_cap = MAX_TILES_ALL if find_all else MAX_TILES
    if precomputed_frontier is not None:
        tiles, levels = precomputed_frontier
        tiles = list(tiles)
        levels = list(levels)
    elif _sync_budget_hit():
        tiles, levels = [], []
    else:
        tiles, levels = frontier_query(
            client,
            board,
            query,
            max_hot_tiles=hot_tile_cap,
            min_screen_score=MIN_SCREEN_SCORE_ALL if find_all else MIN_SCREEN_SCORE,
            find_all=find_all,
            emit=emit,
            ref_assets=resolved_refs,
            budget=budget,
            start_t=start_t,
            _stats=search_stats,
        )
        _sync_budget_hit()
    if not tiles:
        peak_coarse = max(
            (n["score"] for level in levels for n in level),
            default=0.0,
        )
        res = {
            "mode": "find",
            "find_query": query,
            "status": "uncertain",
            "decision": "no_coarse_match",
            "box_xywh": None,
            "presence": None,
            "hidden": None,
            "causal_drop": None,
            "peak_visible": peak_coarse,
            "waves": len(levels),
            "levels": levels,
            "regions": [],
            "refinements": [],
            "checks": [],
        }
        if find_all:
            res.update(find_all=True, matches=[], match_count=0)
        return _finish(res)

    if _sync_budget_hit():
        regions = []
        waves = len(levels)
    else:
        _check_cancelled(client, cancel_event)
        with ThreadPoolExecutor(min(MAX_WORKERS_PARALLEL, len(tiles))) as pool:
            nested = list(
                pool.map(
                    lambda region: _locate_tile_with_ior(
                        client,
                        board,
                        query,
                        region,
                        find_all=find_all,
                        emit=emit,
                        ref_assets=resolved_refs,
                        budget=budget,
                        start_t=start_t,
                    ),
                    tiles,
                )
            )
        regions = [det for group in nested for det in group]
        waves = len(levels) + int(bool(regions))
        _track_small_tile_caps(regions, pass_num=1)
        _sync_budget_hit()

    if not budget_hit and regions:
        extra_regions, extra_levels, extra_waves = _subdivide_and_locate_tiles(
            client,
            board,
            query,
            regions,
            levels,
            find_all=find_all,
            emit=emit,
            ref_assets=resolved_refs,
            budget=budget,
            start_t=start_t,
            _stats=search_stats,
        )
        regions.extend(extra_regions)
        levels.extend(extra_levels)
        waves += extra_waves
        _track_small_tile_caps(extra_regions, pass_num=1)
        _sync_budget_hit()

    peak_coarse = max((r["score"] for r in regions), default=0.0)
    if peak_coarse < MIN_COARSE_SCORE:
        res = {
            "mode": "find",
            "find_query": query,
            "status": "uncertain",
            "decision": "no_coarse_match",
            "box_xywh": None,
            "presence": None,
            "hidden": None,
            "causal_drop": None,
            "peak_visible": peak_coarse,
            "waves": waves,
            "levels": levels,
            "regions": regions,
            "refinements": [],
            "checks": [],
        }
        if find_all:
            res.update(find_all=True, matches=[], match_count=0)
        return _finish(res)

    hot_regions = (
        [r for r in regions if r["score"] >= MIN_COARSE_SCORE]
        if find_all
        else regions
    )
    if _sync_budget_hit():
        refinements, checks, hits, pass1_waves = [], [], [], 0
    else:
        refinements, checks, hits, pass1_waves = _run_refine_and_verify_wave(
            client,
            board,
            query,
            hot_regions,
            find_all=find_all,
            max_matches=max_matches,
            emit=emit,
            check_index_offset=0,
            ref_assets=resolved_refs,
            budget=budget,
            start_t=start_t,
            _stats=search_stats,
        )
        _sync_budget_hit()
    waves += pass1_waves

    # Global Board-Wide Masked IOR Pass 2 (find_all=True): mask ALL Pass-1 verified hits
    # in neutral gray across a working copy of board, re-screen active tiles, and uncover
    # quiet neighbors shadowed during Pass 1.
    if find_all and hits:
        for global_pass in range(2, MAX_GLOBAL_PASSES + 1):
            if _sync_budget_hit():
                break
            unique_so_far = _dedupe_hits(hits, max_matches)
            if len(unique_so_far) >= max_matches:
                max_matches_hit = True
                break
            verified_boxes = [tuple(hit["estimate"]) for hit in unique_so_far]
            masked_board = _mask_board_boxes(
                board, verified_boxes, pad=GLOBAL_MASK_PAD_PX
            )
            tile_max_score = {}
            for det in regions:
                t_key = tuple(det["box_xywh"])
                tile_max_score[t_key] = max(
                    tile_max_score.get(t_key, 0.0), float(det.get("score") or 0.0)
                )
            active_tiles = [
                t
                for t in tiles
                if tile_max_score.get(t, 0.0) >= MIN_COARSE_SCORE
                or any(iou(t, vb) > 0 for vb in verified_boxes)
            ]
            if not active_tiles:
                break
            pass_levels = []
            if len(active_tiles) > 1:
                if _sync_budget_hit():
                    break
                pass_scored = _screen_query_tiles(
                    client,
                    masked_board,
                    query,
                    active_tiles,
                    emit=emit,
                    masked=True,
                    wave=waves,
                    ref_assets=resolved_refs,
                    budget=budget,
                    start_t=start_t,
                )
                if pass_scored:
                    pass_lvl = [
                        {"box_xywh": list(b), "score": s} for b, s in pass_scored
                    ]
                    levels.append(pass_lvl)
                    pass_levels = [pass_lvl]
                    waves += 1
                if _sync_budget_hit():
                    break
                still_hot = [
                    b
                    for b, s in sorted(pass_scored, key=lambda p: -p[1])
                    if s >= MIN_SCREEN_SCORE_ALL
                ]
            else:
                still_hot = active_tiles
            if not still_hot:
                break
            if _sync_budget_hit():
                break
            _check_cancelled(client, cancel_event)

            with ThreadPoolExecutor(min(MAX_WORKERS_PARALLEL, len(still_hot))) as pool:
                p_nested = list(
                    pool.map(
                        lambda region, _mb=masked_board: _locate_tile_with_ior(
                            client,
                            _mb,
                            query,
                            region,
                            find_all=True,
                            masked_hint=True,
                            emit=emit,
                            ref_assets=resolved_refs,
                            budget=budget,
                            start_t=start_t,
                        ),
                        still_hot,
                    )
                )
            p_regions = [det for group in p_nested for det in group]
            waves += int(bool(p_regions))
            _sync_budget_hit()

            if not budget_hit and p_regions:
                p_sub_regions, p_sub_levels, p_sub_waves = _subdivide_and_locate_tiles(
                    client,
                    masked_board,
                    query,
                    p_regions,
                    pass_levels,
                    find_all=True,
                    masked_hint=True,
                    emit=emit,
                    ref_assets=resolved_refs,
                    budget=budget,
                    start_t=start_t,
                    _stats=search_stats,
                )
                p_regions.extend(p_sub_regions)
                levels.extend(p_sub_levels)
                waves += p_sub_waves
                _sync_budget_hit()
            _track_small_tile_caps(p_regions, pass_num=global_pass)
            for det in p_regions:
                det["global_pass"] = global_pass
            regions.extend(p_regions)

            p_hot = [
                r
                for r in p_regions
                if r["score"] >= MIN_COARSE_SCORE
                and r["proposal"] is not None
                and not any(
                    iou(tuple(r["proposal"]), vb) > 0.35 for vb in verified_boxes
                )
            ]
            if not p_hot:
                break
            if budget_hit or _sync_budget_hit():
                break

            p_refs, p_checks, p_hits, p_waves = _run_refine_and_verify_wave(
                client,
                masked_board,
                query,
                p_hot,
                find_all=True,
                max_matches=max_matches,
                sibling_boxes=verified_boxes,
                emit=emit,
                check_index_offset=len(checks),
                ref_assets=resolved_refs,
                budget=budget,
                start_t=start_t,
                _stats=search_stats,
            )
            _sync_budget_hit()
            for ref in p_refs:
                ref["global_pass"] = global_pass
            for chk in p_checks:
                chk["global_pass"] = global_pass
            refinements.extend(p_refs)
            checks.extend(p_checks)
            waves += p_waves
            new_hits = [
                h_new
                for h_new in p_hits
                if not any(
                    _same_hit_box(tuple(h_new["estimate"]), vb)
                    for vb in verified_boxes
                )
            ]
            if not new_hits:
                _sync_budget_hit()
                break
            hits.extend(new_hits)
            if global_pass == MAX_GLOBAL_PASSES:
                if len(_dedupe_hits(hits, max_matches)) >= max_matches:
                    max_matches_hit = True
                else:
                    global_pass_capped = True

    hits.sort(
        key=lambda c: (round(c["score"] - c["hidden"], 6), c["score"]),
        reverse=True,
    )
    peak_visible = max(
        (
            view["score"]
            for c in checks
            for view in (c, c.get("first_check"), c.get("context_check"))
            if view
        ),
        default=peak_coarse,
    )

    if find_all:
        if len(_dedupe_hits(hits, max_matches + 1)) > max_matches:
            max_matches_hit = True
        unique_hits = _dedupe_hits(hits, max_matches)
        for hit in unique_hits:
            hit["winner"] = True
        matches = [
            _format_match(
                hit,
                category=query,
                category_index=category_index,
                category_rank=rank,
            )
            for rank, hit in enumerate(unique_hits, start=1)
        ]
        if matches:
            decision = "causal_verified_all"
            box = matches[0]["box_xywh"]
            presence = matches[0]["score"]
            hidden = matches[0]["hidden"]
            causal_drop = matches[0]["causal_drop"]
        elif any(
            c.get("causal_passed") and not c.get("identity_passed") for c in checks
        ):
            decision = "decoy_veto"
            box = presence = hidden = causal_drop = None
        elif any(c.get("causal_passed") for c in checks):
            decision = "overlap_veto"
            box = presence = hidden = causal_drop = None
        elif any(c["score"] >= CAUSAL_MIN_SHOW for c in checks):
            decision = "causal_veto"
            box = presence = hidden = causal_drop = None
        else:
            decision = "no_verified_match"
            box = presence = hidden = causal_drop = None
        return _finish(
            {
                "mode": "find",
                "find_query": query,
                "find_all": True,
                "status": "found" if matches else "uncertain",
                "decision": decision,
                "box_xywh": box,
                "matches": matches,
                "match_count": len(matches),
                "presence": presence,
                "hidden": hidden,
                "causal_drop": causal_drop,
                "peak_visible": peak_visible,
                "waves": waves,
                "levels": levels,
                "regions": regions,
                "refinements": refinements,
                "checks": checks,
            }
        )

    winner = _select_dominant_hit(hits)
    if winner is not None:
        winner["winner"] = True
    box = winner["estimate"] if winner is not None else None
    if box is not None:
        decision = "causal_verified"
    elif hits and winner is None:
        decision = "ambiguous_match"
    elif any(c.get("causal_passed") and not c.get("identity_passed") for c in checks):
        decision = "decoy_veto"
    elif any(c.get("causal_passed") for c in checks):
        decision = "overlap_veto"
    elif any(c["score"] >= CAUSAL_MIN_SHOW for c in checks):
        decision = "causal_veto"
    else:
        decision = "no_verified_match"
    return _finish(
        {
            "mode": "find",
            "find_query": query,
            "status": "found" if box is not None else "uncertain",
            "decision": decision,
            "box_xywh": box,
            "presence": winner["score"] if winner is not None else None,
            **{
                k: winner[k]
                for k in ("verification_method", "relocations")
                if winner and k in winner
            },
            "hidden": winner["hidden"] if winner is not None else None,
            "causal_drop": winner["causal_drop"] if winner is not None else None,
            "identity_choice": (
                winner.get("identity_choice") if winner is not None else None
            ),
            "identity_exact_prob": (
                winner.get("identity_exact_prob") if winner is not None else None
            ),
            "identity_score": (
                winner.get("identity_score") if winner is not None else None
            ),
            "peak_visible": peak_visible,
            "waves": waves,
            "levels": levels,
            "regions": regions,
            "refinements": refinements,
            "checks": checks,
        }
    )


def search_queries(
    client,
    board,
    queries,
    *,
    max_matches=64,
    on_event=None,
    reference_images=None,
    budget=None,
    cancel_event=None,
):
    """Run concurrent multi-category --find --all search with per-category counts."""
    client = _wrap_budget_client(client, budget, cancel_event=cancel_event)
    _check_cancelled(client, cancel_event)
    start_t = time.monotonic()
    normalized = (
        parse_find_queries(queries)
        if isinstance(queries, str)
        else parse_find_queries(",".join(q for q in queries if isinstance(q, str)))
        if queries is not None
        else []
    )
    ref_assets = _prepare_reference_assets(reference_images)
    ref_state, ref_images, has_refs = ref_assets
    if not normalized:
        if has_refs:
            normalized = [_default_ref_query(ref_state)]
        else:
            raise ValueError("Provide at least one non-empty search category")
    if len(normalized) == 1:
        return _search_single_query(
            client,
            board,
            normalized[0],
            find_all=True,
            max_matches=max_matches,
            emit=_make_emitter(on_event),
            emit_lifecycle=True,
            category_index=0,
            ref_assets=ref_assets,
            budget=budget,
            _start_t=start_t,
        )

    emit = _make_emitter(on_event)
    h, w = board.shape[:2]
    total_cats = len(normalized)
    combined_query = ", ".join(normalized)
    emit(
        {
            "type": "init",
            "mode": "find_batch",
            "query": combined_query,
            "queries": list(normalized),
            "total_categories": total_cats,
            "size_wh": [w, h],
            "stage_label": f"Scanning {total_cats} categories in parallel...",
        }
    )

    # Tile-First Multi-Category Wave-0 Screening: when the board enters the
    # single-wave screening regime (MAX_TILES < len(tiles) <= MAX_SCREEN_TILES),
    # screen all C categories' presence Nouls over each shared tile ONCE.
    precomputed_frontiers = {}
    precomputed_capped = {}
    batch_budget_hit = False
    screen_tiles = _select_screen_tiles(board.shape)
    if screen_tiles is not None:
        precomputed_frontiers, batch_budget_hit, precomputed_capped = (
            _screen_tiles_multi_category(
                client,
                board,
                normalized,
                screen_tiles,
                emit=emit,
                ref_assets=ref_assets,
                budget=budget,
                start_t=start_t,
            )
        )

    def run_category(item):
        _check_cancelled(client, cancel_event)
        cat_idx, cat_query = item
        emit(
            {
                "type": "category_start",
                "category": cat_query,
                "category_index": cat_idx,
                "total_categories": total_cats,
            }
        )

        def cat_emit(payload):
            emit({**payload, "category": cat_query, "category_index": cat_idx})

        cat_res = _search_single_query(
            client,
            board,
            cat_query,
            find_all=True,
            max_matches=max_matches,
            emit=cat_emit,
            emit_lifecycle=False,
            category_index=cat_idx,
            ref_assets=ref_assets,
            budget=budget,
            _start_t=start_t,
            precomputed_frontier=precomputed_frontiers.get(cat_idx),
            _precomputed_budget_hit=batch_budget_hit,
            _precomputed_frontier_capped=precomputed_capped.get(cat_idx, False),
        )
        cat_matches = cat_res.get("matches") or []
        emit(
            {
                "type": "category_done",
                "category": cat_query,
                "category_index": cat_idx,
                "status": cat_res["status"],
                "decision": cat_res["decision"],
                "count": len(cat_matches),
                "peak_visible": cat_res["peak_visible"],
                "matches": cat_matches,
                "truncated": cat_res.get("truncated", False),
                "stop_reason": cat_res.get("stop_reason"),
            }
        )
        return cat_idx, cat_query, cat_res

    indexed_queries = list(enumerate(normalized))
    cat_workers = min(2 if max(w, h) >= 2000 else 4, total_cats)
    with ThreadPoolExecutor(cat_workers) as pool:
        cat_runs = list(pool.map(run_category, indexed_queries))
    cat_runs.sort(key=lambda item: item[0])

    categories = []
    category_counts = {}
    matches = []
    all_regions = []
    all_refinements = []
    all_checks = []
    all_levels = []
    cat_stop_reasons = []
    for cat_idx, cat_query, cat_res in cat_runs:
        cat_matches = cat_res.get("matches") or []
        cat_stop = cat_res.get("stop_reason")
        cat_stop_reasons.append(cat_stop)
        categories.append(
            {
                "index": cat_idx,
                "query": cat_query,
                "status": cat_res["status"],
                "decision": cat_res["decision"],
                "count": len(cat_matches),
                "peak_visible": cat_res["peak_visible"],
                "matches": cat_matches,
                "truncated": cat_res.get("truncated", False),
                "stop_reason": cat_stop,
            }
        )
        category_counts[cat_query] = len(cat_matches)
        matches.extend(cat_matches)
        for row in cat_res.get("regions") or []:
            all_regions.append({**row, "category": cat_query, "category_index": cat_idx})
        for row in cat_res.get("refinements") or []:
            all_refinements.append(
                {**row, "category": cat_query, "category_index": cat_idx}
            )
        for row in cat_res.get("checks") or []:
            all_checks.append({**row, "category": cat_query, "category_index": cat_idx})
        for lvl in cat_res.get("levels") or []:
            all_levels.append(
                [{**n, "category": cat_query, "category_index": cat_idx} for n in lvl]
            )

    total_count = len(matches)
    peak_visible = max((c["peak_visible"] for c in categories), default=0.0)
    waves = max((r["waves"] for _, _, r in cat_runs), default=1)
    if batch_budget_hit or (isinstance(client, _BudgetedClient) and client.hit):
        cat_stop_reasons.append("budget_exhausted")
    stop_reason = _pick_stop_reason(cat_stop_reasons)
    truncated = stop_reason is not None
    if total_count > 0:
        status = "found"
        decision = "causal_verified_batch"
        box = matches[0]["box_xywh"]
        presence = matches[0]["score"]
        hidden = matches[0]["hidden"]
        causal_drop = matches[0]["causal_drop"]
    else:
        status = "uncertain"
        if all(r["decision"] == "no_coarse_match" for _, _, r in cat_runs):
            decision = "no_coarse_match"
        elif any(r["decision"] == "decoy_veto" for _, _, r in cat_runs):
            decision = "decoy_veto"
        elif any(r["decision"] == "overlap_veto" for _, _, r in cat_runs):
            decision = "overlap_veto"
        elif any(r["decision"] == "causal_veto" for _, _, r in cat_runs):
            decision = "causal_veto"
        else:
            decision = "no_verified_match"
        box = presence = hidden = causal_drop = None

    result = {
        "mode": "find",
        "find_query": combined_query,
        "find_all": True,
        "status": status,
        "decision": decision,
        "box_xywh": box,
        "presence": presence,
        "hidden": hidden,
        "causal_drop": causal_drop,
        "peak_visible": peak_visible,
        "categories": categories,
        "category_counts": category_counts,
        "total_count": total_count,
        "match_count": total_count,
        "matches": matches,
        "truncated": truncated,
        "stop_reason": stop_reason,
        "waves": waves,
        "levels": all_levels,
        "regions": all_regions,
        "refinements": all_refinements,
        "checks": all_checks,
    }
    if has_refs:
        result["reference_count"] = len(ref_images)
    emit(
        {
            "type": "complete",
            "status": status,
            "decision": decision,
            "match_count": total_count,
            "total_count": total_count,
            "categories": categories,
            "category_counts": category_counts,
            "matches": matches,
            "truncated": truncated,
            "stop_reason": stop_reason,
        }
    )
    return result


def search_query(
    client,
    board,
    query,
    *,
    find_all=False,
    max_matches=64,
    on_event=None,
    reference_images=None,
    budget=None,
    cancel_event=None,
):
    """Reference-free or multimodal hierarchical beam search + zoom-refine + causal verification."""
    _check_cancelled(client, cancel_event)
    parsed = parse_find_queries(query)
    if len(parsed) >= 2:
        return search_queries(
            client,
            board,
            parsed,
            max_matches=max_matches,
            on_event=on_event,
            reference_images=reference_images,
            budget=budget,
            cancel_event=cancel_event,
        )
    ref_assets = _prepare_reference_assets(reference_images)
    ref_state, _, has_refs = ref_assets
    target = parsed[0] if parsed else (query.strip() if isinstance(query, str) else "")
    if not target:
        if has_refs:
            target = _default_ref_query(ref_state)
        else:
            raise ValueError(
                "Provide a non-empty search query or at least one reference image"
            )
    return _search_single_query(
        client,
        board,
        target,
        find_all=find_all,
        max_matches=max_matches,
        emit=_make_emitter(on_event),
        emit_lifecycle=True,
        category_index=0,
        ref_assets=ref_assets,
        budget=budget,
        cancel_event=cancel_event,
    )
