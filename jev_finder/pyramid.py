"""Jev-only localization. Pixel operations here are crops, resizes and a deletion control."""

import logging
import math
import threading
from concurrent.futures import ThreadPoolExecutor

import cv2 as cv
import numpy as np

from jev_finder.jev import encode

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
STRONG_CAUSAL_MIN_SHOW = 0.7
STRONG_CAUSAL_MAX_HIDE = 0.25
STRONG_CAUSAL_MIN_DROP = 0.45
STRONG_CAUSAL_MAX_AREA_FRAC = 0.6
IDENTITY_MIN_EXACT_PROB = 0.52
IDENTITY_MIN_SCORE = 2.0
IDENTITY_MIN_SUBJECT_PROB = 0.58
IDENTITY_MIN_LITERAL_PROB = 0.5
IDENTITY_MIN_PATTERN_PROB = 0.58
STRONG_IDENTITY_MIN_EXACT_PROB = 0.70
STRONG_IDENTITY_MIN_SCORE = 1.45
STRONG_IDENTITY_MIN_SHOW = 0.70
STRONG_IDENTITY_MAX_HIDE = 0.12
STRONG_IDENTITY_MIN_DROP = 0.58
MAX_VERTICAL_ASPECT = 4.6
TIGHT_BOX_MARGIN_FRAC = 0.05
DOMINANCE_MIN_SHOW_GAP = 0.2
DOMINANCE_MIN_DROP_GAP = 0.2
NEUTRAL_MASK_VALUE = 128

_ID_CHOICE_CRITERIA_FWD = {
    "wrong_object": (
        "Completely wrong category of person, creature, or object than `target`, "
        "background clutter, an inanimate prop or accessory (such as an empty "
        "hat) when living figures were requested, or a tiny unidentifiable fragment."
    ),
    "similar_decoy": (
        "A lookalike decoy that contradicts a requested visual detail: wrong "
        "category or species, mismatched pattern colors, solid tunic or "
        "military/uniform coat showing only collar/cuff/hem trim, waist belt, "
        "buttons, or crossed straps lacking repeating patterns, or a "
        "disembodied limb/scrap without a recognizable figure."
    ),
    "exact_match": (
        "Recognizable centered subject matching `target` whose visible attire or "
        "body faithfully satisfies the requested attributes with no contradicting "
        "details (small scale, minor blur, or partial occlusion behind foreground "
        "objects or bystanders is fine)."
    ),
}
_ID_CHOICE_CRITERIA_REV = {
    opt: _ID_CHOICE_CRITERIA_FWD[opt]
    for opt in ("exact_match", "similar_decoy", "wrong_object")
}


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
            arr = cv.cvtColor(arr, cv.COLOR_BGRA2BGR)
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
        agreement = iou(box, c["coarse"]) if box else 0
        c.update(
            proposal=box,
            score=score,
            hidden=hidden,
            overlap=agreement,
            accepted=score > 0.5 and hidden <= 0.5 and agreement >= 0.25,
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
    h, w = board.shape[:2]
    beam = [((0, 0, w, h), 1.0)]
    levels = []
    while True:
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


def search(client, board, reference):
    ref, _ = frame(reference, 280)
    tiles, levels = frontier(client, board, ref)
    with ThreadPoolExecutor(len(tiles)) as pool:
        regions = list(
            pool.map(lambda region: locate(client, board, ref, region), tiles)
        )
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
            again = verify(client, board, ref, retry)
            for c in again:
                c["recentered"] = True
            checks.extend(again)
            hits = [c for c in again if c["accepted"]]
            waves += 1
    hits.sort(key=lambda c: c["score"] - c["hidden"], reverse=True)
    unique = hits and all(
        iou(c["proposal"], hits[0]["proposal"]) > 0.3 for c in hits[1:]
    )
    box = hits[0]["estimate"] if unique else None
    return {
        "mode": "pure",
        "status": "found" if box else "uncertain",
        "box_xywh": box,
        "presence": hits[0]["score"] if unique else None,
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
):
    """Score overlapping tiles in parallel batches of <= SCREEN_CHUNK_SIZE."""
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
        ans = client.ask(state, questions, images)["answers"]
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


def frontier_query(
    client,
    board,
    query,
    *,
    max_hot_tiles=MAX_TILES,
    min_screen_score=MIN_SCREEN_SCORE,
    emit=None,
    ref_assets=None,
    reference_images=None,
):
    """Prune or screen a coarse overlapping pyramid for reference-free or multimodal search.

    Standard boards (<= 1920x1080) tile directly into <= MAX_TILES (12) tiles.
    Large 2K-5K boards (e.g. 2560x1595, 3840x2160 spreads) screen all overlapping
    native-res tiles (<= MAX_SCREEN_TILES = 36, preferring 520 px tiles when they
    fit <= 36) in one parallel batched wave so tiny 30-60 px subjects stay sharp.
    Boards larger than 5K prune coarse 2x2 quadrants at 1024 px first.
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
        for side in (520, 672, 840, 960):
            tiles = [b for region, _ in beam for b in split(region, side)]
            if len(tiles) <= MAX_SCREEN_TILES:
                scored = _screen_query_tiles(
                    client, board, query, tiles, emit=emit, ref_assets=resolved_refs
                )
                levels.append(
                    [{"box_xywh": list(b), "score": s} for b, s in scored]
                )
                hot = sorted(
                    ((b, s) for b, s in scored if s >= min_screen_score),
                    key=lambda p: -p[1],
                )
                return [b for b, _ in hot[:hot_cap]], levels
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
        )
        beam = [
            (b, prior * max(0.001, s))
            for (_, prior), (b, s) in zip(nodes, scored_nodes, strict=True)
        ]
        levels.append([{"box_xywh": list(b), "score": s} for b, s in scored_nodes])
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
            questions["multi"] = {
                "type": "choice",
                "instructions": (
                    f"How many distinct unmasked instances matching `target` and {example} "
                    f"are visible in `tile`? {guide}"
                    if is_masked
                    else f"How many distinct instances matching `target` and {example} "
                    f"are visible in `tile`? {guide}"
                ),
                "criteria": {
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
            questions["multi"] = {
                "type": "choice",
                "instructions": (
                    "How many distinct unmasked instances of `target` are visible in `tile`?"
                    if is_masked
                    else "How many distinct instances of `target` are visible in `tile`?"
                ),
                "criteria": {
                    "none": "No clear unmasked instance of `target` is visible in `tile`.",
                    "one": "Exactly one distinct unmasked instance of `target` is visible in `tile`.",
                    "several": "Two or more separate distinct unmasked instances of `target` are visible in `tile`.",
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
        multi_ans = ans.get("multi")
        out["multi"] = multi_ans.get("choice") if isinstance(multi_ans, dict) else None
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
):
    """Locate target(s) in one tile, optionally running neutral-gray masked IOR."""
    resolved_refs = _resolve_ref_assets(ref_assets, reference_images)
    first = locate_query(
        client,
        board,
        query,
        region,
        detect_multi=find_all,
        masked_hint=masked_hint,
        ref_assets=resolved_refs,
    )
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
    while round_idx < max_rounds and len(detections) < max_per_tile:
        round_idx += 1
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
    """Wave 2: zoom into padded windows around top-K coarse boxes in <= 6-item requests."""
    if not candidates:
        return []
    ref_state, ref_images, has_refs = _resolve_ref_assets(ref_assets, reference_images)
    ref_key = _ref_state_key(ref_state) if has_refs else None
    example = _ref_match_clause(ref_key) if has_refs else None
    all_peer_boxes = [tuple(box) for box, _ in candidates]
    if sibling_boxes:
        all_peer_boxes.extend(tuple(b) for b in sibling_boxes)
    indexed = list(enumerate(candidates))
    chunks = [
        indexed[i : i + REFINE_CHUNK_SIZE]
        for i in range(0, len(indexed), REFINE_CHUNK_SIZE)
    ]
    zoom_scale = 1.85 if single_instance else 3.0

    def run_chunk(chunk):
        questions, images, entries = {}, dict(ref_images), []
        for local_i, (global_i, (box, support)) in enumerate(chunk):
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
            tag = f"img-zoom-{local_i}"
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
                        f"Tightly bound the COMPLETE single centered subject matching `target` "
                        f"and {example} inside `crop` (including full visible extent, "
                        f"ignoring any solid gray masked-out boxes). {guide}"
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
                        f"Tightly bound ONLY the exact subject matching `target` and {example} "
                        f"inside `crop`, excluding adjacent bystanders and background. {guide}"
                    )
            elif single_instance:
                q_text = "Is a recognizable instance of `target` clearly visible near the center of `crop`?"
                c_true = "A recognizable instance of `target` is clearly visible in `crop`."
                c_false = (
                    "No instance of `target` appears in `crop` "
                    "(only unrelated objects, solid gray masked boxes, or weak lookalikes)."
                )
                b_task = (
                    "Tightly bound the COMPLETE single centered subject matching `target` inside "
                    "`crop` (including their full head, torso, and limbs, ignoring any solid gray masked-out boxes)."
                )
            else:
                q_text = "Is `target` clearly visible inside `crop`?"
                c_true = "The requested `target` is clearly visible inside `crop`."
                c_false = "The requested `target` is absent from `crop` or only a weak lookalike appears."
                b_task = "Tightly bound ONLY the exact `target` inside `crop`, excluding adjacent bystanders and background."
            questions[f"present{local_i}"] = {
                "type": "noul",
                "instructions": {"question": q_text, "crop": tag},
                "criteria": {"true": c_true, "false": c_false},
            }
            questions[f"box{local_i}"] = {
                "type": "box",
                "instructions": {"task": b_task, "crop": tag},
            }
            entries.append(
                (
                    global_i,
                    {
                        "box_xywh": list(region),
                        "coarse": list(box),
                        "support": support,
                        "transform": trans,
                    },
                )
            )
        state = {"target": query, **ref_state} if has_refs else {"target": query}
        ans = client.ask(state, questions, images)["answers"]
        refined = []
        for local_i, (global_i, entry) in enumerate(entries):
            trans = entry.pop("transform")
            prop = unmap(
                ans[f"box{local_i}"]["box"], trans, tuple(entry["box_xywh"])
            )
            entry.update(
                score=ans[f"present{local_i}"]["noul"],
                confidence=ans[f"box{local_i}"].get("confidence"),
                proposal=list(prop) if prop is not None else None,
            )
            refined.append(entry)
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
        return refined

    if len(chunks) == 1:
        return run_chunk(chunks[0])
    with ThreadPoolExecutor(min(MAX_WORKERS_PARALLEL, len(chunks))) as pool:
        return [entry for part in pool.map(run_chunk, chunks) for entry in part]


def _tight_crop_region(box, shape, pad_frac=0.16, *, unclip_short=False):
    """Aspect-preserving focused specimen crop (~1.32x) isolating one subject with minimal bleed."""
    x, y, w, h = box
    bh, bw = shape[:2]
    px = max(4, round(w * pad_frac))
    py = max(4, round(h * pad_frac))
    if unclip_short and h < 58:
        # Short torso crops clip head/hat or legs; expand vertically so full attire is visible.
        target_h = max(h + 2 * py, min(92, round(max(w, h) * 2.0)))
        cy = y + h / 2
        y0 = max(0, round(cy - target_h / 2))
        y1 = min(bh, round(cy + target_h / 2))
    else:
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
    opts = ("wrong_object", "similar_decoy", "exact_match")
    probs = choice_ans.get("probabilities")
    if isinstance(probs, dict) and all(k in probs for k in opts):
        return {k: float(probs[k]) for k in opts}
    chosen = choice_ans.get("choice")
    conf = float(choice_ans.get("confidence") or 0.0)
    rem = max(0.0, 1.0 - conf) / 2.0
    return {k: (conf if k == chosen else rem) for k in opts}


def verify_query(
    client,
    board,
    query,
    candidates,
    *,
    center_focus=False,
    sibling_boxes=None,
    emit=None,
    index_offset=0,
    ref_assets=None,
    reference_images=None,
):
    """Wave 3: 4-primitive verification (causal Noul + balanced Choice + 0..3 Score + tight Box)."""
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
    chunks = [
        indexed[i : i + VERIFY_CHUNK_SIZE]
        for i in range(0, len(indexed), VERIFY_CHUNK_SIZE)
    ]
    zoom_scale = 1.38 if center_focus else 2.0

    def run_chunk(chunk):
        questions, images, checks = {}, dict(ref_images), []
        for local_i, (global_i, (box, support)) in enumerate(chunk):
            bw_box, bh_box = box[2], box[3]
            max_dim = max(1, max(bw_box, bh_box))
            eff_scale = zoom_scale
            if not center_focus:
                min_ctx = min(120, min(board.shape[:2]))
                if max_dim * eff_scale < min_ctx:
                    eff_scale = min(4.0, min_ctx / max_dim)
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
            name = f"img-view-{local_i}"
            control = f"img-hide-{local_i}"
            tight_tag = f"img-tight-{local_i}"
            images[name], trans = frame(pixels, 448, jpeg=True)
            masked = pixels.copy()
            masked[top : top + h, left : left + w] = NEUTRAL_MASK_VALUE
            images[control], _ = frame(masked, 448, jpeg=True)

            tight_region = _tight_crop_region(box, board.shape, pad_frac=0.16)
            tight_pixels = _mask_siblings(
                cut(board, tight_region), tight_region, box, siblings
            )
            images[tight_tag], tight_trans = frame(tight_pixels, 384, jpeg=True)
            if bh_box < 58:
                spec_region = _tight_crop_region(
                    box, board.shape, pad_frac=0.16, unclip_short=True
                )
                spec_tag = f"img-spec-{local_i}"
                spec_pixels = _mask_siblings(
                    cut(board, spec_region), spec_region, box, siblings
                )
                images[spec_tag], _ = frame(spec_pixels, 384, jpeg=True)
            else:
                spec_tag = tight_tag

            cx_rel = (left + w * 0.5) / max(1, region[2])
            cy_rel = (top + h * 0.5) / max(1, region[3])
            use_center_prompt = center_focus and (0.28 <= cx_rel <= 0.72) and (0.28 <= cy_rel <= 0.72)
            guide = _ref_guidance(ref_key) if has_refs else ""
            for kind, tag in (("show", name), ("hide", control)):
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
                    q_text = (
                        "Is an instance of `target` clearly visible at the center of `closeup`?"
                    )
                    crit_true = (
                        "A clear instance of `target` is visible right at the center of `closeup`."
                    )
                    crit_false = (
                        "The center of `closeup` is erased, masked out with gray, or does not "
                        "contain an instance of `target` (ignore other copies near the borders)."
                    )
                else:
                    q_text = "Is `target` clearly visible in `closeup`?"
                    crit_true = (
                        "The requested `target` is clearly visible and recognizable in `closeup`."
                    )
                    crit_false = (
                        "The requested `target` is missing, erased, masked out, or not present in `closeup`."
                    )
                questions[f"{kind}{local_i}"] = {
                    "type": "noul",
                    "instructions": {"question": q_text, "closeup": tag},
                    "criteria": {"true": crit_true, "false": crit_false},
                }
            if has_refs:
                box_task = (
                    f"Tightly bound the central instance matching `target` and {example} "
                    f"inside `closeup`. {guide}"
                    if use_center_prompt
                    else f"Tightly bound the subject matching `target` and {example} "
                    f"inside `closeup`. {guide}"
                )
            else:
                box_task = (
                    "Tightly bound the central instance of `target` inside `closeup`."
                    if use_center_prompt
                    else "Tightly bound `target` inside `closeup`."
                )
            questions[f"box{local_i}"] = {
                "type": "box",
                "instructions": {"task": box_task, "closeup": name},
            }
            # Order-bias-balanced contrastive Choice (AGENTS.md Rule #5): both forward and reverse
            # option orders share the same Wave-3 state call ($0 extra output tokens) and average P(exact_match).
            if has_refs:
                id_choice_inst = {
                    "question": (
                        f"Inspect the primary subject near the center of `specimen` "
                        f"(ignoring background clutter or foreground bystanders). Does it "
                        f"faithfully match BOTH `target` and the visual identity shown in "
                        f"{example}? {guide}"
                    ),
                    "specimen": spec_tag,
                }
            else:
                id_choice_inst = {
                    "question": (
                        "Inspect the primary subject matching `target` near the center of "
                        "`specimen` (ignoring background clutter or foreground bystanders). "
                        "Does it faithfully match the visual attributes requested in `target`?"
                    ),
                    "specimen": spec_tag,
                }
            questions[f"id_choice_fwd{local_i}"] = {
                "type": "choice",
                "instructions": id_choice_inst,
                "criteria": choice_criteria_fwd,
            }
            questions[f"id_choice_rev{local_i}"] = {
                "type": "choice",
                "instructions": id_choice_inst,
                "criteria": choice_criteria_rev,
            }
            # 4-level independent Score rubric (0..3) on the isolated specimen crop.
            if has_refs:
                id_score_q = (
                    f"Rate how strictly the single centered subject inside `specimen` "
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
                    "Rate how strictly the single centered subject inside `specimen` "
                    "matches every visual detail requested in `target`."
                )
                id_score_criteria = [
                    (
                        "Wrong category, unrelated background, empty space, or "
                        "unidentifiable fragment that does not match `target`."
                    ),
                    (
                        "Superficial decoy or wrong variant: wrong color/pattern pairing, "
                        "solid garment lacking a requested repeating pattern, or a "
                        "detached part/prop rather than the requested `target`."
                    ),
                    (
                        "Partial or ambiguous match where visible unoccluded details "
                        "leave genuine doubt whether it satisfies `target`."
                    ),
                    (
                        "Clear, recognizable match that faithfully satisfies every visual "
                        "detail requested in `target` (small scale or partial occlusion is fine)."
                    ),
                ]
            questions[f"id_score{local_i}"] = {
                "type": "score",
                "instructions": {"question": id_score_q, "specimen": spec_tag},
                "criteria": id_score_criteria,
            }
            # Atomic companion Nouls over the same tight specimen crop:
            # 1) id_subject: whole matching subject vs detached limb, empty hat, or bystander-overlap decoy
            # 2) id_literal: unoccluded named color/attribute fidelity
            # 3) id_pattern: genuine repeating pattern on a garment vs solid-coat/single-band decoy
            if has_refs:
                questions[f"id_subject{local_i}"] = {
                    "type": "noul",
                    "instructions": {
                        "question": (
                            f"Does the main centered entity in `specimen` form a whole "
                            f"recognizable subject matching `target` and {example} on its "
                            f"own body/form (NOT merely a disconnected fragment/limb, NOT a "
                            f"lone empty accessory without the subject, and NOT an unrelated "
                            f"bystander)? {guide}"
                        ),
                        "specimen": tight_tag,
                    },
                    "criteria": {
                        "true": (
                            f"A recognizable whole subject matching `target` and {example} "
                            f"appears clearly as the main centered entity."
                        ),
                        "false": (
                            "Specimen shows only a detached fragment/limb, an unrelated "
                            "object or bystander, or clutter."
                        ),
                    },
                }
                questions[f"id_literal{local_i}"] = {
                    "type": "noul",
                    "instructions": {
                        "question": (
                            f"Ignoring foreground props, background, lighting, pose, or scale "
                            f"differences, does the centered subject faithfully match the "
                            f"distinguishing visual features in {example} and every named "
                            f"color or attribute in `target`?"
                        ),
                        "specimen": spec_tag,
                    },
                    "criteria": {
                        "true": (
                            f"The centered subject faithfully matches the visual identity in "
                            f"{example} and every named color or attribute in `target` "
                            f"(scale, pose, lighting, or background differences are fine)."
                        ),
                        "false": (
                            f"The centered subject contradicts {identity} or "
                            f"misses/swaps a named color or visual attribute in `target`."
                        ),
                    },
                }
            else:
                questions[f"id_subject{local_i}"] = {
                    "type": "noul",
                    "instructions": {
                        "question": (
                            "Does the main centered entity in `specimen` form a complete, "
                            "recognizable instance of `target` itself (NOT an unrelated "
                            "bystander, NOT background clutter, NOT only a disconnected "
                            "fragment or empty accessory when a whole subject is requested)?"
                        ),
                        "specimen": tight_tag,
                    },
                    "criteria": {
                        "true": (
                            "The centered entity itself is a recognizable instance of "
                            "`target`, even if small or partly occluded."
                        ),
                        "false": (
                            "The center shows an unrelated entity, bystander, background "
                            "clutter, or only a fragment or accessory of the requested "
                            "whole subject (such as a detached limb or empty hat when "
                            "a living figure is requested)."
                        ),
                    },
                }
                questions[f"id_literal{local_i}"] = {
                    "type": "noul",
                    "instructions": {
                        "question": (
                            "First check `target`: if `target` does NOT name any specific "
                            "color, pattern, or fine-grained attribute (only a general category "
                            "like an object, food, animal, or character), answer TRUE as long "
                            "as the centered subject in `specimen` belongs to `target`. "
                            "Otherwise, ignoring foreground props or partial occlusion, does "
                            "the centered subject genuinely satisfy `target`'s exact named "
                            "colors and attributes? (If `target` names two colors for a "
                            "repeating pattern, check ONLY the patterned item itself — "
                            "plain secondary clothes/background in other colors are fine, "
                            "as long as the patterned bands use ONLY `target`'s exact named "
                            "hues without swapping or adding an unrequested stripe hue.)"
                        ),
                        "specimen": spec_tag,
                    },
                    "criteria": {
                        "true": (
                            "The centered subject matches `target`, and either `target` names "
                            "no specific colors/attributes OR every named color and visual "
                            "attribute in `target` is faithfully present (with any repeating "
                            "band pattern using strictly the requested hues)."
                        ),
                        "false": (
                            "The centered subject is the wrong category, OR a named color or "
                            "attribute in `target` is missing, swapped for another hue, or "
                            "polluted inside a requested striped pattern by an unmentioned "
                            "third stripe color."
                        ),
                    },
                }
            questions[f"id_pattern{local_i}"] = {
                "type": "noul",
                "instructions": {
                    "question": (
                        "First check `target`: if `target` does NOT ask for a repeating "
                        "pattern (e.g., stripes, checks, or alternating bands), answer "
                        "TRUE immediately. Otherwise, check torso, sleeves, trousers, AND "
                        "hat ONLY (never count pale skin/face/shoes or a solid suit as "
                        "stripes): does at least ONE single worn garment clearly repeat "
                        "BOTH requested pattern hues (`>= 2` separate bands of `A` AND "
                        "`>= 2` separate bands of `B` ON that garment fabric itself, "
                        "ignoring foreground occlusion) — NOT a solid monochrome suit/coat "
                        "with thin belt/straps, and NOT a plain torso with only ONE middle "
                        "chest band?"
                    ),
                    "specimen": spec_tag,
                },
                "criteria": {
                    "true": (
                        "`target` does NOT ask for a repeating pattern (stripes/bands), "
                        "OR one garment (shirt, sleeves, trousers, or hat) repeats BOTH "
                        "pattern hues (`>= 2` bands each)."
                    ),
                    "false": (
                        "`target` asks for a repeating pattern, yet NO garment repeats "
                        "both hues: solid single-color suit/coat (only pale face/hands/"
                        "shoes/belt/straps differ), one `+` cross, tri-color band lacking "
                        "repeating stripes, or ONE lone middle chest band."
                    ),
                },
            }
            # Tight silhouette Box on the zoomed specimen crop.
            if has_refs:
                tight_task = (
                    f"Tightly bound the COMPLETE single centered subject matching `target` "
                    f"and {example} inside `specimen` (full visible subject without "
                    f"slicing off parts or merging adjacent separate objects), excluding "
                    f"neighboring clutter. {guide}"
                )
            else:
                tight_task = (
                    "Tightly bound the COMPLETE single centered subject matching `target` "
                    "inside `specimen` (full visible figure including head/hat, torso, "
                    "and limbs — do not slice off head, arms, or feet, and do not merge "
                    "adjacent separate figures), excluding neighboring clutter."
                )
            questions[f"tight_box{local_i}"] = {
                "type": "box",
                "instructions": {"task": tight_task, "specimen": tight_tag},
            }
            checks.append(
                (
                    global_i,
                    {
                        "box_xywh": list(region),
                        "coarse": list(box),
                        "support": support,
                        "transform": trans,
                        "tight_region": tight_region,
                        "tight_transform": tight_trans,
                    },
                )
            )
        state = {"target": query, **ref_state} if has_refs else {"target": query}
        answers = client.ask(state, questions, images)["answers"]
        out_checks = []
        for local_i, (global_i, c) in enumerate(checks):
            trans = c.pop("transform")
            tight_region = c.pop("tight_region")
            tight_trans = c.pop("tight_transform")
            coarse = tuple(c["coarse"])
            region = tuple(c["box_xywh"])
            box = unmap(answers[f"box{local_i}"]["box"], trans, region)
            raw_tight_box = unmap(
                answers[f"tight_box{local_i}"]["box"], tight_trans, tight_region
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
            score = answers[f"show{local_i}"]["noul"]
            hidden = answers[f"hide{local_i}"]["noul"]
            drop = round(score - hidden, 4)
            agreement_box = iou(box, coarse) if box else 0.0
            agreement_tight = iou(tight_box, coarse) if tight_box else 0.0
            agreement = max(agreement_box, agreement_tight)
            area_frac = (coarse[2] * coarse[3]) / max(1, region[2] * region[3])
            strong_causal = (
                score >= STRONG_CAUSAL_MIN_SHOW
                and hidden <= STRONG_CAUSAL_MAX_HIDE
                and drop >= STRONG_CAUSAL_MIN_DROP
                and area_frac <= STRONG_CAUSAL_MAX_AREA_FRAC
            )
            geom_ok = agreement >= 0.2 or strong_causal

            fwd_probs = _choice_prob_map(answers[f"id_choice_fwd{local_i}"])
            rev_probs = _choice_prob_map(answers[f"id_choice_rev{local_i}"])
            avg_probs = {
                opt: 0.5 * (fwd_probs[opt] + rev_probs[opt])
                for opt in ("wrong_object", "similar_decoy", "exact_match")
            }
            id_choice = max(
                avg_probs, key=lambda opt: (avg_probs[opt], opt != "exact_match")
            )
            exact_prob = round(avg_probs["exact_match"], 4)
            id_score = round(float(answers[f"id_score{local_i}"]["score"]), 4)
            id_subject = round(float(answers[f"id_subject{local_i}"]["noul"]), 4)
            id_literal = round(float(answers[f"id_literal{local_i}"]["noul"]), 4)
            id_pattern = round(float(answers[f"id_pattern{local_i}"]["noul"]), 4)
            identity_evidence_ok = (
                id_choice == "exact_match"
                and id_subject >= IDENTITY_MIN_SUBJECT_PROB
                and id_literal >= IDENTITY_MIN_LITERAL_PROB
                and id_pattern >= IDENTITY_MIN_PATTERN_PROB
            )
            identity_ok = (
                identity_evidence_ok
                and exact_prob >= IDENTITY_MIN_EXACT_PROB
                and id_score >= IDENTITY_MIN_SCORE
            )
            # Only strong deletion and balanced choice can offset a lower rubric score.
            strong_identity_ok = (
                identity_evidence_ok
                and exact_prob >= STRONG_IDENTITY_MIN_EXACT_PROB
                and id_score >= STRONG_IDENTITY_MIN_SCORE
                and score >= STRONG_IDENTITY_MIN_SHOW
                and hidden <= STRONG_IDENTITY_MAX_HIDE
                and drop >= STRONG_IDENTITY_MIN_DROP
            )
            effective_identity_ok = identity_ok or strong_identity_ok
            corroborated_causal = (
                identity_ok
                and exact_prob >= 0.65
                and agreement >= 0.25
                and score >= 0.32
                and hidden <= 0.08
                and drop >= 0.28
                and score >= 4.0 * max(hidden, 0.01)
            )
            causal_ok = (
                (
                    score >= CAUSAL_MIN_SHOW
                    and hidden <= CAUSAL_MAX_HIDE
                    and drop >= CAUSAL_MIN_DROP
                )
                or (score >= 0.45 and hidden <= 0.12 and drop >= 0.38)
                or corroborated_causal
            )

            accepted = causal_ok and geom_ok and effective_identity_ok
            c.update(
                proposal=list(box) if box is not None else None,
                tight_box=list(tight_box) if tight_box is not None else None,
                score=score,
                hidden=hidden,
                causal_drop=drop,
                overlap=agreement,
                causal_passed=causal_ok,
                identity_choice=id_choice,
                identity_exact_prob=exact_prob,
                identity_exact_prob_fwd=round(fwd_probs["exact_match"], 4),
                identity_exact_prob_rev=round(rev_probs["exact_match"], 4),
                identity_score=id_score,
                identity_subject=id_subject,
                identity_literal=id_literal,
                identity_pattern=id_pattern,
                identity_passed=effective_identity_ok,
                accepted=accepted,
            )
            if accepted:
                if agreement_box >= 0.2 and box is not None:
                    base_est = midpoint(coarse, box, board.shape)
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
                    t_aspect = max(tight_box[2], tight_box[3]) / max(
                        1, min(tight_box[2], tight_box[3])
                    )
                    tight_size_ok = (
                        t_aspect <= 5.5
                        and (tight_box[3] / max(1, tight_box[2])) <= MAX_VERTICAL_ASPECT
                        and (t_area >= 0.45 * c_area or max(coarse[2:]) >= 68)
                    )
                    tight_ok = tight_size_ok and (
                        (
                            t_area >= 0.15 * c_area
                            and max(iou(tight_box, base_est), iou(tight_box, coarse)) >= 0.25
                        )
                        or (center_focus and tight_ioa >= 0.65 and t_area >= 0.12 * c_area)
                    )
                else:
                    tight_ok = False
                est = list(tight_box) if tight_ok else list(base_est)
                if est[3] / max(1, est[2]) > MAX_VERTICAL_ASPECT:
                    c["accepted"] = False
                else:
                    c["estimate"] = est
            out_checks.append(c)
            if emit is not None:
                emit(
                    {
                        "type": "causal_check",
                        "wave": 3,
                        "index": index_offset + global_i,
                        "region_xywh": c["box_xywh"],
                        "box_xywh": c.get("estimate") or c["coarse"],
                        "score": c["score"],
                        "hidden": c["hidden"],
                        "causal_drop": c["causal_drop"],
                        "identity_choice": id_choice,
                        "identity_exact_prob": exact_prob,
                        "identity_score": id_score,
                        "accepted": c["accepted"],
                    }
                )
        return out_checks

    if len(chunks) == 1:
        return run_chunk(chunks[0])
    with ThreadPoolExecutor(min(MAX_WORKERS_PARALLEL, len(chunks))) as pool:
        return [c for part in pool.map(run_chunk, chunks) for c in part]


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
        c for c in hits[1:] if iou(tuple(c["estimate"]), leader_box) <= 0.3
    ]
    if not distinct:
        return leader
    if all(
        round(leader["score"] - r["score"], 4) >= DOMINANCE_MIN_SHOW_GAP
        and round(leader["causal_drop"] - r["causal_drop"], 4) >= DOMINANCE_MIN_DROP_GAP
        for r in distinct
    ):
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
        "identity_exact_prob",
        "identity_score",
        "identity_subject",
        "identity_literal",
        "identity_passed",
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
):
    """Run overlapping 2x2 micro-subdivision on weak or crowded hot tiles."""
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
        )
        extra_levels.append([{"box_xywh": list(b), "score": s} for b, s in sub_scored])
        extra_waves += 1
        min_sub_score = SUBDIVIDE_HOT_SCORE_ALL if find_all else MIN_COARSE_SCORE
        sub_cap = SUBDIVIDE_MAX_LOCATE_ALL if find_all else SUBDIVIDE_MAX_LOCATE
        hot_subs = sorted(
            ((b, s) for b, s in sub_scored if s >= min_sub_score),
            key=lambda p: -p[1],
        )
        sub_tiles = [b for b, _ in hot_subs[:sub_cap]]

    extra_regions = []
    if sub_tiles:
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
                    ),
                    sub_tiles,
                )
            )
        for group in sub_nested:
            for det in group:
                det["subdivided"] = True
                extra_regions.append(det)
        extra_waves += 1
    return extra_regions, extra_levels, extra_waves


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
):
    """Run Wave 2 refinement + Wave 3 causal/identity verification + recenter retry."""
    resolved_refs = _resolve_ref_assets(ref_assets, reference_images)
    cluster_iou = 0.35 if find_all else 0.3
    coarse_limit = min(max(96, round(max_matches * 1.5)), 240) if find_all else 4
    coarse_beam = list(cluster(hot_regions, iou_threshold=cluster_iou))[:coarse_limit]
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

    stable_refined = [
        {**entry, "proposal": _stabilize_refined(entry, board.shape)}
        for entry in refinements
        if entry["score"] >= MIN_COARSE_SCORE
    ]
    verify_pool = []
    for box, sup in list(cluster(stable_refined, iou_threshold=cluster_iou))[
        :coarse_limit
    ]:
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

    checks = (
        verify_query(
            client,
            board,
            query,
            verify_pool,
            center_focus=find_all,
            sibling_boxes=sibling_boxes,
            emit=emit,
            index_offset=check_index_offset,
            ref_assets=resolved_refs,
        )
        if verify_pool
        else []
    )
    if checks:
        waves_spent += 1

    hits = [c for c in checks if c["accepted"]]
    need_retry = (not hits) or find_all
    if need_retry:
        retry = [
            (fuse([tuple(c["coarse"]), tuple(c["proposal"])]), c["support"])
            for c in checks
            if not c["accepted"]
            and c.get("causal_passed")
            and c.get("identity_passed")
            and c["proposal"] is not None
            and c["overlap"] > 0
        ][: (16 if find_all else 4)]
        if retry:
            peer_boxes = None
            if find_all:
                peer_boxes = [tuple(c["estimate"]) for c in hits]
                if sibling_boxes:
                    peer_boxes.extend(tuple(b) for b in sibling_boxes)
            again = verify_query(
                client,
                board,
                query,
                retry,
                center_focus=find_all,
                sibling_boxes=peer_boxes,
                emit=emit,
                index_offset=check_index_offset + len(checks),
                ref_assets=resolved_refs,
            )
            for c in again:
                c["recentered"] = True
            checks.extend(again)
            if find_all:
                hits.extend(c for c in again if c["accepted"])
            else:
                hits = [c for c in again if c["accepted"]]
            waves_spent += 1
    return refinements, checks, hits, waves_spent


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
):
    """Run reference-free or multimodal search for one normalized query string."""
    resolved_refs = _resolve_ref_assets(ref_assets, reference_images)
    _, ref_images, has_refs = resolved_refs
    emit = emit or (lambda _payload: None)
    h, w = board.shape[:2]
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
        if has_refs:
            result["reference_count"] = len(ref_images)
        if find_all:
            matches = result.get("matches") or []
            cat_entry = {
                "index": category_index,
                "query": query,
                "status": result["status"],
                "decision": result["decision"],
                "count": len(matches),
                "peak_visible": result["peak_visible"],
                "matches": matches,
            }
            result.setdefault("categories", [cat_entry])
            result.setdefault("category_counts", {query: len(matches)})
            result.setdefault("total_count", len(matches))
            emitted_matches = matches
        elif result["box_xywh"] is not None:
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
                )
            emit(payload)
        return result

    hot_tile_cap = MAX_TILES_ALL if find_all else MAX_TILES
    tiles, levels = frontier_query(
        client,
        board,
        query,
        max_hot_tiles=hot_tile_cap,
        min_screen_score=MIN_SCREEN_SCORE_ALL if find_all else MIN_SCREEN_SCORE,
        emit=emit,
        ref_assets=resolved_refs,
    )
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
                ),
                tiles,
            )
        )
    regions = [det for group in nested for det in group]
    waves = len(levels) + 1

    extra_regions, extra_levels, extra_waves = _subdivide_and_locate_tiles(
        client,
        board,
        query,
        regions,
        levels,
        find_all=find_all,
        emit=emit,
        ref_assets=resolved_refs,
    )
    regions.extend(extra_regions)
    levels.extend(extra_levels)
    waves += extra_waves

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
    )
    waves += pass1_waves

    # Global Board-Wide Masked IOR Pass 2 (find_all=True): mask ALL Pass-1 verified hits
    # in neutral gray across a working copy of board, re-screen active tiles, and uncover
    # quiet neighbors shadowed during Pass 1.
    if find_all and hits:
        for global_pass in range(2, MAX_GLOBAL_PASSES + 1):
            unique_so_far = _dedupe_hits(hits, max_matches)
            if len(unique_so_far) >= max_matches:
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
                pass_scored = _screen_query_tiles(
                    client,
                    masked_board,
                    query,
                    active_tiles,
                    emit=emit,
                    masked=True,
                    wave=waves,
                    ref_assets=resolved_refs,
                )
                pass_lvl = [{"box_xywh": list(b), "score": s} for b, s in pass_scored]
                levels.append(pass_lvl)
                pass_levels = [pass_lvl]
                waves += 1
                still_hot = [
                    b
                    for b, s in sorted(pass_scored, key=lambda p: -p[1])
                    if s >= MIN_SCREEN_SCORE_ALL
                ]
            else:
                still_hot = active_tiles
            if not still_hot:
                break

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
                        ),
                        still_hot,
                    )
                )
            p_regions = [det for group in p_nested for det in group]
            waves += 1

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
            )
            p_regions.extend(p_sub_regions)
            levels.extend(p_sub_levels)
            waves += p_sub_waves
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
            )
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
                break
            hits.extend(new_hits)

    hits.sort(key=lambda c: (c["score"] - c["hidden"], c["score"]), reverse=True)
    peak_visible = max((c["score"] for c in checks), default=peak_coarse)

    if find_all:
        unique_hits = _dedupe_hits(hits, max_matches)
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
):
    """Run concurrent multi-category --find --all search with per-category counts."""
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

    def run_category(item):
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
    for cat_idx, cat_query, cat_res in cat_runs:
        cat_matches = cat_res.get("matches") or []
        categories.append(
            {
                "index": cat_idx,
                "query": cat_query,
                "status": cat_res["status"],
                "decision": cat_res["decision"],
                "count": len(cat_matches),
                "peak_visible": cat_res["peak_visible"],
                "matches": cat_matches,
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
):
    """Reference-free or multimodal hierarchical beam search + zoom-refine + causal verification."""
    parsed = parse_find_queries(query)
    if len(parsed) >= 2:
        return search_queries(
            client,
            board,
            parsed,
            max_matches=max_matches,
            on_event=on_event,
            reference_images=reference_images,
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
    )
