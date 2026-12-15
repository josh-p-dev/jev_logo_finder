"""Jev-only localization. Pixel operations here are crops, resizes and a deletion control."""

import logging
import math
import threading
from concurrent.futures import ThreadPoolExecutor

import cv2 as cv
import numpy as np

from jev import encode

REF = "img-reference"
MAX_TILES = 12
MAX_SCREEN_TILES = 36
SCREEN_CHUNK_SIZE = 4
REFINE_CHUNK_SIZE = 6
VERIFY_CHUNK_SIZE = 6
MIN_SCREEN_SCORE = 0.12
MIN_COARSE_SCORE = 0.2
IOR_MIN_SCORE = 0.45
IOR_PROBE_ONE_MIN_SCORE = 0.6
IOR_MAX_PER_TILE = 4
CAUSAL_MIN_SHOW = 0.5
CAUSAL_MAX_HIDE = 0.5
CAUSAL_MIN_DROP = 0.25
STRONG_CAUSAL_MIN_SHOW = 0.7
STRONG_CAUSAL_MAX_HIDE = 0.25
STRONG_CAUSAL_MIN_DROP = 0.45
STRONG_CAUSAL_MAX_AREA_FRAC = 0.6
DOMINANCE_MIN_SHOW_GAP = 0.2
DOMINANCE_MIN_DROP_GAP = 0.2
NEUTRAL_MASK_VALUE = 128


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
        return r["score"] * (conf if conf is not None else 0.5)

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


def _screen_query_tiles(client, board, query, tiles, *, emit=None):
    """Score overlapping tiles in parallel batches of <= SCREEN_CHUNK_SIZE."""
    chunks = [
        tiles[i : i + SCREEN_CHUNK_SIZE]
        for i in range(0, len(tiles), SCREEN_CHUNK_SIZE)
    ]
    total = len(tiles)
    progress = {"done": 0}
    progress_lock = threading.Lock()

    def run_chunk(chunk):
        questions, images = {}, {}
        for i, region in enumerate(chunk):
            tag = f"img-region-{i}"
            # Keep 2K-5K tiles at 1:1 native detail (capped at 1024 px) so tiny targets stay sharp.
            side = min(1024, max(560, max(region[2:])))
            images[tag], _ = frame(cut(board, region), side, jpeg=True)
            questions[str(i)] = {
                "type": "noul",
                "instructions": {
                    "question": (
                        "Is `target` visible anywhere inside `tile`? "
                        "Answer yes even if the subject is small or partially occluded."
                    ),
                    "tile": tag,
                },
                "criteria": {
                    "true": "A plausible visual match for `target` appears inside `tile`.",
                    "false": "Only unrelated people, objects, symbols, or background appear in `tile`.",
                },
            }
        ans = client.ask({"target": query}, questions, images)["answers"]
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
                        "wave": 0,
                        "box_xywh": list(region),
                        "score": score,
                        "done": done,
                        "total": total,
                    }
                )
        return results

    if len(chunks) == 1:
        return run_chunk(chunks[0])
    with ThreadPoolExecutor(min(8, len(chunks))) as pool:
        return [item for part in pool.map(run_chunk, chunks) for item in part]


def frontier_query(
    client,
    board,
    query,
    *,
    max_hot_tiles=MAX_TILES,
    emit=None,
):
    """Prune or screen a coarse overlapping pyramid for reference-free search.

    Standard boards (<= 1920x1080) tile directly into <= MAX_TILES (12) tiles.
    Large 2K-5K boards (e.g. 3840x2160 spreads) screen all overlapping native-res
    tiles (<= MAX_SCREEN_TILES = 36) in one parallel batched wave so tiny 30-60 px
    subjects are never blurred away by quadrant downscaling. Boards larger than 5K
    prune coarse 2x2 quadrants at 1024 px until the native screen fits <= 36 tiles.
    """
    h, w = board.shape[:2]
    beam = [((0, 0, w, h), 1.0)]
    levels = []
    hot_cap = min(MAX_SCREEN_TILES, max(MAX_TILES, max_hot_tiles))
    while True:
        for side in (384, 520, 672):
            tiles = [b for region, _ in beam for b in split(region, side)]
            if len(tiles) <= MAX_TILES:
                return tiles, levels
        for side in (672, 840, 960):
            tiles = [b for region, _ in beam for b in split(region, side)]
            if len(tiles) <= MAX_SCREEN_TILES:
                scored = _screen_query_tiles(client, board, query, tiles, emit=emit)
                levels.append(
                    [{"box_xywh": list(b), "score": s} for b, s in scored]
                )
                hot = sorted(
                    ((b, s) for b, s in scored if s >= MIN_SCREEN_SCORE),
                    key=lambda p: -p[1],
                )
                return [b for b, _ in hot[:hot_cap]], levels
        nodes = []
        for (x, y, a, b), prior in beam:
            for left, width in spans(a, 2 if a > 960 else 1):
                for top, height in spans(b, 2 if b > 960 else 1):
                    nodes.append(((x + left, y + top, width, height), prior))
        scored_nodes = _screen_query_tiles(
            client, board, query, [b for b, _ in nodes], emit=emit
        )
        beam = [
            (b, prior * max(0.001, s))
            for (_, prior), (b, s) in zip(nodes, scored_nodes, strict=True)
        ]
        levels.append([{"box_xywh": list(b), "score": s} for b, s in scored_nodes])
        beam = sorted(beam, key=lambda p: -p[1])[:2]


def locate_query(
    client,
    board,
    query,
    region,
    *,
    detect_multi=False,
    mask_boxes=None,
):
    """Score one overlapping tile for presence (Noul), location (Box), and optional multiplicity."""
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
    if mask_boxes:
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
                if mask_boxes
                else "How many distinct instances of `target` are visible in `tile`?"
            ),
            "criteria": {
                "none": "No clear unmasked instance of `target` is visible in `tile`.",
                "one": "Exactly one distinct unmasked instance of `target` is visible in `tile`.",
                "several": "Two or more separate distinct unmasked instances of `target` are visible in `tile`.",
            },
        }
    ans = client.ask(
        {"target": query, "tile": "img-tile"},
        questions,
        {"img-tile": image},
    )["answers"]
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
    emit=None,
):
    """Locate target(s) in one tile, optionally running neutral-gray masked IOR."""
    first = locate_query(client, board, query, region, detect_multi=find_all)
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
    while round_idx < max_rounds and len(masked_boxes) < max_per_tile:
        round_idx += 1
        nxt = locate_query(
            client,
            board,
            query,
            region,
            detect_multi=True,
            mask_boxes=masked_boxes,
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
            break
        detections.append(nxt)
        masked_boxes.append(prop_t)
        if nxt.get("multi") == "none":
            break
        # If an exploratory single-probe uncovered a genuine 2nd target, unlock remaining rounds.
        if nxt.get("multi") == "several" or round_idx == max_rounds:
            max_rounds = max_per_tile - 1
    return detections


def refine_query(client, board, query, candidates, *, emit=None):
    """Wave 2: zoom into padded windows around top-K coarse boxes in <= 6-item requests."""
    if not candidates:
        return []
    indexed = list(enumerate(candidates))
    chunks = [
        indexed[i : i + REFINE_CHUNK_SIZE]
        for i in range(0, len(indexed), REFINE_CHUNK_SIZE)
    ]

    def run_chunk(chunk):
        questions, images, entries = {}, {}, []
        for local_i, (global_i, (box, support)) in enumerate(chunk):
            region = zoom(box, board.shape, 3.0)
            tag = f"img-zoom-{local_i}"
            images[tag], trans = frame(cut(board, region), 560, jpeg=True)
            questions[f"present{local_i}"] = {
                "type": "noul",
                "instructions": {
                    "question": "Is `target` clearly visible inside `crop`?",
                    "crop": tag,
                },
                "criteria": {
                    "true": "The requested `target` is clearly visible inside `crop`.",
                    "false": "The requested `target` is absent from `crop` or only a weak lookalike appears.",
                },
            }
            questions[f"box{local_i}"] = {
                "type": "box",
                "instructions": {
                    "task": "Tightly bound `target` inside `crop`.",
                    "crop": tag,
                },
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
        ans = client.ask({"target": query}, questions, images)["answers"]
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
    with ThreadPoolExecutor(min(6, len(chunks))) as pool:
        return [entry for part in pool.map(run_chunk, chunks) for entry in part]


def verify_query(
    client,
    board,
    query,
    candidates,
    *,
    center_focus=False,
    emit=None,
    index_offset=0,
):
    """Wave 3: causal show-vs-hide masked deletion verification in <= 6-item requests."""
    if not candidates:
        return []
    indexed = list(enumerate(candidates))
    chunks = [
        indexed[i : i + VERIFY_CHUNK_SIZE]
        for i in range(0, len(indexed), VERIFY_CHUNK_SIZE)
    ]
    zoom_scale = 1.8 if center_focus else 2.2

    def run_chunk(chunk):
        questions, images, checks = {}, {}, []
        for local_i, (global_i, (box, support)) in enumerate(chunk):
            region = zoom(box, board.shape, zoom_scale)
            pixels = cut(board, region)
            name, control = f"img-view-{local_i}", f"img-hide-{local_i}"
            images[name], trans = frame(pixels, 448, jpeg=True)
            masked = pixels.copy()
            x, y, w, h = box
            left, top = x - region[0], y - region[1]
            masked[top : top + h, left : left + w] = NEUTRAL_MASK_VALUE
            images[control], _ = frame(masked, 448, jpeg=True)
            for kind, tag in (("show", name), ("hide", control)):
                if center_focus:
                    q_text = "Is `target` clearly visible at the center of `closeup`?"
                    crit_true = (
                        "The requested `target` is clearly visible right at the center of `closeup`."
                    )
                    crit_false = (
                        "The center of `closeup` is erased, masked out with gray, or does not "
                        "contain `target` (ignore other copies near the borders)."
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
            questions[f"box{local_i}"] = {
                "type": "box",
                "instructions": {
                    "task": (
                        "Tightly bound the central instance of `target` inside `closeup`."
                        if center_focus
                        else "Tightly bound `target` inside `closeup`."
                    ),
                    "closeup": name,
                },
            }
            checks.append(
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
        answers = client.ask({"target": query}, questions, images)["answers"]
        out_checks = []
        for local_i, (global_i, c) in enumerate(checks):
            trans = c.pop("transform")
            coarse = tuple(c["coarse"])
            region = tuple(c["box_xywh"])
            box = unmap(answers[f"box{local_i}"]["box"], trans, region)
            score = answers[f"show{local_i}"]["noul"]
            hidden = answers[f"hide{local_i}"]["noul"]
            drop = round(score - hidden, 4)
            agreement = iou(box, coarse) if box else 0.0
            causal_ok = (
                score > CAUSAL_MIN_SHOW
                and hidden <= CAUSAL_MAX_HIDE
                and drop >= CAUSAL_MIN_DROP
            )
            area_frac = (coarse[2] * coarse[3]) / max(1, region[2] * region[3])
            strong_causal = (
                score >= STRONG_CAUSAL_MIN_SHOW
                and hidden <= STRONG_CAUSAL_MAX_HIDE
                and drop >= STRONG_CAUSAL_MIN_DROP
                and area_frac <= STRONG_CAUSAL_MAX_AREA_FRAC
            )
            accepted = causal_ok and (agreement >= 0.2 or strong_causal)
            c.update(
                proposal=list(box) if box is not None else None,
                score=score,
                hidden=hidden,
                causal_drop=drop,
                overlap=agreement,
                causal_passed=causal_ok,
                accepted=accepted,
            )
            if accepted:
                if agreement >= 0.2 and box is not None:
                    c["estimate"] = list(midpoint(coarse, box, board.shape))
                else:
                    # Overwhelming causal deletion proved the masked coarse box directly.
                    c["estimate"] = list(coarse)
                    c["causal_override"] = True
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
                        "accepted": c["accepted"],
                    }
                )
        return out_checks

    if len(chunks) == 1:
        return run_chunk(chunks[0])
    with ThreadPoolExecutor(min(6, len(chunks))) as pool:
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


def _dedupe_hits(hits, max_matches):
    """Greedily deduplicate accepted causal hits by IoU > 0.3 on final estimates."""
    kept = []
    for hit in hits:
        est = tuple(hit["estimate"])
        if any(iou(est, tuple(k["estimate"])) > 0.3 for k in kept):
            continue
        kept.append(hit)
        if len(kept) >= max_matches:
            break
    return kept


def _format_match(hit):
    est = list(hit["estimate"])
    x, y, w, h = est
    return {
        "box_xywh": est,
        "center_xy": [x + w // 2, y + h // 2],
        "score": hit["score"],
        "hidden": hit["hidden"],
        "causal_drop": hit["causal_drop"],
        "overlap": hit["overlap"],
        "support": hit["support"],
    }


def search_query(
    client,
    board,
    query,
    *,
    find_all=False,
    max_matches=24,
    on_event=None,
):
    """Reference-free hierarchical beam search + zoom-refine + causal deletion verification."""
    emit = _make_emitter(on_event)
    h, w = board.shape[:2]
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
        if find_all:
            emitted_matches = result.get("matches") or []
        elif result["box_xywh"] is not None:
            emitted_matches = [
                {
                    "box_xywh": list(result["box_xywh"]),
                    "center_xy": [
                        result["box_xywh"][0] + result["box_xywh"][2] // 2,
                        result["box_xywh"][1] + result["box_xywh"][3] // 2,
                    ],
                    "score": result["presence"],
                    "causal_drop": result["causal_drop"],
                }
            ]
        else:
            emitted_matches = []
        emit(
            {
                "type": "complete",
                "status": result["status"],
                "decision": result["decision"],
                "match_count": len(emitted_matches),
                "matches": emitted_matches,
            }
        )
        return result

    hot_tile_cap = min(MAX_SCREEN_TILES, max(MAX_TILES, max_matches)) if find_all else MAX_TILES
    tiles, levels = frontier_query(
        client, board, query, max_hot_tiles=hot_tile_cap, emit=emit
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

    with ThreadPoolExecutor(min(12, len(tiles))) as pool:
        nested = list(
            pool.map(
                lambda region: _locate_tile_with_ior(
                    client, board, query, region, find_all=find_all, emit=emit
                ),
                tiles,
            )
        )
    regions = [det for group in nested for det in group]
    waves = len(levels) + 1
    peak_coarse = max((r["score"] for r in regions), default=0.0)
    if peak_coarse < MIN_COARSE_SCORE:
        res = {
            "mode": "find",
            "find_query": query,
            "status": "uncertain",
            "decision": "no_coarse_match",
            "box_xywh": None,
            "presence": None,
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

    if find_all:
        hot_regions = [r for r in regions if r["score"] >= MIN_COARSE_SCORE]
        coarse_beam = list(cluster(hot_regions, iou_threshold=0.35))[:max_matches]
    else:
        coarse_beam = list(cluster(regions))[:4]
    refinements = (
        refine_query(client, board, query, coarse_beam, emit=emit)
        if coarse_beam
        else []
    )
    if refinements:
        waves += 1

    stable_refined = []
    for entry in refinements:
        if entry["score"] >= MIN_COARSE_SCORE:
            stable_refined.append(
                {**entry, "proposal": _stabilize_refined(entry, board.shape)}
            )
    cluster_iou = 0.35 if find_all else 0.3
    pool_limit = max_matches if find_all else 4
    verify_pool = []
    for box, sup in list(cluster(stable_refined, iou_threshold=cluster_iou))[:pool_limit]:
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
    checks = (
        verify_query(
            client,
            board,
            query,
            verify_pool,
            center_focus=find_all,
            emit=emit,
        )
        if verify_pool
        else []
    )
    if checks:
        waves += 1

    hits = [c for c in checks if c["accepted"]]
    # If causal deletion passed moderately but Wave 3's tight box drifted slightly,
    # recenter once on the fused box (mirroring pyramid.search's recenter retry).
    need_retry = (not hits) or find_all
    if need_retry:
        retry = [
            (fuse([tuple(c["coarse"]), tuple(c["proposal"])]), c["support"])
            for c in checks
            if not c["accepted"]
            and c.get("causal_passed")
            and c["proposal"] is not None
            and c["overlap"] > 0
        ][: (6 if find_all else 4)]
        if retry:
            again = verify_query(
                client,
                board,
                query,
                retry,
                center_focus=find_all,
                emit=emit,
                index_offset=len(checks),
            )
            for c in again:
                c["recentered"] = True
            checks.extend(again)
            if find_all:
                hits.extend(c for c in again if c["accepted"])
            else:
                hits = [c for c in again if c["accepted"]]
            waves += 1

    hits.sort(key=lambda c: (c["score"] - c["hidden"], c["score"]), reverse=True)
    peak_visible = max((c["score"] for c in checks), default=peak_coarse)

    if find_all:
        unique_hits = _dedupe_hits(hits, max_matches)
        matches = [_format_match(h) for h in unique_hits]
        if matches:
            decision = "causal_verified_all"
            box = matches[0]["box_xywh"]
            presence = matches[0]["score"]
            causal_drop = matches[0]["causal_drop"]
        elif any(c.get("causal_passed") for c in checks):
            decision = "overlap_veto"
            box = presence = causal_drop = None
        elif any(c["score"] > CAUSAL_MIN_SHOW for c in checks):
            decision = "causal_veto"
            box = presence = causal_drop = None
        else:
            decision = "no_verified_match"
            box = presence = causal_drop = None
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
    elif any(c.get("causal_passed") for c in checks):
        decision = "overlap_veto"
    elif any(c["score"] > CAUSAL_MIN_SHOW for c in checks):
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
            "causal_drop": winner["causal_drop"] if winner is not None else None,
            "peak_visible": peak_visible,
            "waves": waves,
            "levels": levels,
            "regions": regions,
            "refinements": refinements,
            "checks": checks,
        }
    )
