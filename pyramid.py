"""Jev-only localization. Pixel operations here are crops, resizes and a deletion control."""

import math
from concurrent.futures import ThreadPoolExecutor

import cv2 as cv
import numpy as np

from jev import encode

REF = "img-reference"
MAX_TILES = 12
MAX_SCREEN_TILES = 36
SCREEN_CHUNK_SIZE = 4
MIN_SCREEN_SCORE = 0.12
MIN_COARSE_SCORE = 0.2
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


def cluster(regions):
    """Fuse agreeing views in board space before spending close-ups on them."""

    def strength(r):
        conf = r["confidence"]
        return r["score"] * (conf if conf is not None else 0.5)

    groups = []
    for r in sorted(regions, key=strength, reverse=True):
        if not r["proposal"]:
            continue
        for group in groups:
            if iou(group[0]["proposal"], r["proposal"]) >= 0.3:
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


def _screen_query_tiles(client, board, query, tiles):
    """Score overlapping tiles in parallel batches of <= SCREEN_CHUNK_SIZE."""
    chunks = [
        tiles[i : i + SCREEN_CHUNK_SIZE]
        for i in range(0, len(tiles), SCREEN_CHUNK_SIZE)
    ]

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
        return [(region, ans[str(i)]["noul"]) for i, region in enumerate(chunk)]

    if len(chunks) == 1:
        return run_chunk(chunks[0])
    with ThreadPoolExecutor(min(8, len(chunks))) as pool:
        return [item for part in pool.map(run_chunk, chunks) for item in part]


def frontier_query(client, board, query):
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
    while True:
        for side in (384, 520, 672):
            tiles = [b for region, _ in beam for b in split(region, side)]
            if len(tiles) <= MAX_TILES:
                return tiles, levels
        for side in (672, 840, 960):
            tiles = [b for region, _ in beam for b in split(region, side)]
            if len(tiles) <= MAX_SCREEN_TILES:
                scored = _screen_query_tiles(client, board, query, tiles)
                levels.append(
                    [{"box_xywh": list(b), "score": s} for b, s in scored]
                )
                hot = sorted(
                    ((b, s) for b, s in scored if s >= MIN_SCREEN_SCORE),
                    key=lambda p: -p[1],
                )
                return [b for b, _ in hot[:MAX_TILES]], levels
        nodes = []
        for (x, y, a, b), prior in beam:
            for left, width in spans(a, 2 if a > 960 else 1):
                for top, height in spans(b, 2 if b > 960 else 1):
                    nodes.append(((x + left, y + top, width, height), prior))
        scored_nodes = _screen_query_tiles(
            client, board, query, [b for b, _ in nodes]
        )
        beam = [
            (b, prior * max(0.001, s))
            for (_, prior), (b, s) in zip(nodes, scored_nodes, strict=True)
        ]
        levels.append([{"box_xywh": list(b), "score": s} for b, s in scored_nodes])
        beam = sorted(beam, key=lambda p: -p[1])[:2]


def locate_query(client, board, query, region):
    """Score one overlapping tile for presence (Noul) and coarse location (Box)."""
    image, trans = frame(
        cut(board, region),
        min(1568, max(560, round(1.5 * max(region[2:])))),
        jpeg=True,
    )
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
    ans = client.ask(
        {"target": query, "tile": "img-tile"},
        questions,
        {"img-tile": image},
    )["answers"]
    prop = unmap(ans["locate"]["box"], trans, region)
    return {
        "box_xywh": list(region),
        "score": ans["present"]["noul"],
        "confidence": ans["locate"].get("confidence"),
        "proposal": list(prop) if prop is not None else None,
    }


def refine_query(client, board, query, candidates):
    """Wave 2: zoom into padded windows around top-K coarse boxes in one single request."""
    questions, images, entries = {}, {}, []
    for i, (box, support) in enumerate(candidates):
        region = zoom(box, board.shape, 3.0)
        tag = f"img-zoom-{i}"
        images[tag], trans = frame(cut(board, region), 560, jpeg=True)
        questions[f"present{i}"] = {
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
        questions[f"box{i}"] = {
            "type": "box",
            "instructions": {
                "task": "Tightly bound `target` inside `crop`.",
                "crop": tag,
            },
        }
        entries.append(
            {
                "box_xywh": list(region),
                "coarse": list(box),
                "support": support,
                "transform": trans,
            }
        )
    ans = client.ask({"target": query}, questions, images)["answers"]
    refined = []
    for i, entry in enumerate(entries):
        trans = entry.pop("transform")
        prop = unmap(ans[f"box{i}"]["box"], trans, tuple(entry["box_xywh"]))
        entry.update(
            score=ans[f"present{i}"]["noul"],
            confidence=ans[f"box{i}"].get("confidence"),
            proposal=list(prop) if prop is not None else None,
        )
        refined.append(entry)
    return refined


def verify_query(client, board, query, candidates):
    """Wave 3: causal show-vs-hide masked deletion verification in one single request."""
    questions, images, checks = {}, {}, []
    for i, (box, support) in enumerate(candidates):
        region = zoom(box, board.shape, 2.2)
        pixels = cut(board, region)
        name, control = f"img-view-{i}", f"img-hide-{i}"
        images[name], trans = frame(pixels, 448, jpeg=True)
        masked = pixels.copy()
        x, y, w, h = box
        left, top = x - region[0], y - region[1]
        masked[top : top + h, left : left + w] = NEUTRAL_MASK_VALUE
        images[control], _ = frame(masked, 448, jpeg=True)
        for kind, tag in (("show", name), ("hide", control)):
            questions[f"{kind}{i}"] = {
                "type": "noul",
                "instructions": {
                    "question": "Is `target` clearly visible in `closeup`?",
                    "closeup": tag,
                },
                "criteria": {
                    "true": "The requested `target` is clearly visible and recognizable in `closeup`.",
                    "false": "The requested `target` is missing, erased, masked out, or not present in `closeup`.",
                },
            }
        questions[f"box{i}"] = {
            "type": "box",
            "instructions": {
                "task": "Tightly bound `target` inside `closeup`.",
                "closeup": name,
            },
        }
        checks.append(
            {
                "box_xywh": list(region),
                "coarse": list(box),
                "support": support,
                "transform": trans,
            }
        )
    answers = client.ask({"target": query}, questions, images)["answers"]
    for i, c in enumerate(checks):
        trans = c.pop("transform")
        coarse = tuple(c["coarse"])
        region = tuple(c["box_xywh"])
        box = unmap(answers[f"box{i}"]["box"], trans, region)
        score = answers[f"show{i}"]["noul"]
        hidden = answers[f"hide{i}"]["noul"]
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
    return checks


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


def search_query(client, board, query):
    """Reference-free hierarchical beam search + zoom-refine + causal deletion verification."""
    tiles, levels = frontier_query(client, board, query)
    if not tiles:
        peak_coarse = max(
            (n["score"] for level in levels for n in level),
            default=0.0,
        )
        return {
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
    with ThreadPoolExecutor(len(tiles)) as pool:
        regions = list(
            pool.map(lambda region: locate_query(client, board, query, region), tiles)
        )
    waves = len(levels) + 1
    peak_coarse = max((r["score"] for r in regions), default=0.0)
    if peak_coarse < MIN_COARSE_SCORE:
        return {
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

    coarse_beam = list(cluster(regions))[:4]
    refinements = refine_query(client, board, query, coarse_beam) if coarse_beam else []
    if refinements:
        waves += 1

    stable_refined = []
    for entry in refinements:
        if entry["score"] >= MIN_COARSE_SCORE:
            stable_refined.append(
                {**entry, "proposal": _stabilize_refined(entry, board.shape)}
            )
    verify_pool = []
    for box, sup in list(cluster(stable_refined))[:4]:
        # Preserve multi-tile Wave 1 support across clustered refinements.
        best_sup = max(
            (
                e["support"]
                for e in stable_refined
                if e["proposal"] and iou(tuple(e["proposal"]), box) >= 0.3
            ),
            default=sup,
        )
        verify_pool.append((box, max(sup, best_sup)))
    if not verify_pool and coarse_beam:
        verify_pool = coarse_beam[:2]
    checks = verify_query(client, board, query, verify_pool) if verify_pool else []
    if checks:
        waves += 1

    hits = [c for c in checks if c["accepted"]]
    # If causal deletion passed moderately but Wave 3's tight box drifted slightly,
    # recenter once on the fused box (mirroring pyramid.search's recenter retry).
    if not hits:
        retry = [
            (fuse([tuple(c["coarse"]), tuple(c["proposal"])]), c["support"])
            for c in checks
            if c.get("causal_passed") and c["proposal"] is not None and c["overlap"] > 0
        ]
        if retry:
            again = verify_query(client, board, query, retry)
            for c in again:
                c["recentered"] = True
            checks.extend(again)
            hits = [c for c in again if c["accepted"]]
            waves += 1

    hits.sort(key=lambda c: (c["score"] - c["hidden"], c["score"]), reverse=True)
    winner = _select_dominant_hit(hits)
    box = winner["estimate"] if winner is not None else None
    peak_visible = max((c["score"] for c in checks), default=peak_coarse)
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
    return {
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
