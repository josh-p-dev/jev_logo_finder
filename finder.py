"""Find a reference symbol on a board of separate icons, then let Jev localize it."""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np
import requests

import pyramid
import ranking
from imaging import read_image
from jev import MODEL, Jev, encode
from windows import ink_layers, windows

SLOTS = ("upper_left", "upper_right", "lower_left", "lower_right")


def foreground(image):
    """Estimate the background on a small sample and keep contrast of either polarity."""

    def contrast(background):
        b, g, r = cv.split(cv.absdiff(image, background))
        ink = cv.max(cv.max(b, g), r)
        cut, binary = cv.threshold(ink, 0, 255, cv.THRESH_OTSU)
        return ink, cut, binary

    sample = cv.resize(image, (64, 64), interpolation=cv.INTER_NEAREST).reshape(-1, 3)
    ink, cut, binary = contrast(tuple(int(np.bincount(c).argmax()) for c in sample.T))
    # On a gradient the most frequent exact color can be the glyphs themselves.
    if cv.countNonZero(binary) > ink.size / 2:
        ink, cut, _ = contrast(tuple(np.median(sample, axis=0).tolist()))
    # Keep the dim antialiased edges of thin strokes.
    noise = cv.mean(ink, cv.compare(ink, int(cut), cv.CMP_LE))[0]
    mask = cv.compare(ink, round((noise + cut) / 2), cv.CMP_GT)
    return cv.subtract(ink, int(noise)), mask


def crop(image, box):
    x, y, w, h = box
    return image[y : y + h, x : x + w]


def fit(patch, side, margin):
    """Preserve the aspect ratio of every glyph, including the reference."""
    h, w = patch.shape
    scale = (side - 2 * margin) / max(h, w)
    w, h = max(1, round(w * scale)), max(1, round(h * scale))
    x, y = (side - w) // 2, (side - h) // 2
    canvas = np.zeros((side, side), np.uint8)
    method = cv.INTER_AREA if scale < 1 else cv.INTER_LINEAR
    canvas[y : y + h, x : x + w] = cv.resize(patch, (w, h), interpolation=method)
    return canvas


def correlations(patches, ref, quarter_turns):
    """Compare all boxes against one or four orientations in one matrix pass."""
    templates = [np.rot90(ref, k) for k in range(4)] if quarter_turns else [ref]
    # Smooth only the descriptors. Jev still sees the original stroke detail.
    samples = np.stack(
        [cv.GaussianBlur(fit(p, 24, 1), (3, 3), 0) for p in patches + templates]
    ).astype(np.float32)
    rows = samples.reshape(len(samples), -1)
    rows -= rows.mean(axis=1, keepdims=True)
    rows /= np.linalg.norm(rows, axis=1, keepdims=True).clip(min=1)
    n = len(patches)
    return np.einsum("ij,kj->ik", rows[:n], rows[n:])


def shortlist(board, reference, limit=4, *, quarter_turns=False):
    ink, mask = foreground(board)
    ref, ref_mask = foreground(reference)
    ref = crop(ref, cv.boundingRect(ref_mask))
    if not ref.size:
        raise ValueError("Blank reference")
    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    boxes = [b for b in map(cv.boundingRect, contours) if min(b[2:]) >= 3]
    if not boxes:
        return ink, ref, [], 0
    patches = [crop(ink, b) for b in boxes]
    scores = correlations(patches, ref, quarter_turns).max(axis=1)
    best = np.argsort(-scores, kind="stable")[:limit]
    return ink, ref, [(float(scores[i]), boxes[i]) for i in best], len(boxes)


def tile(patch):
    return cv.normalize(fit(patch, 280, 28), None, 255, 0, cv.NORM_INF)


def grid_of(tiles, order):
    return np.block([[tiles[i] for i in row] for row in (order[:2], order[2:])])


def ask(client, target, tiles, order):
    start = perf_counter()
    grid = grid_of(tiles, order)
    questions = {
        "locate": {
            "type": "box",
            "instructions": "Bound the single symbol in `grid` matching `reference`. Ignore blur.",
        },
        "pick": {
            "type": "choice",
            "instructions": "Which quadrant of `grid` contains the same symbol as `reference`? "
            "Compare stroke layout and internal gaps. Ignore blur and brightness.",
            "criteria": {s: s.replace("_", " ") + " quadrant" for s in SLOTS},
        },
        "present": {
            "type": "noul",
            "instructions": "Does any symbol in `grid` match `reference` exactly apart from image quality?",
        },
    }
    data = client.ask(
        {"reference": "img-reference", "grid": "img-grid"},
        questions,
        {"img-reference": target, "img-grid": encode(grid)},
    )
    answers = data["answers"]
    b = answers["locate"]["box"]
    slot = int(b["left"] + b["right"] >= 1) + 2 * int(b["top"] + b["bottom"] >= 1)
    valid = b["right"] > b["left"] and b["bottom"] > b["top"]
    return {
        "order": order,
        "box_vote": order[slot] if valid else None,
        "choice_vote": order[SLOTS.index(answers["pick"]["choice"])],
        "answers": answers,
        "usage": data.get("usage"),
        "elapsed_ms": round((perf_counter() - start) * 1000),
    }


def patches_for(layers, items):
    return [
        np.rot90(crop(layers[c.get("layer", 0)], c["box_xywh"]), -c.get("turns_ccw", 0))
        for c in items
    ]


def make_tiles(layers, items):
    return [tile(patch) for patch in patches_for(layers, items)]


def verify_split(client, ref, tiles):
    """Remove the grid and compare each finalist independently in one request."""
    answers = ranking.ask(client, tile(ref), tiles)
    return [answers[str(i)]["noul"] for i in range(len(tiles))]


def judge(client, ref, tiles):
    target = encode(tile(ref))
    tiles = tiles.copy()
    while len(tiles) < 4:
        tiles.append(np.zeros_like(tiles[0]))
    # A balanced design puts each symbol in every quadrant exactly once.
    order = np.random.default_rng(0).permutation(4)
    orders = [np.roll(order, i).tolist() for i in range(4)]
    with ThreadPoolExecutor(4) as pool:
        calls = list(pool.map(lambda p: ask(client, target, tiles, p), orders))
    return calls


def decide(calls, count):
    # A forced choice alone can't tell us the target is absent.
    votes = [r[k] for r in calls for k in ("box_vote", "choice_vote")]
    tally = [votes.count(i) for i in range(count)]
    winner = int(np.argmax(tally))
    presence = float(np.median([r["answers"]["present"]["noul"] for r in calls]))
    if presence <= 0.5 or tally[winner] <= len(votes) / 2:
        winner = None
    return winner, tally, presence


def proposals(board, ink, ref, candidates, limit, quarter_turns):
    """Reserve space for both contours and spatially distinct window matches."""
    items = []
    if limit > 4:
        dense = []
        layers = [ink, *ink_layers(board)]
        for channel, plane in enumerate(layers):
            for k in range(4 if quarter_turns else 1):
                for score, box in windows(plane, np.rot90(ref, k), limit=limit // 2):
                    dense.append((score, box, k, channel))
        for score, box, k, channel in sorted(dense, reverse=True):
            if any(pyramid.iou(c["box_xywh"], box) > 0.5 for c in items):
                continue
            items.append(
                {
                    "correlation": score,
                    "box_xywh": box,
                    "source": "window",
                    "turns_ccw": k,
                    "layer": channel,
                }
            )
            if len(items) >= limit // 2:
                break
    else:
        layers = [ink]
    if (
        candidates
        and items
        and pyramid.iou(candidates[0][1], items[0]["box_xywh"]) > 0.5
    ):
        # A template window can shave off stroke ends. Keep the full outline
        # when both retrieval methods independently chose the same region.
        score, box = candidates[0]
        items[0] = {
            "source": "contour",
            "correlation": score,
            "box_xywh": box,
            "also_top_contour": True,
            "window_xywh": items[0]["box_xywh"],
            "turns_ccw": items[0]["turns_ccw"],
            "layer": 0,
        }
    turns = [0] * len(candidates)
    if quarter_turns and candidates:
        turns = (
            correlations([crop(ink, b) for _, b in candidates], ref, True)
            .argmax(axis=1)
            .tolist()
        )
    for (score, box), k in zip(candidates, turns):
        if len(items) >= limit:
            break
        if limit > 4 and any(pyramid.iou(c["box_xywh"], box) > 0.5 for c in items):
            continue
        items.append(
            {
                "correlation": score,
                "box_xywh": box,
                "source": "contour",
                "turns_ccw": k,
                "layer": 0,
            }
        )
    return layers, items


def separated(scores, index):
    """A threshold crossing alone is unstable when two candidates nearly tie."""
    second = max((p for i, p in enumerate(scores) if i != index), default=0)
    return scores[index] > 0.5 and second <= 0.5 and scores[index] - second >= 0.25


def hybrid(
    board,
    reference,
    client,
    screen,
    quarter_turns,
    *,
    adaptive=False,
    rank=False,
    where=None,
):
    start = perf_counter()
    if adaptive or rank:
        screen = ranking.POOL
    ink, ref, candidates, count = shortlist(
        board, reference, limit=screen, quarter_turns=quarter_turns
    )
    probe = []
    probe_ms = 0
    if adaptive and len(candidates) >= 2:
        # The descriptors have unit length. Squared distance is 2 * (1 - NCC).
        first, second = candidates[0][0], candidates[1][0]
        if 1 - first < 0.5 * (1 - second):
            _, pair = proposals(board, ink, ref, candidates[:2], 2, quarter_turns)
            then = perf_counter()
            scores = verify_split(client, ref, make_tiles([ink], pair))
            probe_ms = (perf_counter() - then) * 1000
            probe = [dict(**c, score=p) for c, p in zip(pair, scores)]
            if scores[0] >= 0.75 and scores[1] <= 0.25:
                return {
                    "mode": "hybrid",
                    "decision": "clear_pair",
                    "proposals": count,
                    "candidates": pair,
                    "screen": probe,
                    "local_ms": round((then - start) * 1000, 1),
                    "waves": 1,
                    "status": "found",
                    "presence": scores[0],
                    "box_xywh": pair[0]["box_xywh"],
                }
    layers, items = proposals(board, ink, ref, candidates, screen, quarter_turns)
    result = {
        "mode": "hybrid" if client else "offline",
        "proposals": count,
        "candidates": items,
        "local_ms": round((perf_counter() - start) * 1000 - probe_ms, 1),
        "waves": int(bool(probe)),
        "status": "no_candidates",
        "box_xywh": None,
    }
    if probe:
        result["initial_pair"] = probe
    if rank:
        result["mode"] = "rank"
        if items:
            result.update(
                ranking.search(
                    client,
                    ref,
                    patches_for(layers, items),
                    items,
                    board.shape,
                    where,
                    fit=fit,
                    tile=tile,
                )
            )
        return result
    if not items:
        return result
    if not client:
        result.update(status="proposal", box_xywh=candidates[0][1])
        return result
    tiles = make_tiles(layers, items)
    prior = None
    if screen > 4:
        scores = verify_split(client, ref, tiles)
        ranked = sorted(range(len(items)), key=lambda i: -scores[i])
        top = scores[ranked[0]]
        result.update(
            screen=[dict(**c, score=p) for c, p in zip(items, scores)],
            waves=result["waves"] + 1,
            presence=top,
            status="uncertain",
        )
        # Spend the extra round trip only if the independent checks are ambiguous.
        if top < 0.25:
            if count >= screen and len(items) == screen:
                result["decision"] = "no_screen_support"
            return result
        if items[0].get("also_top_contour") and separated(scores, 0):
            result.update(
                status="found",
                box_xywh=items[0]["box_xywh"],
                presence=scores[0],
                decision="two_retrievers_and_jev",
            )
            return result
        if top >= 0.75 and all(scores[i] <= 0.25 for i in ranked[1:]):
            result.update(
                status="found",
                box_xywh=items[ranked[0]]["box_xywh"],
                decision="isolated_match",
            )
            return result
        selected = ranked[:4]
        tiles = [tiles[i] for i in selected]
        prior = [scores[i] for i in selected]
        result["candidates"] = [items[i] for i in selected]
    calls = judge(client, ref, tiles)
    result["waves"] += 1
    winner, tally, presence = decide(calls, len(tiles))
    # A fixed quadrant in both heads gives two votes per real candidate.
    # A crop cannot rescue a grid without any support beyond that baseline.
    if sum(tally) <= len(calls) or max(tally) <= 2:
        winner = None
    elif presence > 0.5 and max(tally) < 2 * len(calls):
        checks = prior if prior is not None else verify_split(client, ref, tiles)
        result["waves"] += int(prior is None)
        result["individual_presence"] = checks
        strongest = int(np.argmax(checks))
        winner = (
            strongest if tally[strongest] and separated(checks, strongest) else None
        )
    elif winner is not None and prior is not None and prior[winner] <= 0.25:
        result["decision"] = "conflicting_crop"
        winner = None
    result.update(
        calls=calls,
        votes=tally,
        presence=presence,
        status="found" if winner is not None else "uncertain",
    )
    if winner is not None:
        result["box_xywh"] = result["candidates"][winner]["box_xywh"]
    return result


def validate_options(mode, screen, quarter_turns, *, offline, where=None):
    if screen is None:
        screen = ranking.POOL if mode == "rank" else 4
    if mode not in ("hybrid", "auto", "pure", "rank") or not 4 <= screen <= 16:
        raise ValueError(
            "Choose hybrid, pure, auto or rank with screen size 4 through 16"
        )
    if mode == "rank" and screen != ranking.POOL:
        raise ValueError("Rank uses a fixed pool of 12. Omit --screen.")
    if where is not None and (mode != "rank" or not where.strip() or len(where) > 256):
        raise ValueError(
            "--where requires --mode rank and a location phrase of 1 to 256 characters"
        )
    if offline and (mode != "hybrid" or screen != 4):
        raise ValueError("Offline mode supports only the default local shortlist")
    if mode == "pure" and (screen != 4 or quarter_turns):
        raise ValueError("Pure mode has no local screen or template rotation")
    return screen


def find(
    board,
    reference,
    key=None,
    *,
    mode="hybrid",
    screen=None,
    quarter_turns=False,
    where=None,
):
    screen = validate_options(mode, screen, quarter_turns, offline=not key, where=where)
    start = perf_counter()
    client = Jev(key) if key else None
    if mode == "pure":
        result = pyramid.search(client, board, reference)
    else:
        result = hybrid(
            board,
            reference,
            client,
            screen,
            quarter_turns,
            adaptive=mode == "auto" and screen == 4,
            rank=mode == "rank",
            where=where,
        )
        if (
            mode == "auto"
            and not result["box_xywh"]
            and result.get("decision") != "no_screen_support"
        ):
            first = result
            result = pyramid.search(client, board, reference)
            result["fallback_from"] = first
            result["waves"] += first["waves"]
    if client:
        result.update(
            model=MODEL, metrics=dict(**client.metrics(), waves=result.pop("waves"))
        )
    result.update(
        requested_mode=mode,
        size_wh=list(board.shape[1::-1]),
        search_ms=round((perf_counter() - start) * 1000, 1),
    )
    if result["box_xywh"] is not None:
        x, y, w, h = result["box_xywh"]
        result["center_xy"] = [x + w // 2, y + h // 2]
    return result


def read_key(path):
    value = (
        os.getenv("TYPESAFE_API_KEY")
        or Path(path).read_text(encoding="utf-8-sig").strip()
    )
    if not value:
        raise ValueError("Missing TypeSafe key. Use --offline for local proposals.")
    return value


def save_result(out, board, result, *, html=None):
    out.mkdir(parents=True, exist_ok=True)
    report = out / "result.json"
    replay = out / "replay.html"
    if html is not None:
        payload = html.encode("utf-8")
        replay.write_bytes(payload)
        result = {**result, "replay_sha256": sha256(payload).hexdigest()}
    elif report.is_file() and replay.is_file():
        # Preserve unrelated or hand-edited files when reusing the directory.
        try:
            previous = json.loads(report.read_bytes())
        except (ValueError, UnicodeError):
            previous = {}
        if (
            isinstance(previous, dict)
            and previous.get("replay_sha256") == sha256(replay.read_bytes()).hexdigest()
        ):
            replay.unlink()
    if not result["box_xywh"] and report.exists():
        # Don't leave the previous hit next to an abstention on a repeated run.
        for name in ("marked.jpg", "crop.png"):
            (out / name).unlink(missing_ok=True)
    report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if not result["box_xywh"]:
        return
    w, h = result["box_xywh"][2:]
    cx, cy = result["center_xy"]
    marked = board.copy()
    radius = max(1, int(np.hypot(w, h) * 0.7))
    for color, thickness in [((0, 0, 0), 6), ((0, 255, 210), 3)]:
        cv.circle(marked, (cx, cy), radius, color, thickness, cv.LINE_AA)
    zoom = board[max(0, cy - radius) : cy + radius, max(0, cx - radius) : cx + radius]
    zoom = cv.resize(zoom, None, fx=8, fy=8, interpolation=cv.INTER_NEAREST)
    for name, image in [("marked.jpg", marked), ("crop.png", zoom)]:
        if not cv.imwrite(str(out / name), image):
            raise OSError(f"Couldn't save {name}")


def main():
    # Tiny thumbnail filters cost more to schedule across a CPU pool than to run.
    cv.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("board", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument(
        "--mode",
        choices=("hybrid", "pure", "auto", "rank"),
        default="hybrid",
        help="Balanced grids, Jev-only search, adaptive fallback or single-request ranking",
    )
    parser.add_argument(
        "--where",
        help="Spatial constraint sent to Jev with --mode rank, e.g. 'left half'",
    )
    parser.add_argument(
        "--screen",
        type=int,
        metavar="K",
        help="5 to 16 enables dense search. Rank always uses 12.",
    )
    parser.add_argument(
        "--quarter-turns",
        action="store_true",
        help="Allow 90, 180 and 270 degree rotations of the reference",
    )
    parser.add_argument(
        "--offline", action="store_true", help="Return only the top local proposal"
    )
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument(
        "--replay", action="store_true", help="Also write a self-contained replay.html"
    )
    parser.add_argument("--key-file", type=Path, default=Path("typesafeAPI_key.txt"))
    args = parser.parse_args()
    try:
        validate_options(
            args.mode,
            args.screen,
            args.quarter_turns,
            offline=args.offline,
            where=args.where,
        )
        key = None if args.offline else read_key(args.key_file)
        board = read_image(args.board)
        result = find(
            board,
            read_image(args.reference),
            key,
            quarter_turns=args.quarter_turns,
            mode=args.mode,
            screen=args.screen,
            where=args.where,
        )
        html = None
        if args.replay:
            from replay import render

            html = render(args.board, args.reference, result)
        save_result(args.out, board, result, html=html)
        print(
            json.dumps(
                {
                    k: v
                    for k, v in result.items()
                    if k
                    not in (
                        "candidates",
                        "calls",
                        "levels",
                        "regions",
                        "checks",
                        "fallback_from",
                        "screen",
                    )
                }
            )
        )
    except (ValueError, OSError, requests.RequestException) as error:
        parser.exit(1, f"Search failed. {error}\n")
    if not result["box_xywh"]:
        parser.exit(2)


if __name__ == "__main__":
    main()
