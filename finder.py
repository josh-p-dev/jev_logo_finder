"""Find a reference symbol on a board of separate icons, then let Jev localize it."""

import argparse
import base64
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np
import requests

MODEL = "jev-1.14.0"
ENDPOINT = "https://api.typesafe.ai/v1/systemone"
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


def asset(pixels):
    png = cv.imencode(".png", pixels, [cv.IMWRITE_PNG_COMPRESSION, 1])[1]
    return dict(type="image", format="png", data_base64=base64.b64encode(png).decode())


def grid_of(tiles, order):
    return np.block([[tiles[i] for i in row] for row in (order[:2], order[2:])])


def request_jev(key, body):
    headers = {"Authorization": f"Bearer {key}", "TypeSafe-Danger-Zone-Images": "true"}
    response = requests.post(
        ENDPOINT, headers=headers, json=body, timeout=(4, 12), allow_redirects=False
    )
    response.raise_for_status()
    return response.json()


def ask(key, target, tiles, order):
    start = perf_counter()
    grid = grid_of(tiles, order)
    body = {
        "model": MODEL,
        "state": {"reference": "img-reference", "grid": "img-grid"},
        "assets": {"img-reference": target, "img-grid": asset(grid)},
        "questions": {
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
        },
    }
    data = request_jev(key, body)
    answers = data["answers"]
    b = answers["locate"]["box"]
    slot = int(b["left"] + b["right"] >= 1) + 2 * int(b["top"] + b["bottom"] >= 1)
    return dict(
        order=order,
        box_vote=order[slot],
        choice_vote=order[SLOTS.index(answers["pick"]["choice"])],
        answers=answers,
        usage=data.get("usage"),
        elapsed_ms=round((perf_counter() - start) * 1000),
    )


def make_tiles(ink, candidates, turns):
    return [
        tile(np.rot90(crop(ink, b), -k))
        for (_, b), k in zip(candidates, turns, strict=True)
    ]


def verify_split(key, ref, tiles):
    """Remove the grid and compare each finalist independently in one request."""
    assets = {"img-target": asset(tile(ref))}
    questions = {}
    for i, image in enumerate(tiles):
        name = f"img-option-{i}"
        assets[name] = asset(image)
        questions[str(i)] = dict(
            type="noul",
            instructions=(
                f"Does this candidate {name} have the same strokes in the same positions as `reference`? "
                "Ignore blur, but reject mirrored, rotated, or relocated details."
            ),
        )
    data = request_jev(
        key,
        dict(
            model=MODEL,
            state={"reference": "img-target"},
            assets=assets,
            questions=questions,
        ),
    )
    return [data["answers"][str(i)]["noul"] for i in range(len(tiles))]


def judge(key, ref, tiles):
    target = asset(tile(ref))
    tiles = tiles.copy()
    while len(tiles) < 4:
        tiles.append(np.zeros_like(tiles[0]))
    # A balanced design puts each symbol in every quadrant exactly once.
    order = np.random.default_rng(0).permutation(4)
    orders = [np.roll(order, i).tolist() for i in range(4)]
    with ThreadPoolExecutor(4) as pool:
        calls = list(pool.map(lambda p: ask(key, target, tiles, p), orders))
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


def find(board, reference, key=None, *, quarter_turns=False):
    start = perf_counter()
    ink, ref, candidates, count = shortlist(
        board, reference, quarter_turns=quarter_turns
    )
    turns = [0] * len(candidates)
    if quarter_turns and candidates:
        patches = [crop(ink, b) for _, b in candidates]
        turns = correlations(patches, ref, True).argmax(axis=1).tolist()
    local_ms = round((perf_counter() - start) * 1000, 1)
    result = dict(
        size_wh=list(board.shape[1::-1]),
        proposals=count,
        candidates=[
            dict(correlation=s, box_xywh=b, turns_ccw=k)
            for (s, b), k in zip(candidates, turns)
        ],
        local_ms=local_ms,
        mode="live" if key else "offline",
    )
    if not candidates:
        result.update(status="no_candidates", box_xywh=None, search_ms=local_ms)
        return result
    if key:
        tiles = make_tiles(ink, candidates, turns)
        calls = judge(key, ref, tiles)
        winner, tally, presence = decide(calls, len(candidates))
        if presence > 0.5 and max(tally) < 2 * len(calls):
            checks = verify_split(key, ref, tiles)
            result["individual_presence"] = checks
            confirmed = [i for i, p in enumerate(checks) if p > 0.5 and tally[i]]
            winner = confirmed[0] if len(confirmed) == 1 else None
        result.update(
            model=MODEL,
            calls=calls,
            votes=tally,
            presence=presence,
            status="found" if winner is not None else "uncertain",
        )
    else:
        winner = 0
        result.update(status="proposal")
    result["search_ms"] = round((perf_counter() - start) * 1000, 1)
    result["box_xywh"] = candidates[winner][1] if winner is not None else None
    if winner is not None:
        x, y, w, h = result["box_xywh"]
        result["center_xy"] = [x + w // 2, y + h // 2]
    return result


def save_result(out, board, result):
    out.mkdir(parents=True, exist_ok=True)
    report = out / "result.json"
    if not result["box_xywh"] and report.exists():
        # Don't leave the previous hit next to an abstention on a repeated run.
        for name in ("marked.jpg", "crop.png"):
            (out / name).unlink(missing_ok=True)
    report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if not result["box_xywh"]:
        return
    x, y, w, h = result["box_xywh"]
    cx, cy = result["center_xy"]
    marked = board.copy()
    radius = int(np.hypot(w, h) * 0.7)
    for color, thickness in [((0, 0, 0), 6), ((0, 255, 210), 3)]:
        cv.circle(marked, (cx, cy), radius, color, thickness, cv.LINE_AA)
    zoom = board[max(0, cy - radius) : cy + radius, max(0, cx - radius) : cx + radius]
    zoom = cv.resize(zoom, None, fx=8, fy=8, interpolation=cv.INTER_NEAREST)
    for name, image in [("marked.jpg", marked), ("crop.png", zoom)]:
        if not cv.imwrite(str(out / name), image):
            raise OSError(f"Couldn't save {name}")


def read_image(path):
    image = cv.imread(str(path))
    if image is None:
        raise ValueError(f"Can't read {path}")
    return image


def main():
    # Tiny thumbnail filters cost more to schedule across a CPU pool than to run.
    cv.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("board", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument(
        "--quarter-turns",
        action="store_true",
        help="Allow 90, 180 and 270 degree rotations of the reference",
    )
    parser.add_argument(
        "--offline", action="store_true", help="Return only the top local proposal"
    )
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--key-file", type=Path, default=Path("typesafeAPI_key.txt"))
    args = parser.parse_args()
    try:
        key = None
        if not args.offline:
            key = (
                os.getenv("TYPESAFE_API_KEY")
                or args.key_file.read_text(encoding="utf-8-sig").strip()
            )
            if not key or len(key.split()) != 1:
                parser.error("Expected a TypeSafe key. Use --offline to skip Jev.")
        board = read_image(args.board)
        result = find(
            board, read_image(args.reference), key, quarter_turns=args.quarter_turns
        )
        save_result(args.out, board, result)
        print(
            json.dumps(
                {k: v for k, v in result.items() if k not in ("candidates", "calls")}
            )
        )
    except (ValueError, OSError, requests.RequestException) as error:
        parser.exit(1, f"Search failed. {error}\n")
    if not result["box_xywh"]:
        parser.exit(2)


if __name__ == "__main__":
    main()
