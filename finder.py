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
    sample = cv.resize(image, (64, 64), interpolation=cv.INTER_NEAREST)
    background = tuple(int(np.bincount(c).argmax()) for c in sample.reshape(-1, 3).T)
    b, g, r = cv.split(cv.absdiff(image, background))
    ink = cv.max(cv.max(b, g), r)
    cut, _ = cv.threshold(ink, 0, 255, cv.THRESH_OTSU)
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


def shortlist(board, reference, limit=4):
    ink, mask = foreground(board)
    ref, ref_mask = foreground(reference)
    ref = crop(ref, cv.boundingRect(ref_mask))
    if not ref.size:
        raise ValueError("Blank reference")
    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    boxes = [b for b in map(cv.boundingRect, contours) if min(b[2:]) >= 3]
    if not boxes:
        return ink, ref, [], 0
    # All comparisons are one batched normalized cross-correlation.
    patches = [crop(ink, b) for b in boxes] + [ref]
    samples = np.stack([fit(p, 24, 1) for p in patches]).astype(np.float32)
    rows = samples.reshape(len(patches), -1)
    rows -= rows.mean(axis=1, keepdims=True)
    rows /= np.linalg.norm(rows, axis=1, keepdims=True).clip(min=1)
    scores = np.einsum("ij,j->i", rows[:-1], rows[-1])
    best = np.argsort(-scores, kind="stable")[:limit]
    return ink, ref, [(float(scores[i]), boxes[i]) for i in best], len(boxes)


def tile(patch):
    return cv.normalize(fit(patch, 280, 28), None, 255, 0, cv.NORM_INF)


def asset(pixels):
    png = cv.imencode(".png", pixels, [cv.IMWRITE_PNG_COMPRESSION, 1])[1]
    return dict(type="image", format="png", data_base64=base64.b64encode(png).decode())


def grid_of(tiles, order):
    return np.block([[tiles[i] for i in row] for row in (order[:2], order[2:])])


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
    headers = {"Authorization": f"Bearer {key}", "TypeSafe-Danger-Zone-Images": "true"}
    response = requests.post(
        ENDPOINT, headers=headers, json=body, timeout=(4, 12), allow_redirects=False
    )
    response.raise_for_status()
    data = response.json()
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


def judge(key, ref, ink, candidates):
    target = asset(tile(ref))
    tiles = [tile(crop(ink, b)) for _, b in candidates]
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


def find(board, reference, key=None):
    start = perf_counter()
    ink, ref, candidates, count = shortlist(board, reference)
    local_ms = round((perf_counter() - start) * 1000, 1)
    result = dict(
        size_wh=list(board.shape[1::-1]),
        proposals=count,
        candidates=[dict(correlation=s, box_xywh=b) for s, b in candidates],
        local_ms=local_ms,
        mode="live" if key else "offline",
    )
    if not candidates:
        result.update(status="no_candidates", box_xywh=None, search_ms=local_ms)
        return result
    if key:
        calls = judge(key, ref, ink, candidates)
        winner, tally, presence = decide(calls, len(candidates))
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
    report.write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("board", type=Path)
    parser.add_argument("reference", type=Path)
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
        result = find(board, read_image(args.reference), key)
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
