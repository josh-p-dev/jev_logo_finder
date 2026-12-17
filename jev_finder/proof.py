"""Render a live finder result and its four Jev replies without another API call."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from jev_finder.fast_cv import ink_layers
from jev_finder.finder import foreground, grid_of, make_tiles, read_image
from jev_finder.windows import ink_layers as legacy_ink_layers

WHITE, MINT, MUTED = (248, 248, 248), (184, 255, 105), (186, 171, 166)


def render(board, reference, result):
    if not result.get("calls"):
        raise ValueError("This view needs four recorded grids.")
    if result["status"] != "found" or list(board.shape[1::-1]) != result["size_wh"]:
        raise ValueError("Supply a successful live report and its original board.")
    page = np.full((1000, 1600, 3), (22, 17, 16), np.uint8)

    def label(x, y, text, height=16, color=WHITE, right=False):
        font = cv.FONT_HERSHEY_SIMPLEX
        weight = max(1, round(height / 14))
        scale = cv.getFontScaleFromHeight(font, height, weight)
        if right:
            x -= cv.getTextSize(text, font, scale, weight)[0][0]
        cv.putText(page, text, (x, y), font, scale, color, weight, cv.LINE_AA)

    def place(image, x, y, width, height, method=cv.INTER_AREA):
        h, w = image.shape[:2]
        scale = min(width / w, height / h)
        dw, dh = round(w * scale), round(h * scale)
        x, y = x + (width - dw) // 2, y + (height - dh) // 2
        page[y : y + dh, x : x + dw] = cv.resize(image, (dw, dh), interpolation=method)
        return x, y, scale

    cx, cy = result["center_xy"]
    width, height = result["size_wh"]
    label(48, 80, f"Logo found at ({cx}, {cy})", 42)
    label(1552, 43, "SEARCH TIME", 14, MUTED, True)
    label(1552, 86, f"{result['search_ms']} ms", 30, MINT, True)
    label(48, 148, "SOURCE BOARD", 15, MUTED)
    label(936, 148, f"{width} x {height} px", 15, MUTED, True)
    x, y, scale = place(board, 48, 170, 888, 500)
    center = round(x + cx * scale), round(y + cy * scale)
    box = result["box_xywh"]
    radius = max(18, round(0.8 * max(box[2:]) * scale))
    for color, thickness in [((0, 0, 0), 8), (MINT, 4)]:
        cv.circle(page, center, radius, color, thickness, cv.LINE_AA)

    label(48, 734, "REFERENCE", 15, MUTED)
    label(270, 734, "SOURCE CROP", 15, MUTED)
    place(reference, 48, 756, 196, 196, cv.INTER_LINEAR)
    pad = round(max(box[2:]) * 0.66)
    patch = board[max(0, cy - pad) : cy + pad, max(0, cx - pad) : cx + pad]
    place(patch, 270, 756, 196, 196, cv.INTER_NEAREST)
    rows = [
        ("Regions scored", f"{result['proposals']:,}"),
        ("Local search", f"{result['local_ms']} ms"),
        ("Finalists", str(len(result["candidates"]))),
        ("Match size", f"{box[2]} x {box[3]} px"),
        ("Median presence", f"{result['presence']:.2f}"),
    ]
    for i, (name, value) in enumerate(rows):
        label(508, 751 + i * 47, name, 17, MUTED)
        label(936, 751 + i * 47, value, 18, WHITE, True)

    label(976, 148, "PARALLEL REQUESTS", 15, MUTED)
    label(1552, 148, result["model"], 15, MUTED, True)
    ink, _ = foreground(board)
    layers = [ink, *ink_layers(board)]
    if any(c.get("layer", 0) >= len(layers) for c in result["candidates"]):
        layers = [ink, *legacy_ink_layers(board)]
    tiles = make_tiles(layers, result["candidates"])
    tiles.extend(np.zeros_like(tiles[0]) for _ in range(4 - len(tiles)))
    for i, call in enumerate(result["calls"]):
        x, y = 976 + 304 * (i % 2), 170 + 336 * (i // 2)
        grid = grid_of(tiles, call["order"])
        place(cv.cvtColor(grid, cv.COLOR_GRAY2BGR), x, y, 272, 272)
        answers = call["answers"]
        b = answers["locate"]["box"]
        x1, y1, x2, y2 = [round(b[k] * 272) for k in ("left", "top", "right", "bottom")]
        cv.rectangle(page, (x + x1, y + y1), (x + x2, y + y2), MINT, 2, cv.LINE_AA)
        label(x, y + 302, answers["pick"]["choice"].replace("_", " ").capitalize())
        label(x + 272, y + 302, f"{call['elapsed_ms']} ms", 16, MUTED, True)

    index = next(i for i, c in enumerate(result["candidates"]) if c["box_xywh"] == box)
    votes = result["votes"][index]
    label(
        976,
        891,
        f"{votes} of {2 * len(result['calls'])} votes for this match",
        24,
        MINT,
    )
    note = "Box marks the symbol. Choice gives its quadrant."
    if "individual_presence" in result:
        note = (
            f"Individual Jev check scored {result['individual_presence'][index]:.2f}."
        )
    label(976, 937, note, 15, MUTED)
    return page


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("board", "reference", "report", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    proof = render(read_image(args.board), read_image(args.reference), report)
    if not cv.imwrite(str(args.output), proof):
        parser.error("Could not save proof image")
