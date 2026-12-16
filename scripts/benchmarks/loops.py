"""Twelve synthetic boards with single-edge near misses and verified loop counts."""

import json
from hashlib import sha256
from pathlib import Path
from random import Random

import cv2 as cv
import numpy as np

ROOT = Path("results/loops")
SEED = 895214
POINTS = [(x, y) for y in range(3) for x in range(4)]
EDGES = [
    (a, b)
    for a in POINTS
    for b in POINTS
    if (b[0] - a[0], b[1] - a[1]) in ((1, 0), (0, 1))
]


def connected(edges):
    seen = {POINTS[0]}
    while True:
        n = len(seen)
        for a, b in edges:
            if a in seen or b in seen:
                seen.update((a, b))
        if len(seen) == n:
            return n == len(POINTS)


def graph(rng, count):
    while True:
        edges = rng.sample(EDGES, count)
        if connected(edges):
            return sorted(edges)


def glyph(edges, pitch):
    # Supersample rounded strokes. Every vertex belongs to the same component.
    thick = 4 * pitch // 3
    shape = (8 * pitch + thick * 2, 12 * pitch + thick * 2)
    plane = np.zeros(shape, np.uint8)

    def pixel(x, y):
        return 4 * pitch * x + thick, 4 * pitch * y + thick

    for a, b in edges:
        cv.line(plane, pixel(*a), pixel(*b), 255, thick, cv.LINE_AA)
    return cv.resize(plane, None, fx=0.25, fy=0.25, interpolation=cv.INTER_AREA)


def loops(ink):
    mask = np.uint8(ink > 127)
    assert cv.connectedComponents(mask, connectivity=8)[0] == 2
    return cv.connectedComponents(1 - mask, connectivity=4)[0] - 2


def save(name, pixels):
    path = ROOT / name
    if not cv.imwrite(str(path), pixels):
        raise OSError(f"Cannot save {path}")
    return sha256(path.read_bytes()).hexdigest()


def generate():
    ROOT.mkdir(parents=True, exist_ok=True)
    rng = Random(SEED)
    flags = [True, False] * 6
    rng.shuffle(flags)
    rows, queries = [], set()
    for index, present in enumerate(flags):
        query = graph(rng, 12)
        assert tuple(query) not in queries
        queries.add(tuple(query))
        # Connected planar graphs with 12 vertices have exactly E - 11 holes.
        misses = [sorted(set(query) ^ {e}) for e in EDGES]
        misses = [edges for edges in misses if connected(edges)]
        assert all(len(set(m) ^ set(query)) == 1 for m in misses)
        symbols = rng.sample(misses, 4)
        if present:
            symbols.append(query)
        while len(symbols) < 70:
            decoy = graph(rng, rng.choice((11, 13)))
            if decoy not in symbols:
                symbols.append(decoy)
        rng.shuffle(symbols)
        board = np.zeros((350, 500), np.uint8)
        bounds = None
        for pos, edges in enumerate(symbols):
            patch = glyph(edges, rng.randint(8, 12))
            h, w = patch.shape
            x = pos % 10 * 50 + rng.randint(2, 48 - w)
            y = pos // 10 * 50 + rng.randint(2, 48 - h)
            board[y : y + h, x : x + w] = patch
            if edges == query:
                a, b, dx, dy = cv.boundingRect(np.uint8(patch > 127))
                assert bounds is None
                bounds = [x + a, y + b, dx, dy]
        assert bool(bounds) == present
        light = rng.randint(187, 250)
        dark = rng.randint(4, 63)
        lo, hi = (dark, light) if rng.getrandbits(1) else (light, dark)
        board = np.uint8(np.rint(lo + board.astype(float) * (hi - lo) / 255))
        reference = 255 - np.pad(glyph(query, 46), 24)
        a, b = f"board_{index:02}.png", f"reference_{index:02}.png"
        rows.append(
            {
                "board": a,
                "reference": b,
                "target_bbox": bounds,
                "board_sha256": save(a, board),
                "reference_sha256": save(b, reference),
            }
        )
        # Check raster topology after saving, independently of graph labels.
        img = cv.imread(str(ROOT / a), cv.IMREAD_GRAYSCALE)
        mask = np.uint8((img > (lo + hi) / 2) == (hi > lo)) * 255
        assert loops(255 - cv.imread(str(ROOT / b), cv.IMREAD_GRAYSCALE)) == 1
        cells = mask.reshape(7, 50, 10, 50).transpose(0, 2, 1, 3).reshape(-1, 50, 50)
        assert [loops(cell) for cell in cells] == [len(e) - 11 for e in symbols]
    output = ROOT / "manifest.json"
    output.write_bytes((json.dumps(rows, indent=2) + "\n").encode())
    print(len(rows), sha256(output.read_bytes()).hexdigest())


if __name__ == "__main__":
    generate()
