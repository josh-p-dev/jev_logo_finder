"""One hole, five protruding teeth, ten possible positions. Near misses move one tooth."""
from functools import lru_cache
from itertools import combinations
from random import Random

import cv2 as cv
import numpy as np

WORDS = list(combinations(range(10), 5))


def check(mask):
    contours, tree = cv.findContours(mask.astype(np.uint8), cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE)
    if len(contours) != 2 or list(tree[0, :, 3]) != [-1, 0]:
        raise ValueError("Expected one connected mark with one hole")


@lru_cache(maxsize=4096)
def draw(word, size):
    """All glyphs have a central ring and five identical trapezoid teeth."""
    n = size * 4
    a = np.zeros((n, n), np.uint8)
    center = (n // 2, n // 2)
    cv.circle(a, center, round(n * .33), 255, -1, cv.LINE_AA)
    for i in word:
        theta = np.pi * (np.array([-.20, -.15, .15, .20]) + i - 2.5) / 5
        radius = n * np.array([.27, .47, .47, .27])
        polygon = np.column_stack([np.cos(theta), np.sin(theta)]) * radius[:, None] + n/2
        cv.fillConvexPoly(a, np.rint(polygon).astype(np.int32), 255, cv.LINE_AA)
    cv.circle(a, center, round(n * .16), 0, -1, cv.LINE_AA)
    a = cv.resize(a, (size, size), interpolation=cv.INTER_AREA)
    check(a > 127)
    return a


def paint(mask, colors):
    bg, fg = (np.array(c, dtype=np.float32) for c in colors)
    return np.rint(bg + (fg - bg) * (mask[..., None] / 255.)).astype(np.uint8)


def generate_group(seed):
    rng = Random(seed)
    queries = rng.sample(WORDS, 3)
    # Include all one-tooth exchanges for any query. Removing a query also
    # removes it as a rival to another queried glyph, if they were close.
    rivals = [w for w in WORDS if w not in queries and
              any(len(set(w) ^ set(q)) == 2 for q in queries)]
    others = [w for w in WORDS if w not in rivals and w not in queries]
    distractors = rivals + rng.sample(others, 78 - len(rivals))
    light = ((244, 248, 249), (41, 36, 18))
    dark = ((31, 20, 17), (137, 97, 255))
    refs = [paint(draw(q, 280), light) for q in queries]
    group = []
    for missing in queries:
        colors = rng.choice([light, dark])
        words = distractors + [q for q in queries if q != missing]
        rng.shuffle(words)
        board = np.full((8 * 62, 10 * 62, 3), colors[0], np.uint8)
        boxes = {}
        rasters = set()
        for index, word in enumerate(words):
            row, col = divmod(index, 10)
            size = rng.randint(30, 53)
            x = col * 62 + rng.randint(3, 59-size)
            y = row * 62 + rng.randint(3, 59-size)
            alpha = draw(word, size)
            patch = paint(alpha, colors)
            board[y:y+size, x:x+size] = patch
            # Measure the visible glyph after color conversion.
            mask = (patch[..., 2] > 136) if colors == dark else (patch[..., 2] < 134)
            check(mask)
            rasters.add((size, mask.tobytes()))
            dx, dy, w, h = cv.boundingRect(mask.astype(np.uint8))
            boxes[word] = (x+dx, y+dy, w, h)
        if len(rasters) != 80 or len(boxes) != 80:
            raise ValueError("Duplicate gear")
        group.append((board, refs, [boxes.get(q) for q in queries]))
    return group
