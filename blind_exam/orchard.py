"""Orchard: 63 six-branch tree glyphs, 3 exchangeable reference queries.

Every six-bit word describes one tree. Each bit makes one branch longer.
One uniformly drawn tree is omitted. Every visible tree still has at least
five single-edit rivals, and the missing one has all six on the board.
"""
from __future__ import annotations

import random

import cv2
import numpy as np


def _tree(word: int, scale: int) -> np.ndarray:
    # Render geometry independently at the requested scale. Coordinates use
    # a 56-unit square, and all nodes are drawn at fourfold supersampling.
    k = 4 * scale
    canvas = np.zeros((56 * k, 56 * k), np.uint8)

    def branch(*points):
        path = np.array(points, np.int32) * k
        cv2.polylines(canvas, [path], False, 255, 3 * k)

    branch((28, 5), (28, 47))
    cv2.fillConvexPoly(canvas, k * np.array([(28, 1), (32, 5), (28, 9), (24, 5)], np.int32), 255)
    for side, sign in enumerate((-1, 1)):
        branch((28, 47), (28 + sign * 9, 52), (28 + sign * 20, 52))
        for level, y in enumerate((17, 30, 43)):
            bit = 2 * level + side
            length = 20 if (word >> bit) & 1 else 11
            tip = (28 + sign * length, y - 7)
            branch((28, y), (28 + sign * 4, y), (28 + sign * 11, y - 7), tip)
            cv2.circle(canvas, (tip[0] * k, tip[1] * k), 3 * k, 255, -1)
    return cv2.resize(canvas, (56 * scale, 56 * scale), interpolation=cv2.INTER_AREA)


def _paint(alpha, background, ink):
    a = alpha[..., None].astype(np.float32) / 255
    return np.rint(np.array(background) + a * (np.array(ink) - background)).astype(np.uint8)


def _validate(mask):
    # Check a single foreground component, zero enclosed background components.
    padded = np.pad(mask.astype(np.uint8), 1)
    if cv2.connectedComponents(padded, connectivity=8)[0] != 2:
        raise ValueError("Broken branch")
    if cv2.connectedComponents(1 - padded, connectivity=4)[0] != 2:
        raise ValueError("Enclosed hole")


def generate(seed: int):
    """Return a BGR uint8 board, three BGR refs and their xywh boxes or None."""
    rng = random.Random(int(seed))
    queries = rng.sample(range(64), 3)
    missing = rng.choice(queries)
    return _board(rng, queries, missing)


def generate_group(seed: int):
    """Three independently shuffled boards using references A B C, absent C A B."""
    rng = random.Random(int(seed))
    queries = rng.sample(range(64), 3)
    return [_board(rng, queries, queries[absent]) for absent in (2, 0, 1)]


def _board(rng, queries, missing):
    order = [i for i in range(64) if i != missing]
    rng.shuffle(order)
    pitch = 72
    background = (32, 22, 18)
    ink = (124, 228, 171)
    board = np.full((7 * pitch, 9 * pitch, 3), background, np.uint8)
    boxes_by_word = {}
    gallery = []
    for cell, word in enumerate(order):
        alpha = _tree(word, 1)
        patch = _paint(alpha, background, ink)
        mask = patch[:, :, 1] >= 125
        _validate(mask)
        gallery.append(mask)
        y, x = divmod(cell, 9)
        x = x * pitch + rng.randint(4, 12)
        y = y * pitch + rng.randint(4, 12)
        board[y:y+56, x:x+56] = patch
        dx, dy, w, h = cv2.boundingRect(mask.astype(np.uint8))
        boxes_by_word[word] = (x + dx, y + dy, w, h)

    if len({mask.tobytes() for mask in gallery}) != 63:
        raise ValueError("Raster collision")
    if cv2.connectedComponents((board[:, :, 1] >= 125).astype(np.uint8))[0] != 64:
        raise ValueError("Glyphs touched")

    refs = []
    gallery = np.stack(gallery)
    for word in queries:
        render = _paint(_tree(word, 5), (238, 246, 245), (36, 38, 22))
        _validate(render[:, :, 1] <= 142)
        small = cv2.resize(render, (56, 56), interpolation=cv2.INTER_AREA)
        mask = small[:, :, 1] <= 142
        _validate(mask)
        # Check independent high-resolution reference identity with a simple
        # per-pixel disagreement count against all 63 rendered board glyphs.
        distances = np.count_nonzero(gallery != mask, axis=(1, 2))
        true_match = np.array(order) == word
        if (distances[true_match] > 45).any() or (distances[~true_match] < 70).any():
            raise ValueError(f"Reference {word} has ambiguous geometry")
        if sum((word ^ rival).bit_count() == 1 for rival in order) < 5:
            raise ValueError("Missing single-branch distractors")
        refs.append(render)

    return board, refs, [boxes_by_word.get(word) for word in queries]
