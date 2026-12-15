"""Generate a sealed glyph localization benchmark with no solver dependency."""

import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

import cv2 as cv
import numpy as np

ROOT = Path("results/letters")
SEED = 617401
QUERIES = (
    ("R", "PBK"),
    ("8", "B63"),
    ("G", "CD6"),
    ("K", "RXH"),
    ("A", "V4H"),
    ("P", "RBF"),
    ("6", "G89"),
    ("H", "NMA"),
    ("B", "8RD"),
    ("U", "VJD"),
    ("3", "B85"),
    ("F", "EPT"),
    ("C", "GD6"),
    ("M", "NHW"),
    ("E", "FLB"),
    ("X", "KYV"),
)
ALPHABET = "ABCDEFGHJKLMNPRSTUVWXYZ23456789"
FONTS = (
    cv.FONT_HERSHEY_SIMPLEX,
    cv.FONT_HERSHEY_DUPLEX,
    cv.FONT_HERSHEY_COMPLEX,
    cv.FONT_HERSHEY_TRIPLEX,
)
# BGR. All inks contrast with their background and adjacent pairs use different inks.
PALETTES = (
    ((22, 25, 23), [(242, 163, 59), (72, 207, 253), (192, 240, 134), (173, 116, 248)]),
    ((245, 244, 236), [(111, 47, 18), (33, 53, 165), (69, 103, 29), (152, 43, 93)]),
)


def glyph(character, font, height):
    # Both the reference and every distractor are sampled from full-size type.
    canvas = np.zeros((320, 320), np.uint8)
    cv.putText(canvas, character, (22, 240), font, 8, 255, 16, cv.LINE_AA)
    x, y, w, h = cv.boundingRect(canvas)
    mask = cv.resize(
        canvas[y : y + h, x : x + w],
        (round(w * height / h), height),
        interpolation=cv.INTER_AREA,
    )
    assert min(mask.shape) > 8 and np.any(mask >= 128)
    return mask


def place(canvas, mask, x, y, color):
    h, w = mask.shape
    patch = canvas[y : y + h, x : x + w]
    assert patch.shape[:2] == mask.shape
    alpha = mask[..., None].astype(np.float32) / 255
    patch[:] = np.rint((1 - alpha) * patch + alpha * color).astype(np.uint8)


def save(name, image):
    data = cv.imencode(
        Path(name).suffix,
        image,
        [cv.IMWRITE_JPEG_QUALITY, 92]
        if name.endswith(".jpg")
        else [cv.IMWRITE_PNG_COMPRESSION, 6],
    )[1].tobytes()
    (ROOT / name).write_bytes(data)
    return sha256(data).hexdigest()


def pair_spacing(left, right):
    """Find the first horizontal translation with adjacent, disjoint strokes."""
    a, b = left >= 128, right >= 128
    shared = a.any(axis=1) & b.any(axis=1)
    last_l = a.shape[1] - 1 - a[:, ::-1].argmax(axis=1)
    first_r = b.argmax(axis=1)
    dx = int((last_l - first_r)[shared].max()) + 1
    assert dx > 0
    check = np.zeros((a.shape[0], max(a.shape[1], dx + b.shape[1])), np.uint8)
    check[:, : a.shape[1]] = a
    assert not np.any(check[:, dx : dx + b.shape[1]] & b)
    assert np.any(check[:, dx - 1 : dx - 1 + b.shape[1]] & b)
    return dx


def render(
    rng, serial, query, family, touching, absent, height, polarity, inverse, jpeg
):
    target, alternatives = QUERIES[query]
    font = FONTS[family]
    bg, inks = PALETTES[polarity]
    ref_bg, ref_inks = PALETTES[polarity ^ inverse]
    reference = np.full((200, 200, 3), ref_bg, np.uint8)
    mark = glyph(target, font, 120)
    place(reference, mark, (200 - mark.shape[1]) // 2, 40, ref_inks[serial % 4])

    rows, columns = 6, 8
    chars = list(alternatives * 3)
    chars += rng.choice(
        list(ALPHABET.replace(target, "")),
        rows * columns - len(chars) - int(not absent),
    ).tolist()
    if not absent:
        chars.append(target)
    rng.shuffle(chars)
    assert chars.count(target) == int(not absent) and set(alternatives) <= set(chars)
    pitch = height + 28
    pair_width = 2 * (height + 38)
    canvas = np.full((rows * pitch, columns // 2 * pair_width, 3), bg, np.uint8)
    truth = np.zeros(canvas.shape[:2], np.uint8)
    expected = None
    for index in range(0, len(chars), 2):
        pair = chars[index : index + 2]
        row, col = divmod(index // 2, columns // 2)
        size = int(np.clip(height + rng.integers(-3, 4), 24, 56))
        masks = [glyph(ch, font, size) for ch in pair]
        dx = (
            pair_spacing(*masks)
            if touching
            else masks[0].shape[1] + int(rng.integers(12, 25))
        )
        right = max(masks[0].shape[1], dx + masks[1].shape[1])
        x = col * pair_width + int(rng.integers(4, pair_width - right - 3))
        y = row * pitch + int(rng.integers(4, pitch - size - 3))
        colors = rng.choice(len(inks), 2, replace=False)
        for j, (char, mask) in enumerate(zip(pair, masks)):
            left = x + dx * j
            place(canvas, mask, left, y, inks[colors[j]])
            if char == target:
                truth[y : y + size, left : left + mask.shape[1]] = mask
                xs, ys, w, h = cv.boundingRect((mask >= 128).astype(np.uint8))
                expected = [left + xs, y + ys, w, h]

    y, x = np.nonzero(truth >= 128)
    actual = (
        [int(x.min()), int(y.min()), int(np.ptp(x)) + 1, int(np.ptp(y)) + 1]
        if len(x)
        else None
    )
    assert actual == expected and (actual is None) == absent
    board = f"board_{serial:02d}" + (".jpg" if jpeg else ".png")
    ref = f"reference_{serial:02d}.png"
    return {
        "board": board,
        "reference": ref,
        "target_bbox": actual,
        "board_sha256": save(board, canvas),
        "reference_sha256": save(ref, reference),
        "group": "absent" if absent else "touching" if touching else "ordinary",
    }


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    order = rng.permutation(16)
    heights = rng.permutation(np.linspace(24, 56, 16).round().astype(int))
    data = []
    for i, query in enumerate(order):
        family, variant = divmod(i, 4)
        data.append(
            render(
                rng,
                i,
                query,
                family,
                touching=bool(variant % 2),
                absent=variant == family,
                height=int(heights[i]),
                polarity=(family + variant) % 2,
                inverse=int(variant >= 2),
                jpeg=bool((variant + family // 2) % 2),
            )
        )
    rng.shuffle(data)
    assert len({row["board_sha256"] for row in data}) == 16
    assert len({row["reference_sha256"] for row in data}) == 16
    counts = Counter(row["group"] for row in data)
    assert counts == {"ordinary": 6, "touching": 6, "absent": 4}
    raw = (json.dumps(data, indent=2) + "\n").encode()
    (ROOT / "manifest.json").write_bytes(raw)
    print(sha256(raw).hexdigest(), dict(counts))


if __name__ == "__main__":
    main()
