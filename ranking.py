"""One wave. Jev orders the candidates and a stroke test verifies presence."""

import cv2 as cv
import numpy as np

from jev import encode

CANVAS = 64
MAX_DISTANCE = CANVAS / 16
SHORTLIST = 3
POOL = 12


def _shape(ink, fit):
    canvas = fit(ink, CANVAS, 4)
    mask = np.uint8(canvas > 0.5 * canvas.max())
    # OpenCV measures distances to zeros. Invert to measure distance to ink.
    return mask, cv.distanceTransform(1 - mask, cv.DIST_L2, 5)


def _distance(a, b):
    """Two directed maxima catch both missing and extra strokes."""
    x, dx = a
    y, dy = b
    if not (x.any() and y.any()):
        return float(CANVAS)
    return float(max((x * dy).max(), (y * dx).max()))


def _location(box, shape):
    x, y, w, h = box
    height, width = shape[:2]
    u, v = (x + w / 2) / width, (y + h / 2) / height
    return ("top" if v < 0.5 else "bottom") + (" left" if u < 0.5 else " right")


def ask(client, reference, tiles, *, positions=None, where=None):
    """Each crop has its own Noul. Interpret a location once per occupied quadrant."""
    assets = {"img-target": encode(reference)}
    state = {"reference": "img-target"}
    questions = {}
    for i, image in enumerate(tiles):
        name = f"img-option-{i:02d}"
        assets[name] = encode(image)
        questions[str(i)] = {
            "type": "noul",
            "instructions": (
                f"Does this candidate {name} have the same strokes in the same positions as `reference`? "
                "Ignore blur, but reject mirrored, rotated, or relocated details."
            ),
        }
    if where:
        state["location_request"] = where
        for position in sorted(set(positions)):
            questions[position.replace(" ", "_")] = {
                "type": "noul",
                "instructions": (
                    f"The candidate is in the {position} quadrant of the board. "
                    "Does its location match the user's `location_request`?"
                ),
            }
    return client.ask(state, questions, assets)["answers"]


def decide(screen):
    """Rank without an absolute Noul cutoff. Use a separate presence test."""
    order = sorted(range(len(screen)), key=lambda i: -screen[i]["score"])
    for rank, i in enumerate(order, 1):
        screen[i]["rank"] = rank
    eligible = [i for i in order if screen[i].get("eligible_score", 1) > 0.5]
    shortlist = eligible[:SHORTLIST]
    verified = [i for i in shortlist if screen[i]["stroke_distance"] <= MAX_DISTANCE]
    result = {
        "max_distance": MAX_DISTANCE,
        "shortlist_size": SHORTLIST,
        "screen": screen,
        "waves": 1,
        "box_xywh": None,
        "status": "uncertain",
        "decision": "no_verified_match",
    }
    if verified:
        winner = screen[verified[0]]
        if any(
            i != verified[0]
            and screen[i]["score"] == winner["score"]
            and screen[i]["stroke_distance"] <= MAX_DISTANCE
            for i in eligible
        ):
            result["decision"] = "ambiguous_rank"
        else:
            result.update(
                status="found",
                decision="verified_rank",
                box_xywh=winner["box_xywh"],
                selected_rank=winner["rank"],
            )
    return result


def search(client, ref, patches, items, board_shape, where, *, fit, tile):
    """Keep distances for the full pool so the no-Jev control is auditable."""
    target = _shape(ref, fit)
    positions = (
        [_location(c["box_xywh"], board_shape) for c in items] if where else None
    )
    answers = ask(
        client, tile(ref), [tile(p) for p in patches], positions=positions, where=where
    )
    screen = []
    for i, (candidate, patch) in enumerate(zip(items, patches, strict=True)):
        item = {
            **candidate,
            "score": answers[str(i)]["noul"],
            "stroke_distance": _distance(target, _shape(patch, fit)),
        }
        if where:
            item["eligible_score"] = answers[positions[i].replace(" ", "_")]["noul"]
            item["position"] = positions[i]
        screen.append(item)
    return decide(screen)
