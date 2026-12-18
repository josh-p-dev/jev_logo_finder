"""One wave. Jev orders the candidates and a stroke test verifies presence."""

from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor

import cv2 as cv
import numpy as np

from jev_finder import jev_fast
from jev_finder.jev import choice_probabilities, encode, score_mad_confidence

CANVAS = 64
MAX_DISTANCE = CANVAS / 16
SHORTLIST = 3
POOL = 12
CONTEXT_SIDE = 280
CONTEXT_SCALE = 5.4
CONTEXT_MAX_ASPECT = 1.5
ELIGIBLE_THRESHOLD = 0.5
AUTO_MIN_SCORE = 0.25
COMPARATIVE_MAX_FINALISTS = 4
COMPARATIVE_TRIGGER_MARGIN = 0.25
COMPARATIVE_MIN_MARGIN_NONE = 0.15
COMPARATIVE_MIN_NONE_RATIO = 1.5
COMPARATIVE_MIN_MARGIN_SECOND = 0.10
COMPARATIVE_MIN_ANY_EXACT = 0.55
COMPARATIVE_MIN_GRADE = 1.5
COMPARATIVE_MIN_MAD_CONF = 0.25


_MIN_REF_CC_AREA = 9
_MIN_PRIMARY_CC_AREA = 16
_MAX_SPECK_AREA = 2


def _mask(ink, fit):
    canvas = fit(ink, CANVAS, 4)
    return np.uint8(canvas > 0.5 * canvas.max())


def _mask_convex_hull(mask):
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return None
    pts = np.column_stack((xs, ys)).astype(np.float32)
    return cv.convexHull(pts)


def _denoise_candidate_mask(cand_mask, ref_dt, ref_hull, min_ref_cc_area):
    """Drop a lone 1-2 px exterior candidate noise speck only when ref has no tiny features."""
    if (
        min_ref_cc_area < _MIN_REF_CC_AREA
        or ref_dt is None
        or ref_hull is None
        or not cand_mask.any()
    ):
        return cand_mask
    num_labels, labels, stats, _ = cv.connectedComponentsWithStats(
        cand_mask, connectivity=8
    )
    if num_labels <= 2:
        return cand_mask
    areas = stats[1:, cv.CC_STAT_AREA]
    if int(areas.max()) < _MIN_PRIMARY_CC_AREA:
        return cand_mask
    small_labels = [
        label_idx
        for label_idx, area in enumerate(areas, start=1)
        if int(area) <= _MAX_SPECK_AREA
    ]
    if len(small_labels) != 1:
        return cand_mask
    speck_label = small_labels[0]
    speck_ys, speck_xs = np.nonzero(labels == speck_label)
    if float(ref_dt[speck_ys, speck_xs].min()) <= MAX_DISTANCE:
        return cand_mask
    cand_main_hull = _mask_convex_hull((labels != 0) & (labels != speck_label))
    if cand_main_hull is None:
        return cand_mask
    for sx, sy in zip(speck_xs, speck_ys, strict=True):
        pt = (float(sx), float(sy))
        if (
            cv.pointPolygonTest(ref_hull, pt, False) >= 0.0
            or cv.pointPolygonTest(cand_main_hull, pt, False) >= 0.0
        ):
            return cand_mask
    out = cand_mask.copy()
    out[speck_ys, speck_xs] = 0
    return out


def _shape(ink, fit):
    mask = _mask(ink, fit)
    # OpenCV measures distances to zeros. Invert to measure distance to ink.
    return mask, cv.distanceTransform(1 - mask, cv.DIST_L2, cv.DIST_MASK_PRECISE)


def _distance(a, b):
    """Two directed maxima catch both missing and extra strokes."""
    x, dx = a
    y, dy = b
    if not (x.any() and y.any()):
        return float(CANVAS)
    return float(max((x * dy).max(), (y * dx).max()))


def _stroke_distances(ref, patches, fit):
    """Compute symmetric Hausdorff stroke distances using Rust FH EDT when available."""
    if not patches:
        return []
    ref_mask = _mask(ref, fit)
    ref_has_fg = bool(ref_mask.any())
    if ref_has_fg:
        n_ref, _, ref_stats, _ = cv.connectedComponentsWithStats(
            ref_mask, connectivity=8
        )
        min_ref_cc_area = (
            int(ref_stats[1:, cv.CC_STAT_AREA].min()) if n_ref > 1 else 0
        )
    else:
        min_ref_cc_area = 0
    use_rust = jev_fast.available()
    can_denoise = ref_has_fg and min_ref_cc_area >= _MIN_REF_CC_AREA
    ref_dt = (
        cv.distanceTransform(1 - ref_mask, cv.DIST_L2, cv.DIST_MASK_PRECISE)
        if ref_has_fg and (can_denoise or not use_rust)
        else None
    )
    ref_hull = _mask_convex_hull(ref_mask) if can_denoise else None
    cand_masks = [
        _denoise_candidate_mask(_mask(p, fit), ref_dt, ref_hull, min_ref_cc_area)
        for p in patches
    ]
    if use_rust:
        dists = jev_fast.hausdorff_l2_masks(ref_mask, np.stack(cand_masks, axis=0))
        if dists is not None:
            return [float(d) for d in dists]
    if ref_has_fg and ref_dt is None:
        ref_dt = cv.distanceTransform(1 - ref_mask, cv.DIST_L2, cv.DIST_MASK_PRECISE)
    target = (ref_mask, ref_dt)
    return [
        _distance(
            target,
            (cm, cv.distanceTransform(1 - cm, cv.DIST_L2, cv.DIST_MASK_PRECISE)),
        )
        for cm in cand_masks
    ]


def board_position(box, shape):
    """Return normalized semantic and percentage board-position metadata."""
    x, y, w, h = box
    height, width = shape[:2]
    u = (x + w / 2.0) / width
    v = (y + h / 2.0) / height
    v_half = "top" if v < 0.5 else "bottom"
    h_half = "left" if u < 0.5 else "right"
    v_third = "top" if v < 1 / 3 else ("middle" if v <= 2 / 3 else "bottom")
    h_third = "left" if u < 1 / 3 else ("center" if u <= 2 / 3 else "right")
    return {
        "quadrant": f"{v_half} {h_half}",
        "horizontal_half": f"{h_half} half",
        "vertical_half": f"{v_half} half",
        "region": f"{v_third} {h_third}",
        "x_pct": round(u * 100.0, 1),
        "y_pct": round(v * 100.0, 1),
    }


def _location(box, shape):
    return board_position(box, shape)["quadrant"]


def context_crop(board, box, *, side=CONTEXT_SIDE, scale=CONTEXT_SCALE):
    """Extract a clamped visual-context crop around `box` with an achromatic target frame.

    Adapts the context aspect ratio gently to the board's own aspect ratio (up to
    ``CONTEXT_MAX_ASPECT``) so widescreen or portrait scenes capture generous nearby
    context without spilling across distant zones. Always returns ``(image_bgr, [x,y,w,h])``
    with every output image side strictly inside Jev's ``280..1568`` px bounds.
    """
    if board.ndim == 2:
        color = cv.cvtColor(board, cv.COLOR_GRAY2BGR)
    else:
        color = board[:, :, :3]
    height, width = color.shape[:2]
    x, y, w, h = (int(v) for v in box)
    board_aspect = width / max(1, height)
    aspect = max(1.0 / CONTEXT_MAX_ASPECT, min(CONTEXT_MAX_ASPECT, board_aspect))
    if aspect >= 1.0:
        out_h = side
        out_w = max(side, round(side * aspect))
    else:
        out_w = side
        out_h = max(side, round(side / aspect))

    base_span = max(round(max(w, h) * scale), max(w, h), 1)
    if aspect >= 1.0:
        target_h = base_span
        target_w = round(base_span * aspect)
    else:
        target_w = base_span
        target_h = round(base_span / aspect)

    if target_w <= width and target_h <= height:
        cw, ch = target_w, target_h
    else:
        shrink = min(width / max(1, target_w), height / max(1, target_h))
        cw = max(w, min(width, round(target_w * shrink)))
        ch = max(h, min(height, round(target_h * shrink)))

    cx = x + w / 2.0
    cy = y + h / 2.0
    cx0 = max(0, min(width - cw, round(cx - cw / 2.0)))
    cy0 = max(0, min(height - ch, round(cy - ch / 2.0)))
    patch = color[cy0 : cy0 + ch, cx0 : cx0 + cw]

    if abs((cw / max(1, ch)) - (out_w / out_h)) <= 0.08:
        interp = cv.INTER_AREA if max(cw / out_w, ch / out_h) > 1.0 else cv.INTER_LINEAR
        canvas = cv.resize(patch, (out_w, out_h), interpolation=interp)
        sx = out_w / cw
        sy = out_h / ch
        ox = oy = 0
    else:
        fit_scale = min(out_w / cw, out_h / ch)
        nw = max(1, min(out_w, round(cw * fit_scale)))
        nh = max(1, min(out_h, round(ch * fit_scale)))
        ox = (out_w - nw) // 2
        oy = (out_h - nh) // 2
        canvas = np.zeros((out_h, out_w, 3), dtype=np.uint8)
        interp = cv.INTER_AREA if fit_scale < 1.0 else cv.INTER_LINEAR
        canvas[oy : oy + nh, ox : ox + nw] = cv.resize(
            patch, (nw, nh), interpolation=interp
        )
        sx = nw / cw
        sy = nh / ch

    # Achromatic black+white double-outline box avoids chromatic bias on any scene.
    pad = 4
    bx0 = max(2, min(out_w - 3, round((x - cx0) * sx) + ox - pad))
    by0 = max(2, min(out_h - 3, round((y - cy0) * sy) + oy - pad))
    bx1 = max(bx0 + 1, min(out_w - 3, round((x + w - cx0) * sx) + ox + pad))
    by1 = max(by0 + 1, min(out_h - 3, round((y + h - cy0) * sy) + oy + pad))
    cv.rectangle(canvas, (bx0, by0), (bx1, by1), (0, 0, 0), 4, cv.LINE_AA)
    cv.rectangle(canvas, (bx0, by0), (bx1, by1), (255, 255, 255), 2, cv.LINE_AA)
    return canvas, [cx0, cy0, cw, ch]


def _encode_jpeg(image):
    rgb = cv.cvtColor(image, cv.COLOR_GRAY2BGR) if image.ndim == 2 else image
    return encode(rgb, jpeg=True, quality=90)


def _position_question_key(pos):
    if isinstance(pos, str):
        return "pos_" + pos.replace(" ", "_")
    quadrant = pos["quadrant"]
    region = pos.get("region")
    if region:
        return "pos_" + quadrant.replace(" ", "_") + "__" + region.replace(" ", "_")
    return "pos_" + quadrant.replace(" ", "_")


def ask(client, reference, tiles, *, positions=None, where=None, contexts=None):
    """Ask Jev one visual Noul per crop, plus parallel context/position Nouls when `where` is set."""
    use_context = bool(where and contexts is not None)
    if use_context:
        if len(contexts) != len(tiles):
            raise ValueError("Expected one context crop per candidate tile")
        if positions is None or len(positions) != len(tiles):
            raise ValueError("Expected one board position per candidate tile")
    # Always encode visual-identity tiles as lossless PNG so `--where` causes
    # zero compression perturbation on visual match scores.
    assets = {"img-target": encode(reference)}
    # Keep shared state strictly to `reference` so `--where` never perturbs visual scores.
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
    if use_context:
        pos_specs = {}
        for p in positions:
            key = _position_question_key(p)
            if key not in pos_specs:
                if isinstance(p, str):
                    pos_specs[key] = (p, None)
                else:
                    pos_specs[key] = (p["quadrant"], p.get("region"))
        questions["need_visual"] = {
            "type": "noul",
            "instructions": (
                f'User filter: "{where}". '
                "Does this filter refer to visual surroundings, colors, cards, text, labels, "
                "badges, stamps, or nearby objects (rather than only a board center, middle, "
                "edge, side, half, corner, or quadrant)?"
            ),
        }
        questions["need_position"] = {
            "type": "noul",
            "instructions": (
                f'User filter: "{where}". '
                "Does this filter restrict where on the board the target is located, such as a "
                "center, middle, edge, side, half, corner, or quadrant "
                "(e.g., left, right, top, bottom, upper, lower, center, or middle)?"
            ),
        }
        for key in sorted(pos_specs):
            quadrant, region = pos_specs[key]
            if region:
                pos_desc = (
                    f"the {quadrant} quadrant and the {region} 3x3 region of the board"
                )
            else:
                pos_desc = f"the {quadrant} quadrant of the board"
            questions[key] = {
                "type": "noul",
                "instructions": (
                    f"A candidate is in {pos_desc}. "
                    f'Does its board position match the user request "{where}"?'
                ),
            }
        for i, ctx_image in enumerate(contexts):
            ctx_name = f"img-context-{i:02d}"
            assets[ctx_name] = _encode_jpeg(ctx_image)
            questions[f"w{i}"] = {
                "type": "noul",
                "instructions": (
                    f"Look at this board crop {ctx_name}. "
                    f'Does the boxed mark and its surrounding visual context clearly match "{where}"?'
                ),
                "criteria": {
                    "true": (
                        "The requested surrounding visual elements, objects, or scene "
                        "context are unmistakably present right around the boxed mark."
                    ),
                    "false": (
                        "Any requested surrounding visual element or object is missing "
                        "from this crop, even if the mark's own color or background shares a hue."
                    ),
                },
            }
    elif where:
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


def _has_complete_choice_probabilities(choice_ans, options):
    probs = choice_ans.get("probabilities")
    if not isinstance(probs, Mapping) or not all(k in probs for k in options):
        return False
    return sum(max(0.0, float(probs[k])) for k in options) > 0.0


def comparative_verify(
    client,
    ref_tile,
    cand_tiles,
    valid_indices,
    *,
    screen,
):
    """Tier-2A dual-axis balanced comparative choice + presence/rubric verifier.

    Runs parallel shared-state requests using fixed-point-free cyclic shifts
    (2 passes for K=2 or K=4; 3 Latin-square cyclic passes for K=3), each
    asking forward- and reversed-key `choice` questions plus a companion
    `noul` (`any_exact`) and 4-level `score` (`best_grade`).
    """
    seen = set()
    unique_valid = []
    for raw_idx in valid_indices:
        idx = int(raw_idx)
        if idx not in seen and 0 <= idx < len(screen):
            seen.add(idx)
            unique_valid.append(idx)
    if len(unique_valid) < 2:
        raise ValueError("comparative_verify requires at least 2 valid candidate indices")

    ordered = sorted(
        unique_valid,
        key=lambda i: (-float(screen[i]["score"]), int(screen[i].get("rank", i)), i),
    )
    k = min(COMPARATIVE_MAX_FINALISTS, len(ordered))
    finalists = list(ordered[:k])

    letters = [chr(ord("A") + slot) for slot in range(k)]
    fwd_options = [*letters, "none"]
    rev_options = list(reversed(fwd_options))

    choice_instructions = (
        "Compare each candidate in `candidates` side-by-side against `reference`. "
        "Which single candidate is an exact stroke-for-stroke match to `reference` "
        "(same strokes, junctions, and layout, ignoring blur or brightness)? "
        "Choose `none` if all candidates are lookalikes with any altered, missing, "
        "shifted, or extra stroke."
    )
    fwd_criteria = {
        letter: (
            f"Candidate {letter} (`candidates.{letter}`) is an exact "
            "stroke-for-stroke match to `reference`."
        )
        for letter in letters
    }
    fwd_criteria["none"] = (
        "None of the candidates is an exact stroke-for-stroke match; all are "
        "lookalikes with altered, missing, shifted, or extra strokes."
    )
    rev_criteria = {opt: fwd_criteria[opt] for opt in rev_options}

    questions = {
        "pick_fwd": {
            "type": "choice",
            "instructions": choice_instructions,
            "criteria": fwd_criteria,
        },
        "pick_rev": {
            "type": "choice",
            "instructions": choice_instructions,
            "criteria": rev_criteria,
        },
        "any_exact": {
            "type": "noul",
            "instructions": (
                "Is at least one candidate in `candidates` an exact stroke-for-stroke "
                "match to `reference` (not merely a lookalike)?"
            ),
            "criteria": {
                "true": (
                    "At least one candidate in `candidates` matches every stroke, "
                    "junction, and gap of `reference` apart from blur or compression."
                ),
                "false": (
                    "Every candidate in `candidates` is a lookalike or unrelated "
                    "symbol with at least one altered, missing, shifted, or extra stroke."
                ),
            },
        },
        "best_grade": {
            "type": "score",
            "instructions": (
                "Rate the single closest candidate in `candidates` as a visual match "
                "to `reference`."
            ),
            "criteria": [
                "All candidates are unrelated shapes with a different outer structure or topology from `reference`.",
                "Only similar lookalikes appear: the closest candidate shares an overall silhouette with `reference` but has subtle stroke, junction, gap, or proportion differences.",
                "An exact stroke-for-stroke match to `reference` is present, with every stroke and junction matching cleanly apart from blur, noise, or compression.",
                "A crisp, unmistakable exact stroke-for-stroke match to `reference` is present with every stroke, junction, and gap matching cleanly.",
            ],
        },
    }

    ref_img = encode(ref_tile)
    cand_imgs = {idx: encode(cand_tiles[idx]) for idx in finalists}

    def _run_pass(order):
        state = {
            "reference": "img-ref",
            "candidates": {
                letter: f"img-{slot}" for slot, letter in enumerate(letters)
            },
        }
        assets = {"img-ref": ref_img}
        for slot, idx in enumerate(order):
            assets[f"img-{slot}"] = cand_imgs[idx]
        answers = client.ask(state, questions, assets)["answers"]
        slot_to_idx = dict(zip(letters, order, strict=True))
        return answers, slot_to_idx

    # Use fixed-point-free cyclic shifts so NO candidate stays stationary in any
    # slot (3 Latin-square passes for K=3; 2 half-shifted passes for K=2 or K=4).
    if k == 3:
        pass_orders = [finalists[shift:] + finalists[:shift] for shift in range(3)]
    else:
        half = k // 2
        pass_orders = [list(finalists), finalists[half:] + finalists[:half]]

    with ThreadPoolExecutor(max_workers=len(pass_orders)) as pool:
        futures = [pool.submit(_run_pass, order) for order in pass_orders]
        passes = tuple(fut.result() for fut in futures)

    p_cand_sum = dict.fromkeys(finalists, 0.0)
    p_none_sum = 0.0
    any_exact_scores = []
    grade_scores = []
    mad_confs = []
    missing_probabilities = False

    for answers, slot_to_idx in passes:
        if not (
            _has_complete_choice_probabilities(answers["pick_fwd"], fwd_options)
            and _has_complete_choice_probabilities(answers["pick_rev"], rev_options)
        ):
            missing_probabilities = True
        pf = choice_probabilities(answers["pick_fwd"], fwd_options)
        pr = choice_probabilities(answers["pick_rev"], rev_options)
        for letter, idx in slot_to_idx.items():
            p_cand_sum[idx] += pf[letter] + pr[letter]
        p_none_sum += pf["none"] + pr["none"]
        any_exact_scores.append(float(answers["any_exact"]["noul"]))
        grade_ans = answers["best_grade"]
        grade_scores.append(float(grade_ans["score"]))
        grade_probs = grade_ans.get("probabilities")
        if grade_probs is not None:
            if isinstance(grade_probs, Mapping):
                norm_probs = {str(lvl): val for lvl, val in grade_probs.items()}
                mad_confs.append(float(score_mad_confidence(norm_probs)))
            else:
                mad_confs.append(float(score_mad_confidence(grade_probs)))

    n_choice_evals = 2.0 * len(passes)
    p_cand = {idx: p_cand_sum[idx] / n_choice_evals for idx in finalists}
    p_none = p_none_sum / n_choice_evals
    p_any_exact = sum(any_exact_scores) / len(any_exact_scores)
    grade_mean = sum(grade_scores) / len(grade_scores)
    min_mad_conf = min(mad_confs) if mad_confs else None

    ranked_finalists = sorted(
        finalists,
        key=lambda i: (-p_cand[i], -float(screen[i]["score"]), i),
    )
    best_idx = ranked_finalists[0]
    p_best = p_cand[best_idx]
    p_second = p_cand[ranked_finalists[1]] if len(ranked_finalists) >= 2 else 0.0
    margin_none = p_best - p_none
    margin_second = p_best - p_second
    none_ratio = (p_best / p_none) if p_none > 0.0 else None

    reasons = []
    if missing_probabilities:
        reasons.append("missing_probabilities")
    if not (p_best > p_none and round(margin_none, 9) >= COMPARATIVE_MIN_MARGIN_NONE):
        reasons.append("margin_vs_none")
    if p_none > 0.0 and round(p_best - COMPARATIVE_MIN_NONE_RATIO * p_none, 9) < 0.0:
        reasons.append("none_ratio")
    if p_second != 0.0 and round(margin_second, 9) < COMPARATIVE_MIN_MARGIN_SECOND:
        reasons.append("margin_vs_second")
    if p_any_exact < COMPARATIVE_MIN_ANY_EXACT:
        reasons.append("any_exact")
    if grade_mean < COMPARATIVE_MIN_GRADE:
        reasons.append("grade_mean")
    if min_mad_conf is not None and min_mad_conf < COMPARATIVE_MIN_MAD_CONF:
        reasons.append("bimodal_grade")
    if float(screen[best_idx]["score"]) < AUTO_MIN_SCORE:
        reasons.append("screen_score")
    if float(screen[best_idx]["stroke_distance"]) > MAX_DISTANCE:
        reasons.append("stroke_distance")

    accepted = not reasons
    return {
        "accepted": accepted,
        "selected_index": best_idx if accepted else None,
        "top_index": best_idx,
        "finalist_indices": finalists,
        "passes": len(passes),
        "candidate_probs": {str(idx): round(p_cand[idx], 4) for idx in finalists},
        "p_best": round(p_best, 4),
        "p_second": round(p_second, 4),
        "p_none": round(p_none, 4),
        "margin_vs_none": round(margin_none, 4),
        "none_ratio": round(none_ratio, 4) if none_ratio is not None else None,
        "margin_vs_second": round(margin_second, 4),
        "p_any_exact": round(p_any_exact, 4),
        "grade_mean": round(grade_mean, 4),
        "min_mad_confidence": (
            round(min_mad_conf, 4) if min_mad_conf is not None else None
        ),
        "reasons": reasons,
    }


def decide(screen):
    """Rank without an absolute Noul cutoff. Use a separate presence test."""
    order = sorted(range(len(screen)), key=lambda i: -screen[i]["score"])
    for rank, i in enumerate(order, 1):
        screen[i]["rank"] = rank
    has_elig = any("eligible_score" in row for row in screen)
    eligible = [
        i for i in order if screen[i].get("eligible_score", 1) > ELIGIBLE_THRESHOLD
    ]
    if has_elig:
        # Rank eligible candidates by joint probability P(visual) * P(context)
        # so small visual jitter on identical copies cannot override a context win.
        eligible.sort(
            key=lambda i: -(
                screen[i]["score"] * screen[i].get("eligible_score", 1.0)
            )
        )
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
        win_key = (
            winner["score"] * winner.get("eligible_score", 1.0)
            if has_elig
            else winner["score"]
        )
        if any(
            i != verified[0]
            and (
                screen[i]["score"] * screen[i].get("eligible_score", 1.0)
                if has_elig
                else screen[i]["score"]
            )
            == win_key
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


def search(
    client, ref, patches, items, board_shape, where, *, fit, tile, board=None, probe_pair=False
):
    """Rank the pool, or skip Auto's probe when the strokes cannot isolate its leader."""
    distances = _stroke_distances(ref, patches, fit)
    if probe_pair and not (distances[0] <= MAX_DISTANCE < distances[1]):
        return None
    use_context = bool(where and board is not None)
    if use_context:
        pos_details = [board_position(c["box_xywh"], board_shape) for c in items]
        ctx_pairs = [context_crop(board, c["box_xywh"]) for c in items]
        ctx_images = [img for img, _ in ctx_pairs]
        ctx_boxes = [box for _, box in ctx_pairs]
        answers = ask(
            client,
            tile(ref),
            [tile(p) for p in patches],
            positions=pos_details,
            where=where,
            contexts=ctx_images,
        )
    else:
        positions = (
            [_location(c["box_xywh"], board_shape) for c in items] if where else None
        )
        answers = ask(
            client,
            tile(ref),
            [tile(p) for p in patches],
            positions=positions,
            where=where,
        )
    need_visual_p = answers["need_visual"]["noul"] if use_context else None
    need_position_p = answers["need_position"]["noul"] if use_context else None
    use_visual_gate = (
        bool(need_visual_p > ELIGIBLE_THRESHOLD or need_position_p <= ELIGIBLE_THRESHOLD)
        if use_context
        else False
    )
    use_position_gate = (
        bool(need_position_p > ELIGIBLE_THRESHOLD) if use_context else False
    )
    screen = []
    for i, (candidate, dist) in enumerate(zip(items, distances, strict=True)):
        item = {
            **candidate,
            "score": answers[str(i)]["noul"],
            "stroke_distance": dist,
        }
        if use_context:
            quadrant = pos_details[i]["quadrant"]
            vis_score = answers[f"w{i}"]["noul"]
            pos_score = answers[_position_question_key(pos_details[i])]["noul"]
            if use_visual_gate and use_position_gate:
                elig = min(vis_score, pos_score)
            elif use_visual_gate:
                elig = vis_score
            else:
                elig = pos_score
            item["eligible_score"] = elig
            item["visual_context_score"] = vis_score
            item["position_score"] = pos_score
            item["position"] = quadrant
            item["board_position"] = pos_details[i]
            item["context_box_xywh"] = ctx_boxes[i]
        elif where:
            item["eligible_score"] = answers[positions[i].replace(" ", "_")]["noul"]
            item["position"] = positions[i]
        screen.append(item)
    result = decide(screen)
    if where:
        result["where"] = where
        result["context_mode"] = "visual_context" if use_context else "quadrant"
        result["eligible_threshold"] = ELIGIBLE_THRESHOLD
        result["eligible_count"] = sum(
            1 for row in screen if row.get("eligible_score", 0.0) > ELIGIBLE_THRESHOLD
        )
        result["verified_visual_count"] = sum(
            1 for row in screen if row["stroke_distance"] <= MAX_DISTANCE
        )
        if use_context:
            result["where_routing"] = {
                "needs_visual": need_visual_p,
                "needs_position": need_position_p,
                "active_gates": (
                    (["visual_context"] if use_visual_gate else [])
                    + (["board_position"] if use_position_gate else [])
                ),
            }
    return result
