"""Find a reference symbol on a board of separate icons, then let Jev localize it."""

import argparse
import atexit
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np
import requests

from jev_finder import pyramid, ranking
from jev_finder.evidence import compute_board_sha256
from jev_finder.fast_cv import (
    correlations,
    crop,
    fit,
    foreground,
    ink_layers,
    make_tiles,
    patches_for,
    proposals,
    shortlist,
    tile,
    windows,
)
from jev_finder.imaging import read_image
from jev_finder.jev import MODEL, Jev, SearchCancelledError, encode
from jev_finder.pyramid import parse_find_queries

SLOTS = ("upper_left", "upper_right", "lower_left", "lower_right")
COMPRESS_MODES = ("none", "auto", "zstd", "gzip")
AUTO_PYRAMID_FALLBACK_MAX_SIDE = 4096
AUTO_PYRAMID_FALLBACK_MAX_NCC = 0.72
CATEGORY_PALETTE_BGR = (
    (255, 240, 0),    # #00F0FF cyan
    (138, 30, 255),   # #FF1E8A hot pink
    (0, 255, 204),    # #CCFF00 acid lime
    (0, 184, 255),    # #FFB800 amber
    (255, 102, 179),  # #B366FF violet
    (91, 94, 255),    # #FF5E5B coral
)

__all__ = [
    "COMPRESS_MODES",
    "SLOTS",
    "AutoProposalCache",
    "SearchCancelledError",
    "ask",
    "build_parser",
    "correlations",
    "crop",
    "decide",
    "find",
    "find_anything",
    "fit",
    "foreground",
    "grid_of",
    "hybrid",
    "ink_layers",
    "judge",
    "main",
    "make_tiles",
    "parse_find_queries",
    "patches_for",
    "proposals",
    "read_image",
    "read_key",
    "save_result",
    "separated",
    "shortlist",
    "tile",
    "validate_options",
    "verify_split",
    "windows",
]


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
            "instructions": (
                "Which quadrant of `grid` contains the same symbol as `reference`? "
                "Compare stroke layout and internal gaps. Ignore blur and brightness."
            ),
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


def separated(scores, index):
    """A threshold crossing alone is unstable when two candidates nearly tie."""
    second = max((p for i, p in enumerate(scores) if i != index), default=0)
    return scores[index] > 0.5 and second <= 0.5 and scores[index] - second >= 0.25


_HASH_POOL = None
_HASH_POOL_LOCK = threading.Lock()


def _get_hash_pool():
    global _HASH_POOL
    pool = _HASH_POOL
    if pool is None:
        with _HASH_POOL_LOCK:
            if _HASH_POOL is None:
                _HASH_POOL = ThreadPoolExecutor(max_workers=4)
                atexit.register(_HASH_POOL.shutdown, wait=False)
            pool = _HASH_POOL
    return pool


def _content_digest(image):
    """Fast deterministic SHA-256 content digest, parallelized over 4 strips for large arrays."""
    buf = np.ascontiguousarray(image)
    view = memoryview(buf).cast("B")
    n = len(view)
    if n < 1_048_576:
        return sha256(view).digest()
    chunks = [view[n * i // 4 : n * (i + 1) // 4] for i in range(4)]
    parts = list(_get_hash_pool().map(lambda c: sha256(c).digest(), chunks))
    return sha256(b"".join(parts)).digest()


class _InFlightScan:
    """Per-key single-flight coordination handle for concurrent AutoProposalCache lookups."""

    __slots__ = ("done", "error", "scan", "seq")

    def __init__(self, seq):
        self.done = threading.Event()
        self.scan = None
        self.error = None
        self.seq = seq


class _AutoScan:
    """Only local, upright retrieval. Keep window search lazy for the clear-pair path."""

    def __init__(self, board, reference):
        sizes_out = []
        try:
            self.contours = shortlist(
                board, reference, limit=ranking.POOL, _sizes_out=sizes_out
            )
            # Only reuse sizes when shortlist proved its mask is pixel-identical to Otsu.
            self._sizes = sizes_out if sizes_out else None
        except TypeError:
            self.contours = shortlist(board, reference, limit=ranking.POOL)
            self._sizes = None
        self._windows = None
        self._lock = threading.Lock()

    def primary_windows(self):
        # A click during preparation joins the scan instead of allocating
        # a second set of full-board heat maps. Failures are never cached.
        with self._lock:
            if self._windows is not None:
                return self._windows, True
            ink, ref, _, _ = self.contours
            if self._sizes is not None:
                hits = windows(ink, ref, sizes=self._sizes, limit=ranking.POOL // 2)
            else:
                hits = windows(ink, ref, limit=ranking.POOL // 2)
            self._windows = tuple(hits)
            return self._windows, False


class AutoProposalCache:
    """Keep one board's local retrieval per web server. Never store Jev answers."""

    def __init__(self):
        self._entry = None
        self._entry_seq = 0
        self._seq = 0
        self._inflight = {}
        self._lock = threading.Lock()

    def prepare(self, board, reference):
        """Prepare local proposals while displaying the selected large board."""
        self.get(board, reference).primary_windows()

    def get(self, board, reference):
        # Assign monotonic request sequence BEFORE hashing so an older request
        # stalled during fingerprinting can never evict a newer completed entry.
        with self._lock:
            self._seq += 1
            my_seq = self._seq

        key = (
            (board.shape, board.dtype, _content_digest(board)),
            (reference.shape, reference.dtype, _content_digest(reference)),
        )

        with self._lock:
            if self._entry is not None and self._entry[0] == key:
                self._entry_seq = max(self._entry_seq, my_seq)
                return self._entry[1]
            flight = self._inflight.get(key)
            if flight is None:
                flight = _InFlightScan(seq=my_seq)
                self._inflight[key] = flight
                is_owner = True
            else:
                flight.seq = max(flight.seq, my_seq)
                is_owner = False

        if not is_owner:
            flight.done.wait()
            if flight.error is not None:
                raise flight.error
            return flight.scan

        try:
            scan = _AutoScan(board, reference)
        except BaseException as exc:
            with self._lock:
                self._inflight.pop(key, None)
            flight.error = exc
            flight.done.set()
            raise

        with self._lock:
            self._inflight.pop(key, None)
            if flight.seq >= self._entry_seq:
                self._entry = (key, scan)
                self._entry_seq = flight.seq
        flight.scan = scan
        flight.done.set()
        return scan


def _check_cancelled(cancel_event):
    if cancel_event is not None and cancel_event.is_set():
        raise SearchCancelledError("Search cancelled")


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
    any_angle=False,
    proposal_cache=None,
    cancel_event=None,
):
    _check_cancelled(cancel_event)
    start = perf_counter()
    try_pair = adaptive and screen == 4
    if try_pair or rank:
        screen = ranking.POOL
    scan = None
    if try_pair and proposal_cache is not None and not (quarter_turns or any_angle):
        scan = proposal_cache.get(board, reference)
        ink, ref, candidates, count = scan.contours
    else:
        ink, ref, candidates, count = shortlist(
            board,
            reference,
            limit=screen,
            quarter_turns=quarter_turns,
            any_angle=any_angle,
            return_angles=any_angle,
        )
    _check_cancelled(cancel_event)
    probe = []
    probe_ms = 0.0
    if try_pair and len(candidates) >= 2:
        # The descriptors have unit length. Squared distance is 2 * (1 - NCC).
        first, second = candidates[0][0], candidates[1][0]
        if 1 - first < 0.5 * (1 - second):
            _, pair = proposals(
                board, ink, ref, candidates[:2], 2, quarter_turns, any_angle=any_angle
            )
            _check_cancelled(cancel_event)
            then = perf_counter()
            pair_result = ranking.search(
                client, ref, patches_for([ink], pair), pair, board.shape, None,
                fit=fit, tile=tile, probe_pair=True,
            )
            if pair_result is not None:
                probe_ms = (perf_counter() - then) * 1000
                probe = pair_result["screen"]
                if probe[0]["score"] >= 0.75 and probe[1]["score"] <= 0.25:
                    return {
                        **pair_result,
                        "mode": "rank",
                        "decision": "clear_pair",
                        "proposals": count,
                        "candidates": pair,
                        "local_ms": round((then - start) * 1000, 1),
                        "presence": probe[0]["score"],
                    }
    primary_windows = None
    _check_cancelled(cancel_event)
    if scan is not None:
        primary_windows, reused = scan.primary_windows()
    _check_cancelled(cancel_event)
    layers, items = proposals(
        board, ink, ref, candidates, screen, quarter_turns, any_angle=any_angle,
        primary_windows=primary_windows,
    )
    _check_cancelled(cancel_event)
    result = {
        "mode": "hybrid" if client else "offline",
        "proposals": count,
        "candidates": items,
        "local_ms": round((perf_counter() - start) * 1000 - probe_ms, 1),
        "waves": int(bool(probe)),
        "status": "no_candidates",
        "box_xywh": None,
    }
    if primary_windows is not None:
        result["window_cache_hit"] = reused
    if probe:
        result["initial_pair"] = probe
    if rank or adaptive:
        result["mode"] = "rank"
        if items:
            _check_cancelled(cancel_event)
            patches = patches_for(layers, items)
            _check_cancelled(cancel_event)
            ranked = ranking.search(
                client,
                ref,
                patches,
                items,
                board.shape,
                where,
                fit=fit,
                tile=tile,
                board=board,
            )
            ranked["waves"] += result["waves"]
            result.update(ranked)
            if adaptive:
                rows = result["screen"]
                # Auto keeps its negative-screen veto even when one crop is
                # a relative leader. Standalone Rank permits a weak winner.
                if max(row["score"] for row in rows) < ranking.AUTO_MIN_SCORE:
                    result.update(
                        status="uncertain",
                        decision="no_screen_support",
                        box_xywh=None,
                    )
                    result.pop("selected_rank", None)
                elif result["status"] == "found":
                    winner_idx = next(
                        i
                        for i, row in enumerate(rows)
                        if row["rank"] == result["selected_rank"]
                    )
                    winner = rows[winner_idx]
                    if winner["score"] < ranking.AUTO_MIN_SCORE:
                        result.update(
                            status="uncertain",
                            decision="no_winner_support",
                            box_xywh=None,
                        )
                        result.pop("selected_rank", None)
                    else:
                        valid_indices = [
                            i
                            for i, row in enumerate(rows)
                            if row["stroke_distance"] <= ranking.MAX_DISTANCE
                        ]
                        other_valid_scores = [
                            rows[i]["score"]
                            for i in valid_indices
                            if i != winner_idx
                        ]
                        if (
                            len(valid_indices) >= 2
                            and round(winner["score"] - max(other_valid_scores), 9)
                            < ranking.COMPARATIVE_TRIGGER_MARGIN
                        ):
                            _check_cancelled(cancel_event)
                            comp = ranking.comparative_verify(
                                client,
                                tile(ref),
                                [tile(p) for p in patches],
                                valid_indices,
                                screen=rows,
                            )
                            result["waves"] += 1
                            result["comparative"] = comp
                            if comp["accepted"]:
                                chosen = rows[comp["selected_index"]]
                                result.update(
                                    status="found",
                                    decision="verified_comparative",
                                    selected_rank=chosen["rank"],
                                    box_xywh=chosen["box_xywh"],
                                    presence=chosen["score"],
                                )
                            else:
                                result.update(
                                    status="uncertain",
                                    decision="comparative_veto",
                                    box_xywh=None,
                                )
                                result.pop("selected_rank", None)
                        else:
                            result["presence"] = winner["score"]
        return result
    if not items:
        return result
    if not client:
        result.update(status="proposal", box_xywh=candidates[0][1])
        return result
    tiles = make_tiles(layers, items)
    prior = None
    if screen > 4:
        _check_cancelled(cancel_event)
        scores = verify_split(client, ref, tiles)
        ranked = sorted(range(len(items)), key=lambda i: -scores[i])
        top = scores[ranked[0]]
        result.update(
            screen=[{**c, "score": p} for c, p in zip(items, scores, strict=True)],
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
    _check_cancelled(cancel_event)
    calls = judge(client, ref, tiles)
    result["waves"] += 1
    winner, tally, presence = decide(calls, len(tiles))
    # A fixed quadrant in both heads gives two votes per real candidate.
    # A crop cannot rescue a grid without any support beyond that baseline.
    if sum(tally) <= len(calls) or max(tally) <= 2:
        winner = None
    elif presence > 0.5 and max(tally) < 2 * len(calls):
        if prior is None:
            _check_cancelled(cancel_event)
            checks = verify_split(client, ref, tiles)
        else:
            checks = prior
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


def validate_options(
    mode,
    screen,
    quarter_turns,
    *,
    offline,
    where=None,
    find_query=None,
    find_all=False,
    max_matches=64,
    has_reference=True,
    has_find_refs=False,
    any_angle=False,
    compress="none",
):
    if (
        not isinstance(max_matches, int)
        or isinstance(max_matches, bool)
        or not 1 <= max_matches <= 200
    ):
        raise ValueError("--max-matches must be an integer between 1 and 200")
    if find_all and find_query is None:
        raise ValueError("--all requires --find '<target description>'")
    if find_query is not None:
        if not isinstance(find_query, str):
            raise ValueError(
                "--find requires 1 to 12 comma-separated target descriptions of 1 to 256 characters each"
            )
        parsed_queries = parse_find_queries(find_query)
        if not parsed_queries:
            if not has_find_refs:
                raise ValueError(
                    "--find requires 1 to 12 comma-separated target descriptions of 1 to 256 characters each"
                )
        elif (
            len(parsed_queries) > pyramid.MAX_BATCH_CATEGORIES
            or any(len(q) > 256 for q in parsed_queries)
        ):
            raise ValueError(
                "--find requires 1 to 12 comma-separated target descriptions of 1 to 256 characters each"
            )
        if has_reference:
            raise ValueError(
                "Cannot combine a reference image with --find; omit the reference image for reference-free search"
            )
        if offline:
            raise ValueError(
                "--find requires live Jev inference and cannot run with --offline"
            )
        if mode not in ("hybrid", "pure", "find"):
            raise ValueError(
                "--find cannot be combined with --mode auto or --mode rank"
            )
        if where is not None:
            raise ValueError("Cannot combine --find with --where")
        if screen is not None or quarter_turns or any_angle:
            raise ValueError("--find has no local screen or template rotation")
        if compress not in COMPRESS_MODES:
            raise ValueError(f"Choose compress from {COMPRESS_MODES}")
        return 4
    if has_find_refs:
        raise ValueError(
            "--ref requires --find '<target description>' (use --find '' for image-only search)"
        )
    if mode == "find":
        raise ValueError("--mode find requires --find '<target description>'")
    if not has_reference:
        raise ValueError(
            "Provide a reference image path or --find '<target description>'"
        )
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
    if compress not in COMPRESS_MODES:
        raise ValueError(f"Choose compress from {COMPRESS_MODES}")
    if offline and (mode != "hybrid" or screen != 4):
        raise ValueError("Offline mode supports only the default local shortlist")
    if mode == "pure" and (screen != 4 or quarter_turns or any_angle):
        raise ValueError("Pure mode has no local screen or template rotation")
    return screen


def _should_fallback_to_pyramid(board, result):
    """Escalate Auto to pyramid only on empty proposals or bounded <=4K retrieval failure."""
    if result["status"] == "no_candidates":
        return True
    if result["status"] != "uncertain":
        return False
    if result.get("decision") in ("comparative_veto", "ambiguous_rank"):
        return False
    if max(board.shape[:2]) > AUTO_PYRAMID_FALLBACK_MAX_SIDE:
        return False
    screen_rows = result.get("screen")
    if not screen_rows:
        return False
    if any(row["stroke_distance"] <= ranking.MAX_DISTANCE for row in screen_rows):
        return False
    max_corr = max(
        (float(c.get("correlation", 0.0)) for c in result.get("candidates", [])),
        default=0.0,
    )
    return max_corr < AUTO_PYRAMID_FALLBACK_MAX_NCC


def find(
    board,
    reference=None,
    key=None,
    *,
    mode="hybrid",
    screen=None,
    where=None,
    find_query=None,
    find_all=False,
    max_matches=64,
    on_event=None,
    reference_images=None,
    quarter_turns=False,
    any_angle=False,
    compress="none",
    proposal_cache=None,
    cancel_event=None,
):
    _check_cancelled(cancel_event)
    # Keep the validated list for search, including when the caller passed a generator.
    reference_images = pyramid._extract_valid_reference_arrays(reference_images)
    screen = validate_options(
        mode,
        screen,
        quarter_turns,
        offline=not key,
        where=where,
        find_query=find_query,
        find_all=find_all,
        max_matches=max_matches,
        has_reference=reference is not None,
        has_find_refs=bool(reference_images),
        any_angle=any_angle,
        compress=compress,
    )
    effective_mode = "find" if find_query is not None else mode
    start = perf_counter()
    if key:
        client = (
            Jev(key, compress=compress, cancel_event=cancel_event)
            if cancel_event is not None
            else Jev(key, compress=compress)
        )
    else:
        client = None
    try:
        _check_cancelled(cancel_event)
        if effective_mode == "find":
            sq_kwargs = {
                "find_all": find_all,
                "max_matches": max_matches,
                "on_event": on_event,
                "reference_images": reference_images,
            }
            if cancel_event is not None:
                sq_kwargs["cancel_event"] = cancel_event
            result = pyramid.search_query(
                client,
                board,
                find_query.strip(),
                **sq_kwargs,
            )
        elif effective_mode == "pure":
            if cancel_event is not None:
                result = pyramid.search(
                    client, board, reference, cancel_event=cancel_event
                )
            else:
                result = pyramid.search(client, board, reference)
        else:
            result = hybrid(
                board,
                reference,
                client,
                screen,
                quarter_turns,
                adaptive=effective_mode == "auto",
                rank=effective_mode == "rank",
                where=where,
                any_angle=any_angle,
                proposal_cache=proposal_cache,
                cancel_event=cancel_event,
            )
            _check_cancelled(cancel_event)
            # Escalate Auto to independent tile search when local proposals are
            # empty (`no_candidates`), or when retrieval completely failed on a
            # <=4K board (`uncertain`, 0/12 stroke passes, max local NCC < 0.72);
            # never escalate `uncertain` results on lookalike vetoes or >4K boards.
            if effective_mode == "auto" and _should_fallback_to_pyramid(board, result):
                _check_cancelled(cancel_event)
                first = result
                if cancel_event is not None:
                    result = pyramid.search(
                        client, board, reference, cancel_event=cancel_event
                    )
                else:
                    result = pyramid.search(client, board, reference)
                result["fallback_from"] = first
                result["waves"] += first["waves"]
        if client:
            result.update(
                model=MODEL,
                metrics=dict(**client.metrics(), waves=result.pop("waves")),
            )
    finally:
        if client is not None:
            client.close()
    result.update(
        requested_mode=effective_mode,
        size_wh=list(board.shape[1::-1]),
        board_sha256=compute_board_sha256(board),
        search_ms=round((perf_counter() - start) * 1000, 1),
    )
    if result["box_xywh"] is not None:
        x, y, w, h = result["box_xywh"]
        result["center_xy"] = [x + w // 2, y + h // 2]
    return result


def find_anything(
    board,
    query,
    key,
    *,
    compress="none",
    find_all=False,
    max_matches=64,
    on_event=None,
    reference_images=None,
    cancel_event=None,
):
    """Plain-English and/or reference-image visual search via Jev 1.16."""
    return find(
        board,
        None,
        key,
        mode="find",
        find_query="" if query is None else query,
        find_all=find_all,
        max_matches=max_matches,
        on_event=on_event,
        reference_images=reference_images,
        compress=compress,
        cancel_event=cancel_event,
    )


def read_key(path):
    value = (
        os.getenv("TYPESAFE_API_KEY")
        or Path(path).read_text(encoding="utf-8-sig").strip()
    )
    if not value:
        raise ValueError("Missing TypeSafe key. Use --offline for local proposals.")
    return value


def save_result(out, board, result, *, html=None):
    out = Path(out)
    if out.exists() and not out.is_dir():
        raise ValueError(f"Output path exists and is not a directory: {out}")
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
    matches = result.get("matches")
    categories = result.get("categories")
    is_multi_cat = isinstance(categories, list) and len(categories) >= 2
    if isinstance(matches, list) and (len(matches) > 1 or is_multi_cat):
        bh, bw = marked.shape[:2]
        for idx, match in enumerate(matches, start=1):
            mx, my, mw, mh = match["box_xywh"]
            cat_idx = int(match.get("category_index") or 0)
            color = (
                CATEGORY_PALETTE_BGR[cat_idx % len(CATEGORY_PALETTE_BGR)]
                if is_multi_cat
                else (0, 255, 210)
            )
            x1, y1 = min(bw - 1, mx + mw), min(bh - 1, my + mh)
            cv.rectangle(marked, (mx, my), (x1, y1), (0, 0, 0), 5, cv.LINE_AA)
            cv.rectangle(marked, (mx, my), (x1, y1), color, 2, cv.LINE_AA)
            if is_multi_cat:
                cat_rank = int(match.get("category_rank") or idx)
                label = f"C{cat_idx + 1} #{cat_rank}"
            else:
                label = f"#{idx}"
            (tw, th), baseline = cv.getTextSize(
                label, cv.FONT_HERSHEY_SIMPLEX, 0.55, 2
            )
            lx = max(2, min(bw - tw - 10, mx))
            ly = my - 4 if my - th - baseline - 8 >= 0 else min(bh - 4, my + th + 6)
            cv.rectangle(
                marked,
                (lx - 2, max(0, ly - th - 4)),
                (min(bw - 1, lx + tw + 6), min(bh - 1, ly + baseline + 2)),
                (14, 18, 19),
                -1,
            )
            cv.putText(
                marked,
                label,
                (lx + 2, ly - 1),
                cv.FONT_HERSHEY_SIMPLEX,
                0.55,
                color if is_multi_cat else (191, 239, 121),
                2,
                cv.LINE_AA,
            )
        if is_multi_cat:
            lines = []
            max_tw = 0
            for cat in categories:
                ci = int(cat.get("index", len(lines)))
                q_txt = str(cat.get("query", ""))
                short_q = q_txt if len(q_txt) <= 28 else q_txt[:25] + "..."
                text = f"C{ci + 1} {short_q}: {int(cat.get('count', 0))}"
                (ltw, _), _ = cv.getTextSize(text, cv.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                max_tw = max(max_tw, ltw)
                lines.append((ci, text))
            pad_y, row_h = 8, 22
            box_w = min(bw - 16, max_tw + 38)
            box_h = min(bh - 16, pad_y * 2 + row_h * len(lines))
            overlay = marked.copy()
            cv.rectangle(overlay, (8, 8), (8 + box_w, 8 + box_h), (14, 18, 19), -1)
            cv.addWeighted(overlay, 0.82, marked, 0.18, 0, marked)
            cv.rectangle(marked, (8, 8), (8 + box_w, 8 + box_h), (70, 84, 84), 1)
            for row_i, (ci, text) in enumerate(lines):
                cy_row = 8 + pad_y + row_i * row_h + 14
                if cy_row > bh - 8:
                    break
                swatch = CATEGORY_PALETTE_BGR[ci % len(CATEGORY_PALETTE_BGR)]
                cv.rectangle(
                    marked,
                    (16, cy_row - 10),
                    (26, cy_row),
                    swatch,
                    -1,
                )
                cv.putText(
                    marked,
                    text,
                    (34, cy_row),
                    cv.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (244, 242, 232),
                    1,
                    cv.LINE_AA,
                )
    else:
        radius = max(1, int(np.hypot(w, h) * 0.7))
        for color, thickness in [((0, 0, 0), 6), ((0, 255, 210), 3)]:
            cv.circle(marked, (cx, cy), radius, color, thickness, cv.LINE_AA)
    radius = max(1, int(np.hypot(w, h) * 0.7))
    zoom = board[max(0, cy - radius) : cy + radius, max(0, cx - radius) : cx + radius]
    scale = 8 if max(zoom.shape[:2]) <= 96 else max(1, min(8, 768 // max(1, max(zoom.shape[:2]))))
    zoom = cv.resize(zoom, None, fx=scale, fy=scale, interpolation=cv.INTER_NEAREST)
    for name, image in [("marked.jpg", marked), ("crop.png", zoom)]:
        if not cv.imwrite(str(out / name), image):
            raise OSError(f"Couldn't save {name}")


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("board", type=Path)
    parser.add_argument(
        "reference",
        nargs="?",
        type=Path,
        default=None,
        help="Reference target image (omit when using --find)",
    )
    parser.add_argument(
        "--find",
        dest="find_query",
        help=(
            "Plain-English target description (or comma-separated categories "
            "for batched multi-category search; pass '' with --ref for image-only search), "
            "e.g. 'octopus, people wearing red and white stripes'"
        ),
    )
    parser.add_argument(
        "--ref",
        action="append",
        type=Path,
        default=None,
        help=(
            "Optional reference image path to guide --find (repeatable, up to 6; "
            "pass --find '' for image-only search)"
        ),
    )
    parser.add_argument(
        "--all",
        dest="find_all",
        action="store_true",
        help=(
            "Find ALL matching instances using multi-instance detection and masked "
            "Inhibition-of-Return (requires --find)"
        ),
    )
    parser.add_argument(
        "--max-matches",
        type=int,
        default=64,
        help="Maximum verified matches to return with --find --all (1 to 200; default 64)",
    )
    parser.add_argument(
        "--mode",
        choices=("hybrid", "pure", "auto", "rank", "find"),
        default="hybrid",
        help="Balanced grids, Jev-only search, adaptive Rank verification, single-request ranking, or reference-free --find",
    )
    parser.add_argument(
        "--where",
        help=(
            "Visual-context or spatial filter sent to Jev with --mode rank, "
            "e.g. 'inside the dark verified card' or 'left half'"
        ),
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
        "--any-angle",
        action="store_true",
        help="Allow arbitrary 0..360 degree rotations with canonical crop de-rotation",
    )
    parser.add_argument(
        "--compress",
        choices=COMPRESS_MODES,
        default="none",
        help="HTTP Content-Encoding for Jev requests (none, auto, zstd, gzip)",
    )
    parser.add_argument(
        "--offline", action="store_true", help="Return only the top local proposal"
    )
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument(
        "--json",
        type=Path,
        help="Also write the full result JSON directly to this file path",
    )
    parser.add_argument(
        "--replay", action="store_true", help="Also write a self-contained replay.html"
    )
    parser.add_argument("--key-file", type=Path, default=Path("typesafeAPI_key.txt"))
    return parser


def main(argv=None):
    # Cap OpenCV thread pool at 8 to avoid 32-thread oversubscription on small
    # masks while keeping full 8K CV_32S CCL and template matching fast.
    cv.setNumThreads(min(8, os.cpu_count() or 4))
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        validate_options(
            args.mode,
            args.screen,
            args.quarter_turns,
            offline=args.offline,
            where=args.where,
            find_query=args.find_query,
            find_all=args.find_all,
            max_matches=args.max_matches,
            has_reference=args.reference is not None,
            has_find_refs=bool(args.ref),
            any_angle=args.any_angle,
            compress=args.compress,
        )
        key = None if args.offline else read_key(args.key_file)
        board = read_image(args.board)
        ref_image = read_image(args.reference) if args.reference is not None else None
        find_refs = (
            [read_image(p) for p in args.ref[: pyramid.MAX_REFERENCE_IMAGES]]
            if args.ref
            else None
        )
        result = find(
            board,
            ref_image,
            key,
            quarter_turns=args.quarter_turns,
            any_angle=args.any_angle,
            mode=args.mode,
            screen=args.screen,
            where=args.where,
            find_query=args.find_query,
            find_all=args.find_all,
            max_matches=args.max_matches,
            reference_images=find_refs,
            compress=args.compress,
        )
        html = None
        if args.replay:
            from jev_finder.replay import render

            html = render(args.board, args.reference, result)
        save_result(args.out, board, result, html=html)
        if args.json is not None:
            if args.json.exists() and args.json.is_dir():
                raise ValueError(f"JSON output path is a directory: {args.json}")
            args.json.parent.mkdir(parents=True, exist_ok=True)
            args.json.write_text(
                json.dumps(result, indent=2) + "\n", encoding="utf-8"
            )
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
                        "refinements",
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
