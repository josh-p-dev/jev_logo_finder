"""Benchmark a manifest in file order. Network access requires --live."""

import argparse
import json
import math
from hashlib import sha256
from pathlib import Path

import cv2 as cv
import numpy as np

from jev_finder.finder import find, read_image, validate_options
from jev_finder.pyramid import iou


def inputs(root, cases):
    """Preflight every path and optional digest before the first paid request."""
    root = root.resolve(strict=True)
    if not isinstance(cases, list) or not cases:
        raise ValueError("Expected a nonempty JSON list")
    pairs = []
    seen = set()
    for case in cases:
        pair, hashes = [], []
        for name in ("board", "reference"):
            relative = Path(case[name])
            if relative.anchor or ".." in relative.parts:
                raise ValueError("Image paths must stay under the manifest directory")
            path = (root / relative).resolve(strict=True)
            if (
                not path.is_relative_to(root)
                or not path.is_file()
                or path.suffix.lower()
                not in {
                    ".png",
                    ".jpg",
                    ".jpeg",
                    ".webp",
                    ".bmp",
                }
            ):
                raise ValueError("Expected a local image under the manifest directory")
            digest = sha256(path.read_bytes()).hexdigest()
            if case.get(name + "_sha256", digest) != digest:
                raise ValueError(f"Checksum mismatch for {relative}")
            pair.append(path)
            hashes.append(digest)
        if tuple(hashes) in seen:
            raise ValueError(f"Duplicate board and reference at index {len(pairs)}")
        seen.add(tuple(hashes))
        target = case["target_bbox"]
        if target is not None and (
            not isinstance(target, list)
            or len(target) != 4
            or not all(type(v) in (int, float) and math.isfinite(v) for v in target)
            or min(target[:2]) < 0
            or min(target[2:]) <= 0
        ):
            raise ValueError("Expected target_bbox as [x, y, width, height] or null")
        pairs.append(pair)
    return pairs


def summarize(cases, reports):
    """Score completed reports in manifest order, without invoking the solver."""
    if not cases:
        raise ValueError("Expected at least one evaluation case")
    rows = []
    for index, (case, result) in enumerate(zip(cases, reports, strict=True)):
        target, box = case["target_bbox"], result["box_xywh"]
        overlap = iou(box, target) if box and target else None
        if target is None:
            outcome = "false_alarm" if box else "correct_rejection"
        elif box is None:
            outcome = "abstained_present"
        else:
            outcome = "hit" if overlap >= 0.5 else "wrong_location"
        rows.append({"index": index, "outcome": outcome, "iou": overlap})

    def total(field):
        counts = [
            (r.get("metrics") or {}).get(
                field, 0 if r.get("mode") == "offline" else None
            )
            for r in reports
        ]
        return None if None in counts else sum(counts)

    outcomes = [row["outcome"] for row in rows]
    hits, rejected = outcomes.count("hit"), outcomes.count("correct_rejection")
    wrong, missed = (
        outcomes.count("wrong_location"),
        outcomes.count("abstained_present"),
    )
    p50, p95 = np.percentile([r["search_ms"] for r in reports], [50, 95])
    return {
        "count": len(rows),
        "correct": hits + rejected,
        "hits": hits,
        "misses": wrong + missed,
        "wrong_locations": wrong,
        "false_alarms": outcomes.count("false_alarm"),
        "correct_rejections": rejected,
        "abstentions": missed + rejected,
        "p50_ms": round(float(p50), 2),
        "p95_ms": round(float(p95), 2),
        "requests": total("requests"),
        "upload_bytes": total("upload_bytes"),
        "input_tokens": total("input_tokens"),
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results/benchmark"))
    parser.add_argument(
        "--mode", choices=["hybrid", "pure", "auto", "rank"], default="hybrid"
    )
    parser.add_argument("--screen", type=int)
    parser.add_argument("--quarter-turns", action="store_true")
    parser.add_argument(
        "--live", action="store_true", help="Send images to Jev for paid inference"
    )
    parser.add_argument("--key-file", type=Path, default=Path("typesafeAPI_key.txt"))
    args = parser.parse_args()
    try:
        args.screen = validate_options(
            args.mode, args.screen, args.quarter_turns, offline=not args.live
        )
    except ValueError as error:
        parser.error(str(error))
    raw = args.manifest.read_bytes()
    cases = json.loads(raw)
    pairs = inputs(args.manifest.resolve().parent, cases)
    outputs = [args.out / "summary.json"] + [
        args.out / f"{i:03d}.json" for i in range(len(pairs))
    ]
    if any(p.exists() and p.samefile(args.manifest) for p in outputs):
        parser.error("Choose a different --out directory to preserve the manifest")
    key = None
    if args.live:
        from jev_finder.finder import read_key

        key = read_key(args.key_file)
    cv.setNumThreads(1)
    args.out.mkdir(exist_ok=True, parents=True)
    options = {
        "mode": args.mode,
        "screen": args.screen,
        "quarter_turns": args.quarter_turns,
    }
    reports = []
    for index, (board, reference) in enumerate(pairs):
        report = find(read_image(board), read_image(reference), key, **options)
        (args.out / f"{index:03d}.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        reports.append(report)
    summary = summarize(cases, reports)
    for row, report in zip(summary["rows"], reports, strict=True):
        row.update(
            box_xywh=report["box_xywh"],
            search_ms=report["search_ms"],
            **(report.get("metrics") or {}),
        )
    summary.update(options, live=args.live, manifest_sha256=sha256(raw).hexdigest())
    (args.out / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}))


if __name__ == "__main__":
    main()
