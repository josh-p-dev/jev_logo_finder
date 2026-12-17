"""Verify and score locked wide and Jev logs after the evaluator reveals the labels."""

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import median

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jev_finder import ranking
from jev_finder.jev import MODEL
from jev_finder.pyramid import iou
from scripts import blind_predict as runner

PASS = {"hit", "correct_rejection"}
OUTCOMES = (
    "hit",
    "wrong_location",
    "abstained_present",
    "false_alarm",
    "correct_rejection",
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "Duplicate JSON key")
    return obj


def number(value):
    require(
        type(value) in (float, int) and math.isfinite(value), "Invalid numeric field"
    )
    return value


def box(value):
    require(isinstance(value, list) and len(value) == 4, "Malformed box")
    x, y, w, h = map(number, value)
    require(min(x, y) >= 0 and min(w, h) > 0, "Invalid box extent")
    return value


def outcome(target, row, negative_statuses):
    prediction = row["prediction"]
    require(number(row["ms"]) >= 0, "Negative elapsed time")
    if prediction is None:
        require(
            row["status"] in negative_statuses, "Invalid abstention or failed inference"
        )
    else:
        require(row["status"] == "found", "Inconsistent prediction")
        box(prediction)
    return classify(target, prediction)


def classify(target, prediction):
    if prediction is None:
        return "correct_rejection" if target is None else "abstained_present"
    if target is None:
        return "false_alarm"
    return "hit" if iou(target, prediction) >= 0.5 else "wrong_location"


def paired_row(label, wide, live):
    truth = label["truth"]
    if truth is not None:
        box(truth)
    a = outcome(truth, wide, {"abstain"})
    b = outcome(truth, live, {"uncertain", "no_candidates"})
    trace = live["trace"]
    require(
        trace["mode"] == trace["requested_mode"] == "rank" and trace["model"] == MODEL,
        "Unexpected route or model",
    )
    require(
        trace["status"] == live["status"] and trace["box_xywh"] == live["prediction"],
        "Jev result disagrees with its trace",
    )
    empty = live["status"] == "no_candidates"
    screen = trace.get("screen", []) if empty else trace["screen"]
    pool = [box(item["box_xywh"]) for item in screen]
    corr = [number(p["correlation"]) for p in screen]
    local = sorted(range(len(pool)), key=corr.__getitem__, reverse=True)
    require(
        isinstance(wide["pool"], list)
        and (not pool) == empty
        and len(pool) <= ranking.POOL
        and [pool[i] for i in local] == [box(x) for x in wide["pool"]],
        "Proposal pools differ",
    )
    require(
        wide["top"] == (pool[local[0]] if pool else None)
        and number(wide["score"]) == (corr[local[0]] if pool else -1),
        "Inconsistent wide leader",
    )
    expected = wide["top"] if number(wide["score"]) >= runner.WIDE_THRESHOLD else None
    require(wide["prediction"] == expected, "Inconsistent wide decision")
    scores = [number(item["score"]) for item in screen]
    require(all(0 <= s <= 1 for s in scores), "Invalid Noul score")
    # Stable ordering matches the screen. Report ties separately from unique winners.
    order = sorted(range(len(pool)), key=scores.__getitem__, reverse=True)
    hits = [truth is not None and iou(truth, p) >= 0.5 for p in pool]
    metrics = trace["metrics"]
    for field in ("input_tokens", "requests", "retries"):
        n = metrics[field]
        if n is None and field == "input_tokens":
            continue
        require(type(n) is int and n >= 0, "Invalid usage")
    require(
        metrics["waves"] == int(not empty)
        and metrics["requests"] == (0 if empty else 1 + metrics["retries"]),
        "Expected one screen plus retries",
    )
    row = {
        "board": label["board"],
        "family": label["family"],
        "present": truth is not None,
        "wide": a,
        "jev_rank": b,
        "wide_ms": wide["ms"],
        "jev_rank_ms": live["ms"],
        "in_pool": any(hits),
        "wide_first": bool(pool) and hits[pool.index(wide["top"])],
        "jev_first": bool(pool) and hits[order[0]],
        "tie": bool(pool) and scores.count(max(scores)) > 1,
        "metrics": metrics,
    }
    if empty:
        row.update(geometry_only=b, local_order_ablation=b)
    else:
        require(
            trace.get("max_distance") == ranking.MAX_DISTANCE
            and trace.get("shortlist_size") == ranking.SHORTLIST
            and all("eligible_score" not in p for p in screen),
            "Inconsistent geometric gate or location filter",
        )
        distances = [number(p["stroke_distance"]) for p in screen]
        require(min(distances) >= 0, "Negative distance")
        replay = ranking.decide([p.copy() for p in screen])
        require(
            all(
                replay.get(k) == trace.get(k)
                for k in ("status", "box_xywh", "selected_rank", "decision")
            )
            and replay["screen"] == screen,
            "Recorded rank decision does not replay",
        )
        # Change only the ordering signal. Preserve the shortlist and tie policy.
        control = ranking.decide([dict(p, score=p["correlation"]) for p in screen])
        best = min(range(len(pool)), key=distances.__getitem__)
        row["geometry_only"] = classify(
            truth, pool[best] if distances[best] <= ranking.MAX_DISTANCE else None
        )
        row["local_order_ablation"] = classify(truth, control["box_xywh"])
    return row


def summary(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["board"]].append(r)
    require(
        all(len(g) == 3 and sum(r["present"] for r in g) == 2 for g in groups.values()),
        "Expected two positives and one negative per board",
    )
    present = [r for r in rows if r["present"]]
    changes = Counter()
    names = {
        (True, True): "both passed",
        (False, False): "both missed",
        (False, True): "second fixed",
        (True, False): "second regressed",
    }
    for group in groups.values():
        pair = tuple(all(r[m] in PASS for r in group) for m in ("wide", "jev_rank"))
        changes[names[pair]] += 1
    result = {
        "same_pool_verified_queries": len(rows),
        "present": len(present),
        "absent": len(rows) - len(present),
        "present_in_pool": sum(r["in_pool"] for r in present),
        "boards": changes,
        "questions": Counter(f"{r['wide']} -> {r['jev_rank']}" for r in rows),
        "wide_ranked_first": sum(r["wide_first"] for r in present),
        "noul_ranked_first": sum(r["jev_first"] for r in present),
        "noul_unique_first_correct": sum(
            r["jev_first"] and not r["tie"] for r in present
        ),
        "noul_top_ties_present": sum(r["tie"] for r in present),
    }
    result["max_distance"] = ranking.MAX_DISTANCE
    for method in ("wide", "jev_rank", "geometry_only", "local_order_ablation"):
        counts = Counter(r[method] for r in rows)
        result[method] = {k: counts[k] for k in OUTCOMES}
        result[method].update(
            correct=sum(counts[v] for v in PASS),
            boards=len(groups),
            clean_boards=sum(
                all(r[method] in PASS for r in g) for g in groups.values()
            ),
        )
        if method in ("wide", "jev_rank"):
            result[method]["median_ms"] = median(r[method + "_ms"] for r in rows)
    for k in ("requests", "retries", "input_tokens"):
        values = [r["metrics"][k] for r in rows]
        result["jev_rank"][k] = None if None in values else sum(values)
    return result


def compare(inputs, labels, wide, jev, commitment):
    manifest, questions, _ = runner.preflight(inputs)
    raw = labels.read_bytes()
    key_hash = sha256(raw).hexdigest()
    expected = [
        f"Questions {len(questions)}",
        f"Manifest SHA256 {manifest}",
        f"Key SHA256 {key_hash}",
    ]
    require(
        commitment.read_text(encoding="utf-8-sig").strip().splitlines() == expected,
        "Commitment mismatch",
    )
    key = json.loads(raw, object_pairs_hook=unique)
    answers = key["answers"]
    require(
        key["manifest"] == manifest and len(answers) == len(questions),
        "Mismatched labels",
    )
    solver = runner.source_hashes()
    report = {"manifest": manifest, "key_sha256": key_hash, "solver": solver}
    logs = []
    for path, method, cutoff in (
        (wide, "wide", runner.WIDE_THRESHOLD),
        (jev, "jev-rank", None),
    ):
        blob = path.read_bytes()
        report[method + "_sha256"] = sha256(blob).hexdigest()
        head, *rows = [
            json.loads(line, object_pairs_hook=unique) for line in blob.splitlines()
        ]
        require(
            head["method"] == method and head["threshold"] == cutoff,
            "Incorrect method or cutoff",
        )
        require(
            head["manifest"] == manifest and head["solver"] == solver,
            "Solver or manifest mismatch",
        )
        if "backend" in head:
            backend = head["backend"]
            require(
                isinstance(backend, str) and bool(backend),
                "Invalid backend metadata",
            )
            if backend == "rust":
                digest = head.get("native_lib_sha256")
                require(
                    isinstance(digest, str)
                    and len(digest) == 64
                    and all(c in "0123456789abcdef" for c in digest),
                    "Missing or invalid native_lib_sha256 for rust backend",
                )
                require(
                    isinstance(head.get("nms_f64"), bool),
                    "Missing or invalid nms_f64 for rust backend",
                )
        environment = {
            k: head[k] for k in ("python", "opencv", "numpy", "pillow", "requests")
        }
        for optional_key in ("backend", "native_lib_sha256", "nms_f64"):
            if optional_key in head:
                environment[optional_key] = head[optional_key]
        require(
            report.setdefault("environment", environment) == environment,
            "Environment mismatch",
        )
        require(len(rows) == len(questions), "Incomplete predictions")
        logs.append(rows)
    families = defaultdict(list)
    all_rows = []
    for q, left, right in zip(questions, *logs, strict=True):
        require(q["id"] == left["id"] == right["id"], "Query order or ID mismatch")
        label = answers.pop(q["id"], None)
        require(label and label["board"] == q["board"], "Label mismatch")
        require(isinstance(label["family"], str) and label["family"], "Missing family")
        row = paired_row(label, left, right)
        families[row["family"]].append(row)
        all_rows.append(row)
    report["all"] = summary(all_rows)
    report["families"] = {
        name: summary(rows) for name, rows in sorted(families.items())
    }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for arg in ("inputs", "labels", "wide", "jev"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--commitment", required=True, type=Path)
    try:
        print(
            json.dumps(compare(**vars(parser.parse_args())), indent=2, allow_nan=False)
        )
    except (
        OSError,
        KeyError,
        TypeError,
        AttributeError,
        ValueError,
        OverflowError,
    ) as error:
        parser.exit(1, f"Scoring failed. {error}\n")
