"""Score frozen predictions. Reject partial, mismatched or duplicate submissions."""
import argparse
from base64 import b64encode
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path

from control import PIN


def overlap(a, b):
    if a is None or b is None:
        return 0.
    x,y,w,h = a
    u,v,s,t = b
    area = max(0,min(x+w,u+s)-max(x,u))*max(0,min(y+h,v+t)-max(y,v))
    return area/(w*h+s*t-area)


def outcome(truth, row):
    if row["status"] == "error":
        return "error"
    box = row["prediction"]
    if box is not None and (len(box) != 4 or
        not all(type(p) in (int,float) and math.isfinite(p) for p in box)
        or min(box[:2]) < 0 or min(box[2:]) <= 0):
        raise ValueError("Malformed box")
    if row["status"] not in ("found", "abstain", "uncertain", "no_candidates"):
        raise ValueError("Unknown status")
    if (box is not None) != (row["status"] == "found"):
        raise ValueError("Inconsistent abstention")
    if truth is None:
        return "false_alarm" if box else "correct_rejection"
    if not box:
        return "abstained_present"
    return "hit" if overlap(truth, box) >= .5 else "wrong_location"


def summary(rows):
    totals = Counter(r["outcome"] for r in rows)
    boards = defaultdict(list)
    for row in rows:
        boards[row["board"]].append(row["outcome"] in ("hit","correct_rejection"))
    if not all(len(v) == 3 for v in boards.values()):
        raise ValueError("Incomplete board")
    counts = {k:totals[k] for k in ("hit", "wrong_location", "abstained_present",
                                    "false_alarm", "correct_rejection", "error")}
    counts.update(boards=len(boards), clean_boards=sum(map(all,boards.values())),
                  present=sum(r["truth"] is not None for r in rows),
                  absent=sum(r["truth"] is None for r in rows))
    if all("pool" in r for r in rows):
        counts["present_in_pool"] = sum(any(overlap(r["truth"], b) >= .5 for b in r["pool"]) for r in rows)
        counts["present_ranked_first"] = sum(overlap(r["truth"], r["top"]) >= .5 for r in rows)
    elif all("trace" in r for r in rows):
        for field in ("requests", "input_tokens"):
            vals = [r["trace"]["metrics"].get(field) for r in rows]
            counts[field] = None if None in vals else sum(vals)
    return counts


def score(root, predictions):
    key = json.loads((root/"KEY.json").read_bytes())
    manifest = (root/"inputs/questions.json").read_bytes()
    first, *lines = predictions.read_text().splitlines()
    meta = json.loads(first)
    if key["manifest"] != meta["manifest"] or sha256(manifest).hexdigest() != key["manifest"]:
        raise ValueError("Manifest mismatch")
    fixed = Path(__file__).with_name("frozen.json").read_bytes()
    ctrl = json.loads(fixed)
    if meta["control"] != sha256(fixed).hexdigest() or meta["solver"] != ctrl["sources"]:
        raise ValueError("Frozen source mismatch")
    if meta["threshold"] != ctrl["methods"].get(meta["method"], {}).get("threshold"):
        raise ValueError("Threshold mismatch")
    qs = json.loads(manifest)
    if len(key["answers"]) != len(qs) or not qs:
        raise ValueError("Missing answers")
    rows = []
    for q,line in zip(qs, lines, strict=True):
        r = json.loads(line)
        if q["id"] != r["id"]:
            raise ValueError("Wrong query order or ID")
        label = key["answers"].pop(r["id"])
        if label["board"] != q["board"]:
            raise ValueError("Mismatched board")
        rows.append({**r, **label, "ref":q["reference"], "outcome":outcome(label["truth"],r)})
    by_family = {f:summary([r for r in rows if r["family"]==f])
                 for f in sorted({r["family"] for r in rows})}
    return meta, rows, {"all":summary(rows), **by_family}


def view(root, path, meta, rows):
    from viewer import write_viewer

    def url(identity):
        raw = (root/"inputs"/(identity+".png")).read_bytes()
        if sha256(raw).hexdigest() != identity:
            raise ValueError("Changed image")
        return "data:image/png;base64," + b64encode(raw).decode()

    if meta["method"] != "local" or any(r["status"]=="error" for r in rows):
        raise ValueError("This viewer is designed for completed local runs")
    boards = {}
    for r in rows:
        b = r["board"]
        if b not in boards:
            boards[b] = dict(family=r["family"], image=url(b), cases=[])
        boards[b]["cases"].append(dict(ref=url(r["ref"]),
            **{k:r[k] for k in ("truth","prediction","top","score","outcome")}))
    write_viewer(path, dict(commit=PIN[:7], threshold=meta["threshold"], kind="local",
                            boards=list(boards.values())))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("round", type=Path)
    ap.add_argument("predictions", type=Path)
    ap.add_argument("--html", type=Path)
    args = ap.parse_args()
    meta, rows, totals = score(args.round, args.predictions)
    print(json.dumps(totals, indent=2))
    if args.html:
        view(args.round, args.html, meta, rows)
