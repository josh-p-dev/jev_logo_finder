"""Compare paired decisions, including corrections and regressions."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from score import score


def compare(root, first, second):
    a, x, _ = score(root, first)
    b, y, _ = score(root, second)
    if a["manifest"] != b["manifest"]:
        raise ValueError("Inputs differ")
    changes, boards = Counter(), defaultdict(lambda:[True,True])
    same = {a["method"], b["method"]} == {"wide","jev-screen"}
    matches = 0
    correct = {"hit", "correct_rejection"}
    for r, s in zip(x, y, strict=True):
        if r["id"] != s["id"]:
            raise ValueError("Different questions")
        if same:
            local, live = (r,s) if a["method"] == "wide" else (s,r)
            pool = live.get("trace",{}).get("screen",[])
            if not pool or sorted(i["box_xywh"] for i in pool) != sorted(local["pool"]):
                raise ValueError("Cannot establish matching proposals for " + r["id"])
            matches += 1
        changes[r["outcome"] + " -> " + s["outcome"]] += 1
        pair = boards[r["board"]]
        pair[0] &= r["outcome"] in correct
        pair[1] &= s["outcome"] in correct
    names = {(False,False):"both missed", (True,True):"both passed",
             (False,True):"second fixed", (True,False):"second regressed"}
    return {"first":a["method"], "second":b["method"],
            "same_pool_verified_queries":matches if same else None,
            "boards":Counter(names[tuple(pair)] for pair in boards.values()),
            "questions":dict(sorted(changes.items()))}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("round", type=Path)
    ap.add_argument("first", type=Path)
    ap.add_argument("second", type=Path)
    args = ap.parse_args()
    print(json.dumps(compare(args.round,args.first,args.second), indent=2))
