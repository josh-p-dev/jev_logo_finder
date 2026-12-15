"""Build local baselines that may abstain. Fit only on the original 28 development cases."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2 as cv

PIN = "48e785b5d5fc7a786387a341ec3ad8f115ece671"
SOURCES = ("finder.py", "imaging.py", "jev.py", "pyramid.py", "windows.py")


def source_hashes(repo):
    return {p: hashlib.sha256((repo / p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for p in SOURCES}


def engine(repo):
    sys.path.insert(0, str(repo.resolve()))
    import finder
    for p in SOURCES:
        if Path(sys.modules[p[:-3]].__file__).resolve() != (repo / p).resolve():
            raise ValueError("Unexpected module path: " + p)
    cv.setNumThreads(1)
    return finder


def measure(finder, board, ref, method):
    """No labels or filenames. Use real candidates and their local similarity scores."""
    ink, template, cands, _ = finder.shortlist(board, ref, limit=12)
    if method == "local":
        ranked = cands
    elif method == "wide":
        _, pool = finder.proposals(board, ink, template, cands, 12, False)
        ranked = sorted(((float(c["correlation"]), c["box_xywh"]) for c in pool),
                        key=lambda p: -p[0])
    else:
        raise ValueError(method)
    if not ranked:
        return {"top": None, "score": -1., "pool": []}
    return {"top": ranked[0][1], "score": ranked[0][0], "pool": [b for _, b in ranked]}


def calibrate(finder, examples, method):
    samples = []
    for board, ref, truth in examples:
        row = measure(finder, board, ref, method)
        good = truth is not None and row["top"] and finder.pyramid.iou(row["top"], truth) >= .5
        samples.append((truth is not None, row["score"], bool(good)))
    pos = sum(r[0] for r in samples)
    neg = len(samples) - pos
    levels = sorted(set(s for _, s, _ in samples))
    cutoffs = [-1.] + [(a+b)/2 for a,b in zip(levels, levels[1:])] + [1.000001]

    def evaluate(cut):
        hits = sum(good and s >= cut for _, s, good in samples)
        rejects = sum(not p and s < cut for p, s, _ in samples)
        # Equivalent to averaging present hit rate and absent rejection rate.
        # Prefer fewer false alarms on a tie, then a larger cutoff.
        return hits*neg + rejects*pos, rejects, cut, hits

    _, rejects, cut, hits = max(map(evaluate, cutoffs))
    return dict(threshold=cut, dev_hits=hits, dev_rejections=rejects, dev_present=pos, dev_absent=neg)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("repo", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    finder = engine(args.repo)
    examples = []
    for suite in ["letters", "loops"]:
        root = args.repo / "results" / suite
        manifest = (args.repo / "benchmarks" / (suite + ".json")).read_bytes()
        for item in json.loads(manifest):
            pair = []
            for field in ["board", "reference"]:
                p = root / item[field]
                if hashlib.sha256(p.read_bytes()).hexdigest() != item[field + "_sha256"]:
                    raise ValueError("Regenerated case differs from original " + str(p))
                pair.append(finder.read_image(p))
            examples.append((*pair, item["target_bbox"]))
    report = {"sources":source_hashes(args.repo), "methods":{}}
    for name in ["local", "wide"]:
        report["methods"][name] = calibrate(finder, examples, name)
        print(name, report["methods"][name], flush=True)
    with args.out.open("x") as out:
        json.dump(report, out, indent=2)
