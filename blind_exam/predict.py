"""Run frozen local controls, or explicitly request a paid Jev evaluation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import time

import cv2 as cv
import numpy as np

from control import engine, measure, source_hashes

FROZEN = Path(__file__).with_name("frozen.json")


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def read(directory, name):
    if len(name) != 64 or any(c not in "0123456789abcdef" for c in name):
        raise ValueError("Expected a SHA256 asset ID")
    blob = (directory / (name + ".png")).read_bytes()
    if digest(blob) != name:
        raise ValueError("An input changed")
    image = cv.imdecode(np.frombuffer(blob, np.uint8), cv.IMREAD_COLOR)
    if image is None:
        raise ValueError("Invalid PNG")
    return image


def predict(finder, board, ref, method, threshold, key):
    if method in ("local", "wide"):
        record = measure(finder, board, ref, method)
        box = record["top"] if record["score"] >= threshold else None
        return dict(**record, prediction=box, status="found" if box else "abstain")
    options = dict(mode="auto") if method == "jev-auto" else dict(screen=12)
    trace = finder.find(board, ref, key=key, **options)
    if trace["status"] not in ("found", "uncertain", "no_candidates"):
        raise ValueError("Unexpected finder status")
    if (trace["status"] == "found") != (trace["box_xywh"] is not None):
        raise ValueError("Inconsistent finder status")
    return dict(prediction=trace["box_xywh"], status=trace["status"], trace=trace)


def run(repo, inputs, path, method, live=False):
    if method.startswith("jev-") != live:
        raise ValueError("Jev routes require --live and may incur costs. Local routes run offline.")
    key = os.environ.get("TYPESAFE_API_KEY") if live else None
    if live and not key:
        raise ValueError("Live evaluation requires TYPESAFE_API_KEY")
    frozen = json.loads(FROZEN.read_bytes())
    if source_hashes(repo) != frozen["sources"]:
        raise ValueError("Solver differs from frozen.json. Use the pinned source for this round.")
    finder = engine(repo)
    threshold = frozen["methods"].get(method, {}).get("threshold")
    manifest = (inputs / "questions.json").read_bytes()
    queries = json.loads(manifest)
    ids = set()
    for q in queries:
        if q["id"] in ids or q["id"] != digest((q["board"] + q["reference"]).encode()):
            raise ValueError("Inconsistent or repeated question")
        ids.add(q["id"])
        read(inputs, q["board"])
        read(inputs, q["reference"])
    meta = dict(method=method, threshold=threshold, manifest=digest(manifest),
                solver=frozen["sources"], control=digest(FROZEN.read_bytes()),
                python=platform.python_version(), opencv=cv.__version__, numpy=np.__version__)
    with path.open("x", encoding="utf8") as out:
        print(json.dumps(meta), file=out, flush=True)
        for q in queries:
            board, ref = read(inputs, q["board"]), read(inputs, q["reference"])
            start = time.perf_counter()
            try:
                row = predict(finder, board, ref, method, threshold, key)
            except Exception as exc:
                # Keep a failure distinct from absence. No retrying a bad result.
                row = {"status": "error", "error": type(exc).__name__, "prediction": None}
            row.update(id=q["id"], ms=round(1000 * (time.perf_counter() - start), 3))
            print(json.dumps(row, allow_nan=False), file=out, flush=True)
            if row["status"] == "error" and live:
                raise RuntimeError("Live run incomplete. Keep the partial file and disclose the error.")
    print(method, len(queries), "predictions SHA256", digest(path.read_bytes()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("repo", type=Path)
    ap.add_argument("inputs", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--method", default="local", choices=["local", "wide", "jev-screen", "jev-auto"])
    ap.add_argument("--live", action="store_true", help="Send images to TypeSafe. Costs may apply.")
    args = ap.parse_args()
    run(args.repo, args.inputs, args.output, args.method, args.live)
