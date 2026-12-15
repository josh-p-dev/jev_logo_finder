"""Write ordered, label-free predictions for a blind exam. Paid runs require --live."""

import argparse
import json
import platform
import re
import sys
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np
import PIL
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from jev_finder import finder

SOURCES = (
    "finder.py",
    "jev_finder/finder.py",
    "jev_finder/fast_cv.py",
    "jev_finder/imaging.py",
    "jev_finder/jev.py",
    "jev_finder/pyramid.py",
    "jev_finder/windows.py",
    "jev_finder/ranking.py",
    "scripts/blind_predict.py",
)
# Frozen in the blind-exam-v1 control on the 28 development cases.
WIDE_THRESHOLD = 0.9653371274471283


def source_hashes():
    hashes = {}
    for name in SOURCES:
        path = ROOT / name
        mod_name = ".".join(Path(name).with_suffix("").parts)
        module = sys.modules.get(mod_name)
        if module and getattr(module, "__file__", None) and Path(module.__file__).resolve() != path:
            raise ValueError(f"Unexpected source for {name}")
        hashes[name] = sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    return hashes


def decode(blob):
    image = cv.imdecode(np.frombuffer(blob, np.uint8), cv.IMREAD_COLOR)
    if image is None:
        raise ValueError("Invalid PNG")
    return image


def preflight(inputs):
    """Check every question and image before inference. Reuse only verified bytes."""
    root = inputs.resolve(strict=True)

    def read(name):
        path = root / name
        if path.resolve(strict=True).parent != root or not path.is_file():
            raise ValueError("Expected a regular file in the input directory")
        return path.read_bytes()

    raw = read("questions.json")
    questions = json.loads(raw)
    if not isinstance(questions, list) or not questions:
        raise ValueError("Expected a nonempty question list")
    seen, images = set(), {}
    for q in questions:
        if not isinstance(q, dict) or q.keys() != {"id", "board", "reference"}:
            raise ValueError("Unexpected question fields")
        for name in (q["board"], q["reference"]):
            if not isinstance(name, str) or not re.fullmatch("[a-f0-9]{64}", name):
                raise ValueError("Expected a SHA256 asset ID")
            if name not in images:
                blob = read(name + ".png")
                if sha256(blob).hexdigest() != name or not blob.startswith(
                    b"\x89PNG\r\n\x1a\n"
                ):
                    raise ValueError("Changed or invalid PNG")
                decode(blob)
                images[name] = blob
        identity = sha256((q["board"] + q["reference"]).encode()).hexdigest()
        if q["id"] != identity or identity in seen:
            raise ValueError("Inconsistent or repeated question")
        seen.add(identity)
    return sha256(raw).hexdigest(), questions, images


def wide(board, ref):
    ink, template, candidates, _ = finder.shortlist(board, ref, limit=12)
    _, pool = finder.proposals(board, ink, template, candidates, 12, False)
    ranked = sorted(pool, key=lambda c: -float(c["correlation"]))
    boxes = [c["box_xywh"] for c in ranked]
    score = float(ranked[0]["correlation"]) if ranked else -1.0
    top = boxes[0] if boxes else None
    prediction = top if score >= WIDE_THRESHOLD else None
    return {
        "pool": boxes,
        "score": score,
        "top": top,
        "prediction": prediction,
        "status": "found" if prediction else "abstain",
    }


def rank(board, ref, key):
    trace = finder.find(board, ref, key=key, mode="rank")
    status, box = trace["status"], trace["box_xywh"]
    if status not in ("found", "uncertain", "no_candidates") or (status == "found") != (
        box is not None
    ):
        raise ValueError("Inconsistent Jev decision")
    return {"status": status, "prediction": box, "trace": trace}


def run(inputs, output, method, *, live=False, key_file=None):
    if (method, live) not in (("wide", False), ("jev-rank", True)):
        raise ValueError("Only jev-rank requires and accepts --live")
    manifest, questions, images = preflight(inputs)
    meta = {
        "method": method,
        "threshold": None if live else WIDE_THRESHOLD,
        "manifest": manifest,
        "solver": source_hashes(),
        "python": platform.python_version(),
        "opencv": cv.__version__,
        "numpy": np.__version__,
        "pillow": PIL.__version__,
        "requests": requests.__version__,
    }
    cv.setNumThreads(1)
    with output.open("x", encoding="utf-8", newline="\n") as out:
        print(json.dumps(meta), file=out, flush=True)
        key = (
            finder.read_key(key_file or ROOT / "typesafeAPI_key.txt") if live else None
        )
        for q in questions:
            board, ref = decode(images[q["board"]]), decode(images[q["reference"]])
            start = perf_counter()
            try:
                row = rank(board, ref, key) if live else wide(board, ref)
                row.update(id=q["id"], ms=round(1000 * (perf_counter() - start), 3))
                line = json.dumps(row, allow_nan=False)
            except Exception as exc:  # noqa: BLE001 - expose only the error class in the public log
                failure = {
                    "id": q["id"],
                    "status": "error",
                    "prediction": None,
                    "error": type(exc).__name__,
                    "ms": round(1000 * (perf_counter() - start), 3),
                }
                print(json.dumps(failure), file=out, flush=True)
                raise RuntimeError(
                    "Incomplete predictions. Preserve the partial log."
                ) from None
            print(line, file=out, flush=True)
    print(
        method,
        len(questions),
        "predictions SHA256",
        sha256(output.read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--method", required=True, choices=("wide", "jev-rank"))
    parser.add_argument(
        "--live", action="store_true", help="Send images to TypeSafe for paid inference"
    )
    parser.add_argument("--key-file", type=Path)
    args = parser.parse_args()
    try:
        run(
            args.inputs,
            args.output,
            args.method,
            live=args.live,
            key_file=args.key_file,
        )
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Prediction failed. {error}\n")
