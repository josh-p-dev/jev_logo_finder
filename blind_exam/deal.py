"""Evaluator only. Keep the key and seed outside the solver's environment."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import secrets

import cv2 as cv
import numpy as np

import orchard
import radial


def sha(data):
    return hashlib.sha256(data).hexdigest()


def save(directory, img):
    good, buf = cv.imencode(".png", img)
    if not good:
        raise ValueError("PNG encoding failed")
    payload = buf.tobytes()
    digest = sha(payload)
    (directory / (digest + ".png")).write_bytes(payload)
    return digest


def deal(directory, groups, seed):
    if groups < 1:
        raise ValueError("Specify a positive number of groups")
    directory.mkdir(parents=True, exist_ok=False)
    public = directory / "inputs"
    public.mkdir()
    rng = random.Random(seed)
    questions = []
    answers = {}
    for name, family in [("Radial", radial), ("Orchard", orchard)]:
        for k in range(groups):
            group = family.generate_group(rng.getrandbits(64))
            if len(group) != 3 or any(sum(g[2][j] is None for g in group) != 1 for j in range(3)):
                raise ValueError("Each reference must be absent exactly once per group")
            for b, (board, refs, boxes) in enumerate(group):
                if len(refs) != 3 or len(boxes) != 3 or boxes.count(None) != 1:
                    raise ValueError("Each board needs two targets and one absent query")
                if any(not np.array_equal(a, c) for a, c in zip(group[0][1], refs)):
                    raise ValueError("References changed between boards")
                board_id = save(public, board)
                for ref, box in zip(refs, boxes, strict=True):
                    ref_id = save(public, ref)
                    qid = sha((board_id + ref_id).encode())
                    if qid in answers:
                        raise ValueError("Repeated board/reference pair")
                    questions.append(dict(id=qid, board=board_id, reference=ref_id))
                    answers[qid] = dict(family=name, group=k, board=board_id, truth=box)
    rng.shuffle(questions)
    manifest = json.dumps(questions, indent=2).encode()
    key = json.dumps(dict(seed=seed, groups=groups, manifest=sha(manifest),
                          answers=answers), indent=2).encode()
    (public / "questions.json").write_bytes(manifest)
    (directory / "KEY.json").write_bytes(key)
    print(f"Questions {len(questions)}\nManifest SHA256 {sha(manifest)}\nKey SHA256 {sha(key)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directory", type=Path)
    ap.add_argument("--groups", type=int, default=8, help="Independent draws per family")
    ap.add_argument("--seed", type=int, help="New random 128-bit seed if omitted")
    args = ap.parse_args()
    deal(args.directory, args.groups, secrets.randbits(128) if args.seed is None else args.seed)
