"""Replay the contest's recorded grid votes at finder.decide, with and without presence."""
from copy import deepcopy
import json
import sys
from pathlib import Path

from control import engine, source_hashes


def replay(repo):
    if source_hashes(repo) != json.loads(Path(__file__).with_name("frozen.json").read_bytes())["sources"]:
        raise ValueError("Use the pinned solver")
    finder = engine(repo)
    for label in ("run", "absent"):
        record = json.loads((repo / "example" / (label + ".json")).read_bytes())
        calls = record["calls"]
        real, votes, presence = finder.decide(calls, len(record["candidates"]))
        forced = deepcopy(calls)
        for call in forced:
            call["answers"]["present"]["noul"] = 1.
        no_veto, same, _ = finder.decide(forced, len(record["candidates"]))
        if votes != same or votes != record["votes"]:
            raise ValueError("Inconsistent recorded votes")
        print(label, "votes", votes, "presence", presence, "winner", real, "forced present", no_veto)


if __name__ == "__main__":
    replay(Path(sys.argv[1]))
