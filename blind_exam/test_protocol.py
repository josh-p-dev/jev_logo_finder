"""Offline checks. Run from this directory. No repository or API key needed."""

import json
import tempfile
import unittest
from collections import Counter
from hashlib import sha256
from pathlib import Path
from unittest.mock import Mock

from predict import predict, read, run
from score import outcome, score

HERE = Path(__file__).resolve().parent
ROOT = HERE / "round1"
HAS_ROUND1 = (
    (ROOT / "inputs" / "questions.json").is_file() and (ROOT / "KEY.json").is_file()
)
HAS_ROUND1_LOGS = (
    HAS_ROUND1
    and (HERE / "local.jsonl").is_file()
    and (HERE / "wide.jsonl").is_file()
)
SKIP_ROUND1_MSG = (
    "round1/ inputs not present; download Jev-Blind-Test.zip from release blind-exam-v1"
)
SKIP_LOGS_MSG = (
    "round1/ and local.jsonl/wide.jsonl missing; get Jev-Blind-Test.zip from blind-exam-v1"
)
EXPECTED_PROTOCOL_FILES = frozenset(
    {
        "control.py",
        "deal.py",
        "frozen.json",
        "orchard.py",
        "predict.py",
        "radial.py",
        "score.py",
        "viewer.py",
    }
)


class ProtocolTests(unittest.TestCase):
    def test_protocol_sha256_digests(self):
        manifest = HERE / "protocol.sha256"
        lines = [
            line.strip()
            for line in manifest.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertGreater(len(lines), 0)
        seen = set()
        for line in lines:
            parts = line.split()
            self.assertEqual(len(parts), 2, f"Malformed digest line: {line!r}")
            expected, name = parts
            self.assertEqual(len(expected), 64)
            self.assertTrue(all(c in "0123456789abcdef" for c in expected))
            self.assertEqual(
                Path(name).name, name, f"Non-local path in protocol.sha256: {name!r}"
            )
            self.assertNotIn(name, seen, f"Duplicate entry in protocol.sha256: {name}")
            seen.add(name)
            target = (HERE / name).resolve()
            self.assertTrue(
                target.is_relative_to(HERE),
                f"Path escapes blind_exam/: {name!r}",
            )
            self.assertTrue(target.is_file(), f"Missing committed file: {name}")
            actual = sha256(target.read_bytes()).hexdigest()
            self.assertEqual(actual, expected, f"SHA-256 mismatch for {name}")
        self.assertEqual(seen, EXPECTED_PROTOCOL_FILES)

    @unittest.skipUnless(HAS_ROUND1, SKIP_ROUND1_MSG)
    def test_each_reference_changes_status_each_board_changes_target(self):
        groups = {}
        for q in json.loads((ROOT / "inputs/questions.json").read_bytes()):
            self.assertEqual(set(q), {"id", "board", "reference"})
            self.assertEqual(
                sha256((q["board"] + q["reference"]).encode()).hexdigest(), q["id"]
            )
            for kind in ("board", "reference"):
                read(ROOT / "inputs", q[kind])
            groups[q["id"]] = q
        answers = json.loads((ROOT / "KEY.json").read_bytes())["answers"]
        self.assertEqual(answers.keys(), groups.keys())
        for kind in ("board", "reference"):
            counts = Counter()
            for i, item in answers.items():
                counts[
                    item["family"], item["group"], groups[i][kind], item["truth"] is None
                ] += 1
            self.assertEqual(len(counts), 96)
            for (*_, absent), count in counts.items():
                self.assertEqual(count, 1 if absent else 2)

    def test_absent_is_not_an_exception(self):
        self.assertEqual(
            outcome(None, {"status": "error", "prediction": None}), "error"
        )
        with self.assertRaises(ValueError):
            outcome(None, {"status": "found", "prediction": None})
        self.assertEqual(
            outcome(None, {"status": "uncertain", "prediction": None}),
            "correct_rejection",
        )
        self.assertEqual(
            outcome([0, 0, 10, 10], {"status": "found", "prediction": [0, 0, 5, 10]}),
            "hit",
        )
        self.assertEqual(
            outcome([0, 0, 10, 10], {"status": "found", "prediction": [0, 0, 4, 10]}),
            "wrong_location",
        )

    @unittest.skipUnless(HAS_ROUND1_LOGS, SKIP_LOGS_MSG)
    def test_published_totals(self):
        for method in ["local", "wide"]:
            _, rows, totals = score(ROOT, HERE / (method + ".jsonl"))
            self.assertEqual(
                totals, json.loads((HERE / (method + "-summary.json")).read_bytes())
            )
            self.assertEqual(len(rows), 144)

    @unittest.skipUnless(HAS_ROUND1_LOGS, SKIP_LOGS_MSG)
    def test_reject_partial_repeat_and_changed_binding(self):
        lines = (HERE / "local.jsonl").read_text(encoding="utf-8").splitlines()
        bad = json.loads(lines[0])
        bad["threshold"] = 0.01
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "copy.jsonl"
            for changed in (
                lines[:-1],
                lines[:2] + lines[1:],
                [json.dumps(bad)] + lines[1:],
            ):
                p.write_text("\n".join(changed), encoding="utf-8")
                with self.assertRaises((KeyError, ValueError)):
                    score(ROOT, p)

    def test_explicit_opt_in_and_routing(self):
        with self.assertRaises(ValueError):
            run(None, None, None, "jev-screen")
        with self.assertRaises(ValueError):
            run(None, None, None, "local", True)
        finder = Mock()
        finder.find.return_value = {"box_xywh": None, "status": "uncertain"}
        row = predict(finder, "board", "ref", "jev-screen", None, "mock")
        finder.find.assert_called_once_with("board", "ref", key="mock", screen=12)
        self.assertIsNone(row["prediction"])


if __name__ == "__main__":
    unittest.main()
