"""Exercise blind runs using synthetic PNGs, no labels or live credentials."""

import json
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2 as cv
import numpy as np

from scripts import blind_predict as runner


class BlindPredictionTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.output = self.root / "predictions.jsonl"
        self.manifest = self.root / "questions.json"
        images = []
        for radius in [7, 9, 12]:
            pixels = np.zeros((48, 48), np.uint8)
            cv.circle(pixels, (24, 24), radius, 255, 2)
            blob = cv.imencode(".png", pixels)[1].tobytes()
            name = sha256(blob).hexdigest()
            (self.root / f"{name}.png").write_bytes(blob)
            images.append(name)
        self.questions = [
            {
                "id": sha256((images[0] + ref).encode()).hexdigest(),
                "board": images[0],
                "reference": ref,
            }
            for ref in images[1:]
        ]
        self.manifest.write_text(json.dumps(self.questions), encoding="utf-8")

    def records(self):
        return [json.loads(line) for line in self.output.read_bytes().splitlines()]

    def test_wide_is_offline_ordered_and_exclusive(self):
        with (
            patch.object(runner.finder, "read_key") as key,
            patch.object(runner.finder, "find") as find,
        ):
            runner.run(self.root, self.output, "wide")
            with self.assertRaises(FileExistsError):
                runner.run(self.root, self.output, "jev-rank", live=True)
            find.assert_not_called()
            key.assert_not_called()
        meta, *rows = self.records()
        self.assertEqual(
            meta["manifest"], sha256(self.manifest.read_bytes()).hexdigest()
        )
        self.assertEqual(meta["threshold"], runner.WIDE_THRESHOLD)
        self.assertEqual(meta["solver"], runner.source_hashes())
        self.assertEqual([r["id"] for r in rows], [q["id"] for q in self.questions])
        for row in rows:
            self.assertEqual(row["top"], row["pool"][0])
            self.assertEqual(
                row["prediction"],
                row["top"] if row["score"] >= runner.WIDE_THRESHOLD else None,
            )

    def test_preflight_checks_all_inputs_before_paid_work(self):
        original = self.questions[1]
        with patch.object(runner.finder, "read_key") as key:
            for bad in [
                self.questions[0],
                original | {"id": "0" * 64},
                original | {"board": "../board"},
                original | {"truth": None},
            ]:
                self.manifest.write_text(
                    json.dumps([self.questions[0], bad]), encoding="utf-8"
                )
                with self.assertRaises(ValueError):
                    runner.run(self.root, self.output, "jev-rank", live=True)
            self.manifest.write_text(json.dumps(self.questions), encoding="utf-8")
            (self.root / (original["reference"] + ".png")).write_bytes(b"changed")
            with self.assertRaises(ValueError):
                runner.run(self.root, self.output, "jev-rank", live=True)
            key.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_live_is_explicit(self):
        for method, live in [("wide", True), ("jev-rank", False), ("unknown", True)]:
            with self.assertRaises(ValueError):
                runner.run(self.root, self.output, method, live=live)

    def test_rank_passes_only_pixels_and_records_failure_without_retry(self):
        trace = {"box_xywh": None, "status": "uncertain"}
        with (
            patch.object(runner.finder, "read_key", return_value="mock"),
            patch.object(
                runner.finder, "find", side_effect=[trace, ValueError("private detail")]
            ) as find,
            self.assertRaisesRegex(RuntimeError, "Incomplete predictions"),
        ):
            runner.run(self.root, self.output, "jev-rank", live=True)
        self.assertEqual(find.call_count, 2)
        self.assertEqual(find.call_args.kwargs, {"key": "mock", "mode": "rank"})
        self.assertEqual([a.shape for a in find.call_args.args], [(48, 48, 3)] * 2)
        meta, first, last = self.records()
        self.assertIsNone(meta["threshold"])
        self.assertEqual(first["trace"], trace)
        self.assertEqual(last["status"], "error")
        self.assertEqual(last["error"], "ValueError")
        self.assertNotIn("private detail", self.output.read_text(encoding="utf-8"))
