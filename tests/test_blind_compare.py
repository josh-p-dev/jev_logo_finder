"""Small synthetic deal. No exam data, API calls or secrets."""

import json
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2 as cv
import numpy as np

from scripts import blind_compare as scorer


class BlindComparison(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.inputs = root / "inputs"
        self.inputs.mkdir()
        self.paths = [
            root / p
            for p in ("answers.json", "wide.jsonl", "jev.jsonl", "commitment.txt")
        ]

        def image(value):
            raw = cv.imencode(".png", np.full((12, 24), value, np.uint8))[1].tobytes()
            digest = sha256(raw).hexdigest()
            (self.inputs / (digest + ".png")).write_bytes(raw)
            return digest

        a, b = [0, 0, 10, 10], [12, 0, 10, 10]
        questions, answers = [], {}
        self.wide, self.jev = [], []
        board = image(0)
        for i, truth in enumerate(([0, 0, 5, 10], b, None), 1):
            ref = image(i)
            query = sha256((board + ref).encode()).hexdigest()
            questions.append({"id": query, "board": board, "reference": ref})
            answers[query] = {"family": "test", "board": board, "truth": truth}
            common = {"id": query, "ms": i}
            self.wide.append(
                {
                    **common,
                    "pool": [a, b],
                    "score": 0.99,
                    "top": a,
                    "status": "found",
                    "prediction": a,
                }
            )
            hit = (a, b, None)[i - 1]
            status = "found" if hit else "uncertain"
            screen = [
                {
                    "box_xywh": b,
                    "score": 0.7,
                    "correlation": 0.92,
                    "stroke_distance": 2 if i == 2 else 8,
                    "rank": 2 if i == 1 else 1,
                },
                {
                    "box_xywh": a,
                    "score": 0.8 if i == 1 else 0.7,
                    "correlation": 0.99,
                    "stroke_distance": 4 if i == 1 else 7,
                    "rank": 1 if i == 1 else 2,
                },
            ]
            trace = {
                "model": scorer.MODEL,
                "mode": "rank",
                "requested_mode": "rank",
                "status": status,
                "box_xywh": hit,
                "max_distance": 4,
                "shortlist_size": 3,
                "decision": "verified_rank" if hit else "no_verified_match",
                "selected_rank": 1 if hit else None,
                "screen": screen,
                "metrics": {"requests": 1, "waves": 1, "retries": 0, "input_tokens": 8},
            }
            self.jev.append(
                {**common, "status": status, "prediction": hit, "trace": trace}
            )
        raw = json.dumps(questions).encode()
        (self.inputs / "questions.json").write_bytes(raw)
        digest = sha256(raw).hexdigest()
        labels = json.dumps({"answers": answers, "manifest": digest}).encode()
        self.paths[0].write_bytes(labels)
        self.paths[-1].write_text(
            f"Questions 3\nManifest SHA256 {digest}\nKey SHA256 {sha256(labels).hexdigest()}\n",
            encoding="utf-8",
        )
        self.meta = {
            k: "version" for k in ("python", "numpy", "pillow", "opencv", "requests")
        }
        self.meta.update(manifest=digest, solver={"finder.py": "frozen"})

    def compare(self):
        for path, method, threshold, rows in [
            (self.paths[1], "wide", scorer.runner.WIDE_THRESHOLD, self.wide),
            (self.paths[2], "jev-rank", None, self.jev),
        ]:
            header = {**self.meta, "method": method, "threshold": threshold}
            path.write_text(
                "\n".join(map(json.dumps, [header, *rows])), encoding="utf-8"
            )
        with patch.object(
            scorer.runner, "source_hashes", return_value={"finder.py": "frozen"}
        ):
            return scorer.compare(self.inputs, *self.paths)

    def test_paired_score_and_present_rank_at_iou_boundary(self):
        report = self.compare()
        totals = report["all"]
        self.assertEqual(totals, report["families"]["test"])
        self.assertEqual(totals["boards"]["second fixed"], 1)
        self.assertEqual(totals["wide"]["hit"], 1)
        self.assertEqual(totals["jev_rank"]["clean_boards"], 1)
        self.assertEqual(totals["jev_rank"]["input_tokens"], 24)
        self.assertEqual(totals["jev_rank"]["median_ms"], 2)
        self.assertEqual(totals["questions"]["false_alarm -> correct_rejection"], 1)
        self.assertEqual(totals["noul_ranked_first"], 2)
        self.assertEqual(totals["noul_unique_first_correct"], 1)

    def test_mismatches_are_fatal(self):
        for row, key, value in [
            (self.wide[0], "pool", [self.wide[0]["top"]] * 2),
            (self.jev[0], "id", self.jev[1]["id"]),
            (self.jev[2], "status", "error"),
            (self.jev[2], "status", "unknown"),
            (self.jev[0]["trace"]["screen"][0], "score", float("nan")),
            (self.meta, "solver", {"finder.py": "changed"}),
        ]:
            with (
                self.subTest(field=key),
                patch.dict(row, {key: value}),
                self.assertRaises(ValueError),
            ):
                self.compare()

    def test_geometry_ablations_use_same_cutoff_without_lifting_jev_order(self):
        b, a = self.jev[1]["trace"]["screen"]
        b["score"] = 0.8
        a["stroke_distance"] = 3
        totals = self.compare()["all"]
        self.assertEqual(totals["geometry_only"]["clean_boards"], 1)
        self.assertEqual(totals["local_order_ablation"]["wrong_location"], 1)
        self.assertEqual(totals["local_order_ablation"]["hit"], 1)
        self.assertEqual(totals["local_order_ablation"]["correct_rejection"], 1)
        self.assertNotIn("median_ms", totals["geometry_only"])
        self.jev[0]["trace"]["max_distance"] = 2.0
        with self.assertRaisesRegex(ValueError, "Inconsistent geometric"):
            self.compare()

    def test_rejects_unearned_hit_and_invented_control_score(self):
        trace = self.jev[0]["trace"]
        for record, change, message in [
            (trace["screen"][1], {"stroke_distance": 8}, "does not replay"),
            (
                self.wide[0],
                {"score": 0.1, "prediction": None, "status": "abstain"},
                "wide leader",
            ),
            (trace["screen"][0], {"eligible_score": 0.9}, "location filter"),
        ]:
            with (
                self.subTest(message=message),
                patch.dict(record, change),
                self.assertRaisesRegex(ValueError, message),
            ):
                self.compare()

    def test_verified_correlation_tie_abstains_in_local_ablation(self):
        b, a = self.jev[1]["trace"]["screen"]
        b.update(score=0.8, correlation=0.99)
        a["stroke_distance"] = 3
        row = self.wide[1]
        row["pool"].reverse()
        row["top"] = row["prediction"] = b["box_xywh"]
        totals = self.compare()["all"]
        self.assertEqual(totals["local_order_ablation"]["abstained_present"], 1)
        self.assertEqual(totals["jev_rank"]["hit"], 2)

    def test_empty_pool_scores_as_abstention_with_no_request(self):
        self.wide[2].update(
            pool=[], score=-1, top=None, status="abstain", prediction=None
        )
        row = self.jev[2]
        row["status"] = "no_candidates"
        row["trace"].update(
            status="no_candidates",
            screen=[],
            metrics={"requests": 0, "waves": 0, "retries": 0, "input_tokens": 0},
        )
        totals = self.compare()["all"]
        self.assertEqual(totals["jev_rank"]["requests"], 2)
        self.assertEqual(totals["wide"]["correct_rejection"], 1)

    def test_incomplete_logs_and_tampered_reveal(self):
        self.jev.pop()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            self.compare()
        self.paths[0].write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError, "Commitment"):
            self.compare()
