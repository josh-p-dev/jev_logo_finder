"""Exercise evaluation and paid-run controls without contacting Jev."""

import json
import unittest
from hashlib import sha256
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from jev_finder import benchmark


class ScoringTests(unittest.TestCase):
    def test_empty_cases_and_missing_metrics(self):
        with self.assertRaises(ValueError):
            benchmark.summarize([], [])
        result = benchmark.summarize(
            [{"target_bbox": None}],
            [{"box_xywh": None, "search_ms": 1, "metrics": None}],
        )
        self.assertIsNone(result["requests"])

    def test_iou_boundary_and_all_five_outcomes(self):
        target = [0, 0, 10, 10]
        cases = [{"target_bbox": t} for t in [target] * 3 + [None, None]]
        boxes = [[0, 0, 5, 10], [0, 0, 5, 9], None, target, None]
        reports = [
            {"box_xywh": box, "search_ms": i, "mode": "offline"}
            for i, box in enumerate(boxes, 1)
        ]
        result = benchmark.summarize(cases, reports)
        self.assertEqual(result["rows"][0]["iou"], 0.5)
        self.assertEqual(
            [r["outcome"] for r in result["rows"]],
            [
                "hit",
                "wrong_location",
                "abstained_present",
                "false_alarm",
                "correct_rejection",
            ],
        )
        for field, expected in {
            "hits": 1,
            "correct": 2,
            "misses": 2,
            "abstentions": 2,
            "wrong_locations": 1,
            "correct_rejections": 1,
            "false_alarms": 1,
            "p50_ms": 3,
            "p95_ms": 4.8,
            "input_tokens": 0,
            "requests": 0,
        }.items():
            self.assertEqual(result[field], expected, field)
        with self.assertRaises(ValueError):
            benchmark.summarize(cases, reports[:-1])

    def test_missing_usage_leaves_token_total_unknown(self):
        reports = [
            {
                "box_xywh": None,
                "search_ms": 10,
                "metrics": {"requests": 2, "upload_bytes": 120, "input_tokens": tokens},
            }
            for tokens in [50, None]
        ]
        summary = benchmark.summarize([{"target_bbox": None}] * 2, reports)
        self.assertIsNone(summary["input_tokens"])
        self.assertEqual(summary["requests"], 4)
        self.assertEqual(summary["upload_bytes"], 240)


class ManifestTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.case = {"target_bbox": None}
        for name in ("board", "reference"):
            data = name.encode()
            path = self.root / f"{name}.png"
            path.write_bytes(data)
            self.case[name] = path.name
            self.case[name + "_sha256"] = sha256(data).hexdigest()
        self.manifest = self.root / "manifest.json"
        self.manifest.write_text(json.dumps([self.case]), encoding="utf-8")
        self.argv = ["benchmark.py", str(self.manifest), "--out", str(self.root)]

    def test_malformed_ground_truth_rejected_before_evaluation(self):
        for box in [0, [True] * 4, [0, 0, 1, float("nan")], [0, 0, 1, "2"]]:
            with self.subTest(box=box), self.assertRaises(ValueError):
                benchmark.inputs(self.root, [dict(self.case, target_bbox=box)])

    def test_duplicate_pair_is_detected_by_content(self):
        (self.root / "alias.png").write_bytes(b"board")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            benchmark.inputs(self.root, [self.case, self.case | {"board": "alias.png"}])

    def test_paths_are_relative_and_confined(self):
        for bad in ["../board.png", str(self.root / "board.png"), "manifest.json"]:
            with self.subTest(path=bad), self.assertRaises(ValueError):
                benchmark.inputs(self.root, [self.case | {"board": bad}])

    def test_relative_root_and_image_directory(self):
        cases = [
            {
                "board": "HZicDELakAAsa1W.jpg",
                "reference": "typesafeLogo.png",
                "target_bbox": None,
            }
        ]
        pairs = benchmark.inputs(Path("assets"), cases)
        self.assertEqual(pairs[0][0], Path("assets/HZicDELakAAsa1W.jpg").resolve())
        (self.root / "folder.png").mkdir()
        with self.assertRaises(ValueError):
            benchmark.inputs(self.root, [self.case | {"board": "folder.png"}])

    def test_bad_live_flags_are_rejected_before_loading_inputs(self):
        for flags in [
            ["--screen", "17"],
            ["--mode", "pure", "--quarter-turns"],
            ["--mode", "pure", "--screen", "12"],
        ]:
            with (
                patch("sys.argv", self.argv + ["--live", *flags]),
                patch("sys.stderr", new_callable=StringIO),
                patch("jev_finder.benchmark.inputs") as load,
                patch("jev_finder.finder.read_key") as key,
                self.assertRaises(SystemExit),
            ):
                benchmark.main()
            key.assert_not_called()
            load.assert_not_called()

    def test_late_checksum_error_stops_before_first_live_call(self):
        cases = [self.case, self.case | {"reference_sha256": "0" * 64}]
        self.manifest.write_text(json.dumps(cases), encoding="utf-8")
        with (
            patch("sys.argv", self.argv + ["--live"]),
            patch("jev_finder.finder.read_key") as key,
            patch("jev_finder.benchmark.find") as find,
            self.assertRaisesRegex(ValueError, "Checksum"),
        ):
            benchmark.main()
        key.assert_not_called()
        find.assert_not_called()

    def test_manifest_cannot_be_a_planned_output(self):
        for name in ("000.json", "summary.json"):
            alias = self.root / name
            alias.write_bytes(self.manifest.read_bytes())
            with (
                patch("sys.argv", [self.argv[0], str(alias), *self.argv[2:], "--live"]),
                patch("sys.stderr", new_callable=StringIO),
                patch("jev_finder.finder.read_key") as key,
                self.assertRaises(SystemExit),
            ):
                benchmark.main()
            key.assert_not_called()
            self.assertEqual(alias.read_bytes(), self.manifest.read_bytes())

    def test_default_is_offline_and_live_requires_full_flag(self):
        with (
            patch("jev_finder.finder.read_key", return_value="mock") as key,
            patch("jev_finder.benchmark.find") as find,
            patch("jev_finder.benchmark.read_image"),
            patch("jev_finder.benchmark.cv.setNumThreads"),
            patch("sys.stdout", new_callable=StringIO),
            patch("sys.stderr", new_callable=StringIO),
        ):
            find.return_value = {"mode": "offline", "box_xywh": None, "search_ms": 1}
            with patch("sys.argv", self.argv):
                benchmark.main()
            row = json.loads((self.root / "summary.json").read_bytes())["rows"][0]
            self.assertIsNone(row["box_xywh"])
            self.assertEqual(row["search_ms"], 1)
            key.assert_not_called()
            self.assertIsNone(find.call_args.args[2])
            with (
                patch("sys.argv", self.argv + ["--liv"]),
                self.assertRaises(SystemExit),
            ):
                benchmark.main()
            key.assert_not_called()
            find.assert_called_once()
            with patch("sys.argv", self.argv + ["--live"]):
                benchmark.main()
            key.assert_called_once()
            self.assertEqual(find.call_args.args[2], "mock")
