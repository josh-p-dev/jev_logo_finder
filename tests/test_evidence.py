"""Recompute every published score and check the offline replay boundary."""

import json
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from jev_finder import benchmark, finder, replay

ROOT = Path(__file__).resolve().parents[1]
SUITES = ROOT / "scripts" / "benchmarks"


class EvidenceTests(unittest.TestCase):
    def test_replay_rejects_aggregate_and_tolerates_null_fields(self):
        with self.assertRaises(ValueError):
            replay.evidence([])
        data = replay.evidence({"box_xywh": None, "metrics": None, "calls": None})
        self.assertEqual(data["calls"], [])
        self.assertIsNone(data["metrics"]["requests"])

    def test_stale_replay_removed_only_if_unchanged(self):
        report = {"box_xywh": None}
        with TemporaryDirectory() as temp:
            root = Path(temp)
            page = root / "replay.html"
            finder.save_result(root, None, report, html="generated")
            finder.save_result(root, None, report)
            self.assertFalse(page.exists())
            finder.save_result(root, None, report, html="generated")
            page.write_text("user edits", encoding="utf-8")
            finder.save_result(root, None, report)
            self.assertEqual(page.read_text(encoding="utf-8"), "user edits")

    def test_first_stage_is_retained_when_jevs_tiles_take_over(self):
        first = json.loads((ROOT / "example/run.json").read_bytes())
        last = json.loads((ROOT / "example/pure.json").read_bytes())
        data = replay.evidence({**last, "fallback_from": first})
        self.assertTrue(data["fallback"])
        self.assertEqual(data["votes"], first["votes"])
        self.assertEqual(len(data["calls"]), 4)
        self.assertEqual(len(data["candidates"]), 4)
        self.assertEqual(data["box_xywh"], last["box_xywh"])

    def test_published_totals_match_boxes_and_manifests(self):
        runs = sorted((SUITES / "runs").glob("*/*.json"))
        self.assertTrue(runs)
        for path in runs:
            with self.subTest(report=str(path)):
                suite = "loops" if path.parent.name == "loops" else "letters"
                raw = (SUITES / f"{suite}.json").read_bytes()
                saved = json.loads(path.read_bytes())
                self.assertEqual(sha256(raw).hexdigest(), saved["manifest_sha256"])
                rows = saved["rows"]
                reports = [
                    {
                        "box_xywh": r["box_xywh"],
                        "search_ms": r["search_ms"],
                        "metrics": r,
                    }
                    for r in rows
                ]
                actual = benchmark.summarize(json.loads(raw), reports)
                for row in actual.pop("rows"):
                    self.assertEqual(row, {k: rows[row["index"]][k] for k in row})
                self.assertEqual(actual, {k: saved[k] for k in actual})

    def test_replay_uses_only_the_recorded_evidence(self):
        report = json.loads((ROOT / "example/auto.json").read_bytes())
        report["unrelated"] = "private-field"
        report["model"] = "</script><script>unexpected()</script>"
        args = ROOT / "assets/HZicDELakAAsa1W.jpg", ROOT / "assets/typesafeLogo.png"
        html = replay.render(*args, report)
        self.assertNotIn("private-field", html)
        self.assertEqual(html.count("</script>"), 1)
        self.assertIn("default-src 'none'", html)
        self.assertIn("data:image/png;base64,", html)
        with self.assertRaisesRegex(ValueError, "dimensions"):
            replay.render(*args, {**report, "size_wh": [1, 2]})
