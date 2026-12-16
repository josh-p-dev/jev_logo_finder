"""Ensure the two saved decisions actually isolate spatial intent."""

import json
import unittest

from scripts import intent_demo


class IntentDemoTests(unittest.TestCase):
    def test_saved_runs_select_different_copies_with_identical_geometry(self):
        html = intent_demo.build()
        self.assertNotIn("<script", html)
        self.assertEqual(html.count("data:image/png;base64,"), 2)
        self.assertEqual(html.count('name="where"'), 2)
        panels = html.split("<section>")[1:]
        self.assertEqual(len(panels), 2)
        boxes = []
        for side, panel in zip(("left", "right"), panels, strict=True):
            path = intent_demo.ROOT / f"example/{side}.json"
            run = json.loads(path.read_bytes())
            valid = [
                item
                for item in run["screen"]
                if item["stroke_distance"] <= run["max_distance"]
            ]
            self.assertEqual(len(valid), 2)
            self.assertEqual(valid[0]["stroke_distance"], valid[1]["stroke_distance"])
            eligible = [r["box_xywh"] for r in valid if r["eligible_score"] > 0.5]
            self.assertEqual(eligible, [run["box_xywh"]])
            self.assertEqual(run["metrics"]["requests"], 1)
            self.assertIn(f"{side.title()} copy <small>Selected", panel)
            self.assertIn(f"Found at {tuple(run['center_xy'])}", panel)
            boxes.append(sorted(item["box_xywh"] for item in valid))
        self.assertEqual(*boxes)

    def test_rejects_mismatched_image(self):
        with self.assertRaisesRegex(ValueError, "doubled board"):
            intent_demo.panel({"size_wh": [1, 1]}, 20, 30)
