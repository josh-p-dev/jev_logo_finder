"""Check the public replay boundary for ranked searches."""

import json
import unittest
from pathlib import Path

from jev_finder import replay

LOGO = Path(__file__).resolve().parents[1] / "assets/typesafeLogo.png"


def ranked():
    return {
        "mode": "rank",
        "decision": "verified_rank",
        "max_distance": 4.0,
        "shortlist_size": 3,
        "selected_rank": 2,
        "box_xywh": [12, 24, 32, 32],
        "where": "private location prompt",
        "screen": [
            {
                "box_xywh": [12, 24, 32, 32],
                "rank": 2,
                "score": 0.18,
                "stroke_distance": 2.5,
                "eligible_score": 0.9,
                "constraint": "private location prompt",
            },
            {
                "box_xywh": [72, 24, 32, 32],
                "rank": 1,
                "score": 0.93,
                "stroke_distance": 7.0,
                "eligible_score": 0.0,
            },
        ],
    }


class RankReplayTests(unittest.TestCase):
    def test_replay_orders_by_jev_rank_and_preserves_the_verified_winner(self):
        report = ranked()
        html = replay.render(LOGO, LOGO, report)
        self.assertNotIn("private location prompt", html)
        data, _ = json.JSONDecoder().raw_decode(html.split("const data=", 1)[1])
        first, second = data["screen"]
        self.assertEqual([first["rank"], second["rank"]], [1, 2])
        self.assertEqual(first["eligible_score"], 0.0)
        self.assertEqual(data["selected_rank"], second["rank"])
        self.assertEqual(data["box_xywh"], second["box_xywh"])
        self.assertEqual(second["score"], 0.18)
        self.assertEqual(second["stroke_distance"], 2.5)
        self.assertEqual(data["max_distance"], 4.0)
        self.assertEqual(data["shortlist_size"], 3)
        self.assertEqual(report["screen"][0]["rank"], 2)

    def test_abstentions_preserve_evidence_without_inventing_eligibility(self):
        for decision in ("ambiguous_rank", "no_verified_match"):
            report = dict(ranked(), decision=decision, box_xywh=None)
            del report["selected_rank"]
            for row in report["screen"]:
                del row["eligible_score"]
            data = replay.evidence(report)
            self.assertEqual(data["decision"], decision)
            self.assertIsNone(data["selected_rank"])
            self.assertNotIn("eligible_score", data["screen"][0])

    def test_existing_screen_keeps_proposal_order_and_original_fields(self):
        data = replay.evidence(dict(ranked(), mode="hybrid"))
        self.assertEqual([row["score"] for row in data["screen"]], [0.18, 0.93])
        self.assertNotIn("max_distance", data)
        self.assertNotIn("rank", data["screen"][0])
