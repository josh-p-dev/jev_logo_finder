"""Check the public replay boundary for ranked searches."""

import json
import unittest
from pathlib import Path

from jev_finder import jev, replay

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

    def test_rank_replay_preserves_where_routing_context_scores_and_comparative_odds(self):
        report = {
            **ranked(),
            "status": "found",
            "decision": "verified_comparative",
            "model": "jev-1.16.0",
            "context_mode": "visual_context",
            "eligible_count": 1,
            "verified_visual_count": 2,
            "where_routing": {
                "needs_visual": 0.92,
                "needs_position": 0.81,
                "active_gates": ["visual_context", "board_position"],
            },
            "comparative": {
                "accepted": True,
                "selected_index": 0,
                "top_index": 0,
                "finalist_indices": [0, 1],
                "passes": 2,
                "p_best": 0.62,
                "p_second": 0.14,
                "p_none": 0.18,
                "margin_vs_none": 0.44,
                "none_ratio": 3.4444,
                "margin_vs_second": 0.48,
                "p_any_exact": 0.85,
                "grade_mean": 2.4,
                "min_mad_confidence": 0.72,
                "reasons": [],
            },
            "metrics": {"requests": 3, "input_tokens": 4200, "waves": 2},
        }
        report["screen"][0].update(
            {
                "visual_context_score": 0.94,
                "position_score": 0.90,
                "position": "top left",
                "board_position": {
                    "quadrant": "top left",
                    "region": "top left",
                    "x_pct": 12.5,
                    "y_pct": 18.0,
                },
                "context_box_xywh": [0, 0, 64, 64],
            }
        )
        # Default render keeps raw `where` private while exposing all structured routing & comparative data
        html = replay.render(LOGO, LOGO, report)
        self.assertNotIn("private location prompt", html)
        data, _ = json.JSONDecoder().raw_decode(html.split("const data=", 1)[1])
        self.assertEqual(data["epistemic_status"], "verified_match")
        self.assertEqual(data["context_mode"], "visual_context")
        self.assertEqual(data["eligible_count"], 1)
        self.assertEqual(data["verified_visual_count"], 2)
        self.assertEqual(data["where_routing"]["active_gates"], ["visual_context", "board_position"])
        self.assertEqual(data["comparative"]["margin_vs_none"], 0.44)
        self.assertEqual(data["comparative"]["none_ratio"], 3.4444)
        self.assertEqual(data["metrics"]["cost_usd"], jev.estimate_cost_usd(4200, model="jev-1.16.0"))
        winner_row = data["screen"][1]
        self.assertEqual(winner_row["visual_context_score"], 0.94)
        self.assertEqual(winner_row["position_score"], 0.90)
        self.assertEqual(winner_row["position"], "top left")
        self.assertEqual(winner_row["board_position"]["quadrant"], "top left")
        self.assertEqual(winner_row["context_box_xywh"], [0, 0, 64, 64])
        # Explicit opt-in includes `where`
        opt_in = replay.evidence(report, include_where=True)
        self.assertEqual(opt_in["where"], "private location prompt")
