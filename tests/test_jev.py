"""Check coordinate decoding, parallel dispatch and abstention without HTTP."""

import unittest
from datetime import datetime, timezone
from threading import Barrier
from unittest.mock import patch

import cv2 as cv
import numpy as np

from jev_finder import finder, jev


class JevTests(unittest.TestCase):
    def test_constant_quadrant_cannot_trigger_split_rescue(self):
        for count in (3, 4):
            board = np.zeros((48, 48 * count, 3), np.uint8)
            for i in range(count):
                cv.circle(board, (24 + 48 * i, 24), 15, (255, 255, 255), 3)
            answers = {
                "locate": {"box": {"left": 0, "right": 0.4, "top": 0, "bottom": 0.4}},
                "pick": {"choice": "upper_left"},
                "present": {"noul": 0.9},
            }
            with (
                patch.object(finder.Jev, "ask", return_value={"answers": answers}),
                patch.object(
                    finder, "verify_split", return_value=[0.9] + [0.05] * (count - 1)
                ) as rescue,
            ):
                result = finder.find(board, board[:, :48], "test")
            self.assertEqual(result["votes"], [2] * count)
            self.assertIsNone(result["box_xywh"])
            rescue.assert_not_called()

    def test_split_requires_one_individually_confirmed_match(self):
        board = np.zeros((64, 128, 3), np.uint8)
        cv.circle(board, (32, 32), 17, (255, 255, 255), 3)
        cv.rectangle(board, (78, 15), (112, 49), (255, 255, 255), 3)
        ref = board[:, :64]
        votes = [(0, 0), (1, 1), (1, 0), (1, 1)]
        replies = [
            {"box_vote": a, "choice_vote": b, "answers": {"present": {"noul": 0.9}}}
            for a, b in votes
        ]
        with (
            patch.object(finder, "judge", return_value=replies),
            patch.object(finder, "verify_split", side_effect=[[0.8, 0.2], [0.8, 0.8]]),
        ):
            hit = finder.find(board, ref, "test")
            self.assertEqual(hit["votes"], [3, 5])
            self.assertEqual(hit["center_xy"], [32, 32])
            self.assertIsNone(finder.find(board, ref, "test")["box_xywh"])

    def test_balanced_views_can_overrule_the_first_proposal(self):
        # Force all four workers to rendezvous. A serial implementation fails.
        barrier = Barrier(4, timeout=5)
        seen = []
        ink = np.zeros((32, 128), np.uint8)
        for i in range(4):
            cv.circle(ink, (16 + 32 * i, 16), 10, 255, -1 if i == 2 else 2)
        candidates = [(1 - i / 10, (32 * i, 0, 32, 32)) for i in range(4)]

        def answer(state, questions, images):
            barrier.wait()
            encoded = images[state["grid"]].data
            grid = cv.imdecode(np.frombuffer(encoded, np.uint8), 0)
            # Inspect the actual PNG and choose the solid disk, ranked third.
            centers = grid[140::280, 140::280]
            self.assertEqual(np.count_nonzero(centers), 1)
            i = int(centers.argmax())
            seen.append(i)
            x, y = (i % 2) / 2, (i // 2) / 2
            box = {"left": x, "top": y, "right": x + 0.5, "bottom": y + 0.5}
            answers = {
                "locate": {"box": box},
                "pick": {"choice": finder.SLOTS[i]},
                "present": {"noul": 0.9},
            }
            return {"answers": answers}

        with patch.object(finder.Jev, "ask", side_effect=answer):
            tiles = finder.make_tiles([ink], [{"box_xywh": b} for _, b in candidates])
            calls = finder.judge(finder.Jev("test"), ink[:, 64:96], tiles)
        self.assertEqual(sorted(seen), list(range(4)))
        self.assertEqual(finder.decide(calls, 4), (2, [0, 0, 8, 0], 0.9))

    def test_abstain_if_missing_split_or_padding_wins(self):
        for a, b, p in [(0, 0, 0.1), (0, 1, 0.9), (3, 3, 0.9)]:
            calls = [
                {"box_vote": a, "choice_vote": b, "answers": {"present": {"noul": p}}}
            ] * 4
            self.assertIsNone(finder.decide(calls, 3)[0])

    def test_blank_board_skips_network(self):
        blank = np.zeros((64, 64, 3), np.uint8)
        ref = cv.circle(blank.copy(), (32, 32), 15, (255, 255, 255), -1)
        with patch.object(finder.Jev, "ask") as post:
            self.assertEqual(finder.find(blank, ref, "test")["status"], "no_candidates")
            post.assert_not_called()

    def test_pricing_and_cost_estimation_respect_promo_and_model(self):
        pre_2027_utc = datetime(2026, 12, 31, 23, 59, 59, tzinfo=timezone.utc)
        pre_2027_naive = datetime(2026, 6, 15, 12, 0, 0)
        at_2027_utc = datetime(2027, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
        post_2027_utc = datetime(2027, 7, 1, 0, 0, 0, tzinfo=timezone.utc)

        self.assertEqual(
            jev.price_per_1m_input_tokens(model="jev-1.16.0", as_of=pre_2027_utc),
            0.021,
        )
        self.assertEqual(
            jev.price_per_1m_input_tokens(as_of=pre_2027_naive),
            0.021,
        )
        self.assertEqual(
            jev.price_per_1m_input_tokens(model="jev-1.16.0", as_of=at_2027_utc),
            0.042,
        )
        self.assertEqual(
            jev.price_per_1m_input_tokens(model="jev-1.16.0", as_of=post_2027_utc),
            0.042,
        )
        self.assertEqual(
            jev.price_per_1m_input_tokens(model="jev-1.14.0", as_of=pre_2027_utc),
            0.042,
        )
        self.assertEqual(
            jev.price_per_1m_input_tokens(model="jev-1.13.0", as_of=pre_2027_utc),
            0.042,
        )
        self.assertEqual(
            jev.price_per_1m_input_tokens(model="jev-1.15.0", as_of=pre_2027_utc),
            0.042,
        )

        self.assertIsNone(jev.estimate_cost_usd(None, as_of=pre_2027_utc))
        self.assertEqual(
            jev.estimate_cost_usd(1_000_000, model="jev-1.16.0", as_of=pre_2027_utc),
            0.021,
        )
        self.assertEqual(
            jev.estimate_cost_usd(250_000, model="jev-1.16.0", as_of=pre_2027_utc),
            0.00525,
        )
        self.assertEqual(
            jev.estimate_cost_usd(1_000_000, model="jev-1.16.0", as_of=at_2027_utc),
            0.042,
        )
        self.assertEqual(
            jev.estimate_cost_usd(1_000_000, model="jev-1.14.0", as_of=pre_2027_utc),
            0.042,
        )
        self.assertEqual(
            jev.estimate_cost_usd(1_000_000, model="jev-1.13.0", as_of=pre_2027_utc),
            0.042,
        )

    def test_client_accumulates_per_request_mixed_model_and_timestamp_costs(self):
        current_now = [datetime(2026, 6, 15, 12, 0, 0, tzinfo=timezone.utc)]

        class _FakeDatetime(datetime):
            @classmethod
            def now(cls, tz=None):
                return current_now[0] if tz is not None else current_now[0].replace(tzinfo=None)

        class _FakeResponse:
            status_code = 200

            def __init__(self, tokens):
                self._tokens = tokens
                self.headers = {}

            def json(self):
                return {
                    "answers": {"q": {"noul": 0.9}},
                    "usage": {"input_tokens": self._tokens, "output_tokens": 0},
                }

            def close(self):
                pass

        token_queue = iter((600, 600, 1000))

        class _FakeSession:
            def send(self, _request, **_kwargs):
                return _FakeResponse(next(token_queue))

        img = jev.encode(np.zeros((280, 280), dtype=np.uint8))
        questions = {"q": {"type": "noul", "instructions": "Is the image blank?"}}

        with (
            patch.object(jev, "datetime", _FakeDatetime),
            jev.Jev("mock") as client,
            patch.object(client, "_session", return_value=_FakeSession()),
        ):
                # 600 tokens on jev-1.14.0 ($0.042/1M -> $0.0000252)
                client.ask({"img": "img-0"}, questions, {"img-0": img}, model="jev-1.14.0")
                # 600 tokens on jev-1.16.0 pre-2027 ($0.021/1M -> $0.0000126)
                client.ask({"img": "img-0"}, questions, {"img-0": img}, model="jev-1.16.0")

                self.assertEqual(client.input_tokens, 1200)
                self.assertAlmostEqual(client.cost_usd_est, 0.0000378, places=10)
                self.assertAlmostEqual(
                    client.detailed_metrics()["cost_usd_est"], 0.0000378, places=10
                )

                # Advancing clock past 2027-01-01 must NOT reprice already-recorded calls.
                current_now[0] = datetime(2027, 2, 1, 0, 0, 0, tzinfo=timezone.utc)
                self.assertAlmostEqual(client.cost_usd_est, 0.0000378, places=10)
                self.assertAlmostEqual(
                    client.detailed_metrics()["cost_usd_est"], 0.0000378, places=10
                )

                # Subsequent post-2027 jev-1.16.0 call is billed at standard $0.042/1M (+$0.000042).
                client.ask({"img": "img-0"}, questions, {"img-0": img}, model="jev-1.16.0")
                self.assertAlmostEqual(client.cost_usd_est, 0.0000798, places=10)
                self.assertAlmostEqual(
                    client.detailed_metrics()["cost_usd_est"], 0.0000798, places=10
                )

    def test_score_mad_confidence_handles_unimodal_uniform_bimodal_and_ties(self):
        self.assertAlmostEqual(jev.score_mad_confidence([0.0, 0.0, 1.0, 0.0]), 1.0)
        self.assertAlmostEqual(
            jev.score_mad_confidence({"0": 0.0, "1": 0.0, "2": 1.0, "3": 0.0}),
            1.0,
        )
        self.assertAlmostEqual(
            jev.score_mad_confidence(
                {"probabilities": {"0": 0.0, "1": 0.16, "2": 0.84}}
            ),
            0.76,
            places=6,
        )
        # Uniform distributions and extreme bimodal splits have 0.0 MAD confidence.
        self.assertAlmostEqual(jev.score_mad_confidence([0.25, 0.25, 0.25, 0.25]), 0.0)
        self.assertAlmostEqual(jev.score_mad_confidence([1 / 3, 1 / 3, 1 / 3]), 0.0)
        self.assertAlmostEqual(jev.score_mad_confidence([0.5, 0.5]), 0.0)
        self.assertAlmostEqual(jev.score_mad_confidence([0.5, 0.0, 0.0, 0.5]), 0.0)

        # Conservative modal tie-breaking guarantees exact symmetry under level reversal.
        for dist in ([0.4, 0.4, 0.2, 0.0], [0.45, 0.45, 0.1], [0.3, 0.3, 0.2, 0.2]):
            fwd = jev.score_mad_confidence(dist)
            rev = jev.score_mad_confidence(list(reversed(dist)))
            self.assertAlmostEqual(fwd, rev, places=12)
        self.assertAlmostEqual(jev.score_mad_confidence([0.4, 0.4, 0.2, 0.0]), 0.2)

        for bad in ([1.0], [-0.1, 1.1], [0.0, 0.0], [float("nan"), 1.0], {}):
            with self.assertRaises(ValueError):
                jev.score_mad_confidence(bad)

    def test_choice_probabilities_dict_and_confidence_inversion(self):
        # Direct probabilities mapping is preserved and normalized.
        from_dict = jev.choice_probabilities(
            {"choice": "A", "probabilities": {"A": 0.6, "B": 0.3, "none": 0.1}},
            ("A", "B", "none"),
        )
        self.assertAlmostEqual(from_dict["A"], 0.6)
        self.assertAlmostEqual(from_dict["B"], 0.3)
        self.assertAlmostEqual(from_dict["none"], 0.1)

        unnorm = jev.choice_probabilities(
            {"choice": "A", "probabilities": {"A": 3.0, "B": 1.0}},
            ("A", "B"),
        )
        self.assertAlmostEqual(unnorm["A"], 0.75)
        self.assertAlmostEqual(unnorm["B"], 0.25)

        # Exact Jev confidence inversion: p_max = (1 + (K - 1) * conf) / K.
        for k in (2, 3, 5):
            opts = [f"opt_{i}" for i in range(k)]
            for conf in (0.0, 0.25, 0.5, 0.75, 1.0):
                probs = jev.choice_probabilities(
                    {"choice": opts[0], "confidence": conf}, opts
                )
                expected_max = (1.0 + (k - 1) * conf) / k
                expected_other = (1.0 - expected_max) / (k - 1)
                self.assertAlmostEqual(probs[opts[0]], expected_max, places=12)
                for other in opts[1:]:
                    self.assertAlmostEqual(probs[other], expected_other, places=12)
                self.assertAlmostEqual(sum(probs.values()), 1.0, places=12)
                roundtrip_conf = (k * probs[opts[0]] - 1.0) / (k - 1)
                self.assertAlmostEqual(roundtrip_conf, conf, places=12)

        # Unknown choice falls back to uniform; < 2 options raises ValueError.
        uniform = jev.choice_probabilities({"choice": "missing", "confidence": 0.9}, ("A", "B", "C"))
        for opt in ("A", "B", "C"):
            self.assertAlmostEqual(uniform[opt], 1.0 / 3.0)
        with self.assertRaises(ValueError):
            jev.choice_probabilities({"choice": "only"}, ("only",))

    def test_default_jev_client_pool_maxsize_is_32(self):
        with jev.Jev("mock") as client:
            self.assertEqual(client._pool_maxsize, 32)
            self.assertEqual(client._pool_connections, 32)
            self.assertEqual(client._adapter._pool_maxsize, 32)
            self.assertEqual(client._adapter._pool_connections, 32)
