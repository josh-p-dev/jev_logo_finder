"""Screening and fallback checks with generated icons and offline Jev replies."""

import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

from jev_finder import finder


class ScreenTests(unittest.TestCase):
    def setUp(self):
        self.board = np.zeros((128, 208, 3), np.uint8)
        white = (255, 255, 255)
        for x in range(24, 205, 40):
            for y in (24, 64, 104):
                cv.circle(self.board, (x, y), 9, white, 3)
        self.ref = np.zeros((40, 40, 3), np.uint8)
        for x in (8, 26):
            cv.rectangle(self.ref, (x, 8), (x + 4, 30), white, -1)
        cv.circle(self.ref, (19, 18), 3, white, -1)
        self.board[44:84, 84:124] = self.ref
        self.target = (92, 52, 23, 23)
        stub = patch.object(finder.Jev, "ask")
        self.ask = stub.start()
        self.addCleanup(stub.stop)

    def screen(self, scores, mode="hybrid"):
        self.ask.return_value = {
            "answers": {str(i): {"noul": p} for i, p in enumerate(scores)}
        }
        result = finder.find(self.board, self.ref, "mock", screen=12, mode=mode)
        self.ask.assert_called_once()
        state, questions, images = self.ask.call_args.args
        self.assertEqual(len(questions), len(scores))
        self.assertEqual(len(images), len(scores) + 1)
        self.assertIn(state["reference"], images)
        return result

    def test_disconnected_target_recovered_in_one_screen(self):
        contours = finder.shortlist(self.board, self.ref, limit=12)[2]
        self.assertNotIn(self.target, [box for _, box in contours])
        with patch.object(finder.pyramid, "search") as fallback:
            hit = self.screen([0.9] + [0.1] * 11, mode="auto")
            fallback.assert_not_called()
        self.assertEqual(hit["screen"][0]["source"], "window")
        self.assertEqual(hit["box_xywh"], self.target)
        self.assertEqual(hit["metrics"]["waves"], 1)

    def test_auto_reuses_local_proposals_and_always_rechecks_with_jev(self):
        cache = finder.AutoProposalCache()
        self.ask.side_effect = [
            {"answers": {str(i): {"noul": p} for i, p in enumerate(scores)}}
            for scores in ([0.9] + [0.1] * 11, [0.1] * 12)
        ]
        with patch.object(finder, "windows", wraps=finder.windows) as scan:
            first, second = [
                finder.find(self.board.copy(), self.ref.copy(), "mock", mode="auto", proposal_cache=cache)
                for _ in range(2)
            ]
            scan.assert_called_once()
        self.assertFalse(first["window_cache_hit"])
        self.assertTrue(second["window_cache_hit"])
        self.assertEqual(first["box_xywh"], self.target)
        self.assertEqual(first["candidates"], second["candidates"])
        self.assertEqual(self.ask.call_count, 2)
        self.assertEqual(self.ask.call_args_list[0], self.ask.call_args_list[1])
        self.assertIsNone(second["box_xywh"])
        self.assertEqual(second["decision"], "no_screen_support")

    def test_local_proposal_cache_requires_the_same_board_and_reference(self):
        cache = finder.AutoProposalCache()
        board, ref = self.board, self.ref
        first = cache.get(board, ref)
        self.assertIs(first, cache.get(board.copy(), ref.copy()))
        board[0, 0, 0] ^= 1
        second = cache.get(board, ref)
        self.assertIsNot(first, second)
        ref[0, 0, 0] ^= 1
        third = cache.get(board, ref)
        self.assertIsNot(second, third)
        self.assertIsNot(third, cache.get(board.reshape(64, -1, 3), ref))

    def test_explicit_screen_does_not_reuse_default_auto_pool(self):
        cache = finder.AutoProposalCache()
        self.ask.return_value = {
            "answers": {str(i): {"noul": p} for i, p in enumerate([0.9] + [0.1] * 7)}
        }
        with patch.object(cache, "get", side_effect=AssertionError("unexpected cache lookup")):
            hit = finder.find(self.board, self.ref, "mock", mode="auto", screen=8, proposal_cache=cache)
        self.assertEqual(len(hit["candidates"]), 8)

    def test_first_auto_click_uses_local_preview_and_fresh_rank(self):
        cache = finder.AutoProposalCache()
        self.ask.return_value = {
            "answers": {str(i): {"noul": p} for i, p in enumerate([0.9] + [0.1] * 11)}
        }
        with (
            patch.object(finder, "windows", wraps=finder.windows) as scan,
            patch.object(finder, "shortlist", wraps=finder.shortlist) as contours,
        ):
            cache.prepare(self.board, self.ref)
            self.ask.assert_not_called()
            hit = finder.find(self.board, self.ref, "mock", mode="auto", proposal_cache=cache)
            scan.assert_called_once()
            contours.assert_called_once()
        self.ask.assert_called_once()
        self.assertTrue(hit["window_cache_hit"])
        self.assertEqual(hit["decision"], "verified_rank")
        self.assertEqual(hit["box_xywh"], self.target)

    def test_consensus_accepts_moderate_positive(self):
        # Connect the three strokes so both retrieval methods can find the mark.
        cv.line(self.ref, (10, 18), (28, 18), (255, 255, 255), 2)
        self.board[44:84, 84:124] = self.ref
        hit = self.screen([0.65] + [0.1] * 11)
        self.assertEqual(hit["decision"], "two_retrievers_and_jev")
        self.assertEqual(hit["box_xywh"], self.target)

    def test_frame_does_not_set_the_minimum_glyph_size(self):
        ref = np.zeros((11, 7), np.uint8)
        ref[:, :2] = ref[:2, :] = ref[5:7, :] = ref[9:, :] = 255
        board = np.zeros((103, 103), np.uint8)
        board[50:61, 11:18] = ref
        cv.rectangle(board, (0, 0), (102, 102), 255, 2)
        score, box = finder.windows(board, ref)[0]
        self.assertEqual(box, (11, 50, 7, 11))
        self.assertGreater(score, 0.99)

    def test_conflicting_positive_goes_to_grid_and_negative_vetoes(self):
        cv.line(self.ref, (10, 18), (28, 18), (255, 255, 255), 2)
        self.board[44:84, 84:124] = self.ref
        cv.rectangle(self.board, (111, 69), (112, 70), (0, 0, 0), -1)
        self.board[4:44, 4:44] = cv.GaussianBlur(self.ref, (3, 3), 0)
        for scores, vote in [([0.65, 0.88], 0), ([0.44, 0.19], 1)]:
            replies = [
                {
                    "box_vote": vote,
                    "choice_vote": vote,
                    "answers": {"present": {"noul": 0.9}},
                }
            ] * 4
            self.ask.reset_mock()
            with patch.object(finder, "judge", return_value=replies) as judge:
                result = self.screen(scores + [0.1] * 10)
                judge.assert_called_once()
            if vote == 0:
                self.assertLess(result["box_xywh"][0], 44)
            else:
                self.assertIsNone(result["box_xywh"])
                self.assertEqual(result["decision"], "conflicting_crop")

    def test_position_bias_cannot_rescue_padding(self):
        board = np.zeros_like(self.board)
        cv.circle(board, (32, 32), 10, (255, 255, 255), 2)
        replies = [
            {"box_vote": v, "choice_vote": v, "answers": {"present": {"noul": 0.9}}}
            for v in range(4)
        ]
        with patch.object(finder, "judge", return_value=replies):
            result = finder.find(board, self.ref, "test")
        self.assertEqual(result["votes"], [2])
        self.assertIsNone(result["box_xywh"])
        self.ask.assert_not_called()

    def test_ambiguous_screen_reorders_and_reuses_scores_on_split(self):
        scores = [0.1] * 12
        scores[10], scores[7] = 0.7, 0.4
        replies = [
            {"box_vote": v, "choice_vote": v, "answers": {"present": {"noul": 0.9}}}
            for v in (1, 1, 1, 0)
        ]
        with patch.object(finder, "judge", return_value=replies):
            hit = self.screen(scores)
        self.assertEqual(hit["votes"], [2, 6, 0, 0])
        self.assertEqual(hit["box_xywh"], hit["screen"][10]["box_xywh"])
        self.assertEqual(hit["metrics"]["waves"], 2)

    def test_auto_stops_after_a_full_negative_screen(self):
        result = self.screen([0.18] + [0.1] * 11, mode="auto")
        self.assertIsNone(result["box_xywh"])
        self.assertNotIn("selected_rank", result)
        self.assertEqual(result["decision"], "no_screen_support")

    def test_auto_ranks_close_shapes_without_pair_or_grid(self):
        cv.line(self.ref, (10, 18), (28, 18), (255, 255, 255), 2)
        self.board[44:84, 84:124] = self.ref
        self.board[4:44, 84:124] = self.ref
        cv.rectangle(self.board, (111, 15), (113, 18), (0, 0, 0), -1)
        self.ask.return_value = {
            "answers": {str(i): {"noul": p} for i, p in enumerate([0.89, 0.54] + [0.1] * 10)}
        }
        with patch.object(finder, "judge") as grid, patch.object(finder.pyramid, "search") as pure:
            hit = finder.find(self.board, self.ref, "mock", mode="auto")
            grid.assert_not_called()
            pure.assert_not_called()
        self.ask.assert_called_once()
        self.assertEqual(len(self.ask.call_args.args[1]), 12)
        self.assertEqual((hit["requested_mode"], hit["mode"]), ("auto", "rank"))
        self.assertEqual(hit["decision"], "verified_rank")
        self.assertEqual(hit["selected_rank"], 1)
        self.assertEqual(hit["box_xywh"], self.target)
        self.assertEqual(hit["metrics"]["waves"], 1)
        for item in hit["screen"][:2]:
            self.assertLessEqual(item["stroke_distance"], hit["max_distance"])

    def test_auto_counts_inconclusive_pair_then_rank_wave(self):
        cv.line(self.ref, (10, 18), (28, 18), (255, 255, 255), 2)
        self.board[44:84, 84:124] = self.ref
        self.ask.side_effect = [
            {"answers": {str(i): {"noul": p} for i, p in enumerate(scores)}}
            for scores in ([0.8, 0.7], [0.85, 0.95] + [0.1] * 10)
        ]
        hit = finder.find(self.board, self.ref, "mock", mode="auto")
        self.assertEqual([len(call.args[1]) for call in self.ask.call_args_list], [2, 12])
        self.assertEqual(hit["metrics"]["waves"], 2)
        self.assertEqual(len(hit["initial_pair"]), 2)
        self.assertEqual(hit["box_xywh"], self.target)
        self.assertEqual(hit["selected_rank"], 2)
        self.assertEqual(hit["presence"], 0.85)

    def test_auto_respects_rank_abstention_and_explicit_screen(self):
        self.board[4:44, 84:124] = self.ref
        for decision, scores in (
            ("ambiguous_rank", [0.9, 0.9] + [0.1] * 6),
            ("no_verified_match", [0.1, 0.1, 0.99, 0.92, 0.8, 0.1, 0.1, 0.1]),
        ):
            with self.subTest(decision=decision), patch.object(finder.pyramid, "search") as pure:
                self.ask.return_value = {
                    "answers": {str(i): {"noul": p} for i, p in enumerate(scores)}
                }
                hit = finder.find(self.board, self.ref, "mock", mode="auto", screen=8)
                pure.assert_not_called()
                self.assertEqual(len(self.ask.call_args.args[1]), 8)
                self.assertEqual(hit["decision"], decision)
                self.assertEqual(hit["status"], "uncertain")
                self.assertIsNone(hit["box_xywh"])

    def test_split_cannot_rescue_a_near_tie(self):
        replies = [
            {"box_vote": a, "choice_vote": b, "answers": {"present": {"noul": 0.9}}}
            for a, b in [(0, 0), (0, 0), (0, 1), (1, 1)]
        ]
        with patch.object(finder, "judge", return_value=replies):
            result = self.screen([0.55, 0.50] + [0.03] * 10)
        self.assertIsNone(result["box_xywh"])
        self.assertEqual(result["votes"], [5, 3, 0, 0])

    def test_auto_uses_pure_if_local_retrieval_is_empty(self):
        pure = {"status": "found", "mode": "pure", "box_xywh": self.target, "waves": 2}
        with patch.object(finder.pyramid, "search", return_value=pure) as fallback:
            hit = finder.find(np.zeros_like(self.board), self.ref, "mock", mode="auto")
            fallback.assert_called_once()
        self.assertEqual(hit["fallback_from"]["status"], "no_candidates")
        self.assertEqual(hit["metrics"]["waves"], 2)

    def test_auto_shortcut_needs_separation_and_two_jev_answers(self):
        cv.line(self.ref, (10, 18), (28, 18), (255, 255, 255), 2)
        board = self.board.copy()
        board[44:84, 84:124] = self.ref
        self.ask.return_value = {"answers": {"0": {"noul": 0.9}, "1": {"noul": 0.02}}}
        hit = finder.find(board, self.ref, "mock", mode="auto")
        self.assertEqual(hit["decision"], "clear_pair")
        self.assertEqual(hit["box_xywh"], self.target)
        self.assertEqual(len(self.ask.call_args.args[1]), 2)
        self.ask.assert_called_once()

    def test_offline_rejects_network_modes(self):
        for options in ({"screen": 12}, {"mode": "pure"}, {"mode": "auto"}):
            with self.assertRaises(ValueError):
                finder.find(self.board, self.ref, **options)
        self.ask.assert_not_called()

    def test_auto_rejects_zero_presence_winner_when_rejected_distractor_scores_high(self):
        # Candidate 0 is the geometrically valid target (score=0.00);
        # Candidate 1 is a stroke-rejected circle distractor (score=0.99).
        scores = [0.0, 0.99] + [0.0] * 10
        with patch.object(finder.pyramid, "search") as pure:
            result = self.screen(scores, mode="auto")
            pure.assert_not_called()
        self.assertEqual(result["status"], "uncertain")
        self.assertEqual(result["decision"], "no_winner_support")
        self.assertIsNone(result["box_xywh"])
        self.assertNotIn("selected_rank", result)
        self.assertEqual(result["screen"][1]["rank"], 1)
        self.assertGreater(result["screen"][1]["stroke_distance"], result["max_distance"])
        self.assertLessEqual(result["screen"][0]["stroke_distance"], result["max_distance"])

    def test_auto_skips_tier2a_when_only_one_candidate_passes_geometry(self):
        # Top-2 scores are close (0.60 vs 0.58), but candidate 1 fails stroke geometry.
        with patch.object(finder.pyramid, "search") as pure:
            hit = self.screen([0.60, 0.58] + [0.05] * 10, mode="auto")
            pure.assert_not_called()
        self.assertEqual(hit["status"], "found")
        self.assertEqual(hit["decision"], "verified_rank")
        self.assertEqual(hit["box_xywh"], self.target)
        self.assertEqual(hit["metrics"]["waves"], 1)
        self.assertNotIn("comparative", hit)

    def test_auto_tier2a_confirms_winner_and_vetoes_absent_or_bimodal_close_shapes(self):
        cv.line(self.ref, (10, 18), (28, 18), (255, 255, 255), 2)
        self.board[44:84, 84:124] = self.ref
        self.board[4:44, 84:124] = self.ref
        cv.rectangle(self.board, (111, 15), (113, 18), (0, 0, 0), -1)

        def _make_handler(mode_kind):
            wave1_ref = []

            def _reply(state, questions, assets):
                if "0" in questions:
                    wave1_ref.append(assets["img-target"].data)
                    return {
                        "answers": {
                            str(i): {"noul": p}
                            for i, p in enumerate([0.89, 0.84] + [0.1] * 10)
                        }
                    }
                if mode_kind == "confirm":
                    # Identify whichever slot has pixel-identical reference strokes.
                    best_letter = max(
                        state["candidates"],
                        key=lambda ltr: int(
                            np.count_nonzero(
                                cv.imdecode(
                                    np.frombuffer(assets[state["candidates"][ltr]].data, np.uint8),
                                    0,
                                )
                            )
                        ),
                    )
                    self.assertEqual(assets["img-ref"].data, wave1_ref[0])
                    probs = {
                        k: (0.88 if k == best_letter else 0.06)
                        for k in state["candidates"]
                    }
                    probs["none"] = 0.06
                    return {
                        "answers": {
                            "pick_fwd": {"choice": best_letter, "probabilities": probs},
                            "pick_rev": {"choice": best_letter, "probabilities": probs},
                            "any_exact": {"noul": 0.91},
                            "best_grade": {
                                "score": 2.8,
                                "probabilities": {"0": 0.0, "1": 0.05, "2": 0.10, "3": 0.85},
                            },
                        }
                    }
                if mode_kind == "absent":
                    probs = {k: 0.30 for k in state["candidates"]}
                    probs["none"] = 0.40
                    return {
                        "answers": {
                            "pick_fwd": {"choice": "none", "probabilities": probs},
                            "pick_rev": {"choice": "none", "probabilities": probs},
                            "any_exact": {"noul": 0.20},
                            "best_grade": {
                                "score": 1.0,
                                "probabilities": {"0": 0.1, "1": 0.8, "2": 0.1, "3": 0.0},
                            },
                        }
                    }
                # Bimodal best_grade veto via MAD confidence.
                best_letter = max(
                    state["candidates"],
                    key=lambda ltr: int(
                        np.count_nonzero(
                            cv.imdecode(
                                np.frombuffer(assets[state["candidates"][ltr]].data, np.uint8),
                                0,
                            )
                        )
                    ),
                )
                probs = {
                    k: (0.88 if k == best_letter else 0.06) for k in state["candidates"]
                }
                probs["none"] = 0.06
                return {
                    "answers": {
                        "pick_fwd": {"choice": best_letter, "probabilities": probs},
                        "pick_rev": {"choice": best_letter, "probabilities": probs},
                        "any_exact": {"noul": 0.85},
                        "best_grade": {
                            "score": 1.5,
                            "probabilities": {"0": 0.5, "1": 0.0, "2": 0.0, "3": 0.5},
                        },
                    }
                }

            return _reply

        # 1. Confirmed winner across flipped parallel passes -> verified_comparative.
        self.ask.side_effect = _make_handler("confirm")
        with patch.object(finder, "judge") as grid, patch.object(finder.pyramid, "search") as pure:
            hit = finder.find(self.board, self.ref, "mock", mode="auto")
            grid.assert_not_called()
            pure.assert_not_called()
        self.assertEqual(self.ask.call_count, 3)
        self.assertEqual(hit["status"], "found")
        self.assertEqual(hit["decision"], "verified_comparative")
        self.assertEqual(hit["box_xywh"], self.target)
        self.assertEqual(hit["metrics"]["waves"], 2)
        self.assertTrue(hit["comparative"]["accepted"])

        # 2. Absent crowded lookalike veto -> uncertain / comparative_veto, no pyramid fallback.
        self.ask.reset_mock()
        self.ask.side_effect = _make_handler("absent")
        with patch.object(finder.pyramid, "search") as pure:
            vetoed = finder.find(self.board, self.ref, "mock", mode="auto")
            pure.assert_not_called()
        self.assertEqual(self.ask.call_count, 3)
        self.assertEqual(vetoed["status"], "uncertain")
        self.assertEqual(vetoed["decision"], "comparative_veto")
        self.assertIsNone(vetoed["box_xywh"])
        self.assertNotIn("selected_rank", vetoed)
        self.assertEqual(vetoed["metrics"]["waves"], 2)
        self.assertFalse(vetoed["comparative"]["accepted"])

        # 3. Bimodal score distribution vetoed by MAD confidence -> comparative_veto.
        self.ask.reset_mock()
        self.ask.side_effect = _make_handler("bimodal")
        with patch.object(finder.pyramid, "search") as pure:
            bimodal = finder.find(self.board, self.ref, "mock", mode="auto")
            pure.assert_not_called()
        self.assertEqual(bimodal["status"], "uncertain")
        self.assertEqual(bimodal["decision"], "comparative_veto")
        self.assertIsNone(bimodal["box_xywh"])
        self.assertAlmostEqual(bimodal["comparative"]["min_mad_confidence"], 0.0)
        self.assertIn("bimodal_grade", bimodal["comparative"]["reasons"])

    def test_auto_escalates_to_pyramid_only_on_bounded_degraded_retrieval_failure(self):
        # Construct a <=4K board containing only unrelated horizontal bars so 0/12
        # candidates pass stroke geometry AND max local NCC stays strictly < 0.72.
        degraded_board = np.zeros((160, 240, 3), dtype=np.uint8)
        for y in (24, 72, 120):
            for x in (16, 120):
                cv.rectangle(degraded_board, (x, y), (x + 70, y + 8), (255, 255, 255), -1)

        self.ask.side_effect = lambda state, questions, assets: {
            "answers": {k: {"noul": 0.05} for k in questions}
        }
        pure_hit = {"status": "found", "mode": "pure", "box_xywh": self.target, "waves": 3}
        with patch.object(finder.pyramid, "search", return_value=pure_hit) as fallback:
            res = finder.find(degraded_board, self.ref, "mock", mode="auto")
            fallback.assert_called_once()
        self.assertEqual(res["status"], "found")
        self.assertEqual(res["box_xywh"], self.target)
        self.assertEqual(res["fallback_from"]["status"], "uncertain")
        self.assertTrue(
            all(
                row["stroke_distance"] > finder.ranking.MAX_DISTANCE
                for row in res["fallback_from"]["screen"]
            )
        )
        self.assertLess(
            max(c["correlation"] for c in res["fallback_from"]["candidates"]), 0.72
        )
        self.assertEqual(res["metrics"]["waves"], 4)

    def test_auto_never_escalates_on_high_ncc_lookalikes_or_over_4k_boards(self):
        # 1. High-NCC lookalike board (0/12 pass geometry, but max local NCC >= 0.72): NO fallback.
        # Add an extra diagonal bar across the target so Hausdorff > 4.0 while NCC stays >= 0.72.
        lookalike_ref = np.zeros((40, 40, 3), dtype=np.uint8)
        cv.rectangle(lookalike_ref, (6, 6), (33, 33), (255, 255, 255), 3)
        lookalike_glyph = lookalike_ref.copy()
        cv.line(lookalike_glyph, (6, 6), (33, 33), (255, 255, 255), 3)
        lookalike_board = np.zeros((160, 240, 3), dtype=np.uint8)
        lookalike_board[60:100, 100:140] = lookalike_glyph
        self.ask.side_effect = lambda state, questions, assets: {
            "answers": {k: {"noul": 0.10} for k in questions}
        }
        with patch.object(finder.pyramid, "search") as fallback:
            res_high_ncc = finder.find(lookalike_board, lookalike_ref, "mock", mode="auto")
            fallback.assert_not_called()
        self.assertEqual(res_high_ncc["status"], "uncertain")
        self.assertTrue(
            all(
                row["stroke_distance"] > finder.ranking.MAX_DISTANCE
                for row in res_high_ncc["screen"]
            )
        )
        self.assertGreaterEqual(
            max(c["correlation"] for c in res_high_ncc["candidates"]), 0.72
        )

        # 2. >4K board (4100 px wide) with 0/12 geometry and low NCC < 0.72: NO fallback.
        big_board = np.zeros((128, 4100, 3), dtype=np.uint8)
        low_ncc_uncertain = {
            "mode": "rank",
            "status": "uncertain",
            "decision": "no_screen_support",
            "box_xywh": None,
            "waves": 1,
            "candidates": [{"box_xywh": (10, 10, 20, 20), "correlation": 0.35}],
            "screen": [
                {
                    "box_xywh": (10, 10, 20, 20),
                    "correlation": 0.35,
                    "score": 0.05,
                    "stroke_distance": 12.0,
                }
            ],
        }
        with (
            patch.object(finder, "hybrid", return_value=dict(low_ncc_uncertain)),
            patch.object(finder.pyramid, "search") as fallback,
        ):
            res_big = finder.find(big_board, self.ref, "mock", mode="auto")
            fallback.assert_not_called()
        self.assertEqual(res_big["status"], "uncertain")
        self.assertNotIn("fallback_from", res_big)

        # 3. `comparative_veto` and `ambiguous_rank` never escalate even on <=4K low-NCC mocks.
        small_board = np.zeros((128, 208, 3), dtype=np.uint8)
        for dec in ("comparative_veto", "ambiguous_rank"):
            mock_res = {**low_ncc_uncertain, "decision": dec}
            with (
                self.subTest(decision=dec),
                patch.object(finder, "hybrid", return_value=mock_res),
                patch.object(finder.pyramid, "search") as fallback,
            ):
                res_veto = finder.find(small_board, self.ref, "mock", mode="auto")
                fallback.assert_not_called()
                self.assertEqual(res_veto["decision"], dec)

    def test_auto_tier2a_three_glyph_fixed_slot_b_bias_cleanly_vetoes(self):
        # Place 3 close stroke-valid variants on the board so Tier-2A enters K=3 mode.
        cv.line(self.ref, (10, 18), (28, 18), (255, 255, 255), 2)
        self.board[44:84, 84:124] = self.ref
        self.board[4:44, 84:124] = self.ref
        cv.rectangle(self.board, (112, 16), (113, 17), (0, 0, 0), -1)
        self.board[84:124, 84:124] = self.ref
        cv.rectangle(self.board, (92, 96), (93, 97), (0, 0, 0), -1)

        def _slot_b_biased_reply(state, questions, assets):
            if "0" in questions:
                return {
                    "answers": {
                        str(i): {"noul": p}
                        for i, p in enumerate([0.86, 0.82, 0.78] + [0.05] * 9)
                    }
                }
            # Fixed slot-B bias (0.85 on B regardless of image order) with passing MAD.
            return {
                "answers": {
                    "pick_fwd": {
                        "choice": "B",
                        "probabilities": {"A": 0.05, "B": 0.85, "C": 0.05, "none": 0.05},
                    },
                    "pick_rev": {
                        "choice": "B",
                        "probabilities": {"A": 0.05, "B": 0.85, "C": 0.05, "none": 0.05},
                    },
                    "any_exact": {"noul": 0.88},
                    "best_grade": {
                        "score": 2.7,
                        "probabilities": {"0": 0.0, "1": 0.05, "2": 0.20, "3": 0.75},
                    },
                }
            }

        self.ask.side_effect = _slot_b_biased_reply
        with patch.object(finder.pyramid, "search") as pure:
            res = finder.find(self.board, self.ref, "mock", mode="auto")
            pure.assert_not_called()
        # 1 Wave-1 rank call + 3 cyclic K=3 Tier-2A calls = 4 calls total.
        self.assertEqual(self.ask.call_count, 4)
        self.assertEqual(len(res["comparative"]["finalist_indices"]), 3)
        self.assertEqual(res["comparative"]["passes"], 3)
        self.assertEqual(res["status"], "uncertain")
        self.assertEqual(res["decision"], "comparative_veto")
        self.assertIsNone(res["box_xywh"])
        self.assertNotIn("selected_rank", res)
        self.assertIn("margin_vs_second", res["comparative"]["reasons"])
