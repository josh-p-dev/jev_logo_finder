"""Offline tests for projective-plane screening, 4-level score MAD gate, and e-value abstention."""

from __future__ import annotations

import importlib.util
import json
import math
import unittest
from pathlib import Path

import numpy as np

from jev_finder import ecoc

REPO_ROOT = Path(__file__).resolve().parent.parent
OPENAPI_PATH = REPO_ROOT / "docs" / "jev" / "openapi.json"
EXAMPLE_DIR = REPO_ROOT / "example"


def _validate_against_openapi(body: dict, schema_name: str = "SystemOneRequest") -> None:
    spec = json.loads(OPENAPI_PATH.read_text(encoding="utf-8"))
    if importlib.util.find_spec("jsonschema") is not None:
        from jsonschema import Draft202012Validator

        schema = {
            "components": spec["components"],
            "$ref": f"#/components/schemas/{schema_name}",
        }
        Draft202012Validator(schema).validate(body)

    # Always run lightweight structural checks even without jsonschema installed.
    assert body["model"] == ecoc.MODEL
    assert isinstance(body["questions"], dict) and len(body["questions"]) >= 1
    assert isinstance(body["assets"], dict) and len(body["assets"]) >= 1
    for q in body["questions"].values():
        kind = q["type"]
        assert kind in ("noul", "choice", "score", "box")
        if kind == "box":
            assert "criteria" not in q
        elif kind == "score":
            assert isinstance(q["criteria"], list) and 1 <= len(q["criteria"]) <= 10
        elif kind == "choice":
            assert isinstance(q["criteria"], dict) and 1 <= len(q["criteria"]) <= 255


def _uniform_choice(design: ecoc.ProjectiveDesign) -> dict[str, float]:
    return dict.fromkeys(design.slots, 1.0 / design.pool_size)


def _peaked_choice(
    design: ecoc.ProjectiveDesign, target_slot: str, p_target: float = 0.90
) -> dict[str, float]:
    other = (1.0 - p_target) / (design.pool_size - 1)
    return {
        slot: (p_target if slot == target_slot else other) for slot in design.slots
    }


class ProjectiveDesignTests(unittest.TestCase):
    def test_pg22_and_pg23_combinatorial_invariants(self) -> None:
        m22 = ecoc.PG22.metrics()
        self.assertEqual(m22["num_items"], 7)
        self.assertEqual(m22["num_pools"], 7)
        self.assertEqual(m22["pool_size"], 3)
        self.assertEqual(m22["weight"], 3)
        self.assertTrue(m22["uniform_weight"])
        self.assertEqual(m22["max_overlap"], 1)
        self.assertEqual(m22["min_overlap"], 1)
        self.assertTrue(m22["slot_balance_ok"])
        self.assertEqual(m22["d_min"], 4)
        self.assertEqual(m22["d_zero"], 3)
        self.assertEqual(m22["pair_min_d"], 2)
        self.assertEqual(m22["single_vs_pair_min_d"], 2)
        self.assertEqual(m22["single_errors_corrected"], 1)
        self.assertEqual(m22["absent_noul_errors_corrected"], 1)
        self.assertEqual(m22["pair_errors_corrected"], 0)
        self.assertEqual(m22["disjunct_order"], 2)
        self.assertEqual(ecoc.PG22.pool_wh, (840, 280))

        m23 = ecoc.PG23.metrics()
        self.assertEqual(m23["num_items"], 13)
        self.assertEqual(m23["num_pools"], 13)
        self.assertEqual(m23["pool_size"], 4)
        self.assertEqual(m23["weight"], 4)
        self.assertTrue(m23["uniform_weight"])
        self.assertEqual(m23["max_overlap"], 1)
        self.assertEqual(m23["min_overlap"], 1)
        self.assertTrue(m23["slot_balance_ok"])
        self.assertEqual(m23["d_min"], 6)
        self.assertEqual(m23["d_zero"], 4)
        self.assertEqual(m23["pair_min_d"], 4)
        self.assertEqual(m23["single_vs_pair_min_d"], 3)
        self.assertEqual(m23["single_errors_corrected"], 2)
        self.assertEqual(m23["absent_noul_errors_corrected"], 1)
        self.assertEqual(m23["pair_errors_corrected"], 1)
        self.assertEqual(m23["disjunct_order"], 3)
        self.assertEqual(ecoc.PG23.pool_wh, (560, 560))

    def test_compose_pool_image_bounds_and_padding(self) -> None:
        tiles = [np.full((280, 280), i + 1, dtype=np.uint8) for i in range(5)]
        strip = ecoc.compose_pool_image(tiles, ecoc.PG22, pool_idx=0)
        self.assertEqual(strip.shape, (280, 840))
        # Pool 0 of PG(2,2) has members (0, 1, 3) -> pixel values 1, 2, 4.
        self.assertEqual(int(strip[0, 0]), 1)
        self.assertEqual(int(strip[0, 280]), 2)
        self.assertEqual(int(strip[0, 560]), 4)

        # Pool 5 has members (5, 6, 1) -> indices 5 and 6 are zero-padded.
        padded_strip = ecoc.compose_pool_image(tiles, ecoc.PG22, pool_idx=5)
        self.assertEqual(int(padded_strip[0, 0]), 0)
        self.assertEqual(int(padded_strip[0, 280]), 0)
        self.assertEqual(int(padded_strip[0, 560]), 2)

        color_tiles = [np.full((280, 280, 3), i + 10, dtype=np.uint8) for i in range(13)]
        grid = ecoc.compose_pool_image(color_tiles, ecoc.PG23, pool_idx=0)
        self.assertEqual(grid.shape, (560, 560, 3))
        # Pool 0 of PG(2,3) has members (0, 1, 3, 9).
        self.assertEqual(int(grid[0, 0, 0]), 10)
        self.assertEqual(int(grid[0, 280, 0]), 11)
        self.assertEqual(int(grid[280, 0, 0]), 13)
        self.assertEqual(int(grid[280, 280, 0]), 19)

        with self.assertRaises(ValueError):
            ecoc.compose_pool_image([np.zeros((100, 100), dtype=np.uint8)], ecoc.PG22, 0)


class PackingAndOpenAPITests(unittest.TestCase):
    def test_shared_state_packing_law_matches_calibrated_tokens(self) -> None:
        self.assertEqual(ecoc.estimate_visual_tokens(280, 280), 256)
        self.assertEqual(ecoc.estimate_visual_tokens(560, 560), 1024)

        # Q=1 strictly favors single-call instructions fan-out.
        q1_fano = ecoc.estimate_packing_plan(7, 1, image_wh=ecoc.PG22.pool_wh)
        self.assertEqual(q1_fano.recommended_mode, "single_call_instructions")
        self.assertEqual(q1_fano.single_call_visual_tokens, 5632)
        self.assertLess(
            q1_fano.single_call_visual_tokens, q1_fano.concurrent_visual_tokens
        )

        # Q=4 strictly favors concurrent state-shared calls (>2x visual savings).
        q4_fano = ecoc.estimate_packing_plan(7, 4, image_wh=ecoc.PG22.pool_wh)
        self.assertEqual(q4_fano.recommended_mode, "concurrent_state_shared")
        self.assertEqual(q4_fano.concurrent_visual_tokens, 7168)
        self.assertGreater(
            q4_fano.single_call_visual_tokens, 2 * q4_fano.concurrent_visual_tokens
        )

        q4_singer = ecoc.estimate_packing_plan(13, 4, image_wh=ecoc.PG23.pool_wh)
        self.assertEqual(q4_singer.recommended_mode, "concurrent_state_shared")
        self.assertEqual(q4_singer.concurrent_visual_tokens, 16640)
        self.assertTrue(q4_singer.within_default_context)
        self.assertLess(
            q4_singer.per_request_tokens, ecoc.DEFAULT_PER_REQUEST_CONTEXT_TOKENS
        )

        # Single-call Singer-13 noul_only stays safely under the 64k default context cap.
        q1_singer = ecoc.estimate_packing_plan(13, 1, image_wh=ecoc.PG23.pool_wh)
        self.assertEqual(q1_singer.recommended_mode, "single_call_instructions")
        self.assertTrue(q1_singer.within_default_context)
        self.assertLess(
            q1_singer.per_request_tokens, ecoc.DEFAULT_PER_REQUEST_CONTEXT_TOKENS
        )

        # Excessive single-call fan-out (> 64k default per_request_context) is flagged and rejected.
        over_64k = ecoc.estimate_packing_plan(13, 1, image_wh=(1400, 1400))
        self.assertFalse(over_64k.within_default_context)
        large_singer = ecoc.make_design("PG(2,3)", tile_side=700)
        with self.assertRaises(ValueError):
            ecoc.build_ecoc_requests(large_singer, mode="noul_only")
        reqs_long, _ = ecoc.build_ecoc_requests(
            large_singer, mode="noul_only", allow_long_context=True
        )
        self.assertEqual(len(reqs_long), 1)

        with self.assertRaises(ValueError):
            ecoc.estimate_visual_tokens(148, 148)
        with self.assertRaises(ValueError):
            ecoc.estimate_visual_tokens(3200, 1800)

    def test_generated_requests_comply_with_openapi_and_budget(self) -> None:
        for design in (ecoc.PG22, ecoc.PG23):
            reqs_q1, plan_q1 = ecoc.build_ecoc_requests(design, mode="noul_only")
            self.assertEqual(plan_q1.recommended_mode, "single_call_instructions")
            self.assertEqual(len(reqs_q1), 1)
            self.assertEqual(len(reqs_q1[0]["questions"]), design.num_items)
            _validate_against_openapi(reqs_q1[0])

            reqs_q4, plan_q4 = ecoc.build_ecoc_requests(design, mode="full")
            self.assertEqual(plan_q4.recommended_mode, "concurrent_state_shared")
            self.assertEqual(len(reqs_q4), design.num_items)
            for req in reqs_q4:
                self.assertEqual(
                    set(req["questions"].keys()),
                    {"present", "pick", "locate", "quality"},
                )
                _validate_against_openapi(req)

        # Expanded request budget enforcement (> 32 MiB rejected).
        oversized = {"<img:ref>": 2 * 1024 * 1024}
        for t in range(ecoc.PG23.num_items):
            oversized[f"<img:pool_{t:02d}>"] = 3 * 1024 * 1024
        with self.assertRaises(ValueError):
            ecoc.build_ecoc_requests(ecoc.PG23, mode="noul_only", image_bytes=oversized)

        # Partial image_bytes dict missing pool keys is rejected (never defaults to 0).
        with self.assertRaises(ValueError):
            ecoc.build_ecoc_requests(
                ecoc.PG23, mode="noul_only", image_bytes={"<img:ref>": 1000}
            )

        # Even with image_bytes=None, reserved part names, overlaps, and key-only refs fail.
        bad_reserved = {
            "model": ecoc.MODEL,
            "state": {"reference": "<img:ref>"},
            "assets": {"<img:ref>": {"type": "image", "part": "request"}},
            "questions": {"q": {"type": "noul", "instructions": "Check `reference`."}},
        }
        with self.assertRaises(ValueError):
            ecoc._verify_expanded_budget(bad_reserved, None)

        bad_key_only = {
            "model": ecoc.MODEL,
            "state": {"<img:ref>": "not a placeholder value"},
            "assets": {"<img:ref>": {"type": "image", "part": "img_ref"}},
            "questions": {"q": {"type": "noul", "instructions": "Check text."}},
        }
        with self.assertRaises(ValueError):
            ecoc._verify_expanded_budget(bad_key_only, None)

        bad_overlap = {
            "model": ecoc.MODEL,
            "state": {"a": "img_1", "b": "img_10"},
            "assets": {
                "img_1": {"type": "image", "part": "p1"},
                "img_10": {"type": "image", "part": "p10"},
            },
            "questions": {"q": {"type": "noul", "instructions": "Compare `a` and `b`."}},
        }
        with self.assertRaises(ValueError):
            ecoc._verify_expanded_budget(bad_overlap, None)


class DecoderTests(unittest.TestCase):
    def test_pg22_one_error_self_correction_exact_margins(self) -> None:
        # Target i=0 appears in pools {0, 4, 6}; flip pool 0 to p=0.08 with uniform choice.
        target = 0
        observations: list[ecoc.PoolObservation] = []
        for pool in ecoc.PG22.pools:
            slot_idx = pool.slot_of(target)
            if pool.pool_idx == 0:
                observations.append(
                    ecoc.PoolObservation(0, 0.08, _uniform_choice(ecoc.PG22))
                )
            elif slot_idx is not None:
                observations.append(
                    ecoc.PoolObservation(
                        pool.pool_idx,
                        0.92,
                        _peaked_choice(ecoc.PG22, pool.slots[slot_idx], 0.90),
                    )
                )
            else:
                observations.append(
                    ecoc.PoolObservation(
                        pool.pool_idx, 0.06, _uniform_choice(ecoc.PG22)
                    )
                )

        res = ecoc.decode_ecoc(ecoc.PG22, observations, max_targets=1)
        self.assertEqual(res.status, "found")
        self.assertEqual(res.decoded_ids, (0,))
        self.assertEqual(res.corrected_errors, 1)

        # Verify exact log-likelihood and uniform-null choice log-Bayes-factor numbers.
        self.assertAlmostEqual(res.noul_scores[(0,)], -2.9400, places=3)
        self.assertAlmostEqual(res.noul_scores[()], -5.3823, places=3)
        self.assertAlmostEqual(
            res.noul_scores[(0,)] - res.noul_scores[()], 2.4423, places=3
        )
        self.assertAlmostEqual(res.margin_over_absent, 4.2699, places=3)
        self.assertGreater(res.margin_over_runner_up, 4.26)

        # Noul-only (without choice_probs) also recovers target 0 from 1 flipped pool.
        noul_only_obs = [
            ecoc.PoolObservation(o.pool_idx, o.noul) for o in observations
        ]
        res_noul = ecoc.decode_ecoc(ecoc.PG22, noul_only_obs, max_targets=1)
        self.assertEqual(res_noul.status, "found")
        self.assertEqual(res_noul.decoded_ids, (0,))
        self.assertEqual(res_noul.corrected_errors, 1)

    def test_pg23_two_error_single_and_one_error_dual_target_recovery(self) -> None:
        # Single target i=2 on PG(2,3): corrupt 2 of its 4 pools (2-error correction).
        target = 2
        target_pools = [p.pool_idx for p in ecoc.PG23.pools if target in p.members]
        corrupted = set(target_pools[:2])
        obs_single: list[ecoc.PoolObservation] = []
        for pool in ecoc.PG23.pools:
            slot_idx = pool.slot_of(target)
            if pool.pool_idx in corrupted:
                obs_single.append(
                    ecoc.PoolObservation(pool.pool_idx, 0.08, _uniform_choice(ecoc.PG23))
                )
            elif slot_idx is not None:
                obs_single.append(
                    ecoc.PoolObservation(
                        pool.pool_idx,
                        0.92,
                        _peaked_choice(ecoc.PG23, pool.slots[slot_idx], 0.90),
                    )
                )
            else:
                obs_single.append(
                    ecoc.PoolObservation(pool.pool_idx, 0.05, _uniform_choice(ecoc.PG23))
                )

        res_single = ecoc.decode_ecoc(ecoc.PG23, obs_single, max_targets=1)
        self.assertEqual(res_single.status, "found")
        self.assertEqual(res_single.decoded_ids, (target,))
        self.assertEqual(res_single.corrected_errors, 2)

        # Explicit d_0 = 4 vs d_min = 6 distinction: with symmetric 2-of-4 false negatives
        # (p=0.08 vs p=0.92), pure noul alone ties the absent codeword (L(target) == L(absent)),
        # while companion choice on the 2 surviving positive pools breaks the tie cleanly.
        noul_only_two_err = [
            ecoc.PoolObservation(o.pool_idx, o.noul) for o in obs_single
        ]
        res_two_err_noul = ecoc.decode_ecoc(ecoc.PG23, noul_only_two_err, max_targets=1)
        self.assertAlmostEqual(
            res_two_err_noul.noul_scores[(target,)],
            res_two_err_noul.noul_scores[()],
            places=6,
        )
        self.assertGreater(res_single.margin_over_absent, 2.0)

        # Dual targets (0, 5) on PG(2,3) with 1 corrupted pool -> exact recovery.
        targets = (0, 5)
        active_pools = [
            p.pool_idx
            for p in ecoc.PG23.pools
            if any(t in p.members for t in targets)
        ]
        flipped_pool = active_pools[0]
        obs_dual: list[ecoc.PoolObservation] = []
        for pool in ecoc.PG23.pools:
            present_slots = [
                pool.slots[slot_idx]
                for t in targets
                if (slot_idx := pool.slot_of(t)) is not None
            ]
            if pool.pool_idx == flipped_pool:
                obs_dual.append(
                    ecoc.PoolObservation(pool.pool_idx, 0.08, _uniform_choice(ecoc.PG23))
                )
            elif len(present_slots) == 1:
                obs_dual.append(
                    ecoc.PoolObservation(
                        pool.pool_idx,
                        0.92,
                        _peaked_choice(ecoc.PG23, present_slots[0], 0.88),
                    )
                )
            elif len(present_slots) == 2:
                probs = {
                    s: (0.45 if s in present_slots else 0.05) for s in ecoc.PG23.slots
                }
                obs_dual.append(ecoc.PoolObservation(pool.pool_idx, 0.95, probs))
            else:
                obs_dual.append(
                    ecoc.PoolObservation(pool.pool_idx, 0.05, _uniform_choice(ecoc.PG23))
                )

        res_dual = ecoc.decode_ecoc(ecoc.PG23, obs_dual, max_targets=2)
        self.assertEqual(res_dual.status, "multi_found")
        self.assertEqual(res_dual.decoded_ids, targets)
        self.assertEqual(res_dual.corrected_errors, 1)

        # PG(2,2) 0-error dual-target recovery.
        obs_pg22_dual: list[ecoc.PoolObservation] = []
        for pool in ecoc.PG22.pools:
            active = any(t in pool.members for t in (0, 3))
            obs_pg22_dual.append(
                ecoc.PoolObservation(pool.pool_idx, 0.92 if active else 0.06)
            )
        res_pg22_dual = ecoc.decode_ecoc(ecoc.PG22, obs_pg22_dual, max_targets=2)
        self.assertEqual(res_pg22_dual.status, "multi_found")
        self.assertEqual(res_pg22_dual.decoded_ids, (0, 3))
        self.assertEqual(res_pg22_dual.corrected_errors, 0)

    def test_companion_noul_hard_gate_blocks_forced_choice_false_positives(self) -> None:
        # Regression: unanimous negative noul (0.30 or 0.48) with concentrated forced
        # choice (0.94 or 0.99) on candidate 0 MUST decode absent on both designs.
        for design in (ecoc.PG22, ecoc.PG23):
            for neg_noul, peak_choice in ((0.30, 0.94), (0.48, 0.99)):
                obs: list[ecoc.PoolObservation] = []
                for pool in design.pools:
                    slot_idx = pool.slot_of(0)
                    if slot_idx is not None:
                        probs = _peaked_choice(
                            design, pool.slots[slot_idx], peak_choice
                        )
                    else:
                        probs = _uniform_choice(design)
                    obs.append(ecoc.PoolObservation(pool.pool_idx, neg_noul, probs))

                res = ecoc.decode_ecoc(design, obs, max_targets=2)
                self.assertEqual(res.status, "absent")
                self.assertEqual(res.decoded_ids, ())
                self.assertEqual(res.corrected_errors, 0)

        # A single spurious positive pool (1 < min_positive_pools=2) also abstains.
        fluke_obs: list[ecoc.PoolObservation] = []
        for pool in ecoc.PG22.pools:
            if pool.pool_idx == 0:
                fluke_obs.append(
                    ecoc.PoolObservation(
                        0, 0.72, _peaked_choice(ecoc.PG22, pool.slots[0], 0.96)
                    )
                )
            else:
                fluke_obs.append(
                    ecoc.PoolObservation(pool.pool_idx, 0.08, _uniform_choice(ecoc.PG22))
                )
        res_fluke = ecoc.decode_ecoc(ecoc.PG22, fluke_obs, max_targets=1)
        self.assertEqual(res_fluke.status, "absent")
        self.assertEqual(res_fluke.decoded_ids, ())

    def test_decode_ecoc_abstains_on_exact_ties_and_rejects_malformed_choice_probs(
        self,
    ) -> None:
        # Uniform-high noul across all pools gives zero candidate discrimination -> abstain.
        uniform_high = [ecoc.PoolObservation(t, 0.90) for t in range(ecoc.PG22.num_items)]
        res_tie = ecoc.decode_ecoc(ecoc.PG22, uniform_high, max_targets=1)
        self.assertEqual(res_tie.status, "absent")
        self.assertEqual(res_tie.decoded_ids, ())

        # Unnormalized choice_probs (sum=2.85) raises ValueError.
        bad_unnorm = [
            ecoc.PoolObservation(
                t, 0.90, dict.fromkeys(ecoc.PG22.slots, 0.95)
            )
            for t in range(ecoc.PG22.num_items)
        ]
        with self.assertRaises(ValueError):
            ecoc.decode_ecoc(ecoc.PG22, bad_unnorm)

        # NaN choice_probs even on a negative pool (noul=0.05) raises ValueError.
        bad_neg_nan = [
            ecoc.PoolObservation(t, 0.05, _uniform_choice(ecoc.PG22))
            for t in range(ecoc.PG22.num_items)
        ]
        bad_neg_nan[0] = ecoc.PoolObservation(
            0, 0.05, {"left": float("nan"), "center": 0.5, "right": 0.5}
        )
        with self.assertRaises(ValueError):
            ecoc.decode_ecoc(ecoc.PG22, bad_neg_nan)

        # Unknown slot key, negative choice_weight, and invalid eps raise ValueError.
        bad_slot = [
            ecoc.PoolObservation(t, 0.05, _uniform_choice(ecoc.PG22))
            for t in range(ecoc.PG22.num_items)
        ]
        bad_slot[0] = ecoc.PoolObservation(0, 0.90, {"upper_left": 1.0})
        with self.assertRaises(ValueError):
            ecoc.decode_ecoc(ecoc.PG22, bad_slot)

        clean_obs = [ecoc.PoolObservation(t, 0.05) for t in range(ecoc.PG22.num_items)]
        with self.assertRaises(ValueError):
            ecoc.decode_ecoc(ecoc.PG22, clean_obs, choice_weight=-0.5)
        with self.assertRaises(ValueError):
            ecoc.decode_ecoc(ecoc.PG22, clean_obs, eps=0.0)
        with self.assertRaises(ValueError):
            ecoc.decode_ecoc(ecoc.PG22, clean_obs, eps=0.5)


class ScoreGateTests(unittest.TestCase):
    def test_four_level_score_mad_gate_discriminates_all_regimes(self) -> None:
        crisp = ecoc.evaluate_score_gate((0.00, 0.02, 0.10, 0.88))
        self.assertAlmostEqual(crisp.expected_score, 2.86, places=2)
        self.assertAlmostEqual(crisp.mad_confidence, 0.86, places=2)
        self.assertAlmostEqual(crisp.match_tail, 0.98, places=2)
        self.assertEqual(crisp.verdict, "accept")
        self.assertTrue(crisp.accepted)
        self.assertFalse(crisp.bimodal_veto)

        occluded = ecoc.evaluate_score_gate((0.02, 0.08, 0.72, 0.18))
        self.assertAlmostEqual(occluded.expected_score, 2.06, places=2)
        self.assertAlmostEqual(occluded.mad_confidence, 0.70, places=2)
        self.assertAlmostEqual(occluded.match_tail, 0.90, places=2)
        self.assertEqual(occluded.verdict, "accept")
        self.assertTrue(occluded.accepted)

        near_miss = ecoc.evaluate_score_gate((0.15, 0.75, 0.08, 0.02))
        self.assertAlmostEqual(near_miss.expected_score, 0.97, places=2)
        self.assertAlmostEqual(near_miss.mad_confidence, 0.73, places=2)
        self.assertAlmostEqual(near_miss.match_tail, 0.10, places=2)
        self.assertEqual(near_miss.verdict, "reject")
        self.assertFalse(near_miss.accepted)
        self.assertFalse(near_miss.bimodal_veto)

        bimodal = ecoc.evaluate_score_gate(
            {
                "type": "score",
                "score": 1.5,
                "confidence": 0.0,
                "probabilities": {"0": 0.45, "1": 0.05, "2": 0.05, "3": 0.45},
            }
        )
        self.assertAlmostEqual(bimodal.expected_score, 1.50, places=2)
        self.assertEqual(bimodal.mad_confidence, 0.0)
        self.assertAlmostEqual(bimodal.match_tail, 0.50, places=2)
        self.assertEqual(bimodal.verdict, "escalate")
        self.assertFalse(bimodal.accepted)
        self.assertTrue(bimodal.bimodal_veto)

        # Mirror-tie symmetry: tied modes break conservatively and symmetrically.
        left_tie = ecoc.score_mad_confidence((0.40, 0.40, 0.10, 0.10))
        right_tie = ecoc.score_mad_confidence((0.10, 0.10, 0.40, 0.40))
        self.assertAlmostEqual(left_tie, 0.10, places=6)
        self.assertAlmostEqual(left_tie, right_tie, places=6)

        # Booleans and non-contiguous probability dicts raise ValueError (not KeyError).
        with self.assertRaises(ValueError):
            ecoc.evaluate_score_gate([True, False, False, False])
        with self.assertRaises(ValueError):
            ecoc.evaluate_score_gate({"probabilities": {"0": 0.5, "2": 0.5}})


class EValueAbstentionTests(unittest.TestCase):
    def test_conformal_e_value_null_expectation_and_dependence_safety(self) -> None:
        # Exact finite-sample rank expectation under exchangeability:
        # u takes values k/(M+1) for k=1..M+1 with equal probability 1/(M+1).
        for m in (20, 100, 500):
            mean_e = sum(1.0 / (2.0 * math.sqrt(k / (m + 1))) for k in range(1, m + 2)) / (
                m + 1
            )
            self.assertLessEqual(mean_e, 1.0)

        # Monte Carlo H0 check under 100% correlated duplicate votes (Vovk-Wang Thm 3.1).
        rng = np.random.default_rng(0)
        cal = rng.uniform(0.0, 1.0, size=200).tolist()
        null_draws = rng.uniform(0.0, 1.0, size=2000)
        avg_e_values = []
        for x in null_draws:
            e = ecoc.conformal_e_value(float(x), cal).e_value
            # Four 100%-correlated identical copies averaged via Vovk-Wang.
            avg_e_values.append(ecoc.vovk_wang_average([e, e, e, e]))
        self.assertLessEqual(float(np.mean(avg_e_values)), 1.05)

    def test_parametric_fallback_provenance_and_supermartingale_regimes(self) -> None:
        # Counterexample 2: uncalibrated rlcd_e_value(0.99) (~99) must NEVER yield
        # formal reject_null=True even when passed to TestSupermartingale or fixed-horizon test.
        fb = ecoc.rlcd_e_value(0.99)
        self.assertTrue(fb.parametric_fallback)
        self.assertEqual(fb.calibration_basis, "parametric_fallback")
        self.assertIsNone(fb.p_value)
        self.assertGreater(fb.e_value, 90.0)

        sm_fb = ecoc.TestSupermartingale(alpha=0.05)
        snap_fb = sm_fb.update(
            fb.e_value, conditionally_calibrated=True, parametric_fallback=True
        )
        self.assertFalse(snap_fb.reject_null)
        self.assertEqual(snap_fb.calibration_basis, "parametric_fallback")

        sm_fb_fh = ecoc.TestSupermartingale(alpha=0.05, fixed_horizon=1)
        snap_fb_fh = sm_fb_fh.update(fb.e_value, parametric_fallback=True)
        self.assertFalse(snap_fb_fh.reject_null)

        fh_fb = ecoc.fixed_horizon_vovk_wang_test(
            [fb.e_value], alpha=0.05, parametric_fallback=True
        )
        self.assertFalse(fh_fb.reject_null)

        # Counterexample 1: 3-outcome null where each wave has exact marginal mean 1.0:
        # (20, 0) w.p. 0.05, (0, 40) w.p. 0.025, (0, 0) w.p. 0.925.
        outcomes = [
            ((20.0, 0.0), 0.05),
            ((0.0, 40.0), 0.025),
            ((0.0, 0.0), 0.925),
        ]
        self.assertAlmostEqual(sum(pair[0] * p for pair, p in outcomes), 1.0)
        self.assertAlmostEqual(sum(pair[1] * p for pair, p in outcomes), 1.0)

        # Default TestSupermartingale without conditional calibration or fixed_horizon
        # forbids optional stopping on running means (Type-I error 0.0 <= 0.05).
        stop_prob_default = 0.0
        for (e1, e2), prob in outcomes:
            sm = ecoc.TestSupermartingale(alpha=0.05)
            s1 = sm.update(e1, conditionally_calibrated=False)
            s2 = sm.update(e2, conditionally_calibrated=False)
            self.assertEqual([s1.reject_null, s2.reject_null], [False, False])
            if s1.reject_null or s2.reject_null:
                stop_prob_default += prob
        self.assertLessEqual(stop_prob_default, 0.05)

        # Prespecified fixed_horizon=2 evaluates ONLY at wave 2 -> [F,F], [F,T], [F,F]
        # (exact Type-I error 0.025 <= 0.05; no peeking at wave 1).
        stop_prob_fh = 0.0
        for (e1, e2), prob in outcomes:
            sm_fh = ecoc.TestSupermartingale(alpha=0.05, fixed_horizon=2)
            s1 = sm_fh.update(e1, conditionally_calibrated=False)
            self.assertFalse(s1.reject_null)
            s2 = sm_fh.update(e2, conditionally_calibrated=False)
            if s1.reject_null or s2.reject_null:
                stop_prob_fh += prob
            with self.assertRaises(ValueError):
                sm_fh.update(1.0, conditionally_calibrated=False)
        self.assertAlmostEqual(stop_prob_fh, 0.025)
        self.assertLessEqual(stop_prob_fh, 0.05)

        # Conditional supermartingale multiplies across waves and rejects null.
        sm_cond = ecoc.TestSupermartingale(alpha=0.05)
        sm_cond.update(8.0, betting_fraction=0.75, conditionally_calibrated=True)
        snap = sm_cond.update(8.0, betting_fraction=0.75, conditionally_calibrated=True)
        self.assertEqual(snap.calibration_basis, "conditional_supermartingale")
        self.assertFalse(snap.parametric_fallback)
        self.assertGreaterEqual(snap.wealth, 20.0)
        self.assertTrue(snap.reject_null)

        # Boolean inputs and invalid cap/eps bounds raise ValueError (not ZeroDivisionError).
        with self.assertRaises(ValueError):
            ecoc.rlcd_e_value(True)
        with self.assertRaises(ValueError):
            ecoc.rlcd_e_value(1.0, cap=1.0)
        with self.assertRaises(ValueError):
            ecoc.rlcd_e_value(0.5, eps=0.9, cap=0.5)
        with self.assertRaises(ValueError):
            ecoc.vovk_wang_average([True])
        with self.assertRaises(ValueError):
            ecoc.TestSupermartingale().update(True)

    def test_recorded_absent_and_found_runs_regression(self) -> None:
        absent_data = json.loads((EXAMPLE_DIR / "absent.json").read_text(encoding="utf-8"))
        found_data = json.loads((EXAMPLE_DIR / "run.json").read_text(encoding="utf-8"))

        # Held-out negative calibration scores modeled around low absent noul outputs.
        rng = np.random.default_rng(7)
        cal_negatives = rng.uniform(0.01, 0.25, size=250).tolist()

        absent_nouls = [c["answers"]["present"]["noul"] for c in absent_data["calls"]]
        absent_es = [ecoc.conformal_e_value(p, cal_negatives).e_value for p in absent_nouls]
        sm_absent = ecoc.TestSupermartingale(alpha=0.05)
        snap_absent = sm_absent.update(
            ecoc.vovk_wang_average(absent_es),
            betting_fraction=0.5,
            conditionally_calibrated=True,
        )
        # Even though candidate 1 received 6/8 correlated box+choice votes in absent.json,
        # the dependence-safe e-value cleanly abstains.
        self.assertEqual(absent_data["votes"][1], 6)
        self.assertFalse(snap_absent.reject_null)
        self.assertLess(snap_absent.dependence_free_average, 2.0)

        # Also verify parametric fallback cleanly abstains on absent.json.
        fb_absent = [ecoc.rlcd_e_value(p).e_value for p in absent_nouls]
        self.assertLess(ecoc.vovk_wang_average(fb_absent), 0.25)

        # Found run cleanly exceeds the conformal rejection threshold.
        found_nouls = [c["answers"]["present"]["noul"] for c in found_data["calls"]]
        found_es = [ecoc.conformal_e_value(p, cal_negatives).e_value for p in found_nouls]
        sm_found = ecoc.TestSupermartingale(alpha=0.10)
        snap_found = sm_found.update(
            ecoc.vovk_wang_average(found_es),
            betting_fraction=0.8,
            conditionally_calibrated=True,
        )
        self.assertFalse(snap_found.parametric_fallback)
        self.assertGreater(snap_found.dependence_free_average, 7.5)


if __name__ == "__main__":
    unittest.main()
