"""Offline checks for disagreement between tight and contextual views."""

import threading
import unittest
from unittest.mock import Mock, patch

import cv2 as cv
import numpy as np

from jev_finder import jev, pyramid


def _answer(
    *,
    show=0.90,
    hide=0.03,
    exact=0.91,
    grade=2.7,
    score_probs=None,
    subject=0.92,
    literal=0.9,
    pattern=0.94,
    span=(0.32, 0.32, 0.68, 0.68),
):
    probs = {
        "exact_match": exact,
        "similar_decoy": (1 - exact) * 0.8,
        "wrong_object": (1 - exact) * 0.2,
    }
    choice = {"choice": max(probs, key=probs.get), "probabilities": probs}
    box = dict(zip(("left", "top", "right", "bottom"), span))
    id_score = {"score": grade}
    if score_probs is not None:
        id_score["probabilities"] = score_probs
    return {
        "show": {"noul": show},
        "hide": {"noul": hide},
        "box": {"box": box},
        "tight_box": {"box": box},
        "id_choice_fwd": choice,
        "id_choice_rev": choice,
        "id_score": id_score,
        "id_subject": {"noul": subject},
        "id_literal": {"noul": literal},
        "id_pattern": {"noul": pattern},
    }


class ContextVerificationTests(unittest.TestCase):
    def setUp(self):
        self.board = np.full((420, 610, 3), 32, dtype=np.uint8)
        self.anchor = (151, 176, 50, 50)
        self.board[176:226, 151:201] = 215
        self.events = []
        self.client = Mock()

    def wave(
        self,
        first,
        wide=None,
        *,
        find_all=False,
        references=None,
        recentered=None,
        sources=(),
        shifted=None,
    ):
        initial_views = iter([first] if recentered is None else [first, recentered])
        hide_replies = iter([r for r in (first, recentered, wide) if r is not None])
        ask_lock = threading.Lock()

        def ask(state, questions, images):
            jev.multipart(state, questions, images)
            ref_counts = jev.count_asset_references(state, questions, list(images))
            self.assertTrue(
                all(count == 1 for count in ref_counts.values()),
                f"Expected every image referenced once, got {ref_counts}",
            )

            def decode(tag):
                return cv.imdecode(
                    np.frombuffer(images[tag].data, np.uint8),
                    cv.IMREAD_GRAYSCALE,
                )

            if set(questions) == {"hide0", "hide1"}:
                # Isolated causal deletion batch for _relocate_query.
                self.assertIsNotNone(shifted, "unexpected shifted search")
                self.assertEqual(state, {"target": "a rider on a bicycle"})
                self.assertEqual(set(images), {"img-mask-0", "img-mask-1"})
                answers = {}
                for k in (0, 1):
                    q = questions[f"hide{k}"]
                    self.assertEqual(q["instructions"]["view"], f"img-mask-{k}")
                    self.assertNotIn(
                        "ignoring any images", q["instructions"]["question"].lower()
                    )
                    erased = decode(f"img-mask-{k}")
                    self.assertLess(int(erased.max()), 175)
                    answers[f"hide{k}"] = {"noul": shifted[k][1]}
                return {"answers": answers}

            if "detail0" in questions:
                self.assertIsNotNone(shifted, "unexpected shifted search")
                self.assertEqual(
                    state, {"target": "a rider on a bicycle", "view": "img-view-0"}
                )
                self.assertEqual(set(images), {"img-view-0"})
                self.assertNotIn("hide0", questions)
                self.assertNotIn("view", questions["show0"]["instructions"])
                self.assertNotIn("view", questions["detail0"]["instructions"])
                self.assertNotIn("view", questions["box0"]["instructions"])

                visible = decode("img-view-0")
                x, y, w, h = cv.boundingRect(cv.inRange(visible, 195, 255))
                height, width = visible.shape
                # Scale-4 view makes the 50x50 anchor ~25% of width; scale-6 makes it ~16.7%.
                view_idx = 0 if (w / width) >= 0.20 else 1
                show, _hide, detail = shifted[view_idx]
                answers = {
                    "show0": {"noul": show},
                    "detail0": {"noul": detail},
                    "box0": {
                        "box": {
                            "left": x / width,
                            "top": y / height,
                            "right": (x + w) / width,
                            "bottom": (y + h) / height,
                        }
                    },
                }
                self.assertEqual(set(answers), set(questions))
                return {"answers": answers}

            if set(questions) == {"hide0"}:
                # Isolated causal deletion batch for verify_query.
                self.assertNotIn("closeup", state)
                self.assertNotIn("specimen", state)
                self.assertNotIn("view", state)
                self.assertEqual(
                    questions["hide0"]["instructions"]["closeup"], "img-hide-0"
                )
                self.assertNotIn(
                    "ignoring any images",
                    questions["hide0"]["instructions"]["question"].lower(),
                )
                expected = {"img-hide-0"}
                if references:
                    self.assertEqual(state["reference_image"], "img-ref-0")
                    expected.add("img-ref-0")
                self.assertEqual(set(images), expected)
                with ask_lock:
                    reply = next(hide_replies, None)
                self.assertIsNotNone(reply, "unexpected extra hide request")
                return {"answers": {"hide0": reply["hide"]}}

            context = "tight_box0" not in questions
            with ask_lock:
                reply = wide if context else next(initial_views)
            self.assertIsNotNone(reply, "unexpected extra request")
            if references:
                self.assertEqual(state["reference_image"], "img-ref-0")
                self.assertIn(
                    "`reference_image`",
                    questions["id_subject0"]["instructions"]["question"],
                )
            self.assertEqual(state["closeup"], "img-view-0")
            self.assertNotIn("hide0", questions)
            self.assertFalse(any(k.startswith("img-hide-") for k in images))
            for q in questions.values():
                self.assertNotIn("closeup", q["instructions"])
                self.assertNotIn("specimen", q["instructions"])
            if context:
                expected = {"img-view-0"}
                if references:
                    expected.add("img-ref-0")
                self.assertEqual(set(images), expected)
                self.assertNotIn("specimen", state)
                self.assertIn(
                    "`closeup`",
                    questions["id_subject0"]["instructions"]["question"],
                )
                self.assertEqual(
                    list(questions["id_choice_fwd0"]["criteria"]),
                    list(reversed(questions["id_choice_rev0"]["criteria"])),
                )
            else:
                self.assertEqual(state["specimen"], "img-tight-0")
                self.assertIn(
                    "`specimen`",
                    questions["id_subject0"]["instructions"]["question"],
                )
            return {"answers": {name: reply[name[:-1]] for name in questions}}

        self.client.ask.side_effect = ask
        region = {
            "proposal": self.anchor,
            "coarse": self.anchor,
            "score": 0.85,
            "confidence": 0.9,
            "support": 1,
        }
        with patch.object(pyramid, "refine_query", return_value=[region]):
            _, checks, hits, waves = pyramid._run_refine_and_verify_wave(
                self.client,
                self.board,
                "a rider on a bicycle",
                [
                    dict(region, score=s, box_xywh=[i * 20, 0, 400, 400])
                    for i, s in enumerate(sources)
                ]
                or [region],
                find_all=find_all,
                max_matches=12,
                emit=self.events.append,
                reference_images=references,
                check_index_offset=7,
            )
        count = 1 + int(recentered is not None)
        self.assertEqual(waves, 1 + count + int(wide is not None))
        self.assertEqual(len(checks), count)
        self.assertEqual([e["index"] for e in self.events], list(range(7, 7 + count)))
        self.assertEqual(self.events[-1]["accepted"], bool(hits))
        return checks[-1]

    def test_context_can_recover_a_relationship_with_the_same_mask(self):
        result = self.wave(
            _answer(show=0.79, hide=0.07, exact=0.79, grade=1.86, subject=0.43),
            _answer(span=(0.24, 0.23, 0.81, 0.72)),
        )
        self.assertTrue(result["accepted"])
        self.assertGreater(result["estimate"][2], self.anchor[2])
        (event,) = self.events
        self.assertEqual(event["verification_method"], "context_retry")
        self.assertEqual(event["first_check"]["rejection_reasons"], ["subject"])
        self.assertTrue(event["first_check"]["causal_passed"])
        self.assertEqual(event["first_check"]["identity_subject"], 0.43)
        self.assertEqual(result["coarse"], result["first_check"]["coarse"])
        self.assertGreater(result["box_xywh"][2], result["first_check"]["box_xywh"][2])
        calls = self.client.ask.call_args_list
        show_img = [c.args[2]["img-view-0"] for c in calls if "img-view-0" in c.args[2]][-1]
        hide_img = [c.args[2]["img-hide-0"] for c in calls if "img-hide-0" in c.args[2]][-1]
        show, hide = [
            cv.imdecode(np.frombuffer(img.data, np.uint8), cv.IMREAD_COLOR)
            for img in (show_img, hide_img)
        ]
        self.assertGreater(show[224, 224, 0], 200)
        self.assertLess(abs(int(hide[224, 224, 0]) - pyramid.NEUTRAL_MASK_VALUE), 4)
        np.testing.assert_array_equal(show[:80], hide[:80])

    def test_high_contrast_lookalike_needs_fresh_identity_and_location(self):
        first = _answer(show=0.81, hide=0.02, exact=0.26, grade=1.2)
        for wide, reason in (
            (_answer(), None),
            (_answer(span=(0, 0, 0.29, 0.29)), "location"),
            (_answer(span=(0, 0, 1, 1)), "location"),
            (_answer(literal=0.17), "attributes"),
            (_answer(pattern=0.22), "pattern"),
            (_answer(grade=1.79), "identity score"),
            (_answer(hide=0.77), "mask"),
        ):
            with self.subTest(reason=reason):
                self.events.clear()
                result = self.wave(first, wide, find_all=True)
                self.assertEqual(result["accepted"], reason is None)
                self.assertEqual("estimate" in result, result["accepted"])
                if reason:
                    self.assertIn(reason, result["rejection_reasons"])

    def test_small_subject_with_low_visibility_needs_new_proof(self):
        result = self.wave(
            _answer(show=0.39, hide=0.03, exact=0.64, grade=1.56),
            _answer(),
            find_all=True,
        )
        self.assertIn("visibility", result["first_check"]["rejection_reasons"])
        self.assertTrue(result["accepted"])

    def test_confirmed_fragment_can_expand_even_when_mask_leaves_context_visible(self):
        result = self.wave(
            _answer(grade=2.2),
            _answer(hide=0.65, span=(0.24, 0.2, 0.88, 0.75)),
            find_all=True,
        )
        self.assertTrue(result["accepted"])
        self.assertFalse(result["context_check"]["causal_passed"])
        self.assertGreater(result["estimate"][2], self.anchor[2])

    def test_context_rejects_a_tentative_find_all_lookalike_before_emission(self):
        result = self.wave(
            _answer(grade=1.87), _answer(exact=0.12, grade=1.1), find_all=True
        )
        self.assertTrue(result["first_check"]["accepted"])
        self.assertFalse(result["accepted"])
        self.assertIn("choice", self.events[0]["rejection_reasons"])

    def test_recentered_proposals_use_the_same_identity_review_in_both_modes(self):
        for find_all in (True, False):
            with self.subTest(find_all=find_all):
                self.events.clear()
                result = self.wave(
                    _answer(show=0.63, hide=0.18, span=(0.05, 0.05, 0.36, 0.36)),
                    _answer(literal=0.1),
                    find_all=find_all,
                    recentered=_answer(grade=2.16),
                )
                self.assertEqual(self.events[0]["rejection_reasons"], ["geometry"])
                self.assertTrue(result["recentered"])
                self.assertTrue(result["first_check"]["accepted"])
                self.assertFalse(result["accepted"])
                self.assertIn("attributes", result["rejection_reasons"])

    def test_unrelated_location_cannot_confirm_a_borderline_positive(self):
        result = self.wave(_answer(grade=2.1), _answer(span=(0.01, 0.01, 0.27, 0.32)))
        self.assertFalse(result["accepted"])
        self.assertIn("location", result["rejection_reasons"])

    def test_agreeing_views_do_not_make_one_object_ambiguous(self):
        first = {"estimate": (10, 10, 16, 80), "score": 0.93, "causal_drop": 0.88}
        second = dict(first, estimate=(19, 10, 16, 80))
        self.assertEqual(pyramid._dedupe_hits([first, second], 4), [first])
        self.assertIs(pyramid._select_dominant_hit([first, second]), first)

    def test_clear_and_absent_candidates_do_not_trigger_extra_calls(self):
        self.assertTrue(self.wave(_answer(), find_all=True)["accepted"])
        self.events.clear()
        self.assertFalse(
            self.wave(_answer(show=0.15, exact=0.2, grade=1.2))["accepted"]
        )
        # 2 candidates x (1 unmasked + 1 isolated hide) = 4 calls; zero context/relocate calls.
        self.assertEqual(self.client.ask.call_count, 4)

    def test_reference_is_reused_on_review_and_cannot_be_voted_away(self):
        result = self.wave(
            _answer(grade=1.7, exact=0.58),
            _answer(literal=0.2),
            references=[self.board],
            sources=[0.85, 0.94],
        )
        self.assertFalse(result["accepted"])
        calls = self.client.ask.call_args_list
        self.assertGreaterEqual(len(calls), 4)
        ref0 = calls[0].args[2]["img-ref-0"]
        for call in calls[1:]:
            self.assertIs(ref0, call.args[2]["img-ref-0"])

    def test_low_visibility_can_be_rechecked_without_changing_the_query(self):
        check = self.wave(
            _answer(show=0.16, exact=0.25, grade=1.2),
            _answer(literal=0.31, show=0.43),
            sources=[0.86, 0.91],
            shifted=[(0.87, 0.07, 0.82), (0.90, 0.23, 0.95)],
        )
        self.assertTrue(check["accepted"])
        self.assertEqual(check["verification_method"], "relocated")
        self.assertEqual((check["score"], check["hidden"]), (0.87, 0.07))
        self.assertFalse(check["first_check"]["causal_passed"])
        self.assertFalse(check["context_check"]["identity_passed"])
        self.assertEqual(check["source_scores"], [0.91, 0.86])
        self.assertEqual(self.events[0]["relocations"], check["relocations"])
        self.assertEqual(
            pyramid._format_match(check)["relocations"], check["relocations"]
        )
        a, b = check["relocations"]
        self.assertNotEqual(a["region"], b["region"])
        for v in (a, b):
            np.testing.assert_allclose(v["proposal"], self.anchor, atol=1)

        # Find One replaces streamed candidates with the final event. The
        # same verification evidence must survive that replacement.
        events = []
        with (
            patch.object(pyramid, "frontier_query", return_value=([self.anchor], [])),
            patch.object(
                pyramid, "_locate_tile_with_ior", return_value=[{"score": 0.9}]
            ),
            patch.object(
                pyramid, "_subdivide_and_locate_tiles", return_value=([], [], 0)
            ),
            patch.object(
                pyramid,
                "_run_refine_and_verify_wave",
                return_value=([], [check], [check], 2),
            ),
        ):
            result = pyramid.search_query(
                self.client, self.board, "a rider on a bicycle", on_event=events.append
            )
        self.assertEqual(events[-1]["type"], "complete")
        (match,) = events[-1]["matches"]
        self.assertEqual(match["verification_method"], "relocated")
        self.assertEqual(match["relocations"], result["relocations"])

    def test_two_negative_attributes_need_a_shifted_deletion(self):
        result = self.wave(
            _answer(literal=0.02),
            _answer(literal=0.02),
            sources=[0.74],
            shifted=[(0.95, 0.90, 0.85), (0.90, 0.87, 0.90)],
        )
        self.assertFalse(result["accepted"])
        self.assertIn("attributes", result["rejection_reasons"])

    def test_centered_lookalike_cannot_survive_two_negative_searches(self):
        result = self.wave(
            _answer(grade=2.2),
            _answer(grade=2.3),
            find_all=True,
            sources=[0.91, 0.8],
            shifted=[(0.31, 0.15, 0.27), (0.24, 0.15, 0.18)],
        )
        self.assertFalse(result["accepted"])
        self.assertNotIn("estimate", result)
        self.assertIn("weak corroboration", result["rejection_reasons"])
        self.assertTrue(result["first_check"]["accepted"])
        self.assertTrue(result["context_check"]["accepted"])

    def test_a_forced_box_cannot_outvote_a_negative_companion(self):
        for show, detail, expected in [(0.21, 0.21, False), (0.37, 0.29, True)]:
            with self.subTest(show=show):
                self.events.clear()
                result = self.wave(
                    _answer(grade=2.2),
                    _answer(grade=2.3),
                    sources=[0.85, 0.8],
                    shifted=[(0.9, 0.1, 0.9), (show, 0.13, detail)],
                )
                self.assertEqual(result["accepted"], expected)
                self.assertEqual(
                    "negative shifted view" in result["rejection_reasons"], not expected
                )

    def test_uncertain_tiles_do_not_turn_a_failed_identity_into_a_hit(self):
        check = self.wave(
            _answer(exact=0.61, grade=2.1),
            _answer(exact=0.55, grade=1.85),
            sources=[0.63, 0.57],
            shifted=[(0.85, 0.13, 0.83), (0.77, 0.16, 0.79)],
        )
        self.assertFalse(check["accepted"])
        self.assertIn("identity score", check["rejection_reasons"])

    def test_weak_tile_needs_a_shifted_deletion_to_confirm_centered_identity(self):
        for hide, expected in [(0.2, True), (0.76, False)]:
            with self.subTest(hide=hide):
                self.events.clear()
                result = self.wave(
                    _answer(grade=2.3),
                    _answer(grade=2.3),
                    sources=[0.45],
                    shifted=[(0.6, hide, 0.45), (0.44, 0.22, 0.34)],
                )
                self.assertEqual(result["accepted"], expected)

    def test_nested_boxes_recover_the_subject_without_counting_its_surroundings(self):
        anchor = (20, 20, 100, 65)
        subject = (51, 31, 35, 28)
        first = {
            "coarse": anchor,
            "proposal": subject,
            "box_xywh": [0, 0, 200, 200],
            "source_scores": [0.84, 0.8],
            "identity_pattern": 0.9,
            "identity_score": 2.15,
            "identity_exact_prob": 0.88,
            "identity_subject": 0.93,
            "causal_passed": True,
            "accepted": False,
            "score": 0.93,
            "hidden": 0.04,
            "causal_drop": 0.89,
            "rejection_reasons": ["location"],
        }

        def view(box):
            return {
                "proposal": box,
                "show": 0.9,
                "hide": 0.03,
                "detail": 0.86,
                "overlap": pyramid.iou(anchor, box),
            }

        views = [view(subject), view((24, 22, 90, 63))]
        for paired, pattern, second, expected in (
            (True, 0.9, views[1], True),
            (False, 0.9, views[1], False),
            (True, 0.2, views[1], False),
            (True, 0.9, view((89, 22, 28, 30)), False),
            (True, 0.9, dict(views[1], show=0.1, detail=0.1), False),
        ):
            with self.subTest(paired=paired, pattern=pattern, second=second):
                c = dict(first, causal_passed=paired, identity_pattern=pattern)
                result = pyramid._resolve_relocation(
                    c, c, c, [views[0], second], self.board.shape
                )
                self.assertEqual(result["accepted"], expected)
                if expected:
                    self.assertEqual(result["proposal"], subject)
                    self.assertEqual(result["coarse"], anchor)
                    self.assertTrue(pyramid._same_hit_box(result["estimate"], subject))

    def test_detail_retry_uses_the_actual_box_even_when_tight_overlap_is_high(self):
        detail = (71, 43, 22, 19)
        first = {
            "coarse": (10, 10, 150, 80),
            "proposal": detail,
            "overlap": 0.89,
            "causal_passed": False,
            "identity_exact_prob": 0.84,
            "identity_subject": 0.83,
            "source_scores": [0.79],
        }
        check = {"accepted": False, "first_check": first}
        for box, score, expected in (
            (detail, 0.8, detail),
            (detail, 0.01, None),
            ((20, 20, 22, 19), 0.8, None),
        ):
            with self.subTest(box=box, score=score):
                proposal = {"proposal": box, "score": score}
                self.assertEqual(pyramid._detail_retry(check, [proposal]), expected)
        check["accepted"] = True
        self.assertIsNone(
            pyramid._detail_retry(check, [{"proposal": detail, "score": 0.85}])
        )

    def test_mixed_presence_requires_consistent_extent_after_identity_conflict(self):
        # Both crops return boxes. Only one shift sees the subject clearly.
        # A substantially larger second box must not validate a lookalike.
        check = self.wave(
            _answer(exact=0.15, grade=1.1, subject=0.2),
            _answer(grade=2.2),
            sources=[0.62, 0.55, 0.22],
            shifted=[(0.86, 0.07, 0.8), (0.55, 0.12, 0.59)],
        )
        self.assertTrue(check["accepted"])
        first, second = check["relocations"]
        larger = (141, 166, 70, 70)
        changed = dict(
            second, proposal=larger, overlap=pyramid.iou(larger, self.anchor)
        )
        result = pyramid._resolve_relocation(
            check["first_check"], check, check, [first, changed], self.board.shape
        )
        self.assertFalse(result["accepted"])
        self.assertIn("weak corroboration", result["rejection_reasons"])

    def test_confirmed_subject_with_one_uncertain_view_requires_mask_evidence(self):
        for hide, expected in [(0.2, True), (0.6, False)]:
            with self.subTest(hide=hide):
                self.events.clear()
                check = self.wave(
                    _answer(show=0.24, exact=0.36, grade=1.3),
                    _answer(show=0.61, exact=0.86, grade=1.85),
                    sources=[0.85],
                    shifted=[(0.64, hide, 0.46), (0.86, 0.54, 0.79)],
                )
                self.assertEqual(check["accepted"], expected)

    def test_repeated_locations_require_distinct_tiles_and_a_real_deletion(self):
        uncertain = _answer(show=0.58, grade=1.65, literal=0.35)
        aligned = [(0.52, 0.30, 0.61), (0.57, 0.35, 0.64)]
        for scores, centered, expected in (
            ([0.48], uncertain, False),
            ([0.48, 0.44, 0.32], uncertain, True),
            ([0.48, 0.44, 0.32], _answer(show=0.58, grade=2.27), True),
            ([0.48, 0.44, 0.32], _answer(show=0.41, grade=1.8), False),
            ([0.48, 0.44, 0.32], _answer(show=0.58, grade=1.8, pattern=0.1), False),
            ([0.48, 0.44, 0.32], _answer(show=0.58, grade=1.8, subject=0.06), False),
        ):
            with self.subTest(scores=scores, centered=centered):
                self.events.clear()
                self.assertEqual(
                    self.wave(centered, centered, sources=scores, shifted=aligned)[
                        "accepted"
                    ],
                    expected,
                )

    def test_repeated_masked_searches_get_one_vote_per_source(self):
        same = {"proposal": self.anchor, "box_xywh": [0, 0, 300, 300], "score": 0.4}
        other = dict(same, box_xywh=[0, 100, 300, 300], score=0.5)
        unrelated = dict(other, proposal=[0, 0, 5, 6], score=0.99)
        votes = pyramid._source_scores(
            self.anchor, [same, dict(same, score=0.7), other, unrelated], []
        )
        self.assertEqual(votes, [0.7, 0.5])

    def test_disjoint_parts_of_one_proposal_cannot_confirm_each_other(self):
        check = self.wave(
            _answer(grade=2.22),
            _answer(),
            sources=[0.9],
            shifted=[(0.92, 0.05, 0.95)] * 2,
        )
        self.assertTrue(check["accepted"])
        split = [
            dict(v, proposal=(x, 176, 16, 50), overlap=0.32)
            for v, x in zip(check["relocations"], [151, 185], strict=True)
        ]
        failed = pyramid._resolve_relocation(
            check, check["context_check"], check, split, self.board.shape
        )
        self.assertFalse(failed["accepted"])
        self.assertEqual(failed["rejection_reasons"], ["unstable location"])

    def test_only_a_valid_refinement_can_transfer_tile_evidence(self):
        tile = {"box_xywh": (0, 0, 400, 400), "score": 0.88}
        for origin, score, expected in [
            ((60, 60, 250, 250), 0.8, [0.88]),
            ((60, 60, 250, 250), 0.06, []),
            ((195, 60, 200, 250), 0.8, []),
        ]:
            refined = {"coarse": origin, "proposal": self.anchor, "score": score}
            self.assertEqual(
                pyramid._source_scores(
                    self.anchor, [dict(tile, proposal=origin)], [refined]
                ),
                expected,
            )

    def test_clamped_duplicate_views_are_not_counted(self):
        self.assertEqual(
            pyramid._relocate_query(
                self.client, self.board, "marker", (10, 10, 240, 240), []
            ),
            [],
        )
        self.client.ask.assert_not_called()

    def test_weak_depiction_requires_same_location_and_consistent_detail(self):
        first = _answer(
            show=0.34, hide=0.04, subject=0.8, literal=0.3, grade=1.24, exact=0.28
        )
        wide = _answer(
            show=0.47, hide=0.03, subject=0.47, literal=0.4, grade=1.6, exact=0.48
        )
        for detail, expected in [(0.63, True), (0.17, False)]:
            with self.subTest(detail=detail):
                self.events.clear()
                hit = self.wave(
                    first,
                    wide,
                    sources=[0.36, 0.29, 0.58],
                    shifted=[(0.43, 0.26, 0.64), (0.44, 0.31, detail)],
                )
                self.assertEqual(hit["accepted"], expected)
                self.assertTrue(hit["causal_passed"])

    def test_near_tie_needs_a_clear_leader_in_both_earlier_and_shifted_views(self):
        def hit(x, score, drop, source, detail):
            return {
                "estimate": [x, 20, 30, 42],
                "score": score,
                "causal_drop": drop,
                "source_scores": [source],
                "relocations": [{"detail": d} for d in detail],
            }

        leader = hit(10, 0.93, 0.89, 0.95, [0.93, 0.9])
        for source, detail, drop, expected in [
            (0.61, [0.62, 0.64], 0.63, leader),
            (0.91, [0.62, 0.64], 0.63, None),
            (0.61, [0.83, 0.9], 0.63, None),
            (0.61, [0.62, 0.64], 0.82, None),
        ]:
            runner = hit(170, 0.78, drop, source, detail)
            self.assertIs(pyramid._select_dominant_hit([leader, runner]), expected)

    def test_oversized_parent_votes_capped_to_one_rejects_similar_decoy_detail(self):
        # Regression (Issue #126 / PR #112): a 250x250 parent scene with two tile
        # votes (0.91, 0.86) refined down to a 50x50 detail (IoU = 0.04) MUST cap
        # inherited parent-scene votes to at most ONE so full_context cannot rescue
        # a similar_decoy detail whose centered views both failed identity.
        parent = (60, 60, 250, 250)
        detail = self.anchor  # (151, 176, 50, 50), IoU(parent, detail) == 0.04
        self.assertAlmostEqual(pyramid.iou(parent, detail), 0.04, places=4)
        parent_regions = [
            {
                "box_xywh": [0, 0, 400, 400],
                "proposal": parent,
                "score": 0.91,
                "confidence": 0.9,
            },
            {
                "box_xywh": [40, 0, 400, 400],
                "proposal": parent,
                "score": 0.86,
                "confidence": 0.9,
            },
        ]
        refined = [
            {
                "coarse": parent,
                "proposal": detail,
                "score": 0.85,
                "confidence": 0.9,
                "support": 2,
            }
        ]
        self.assertEqual(
            pyramid._source_scores(detail, parent_regions, refined), [0.91]
        )

        # End-to-end: both centered views vote similar_decoy (exact=0.02, literal=0.02, grade=1/3).
        decoy_centered = _answer(
            show=0.80, hide=0.04, exact=0.02, grade=1.0 / 3.0, subject=0.85, literal=0.02
        )

        def ask(state, questions, images):
            jev.multipart(state, questions, images)
            if set(questions) == {"hide0", "hide1"}:
                self.assertEqual(state, {"target": "a rider on a bicycle"})
                self.assertEqual(set(images), {"img-mask-0", "img-mask-1"})
                return {"answers": {"hide0": {"noul": 0.04}, "hide1": {"noul": 0.04}}}
            if "detail0" in questions:
                self.assertEqual(set(images), {"img-view-0"})
                visible = cv.imdecode(
                    np.frombuffer(images["img-view-0"].data, np.uint8),
                    cv.IMREAD_GRAYSCALE,
                )
                x, y, w, h = cv.boundingRect(cv.inRange(visible, 195, 255))
                height, width = visible.shape
                return {
                    "answers": {
                        "show0": {"noul": 0.90},
                        "detail0": {"noul": 0.88},
                        "box0": {
                            "box": {
                                "left": x / width,
                                "top": y / height,
                                "right": (x + w) / width,
                                "bottom": (y + h) / height,
                            }
                        },
                    }
                }
            if set(questions) == {"hide0"}:
                self.assertNotIn("closeup", state)
                self.assertNotIn("specimen", state)
                self.assertEqual(set(images), {"img-hide-0"})
                return {"answers": {"hide0": decoy_centered["hide"]}}
            return {"answers": {name: decoy_centered[name[:-1]] for name in questions}}

        self.client.ask.side_effect = ask
        with patch.object(pyramid, "refine_query", return_value=refined):
            _, checks, hits, _ = pyramid._run_refine_and_verify_wave(
                self.client,
                self.board,
                "a rider on a bicycle",
                parent_regions,
                find_all=False,
                max_matches=12,
                emit=self.events.append,
            )
        self.assertEqual(hits, [])
        self.assertFalse(checks[-1]["accepted"])
        self.assertEqual(checks[-1]["source_scores"], [0.91])
        self.assertEqual(checks[-1]["identity_choice"], "similar_decoy")

    def test_relocated_acceptance_never_leaves_similar_decoy_with_identity_passed(self):
        # Genuine 2 direct source tiles + 2 clear shifted views + shifted deletion:
        # when centered views voted similar_decoy, relocated acceptance records
        # centered_identity_choice="similar_decoy" and updates identity_choice="relocated_match".
        decoy_view = _answer(
            show=0.16, hide=0.03, exact=0.20, grade=1.2, subject=0.85, literal=0.31
        )
        check = self.wave(
            decoy_view,
            decoy_view,
            sources=[0.91, 0.86],
            shifted=[(0.87, 0.07, 0.82), (0.90, 0.23, 0.95)],
        )
        self.assertTrue(check["accepted"])
        self.assertTrue(check["identity_passed"])
        self.assertEqual(check["verification_method"], "relocated")
        self.assertEqual(check["centered_identity_choice"], "similar_decoy")
        self.assertEqual(check["identity_choice"], "relocated_match")
        self.assertEqual(
            pyramid._format_match(check)["centered_identity_choice"], "similar_decoy"
        )
        self.assertEqual(
            pyramid._format_match(check)["identity_choice"], "relocated_match"
        )
        # When wide already voted exact_match, identity_choice stays exact_match.
        self.events.clear()
        exact_relocated = self.wave(
            _answer(show=0.16, exact=0.25, grade=1.2),
            _answer(literal=0.31, show=0.43),
            sources=[0.86, 0.91],
            shifted=[(0.87, 0.07, 0.82), (0.90, 0.23, 0.95)],
        )
        self.assertTrue(exact_relocated["accepted"])
        self.assertEqual(exact_relocated["centered_identity_choice"], "exact_match")
        self.assertEqual(exact_relocated["identity_choice"], "exact_match")

    def test_physically_disjoint_tile_cannot_supply_source_vote_or_rescue_decoy(self):
        # P1 #3 regression: anchor (151, 176, 50, 50) ends at x=201; a physically
        # disjoint tile [210, 0, 400, 400] (zero intersection with anchor) must NEVER
        # supply a direct OR inherited source tile vote.
        detail = self.anchor  # (151, 176, 50, 50)
        parent = (60, 60, 250, 250)
        disjoint_tile = [210, 0, 400, 400]
        covering_tile = [0, 0, 400, 400]
        self.assertEqual(pyramid.iou(disjoint_tile, detail), 0.0)

        # 1) Direct disjoint tile proposing detail -> rejected.
        self.assertEqual(
            pyramid._source_scores(
                detail,
                [{"box_xywh": disjoint_tile, "proposal": detail, "score": 0.90}],
                [],
            ),
            [],
        )
        # 2) Inherited disjoint tile proposing oversized parent -> rejected.
        refined = [
            {
                "coarse": parent,
                "proposal": detail,
                "score": 0.85,
                "confidence": 0.9,
                "support": 2,
            }
        ]
        self.assertEqual(
            pyramid._source_scores(
                detail,
                [{"box_xywh": disjoint_tile, "proposal": parent, "score": 0.90}],
                refined,
            ),
            [],
        )
        # 3) One genuinely covering tile + one physically disjoint tile -> ONLY 1 vote,
        # so full_context cannot rescue a similar_decoy into relocated_match!
        mixed_regions = [
            {
                "box_xywh": covering_tile,
                "proposal": detail,
                "score": 0.91,
                "confidence": 0.9,
            },
            {
                "box_xywh": disjoint_tile,
                "proposal": detail,
                "score": 0.90,
                "confidence": 0.9,
            },
        ]
        self.assertEqual(pyramid._source_scores(detail, mixed_regions, []), [0.91])
        decoy = _answer(
            show=0.16, hide=0.03, exact=0.20, grade=1.2, subject=0.85, literal=0.31
        )
        direct_refined = [
            {
                "coarse": detail,
                "proposal": detail,
                "score": 0.85,
                "confidence": 0.9,
                "support": 2,
            }
        ]

        def ask(state, questions, images):
            jev.multipart(state, questions, images)
            if set(questions) == {"hide0", "hide1"}:
                return {"answers": {"hide0": {"noul": 0.05}, "hide1": {"noul": 0.06}}}
            if "detail0" in questions:
                visible = cv.imdecode(
                    np.frombuffer(images["img-view-0"].data, np.uint8),
                    cv.IMREAD_GRAYSCALE,
                )
                x, y, w, h = cv.boundingRect(cv.inRange(visible, 195, 255))
                height, width = visible.shape
                return {
                    "answers": {
                        "show0": {"noul": 0.90},
                        "detail0": {"noul": 0.88},
                        "box0": {
                            "box": {
                                "left": x / width,
                                "top": y / height,
                                "right": (x + w) / width,
                                "bottom": (y + h) / height,
                            }
                        },
                    }
                }
            if set(questions) == {"hide0"}:
                return {"answers": {"hide0": decoy["hide"]}}
            return {"answers": {name: decoy[name[:-1]] for name in questions}}

        self.client.ask.side_effect = ask
        with patch.object(pyramid, "refine_query", return_value=direct_refined):
            _, checks, hits, _ = pyramid._run_refine_and_verify_wave(
                self.client,
                self.board,
                "a rider on a bicycle",
                mixed_regions,
                find_all=False,
                max_matches=12,
                emit=self.events.append,
            )
        self.assertEqual(hits, [])
        self.assertFalse(checks[-1]["accepted"])
        self.assertEqual(checks[-1]["source_scores"], [0.91])
        self.assertEqual(checks[-1]["identity_choice"], "similar_decoy")

    def test_dual_bimodal_score_veto_blocks_relocation_and_subject_proof(self):
        # P2 #7 regression: when BOTH centered views trigger MAD bimodal score veto
        # ([0.30, 0.0, 0.0, 0.70] -> score=2.10, MAD conf=0.10 < 0.30), neither
        # _relocation_proof nor _subject_proof may rescue the candidate.
        bimodal_probs = {"0": 0.30, "1": 0.0, "2": 0.0, "3": 0.70}
        self.assertAlmostEqual(jev.score_mad_confidence(bimodal_probs), 0.10, places=4)
        bimodal_view = _answer(
            show=0.90,
            hide=0.04,
            exact=0.90,
            grade=2.10,
            score_probs=bimodal_probs,
            subject=0.92,
            literal=0.90,
            pattern=0.94,
        )
        check = self.wave(
            bimodal_view,
            bimodal_view,
            sources=[0.92, 0.89],
            shifted=[(0.92, 0.04, 0.90), (0.90, 0.05, 0.88)],
        )
        self.assertFalse(check["accepted"])
        self.assertIn("bimodal score", check["first_check"]["rejection_reasons"])
        self.assertIn("bimodal score", check["rejection_reasons"])
        self.assertIsNone(
            pyramid._relocation_proof(
                check["first_check"],
                check,
                check["relocations"],
                1.0,
            )
        )
        self.assertIsNone(
            pyramid._subject_proof(
                check["first_check"],
                check,
                check["relocations"],
            )
        )

        # Direct unit check on _subject_proof with nested boxes + dual bimodal veto.
        nested_first = dict(
            check["first_check"],
            coarse=(20, 20, 100, 65),
            proposal=(51, 31, 35, 28),
            box_xywh=[0, 0, 200, 200],
            source_scores=[0.92, 0.89],
            causal_passed=True,
        )
        nested_wide = dict(nested_first)
        nested_views = [
            {
                "proposal": (51, 31, 35, 28),
                "show": 0.92,
                "hide": 0.03,
                "detail": 0.90,
                "overlap": pyramid.iou((20, 20, 100, 65), (51, 31, 35, 28)),
                "region": [0, 0, 200, 200],
            },
            {
                "proposal": (24, 22, 90, 63),
                "show": 0.90,
                "hide": 0.04,
                "detail": 0.88,
                "overlap": pyramid.iou((20, 20, 100, 65), (24, 22, 90, 63)),
                "region": [0, 0, 200, 200],
            },
        ]
        self.assertIsNone(
            pyramid._subject_proof(nested_first, nested_wide, nested_views)
        )

        # Positive control: if wide is peaked (not bimodal), recovery still works.
        self.events.clear()
        peaked_wide = _answer(
            show=0.90,
            hide=0.04,
            exact=0.90,
            grade=2.70,
            score_probs={"0": 0.0, "1": 0.05, "2": 0.20, "3": 0.75},
            subject=0.92,
            literal=0.90,
            pattern=0.94,
        )
        recovered = self.wave(
            bimodal_view,
            peaked_wide,
            sources=[0.92, 0.89],
            shifted=[(0.92, 0.04, 0.90), (0.90, 0.05, 0.88)],
        )
        self.assertTrue(recovered["accepted"])
