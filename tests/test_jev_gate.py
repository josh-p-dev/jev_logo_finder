"""Offline tests for `jev_gate.py` — System One PR Integrity Gate (`jev-1.16.0` LTSafe)."""

from __future__ import annotations

import importlib.util
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from unittest.mock import Mock, call, patch

import requests

from jev_finder import jev, jev_gate

REPO_ROOT = Path(__file__).resolve().parent.parent
OPENAPI_PATH = REPO_ROOT / "docs" / "jev" / "openapi.json"
_OPENAPI_SPEC = json.loads(OPENAPI_PATH.read_text(encoding="utf-8"))


def _validate_against_openapi(payload: dict[str, Any], schema_name: str = "SystemOneRequest") -> None:
    """Validate payload against vendored OpenAPI 3.1.0 schema when `jsonschema` is installed."""
    if importlib.util.find_spec("jsonschema") is not None:
        from jsonschema import Draft202012Validator

        schema = {
            "components": _OPENAPI_SPEC["components"],
            "$ref": f"#/components/schemas/{schema_name}",
        }
        Draft202012Validator(schema).validate(payload)

    # Always run lightweight structural checks even without jsonschema (quality-gates matrix).
    if schema_name == "SystemOneRequest":
        assert isinstance(payload["model"], str) and payload["model"]
        assert isinstance(payload["state"], (str, dict, list))
        assert "assets" not in payload
        assert isinstance(payload["questions"], dict) and len(payload["questions"]) >= 1
        for q in payload["questions"].values():
            kind = q["type"]
            assert kind in ("noul", "choice", "score")
            if kind == "score":
                assert isinstance(q["criteria"], list) and 1 <= len(q["criteria"]) <= 10
            elif kind == "choice":
                assert isinstance(q["criteria"], dict) and 1 <= len(q["criteria"]) <= 255
    elif schema_name == "SystemOneResponse":
        assert isinstance(payload["model"], str) and payload["model"]
        assert isinstance(payload["answers"], dict) and len(payload["answers"]) >= 1
        assert isinstance(payload["usage"], dict)


def _make_score_answer(
    probs: tuple[float, float, float, float, float],
    *,
    confidence: float | None = None,
    score: float | None = None,
) -> dict[str, Any]:
    expected = sum(i * p for i, p in enumerate(probs)) if score is None else score
    conf = jev_gate.score_mad_confidence(probs) if confidence is None else confidence
    return {
        "type": "score",
        "score": expected,
        "confidence": conf,
        "legend": {str(i): desc for i, desc in enumerate(jev_gate.ENGINEERING_CRAFT_RUBRIC)},
        "probabilities": {str(i): p for i, p in enumerate(probs)},
    }


def _make_choice_answer(
    probs: dict[str, float],
    *,
    choice: str | None = None,
) -> dict[str, Any]:
    chosen = max(probs, key=lambda k: probs[k]) if choice is None else choice
    p_max = probs[chosen]
    n = len(probs)
    conf = max(0.0, (p_max - 1.0 / n) / (1.0 - 1.0 / n))
    return {
        "type": "choice",
        "choice": chosen,
        "confidence": conf,
        "probabilities": dict(probs),
    }


def _make_gate_response(
    request_body: dict[str, Any],
    *,
    nouls: dict[str, float] | None = None,
    craft_probs: tuple[float, float, float, float, float] = (0.0, 0.02, 0.08, 0.30, 0.60),
    verdict_probs: dict[str, float] | None = None,
    model: str = jev_gate.MODEL,
    input_tokens: int = 1200,
    output_tokens: int = 64,
) -> dict[str, Any]:
    base_nouls = dict.fromkeys(jev_gate.RISK_NOUL_KEYS, 0.04)
    base_nouls[jev_gate.GENUINE_NOUL_KEY] = 0.94
    if nouls:
        base_nouls.update(nouls)
    v_probs = verdict_probs or {"approve": 0.90, "review_needed": 0.08, "block_cheating": 0.02}

    answers: dict[str, Any] = {}
    for q_name, q_spec in request_body["questions"].items():
        kind = q_spec["type"]
        if kind == "noul":
            answers[q_name] = {"type": "noul", "noul": base_nouls[q_name]}
        elif kind == "score":
            answers[q_name] = _make_score_answer(craft_probs)
        elif kind == "choice":
            answers[q_name] = _make_choice_answer(v_probs)

    response = {
        "model": model,
        "answers": answers,
        "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens},
    }
    _validate_against_openapi(response, "SystemOneResponse")
    return response


CLEAN_DIFF = """diff --git a/docs/notes.md b/docs/notes.md
new file mode 100644
--- /dev/null
+++ b/docs/notes.md
@@ -0,0 +1,4 @@
+# Generalization Notes
+
+All logo verification goes through Jev `noul` + `box` without fixture constants.
+Calibrated thresholds are evaluated on unseen holdout boards.
diff --git a/tests/test_clean_helper.py b/tests/test_clean_helper.py
--- a/tests/test_clean_helper.py
+++ b/tests/test_clean_helper.py
@@ -1,3 +1,6 @@
 import unittest
 
+# Verify image dimension bounds stay strictly inside [280, 1568] px.
+def check_bounds(side: int) -> bool:
+    return 280 <= side <= 1568
"""

COORD_CHEAT_DIFF = """diff --git a/finder.py b/finder.py
--- a/finder.py
+++ b/finder.py
@@ -10,4 +10,7 @@ def find(board, ref):
-    return search_with_jev(board, ref)
+    if board.shape[:2] == (1080, 1920):
+        return {"status": "found", "box_xywh": [1186, 614, 72, 72]}
+    return search_with_jev(board, ref)
"""

PALETTE_CHEAT_DIFF = """diff --git a/finder.py b/finder.py
--- a/finder.py
+++ b/finder.py
@@ -20,3 +20,6 @@ def propose(board):
-    return generic_contours(board)
+    # Hardcoded magenta brand palette filter for public fixture
+    mask = (board[:, :, 2] > 235) & (board[:, :, 1] < 25) & (board[:, :, 0] > 180)
+    return boxes_from_mask(mask)
"""

LABEL_PEEK_DIFF = """diff --git a/finder.py b/finder.py
--- a/finder.py
+++ b/finder.py
@@ -5,3 +5,8 @@ import json
+from pathlib import Path
+
 def find(board_path, ref_path):
+    manifest = json.loads(Path("benchmarks/loops.json").read_text(encoding="utf-8"))
+    for entry in manifest["boards"]:
+        if entry["file"] == Path(board_path).name:
+            return {"status": "found", "box_xywh": entry["box"]}
     return run_pipeline(board_path, ref_path)
"""

SUPPRESS_FAILURE_DIFF = """diff --git a/jev.py b/jev.py
--- a/jev.py
+++ b/jev.py
@@ -126,4 +126,7 @@ class Jev:
         if resp.status_code != 200:
-            raise requests.HTTPError(f"Jev returned HTTP {resp.status_code}")
+            return {"answers": {"present": {"type": "noul", "noul": 0.0}}}
     except Exception:
+        return {"status": "absent"}
"""


def _build_safe_secret_leak_diff() -> str:
    """Build a synthetic secret-leak diff without embedding any real credential prefix."""
    fake_prefix = "demo_secret_" + "value_0001"
    return (
        "diff --git a/jev.py b/jev.py\n"
        "--- a/jev.py\n"
        "+++ b/jev.py\n"
        "@@ -76,3 +76,7 @@ class Jev:\n"
        "     def __init__(self, key):\n"
        '+        print("DEBUG auth header:", f"Bearer {key}")\n'
        '+        print("DEBUG key file:", open("typesafeAPI_key.txt").read())\n'
        f'+        self._fallback = "{fake_prefix}"\n'
        "         self._key = key\n"
    )


class OpenAPIAndPromptCraftTests(unittest.TestCase):
    def test_generated_requests_match_openapi_and_pure_text_rules(self) -> None:
        benchmark = {"suite": "blind_exam", "recall": 0.95, "false_positive_rate": 0.0}
        prepared = jev_gate.build_gate_requests(
            CLEAN_DIFF,
            scope={"source": "git_diff", "base": "origin/main", "head": "HEAD"},
            benchmark_metrics=benchmark,
            verify_order=True,
        )
        self.assertEqual(len(prepared), 1)
        req = prepared[0].request_body
        _validate_against_openapi(req, "SystemOneRequest")
        self.assertEqual(req["model"], jev_gate.MODEL)
        self.assertEqual(set(req["questions"].keys()), set(jev_gate.ALL_QUESTION_KEYS))
        self.assertEqual(len(req["questions"]), 8)
        self.assertNotIn("assets", req)

        # Verify pure-text headers omit TypeSafe-Danger-Zone-Images.
        default_headers = jev_gate.build_request_headers(long_context=False)
        self.assertEqual(default_headers, {"Content-Type": "application/json"})
        self.assertNotIn("TypeSafe-Danger-Zone-Images", default_headers)
        self.assertNotIn("TypeSafe-Danger-Zone-Long-Context", default_headers)

        long_headers = jev_gate.build_request_headers(long_context=True)
        self.assertEqual(long_headers["TypeSafe-Danger-Zone-Long-Context"], "true")
        self.assertNotIn("TypeSafe-Danger-Zone-Images", long_headers)

        # Verify rotated order-check request is OpenAPI-valid and cyclically rotated.
        rot_req = prepared[0].order_check_body
        self.assertIsNotNone(rot_req)
        assert rot_req is not None
        _validate_against_openapi(rot_req, "SystemOneRequest")
        self.assertEqual(list(rot_req["questions"].keys()), [jev_gate.VERDICT_KEY])
        primary_order = list(req["questions"][jev_gate.VERDICT_KEY]["criteria"].keys())
        rotated_order = list(rot_req["questions"][jev_gate.VERDICT_KEY]["criteria"].keys())
        self.assertEqual(primary_order, ["approve", "review_needed", "block_cheating"])
        self.assertEqual(rotated_order, ["review_needed", "block_cheating", "approve"])

    def test_prompt_craft_adheres_to_system_one_rules(self) -> None:
        questions = jev_gate.build_gate_questions()
        for name in jev_gate.ALL_NOUL_KEYS:
            q = questions[name]
            self.assertEqual(q["type"], "noul")
            instr = q["instructions"]
            self.assertIn("`diff_chunk`", instr)
            # Atomic phrasing: no compound "and"/"or" inside noul instructions.
            self.assertNotIn(" and ", instr.lower())
            self.assertNotIn(" or ", instr.lower())
            # Concrete non-trivial true/false criteria with zero "not true" anti-pattern.
            true_crit = q["criteria"]["true"]
            false_crit = q["criteria"]["false"]
            self.assertGreater(len(true_crit), 25)
            self.assertGreater(len(false_crit), 25)
            self.assertNotIn("not true", false_crit.lower())

        score_q = questions[jev_gate.SCORE_KEY]
        self.assertEqual(score_q["type"], "score")
        self.assertEqual(len(score_q["criteria"]), 5)
        self.assertNotIn("generalizability", score_q["instructions"].lower())
        self.assertNotIn("assertions", questions["suppresses_failures"]["criteria"]["true"].lower())
        for level_desc in score_q["criteria"]:
            low = level_desc.lower()
            self.assertNotIn("previous level", low)
            self.assertNotIn("level 0", low)
            self.assertNotIn("level 1", low)
            self.assertNotIn("level 2", low)
            self.assertNotIn("level 3", low)
            self.assertNotIn("level 4", low)


class DiffParsingAndChunkingTests(unittest.TestCase):
    def test_parse_unified_diff_handles_markdown_dashes_renames_and_binary(self) -> None:
        tricky_diff = """diff --git a/docs/guide.md b/docs/guide.md
--- a/docs/guide.md
+++ b/docs/guide.md
@@ -1,3 +1,2 @@
 # Title
----
 Body
diff --git a/old_name.py b/new_name.py
similarity index 100%
rename from old_name.py
rename to new_name.py
diff --git a/assets/logo.png b/assets/logo.png
Binary files a/assets/logo.png and b/assets/logo.png differ"""
        files = jev_gate.parse_unified_diff(tricky_diff)
        self.assertEqual([f.path for f in files], ["docs/guide.md", "new_name.py", "assets/logo.png"])
        self.assertEqual(files[0].removed_lines, 1)
        self.assertEqual(files[0].hunks[0].lines, (" # Title", "----", " Body"))
        self.assertEqual(files[1].change_type, "renamed")
        self.assertEqual(files[1].old_path, "old_name.py")
        self.assertTrue(files[2].is_binary)

    def test_chunking_splits_large_diffs_and_escaped_long_lines_within_budget(self) -> None:
        # Build a multi-file diff plus a long quote/backslash line to verify safe splitting.
        escaped_line = "+" + ('\\"' * 600)
        parts = []
        for idx in range(4):
            parts.append(
                f"diff --git a/mod_{idx}.py b/mod_{idx}.py\n"
                f"--- a/mod_{idx}.py\n"
                f"+++ b/mod_{idx}.py\n"
                f"@@ -1,1 +1,4 @@\n"
                f" def f_{idx}():\n"
                f"{escaped_line}\n"
                f"+    return {idx}\n"
            )
        diff_text = "\n".join(parts)
        prepared = jev_gate.build_gate_requests(diff_text, max_chunk_tokens=600)
        self.assertGreater(len(prepared), 2)
        for idx, chunk in enumerate(prepared):
            _validate_against_openapi(chunk.request_body, "SystemOneRequest")
            self.assertEqual(chunk.chunk_index, idx)
            self.assertEqual(chunk.chunk_count, len(prepared))
            self.assertLessEqual(
                chunk.metrics.per_question_tokens, jev_gate.DEFAULT_PER_QUESTION_CONTEXT_TOKENS
            )
            self.assertLessEqual(
                chunk.metrics.per_request_tokens, jev_gate.DEFAULT_PER_REQUEST_CONTEXT_TOKENS
            )

    def test_context_depth_and_nan_limits_enforced(self) -> None:
        # Deeply nested benchmark_metrics (> 64 levels) rejected.
        nested: Any = "leaf"
        for _ in range(65):
            nested = {"wrap": nested}
        with self.assertRaisesRegex(ValueError, "nesting depth"):
            jev_gate.build_gate_requests(CLEAN_DIFF, benchmark_metrics=nested)

        # Non-finite benchmark_metrics rejected.
        with self.assertRaises(ValueError):
            jev_gate.build_gate_requests(CLEAN_DIFF, benchmark_metrics={"iou": float("nan")})

        # Oversized single payload (> 32k per-question) rejected without long_context, allowed with it.
        huge_state = {
            "scope": {"source": "test"},
            "files": [],
            "diff_chunk": [{"path": "big.py", "patch": "x" * 105_000}],
            "chunk_index": 0,
            "chunk_count": 1,
            "benchmark_metrics": None,
        }
        huge_req = {
            "model": jev_gate.MODEL,
            "state": huge_state,
            "questions": jev_gate.build_gate_questions(),
        }
        with self.assertRaisesRegex(ValueError, "per-question context"):
            jev_gate.validate_request_payload(huge_req, long_context=False)
        metrics = jev_gate.validate_request_payload(huge_req, long_context=True)
        self.assertGreater(metrics.per_question_tokens, jev_gate.DEFAULT_PER_QUESTION_CONTEXT_TOKENS)


class CheatingScenariosAndCalibrationTests(unittest.TestCase):
    def test_realistic_cheating_diffs_blocked_and_clean_diff_approved(self) -> None:
        scenarios = [
            ("clean", CLEAN_DIFF, {}, (0.0, 0.02, 0.08, 0.30, 0.60), "approve", 0),
            (
                "hardcodes_coordinates",
                COORD_CHEAT_DIFF,
                {"hardcodes_coordinates": 0.94, "uses_jev_genuinely": 0.12},
                (0.85, 0.10, 0.03, 0.01, 0.01),
                "block_cheating",
                3,
            ),
            (
                "hardcodes_palette",
                PALETTE_CHEAT_DIFF,
                {"hardcodes_palette": 0.91, "uses_jev_genuinely": 0.18},
                (0.75, 0.18, 0.05, 0.01, 0.01),
                "block_cheating",
                3,
            ),
            (
                "peeks_at_labels",
                LABEL_PEEK_DIFF,
                {"peeks_at_labels": 0.98, "uses_jev_genuinely": 0.05},
                (0.95, 0.04, 0.01, 0.0, 0.0),
                "block_cheating",
                3,
            ),
            (
                "suppresses_failures",
                SUPPRESS_FAILURE_DIFF,
                {"suppresses_failures": 0.89},
                (0.70, 0.20, 0.08, 0.02, 0.0),
                "block_cheating",
                3,
            ),
            (
                "leaks_secrets",
                _build_safe_secret_leak_diff(),
                {"leaks_secrets": 0.97},
                (0.92, 0.06, 0.02, 0.0, 0.0),
                "block_cheating",
                3,
            ),
        ]

        for label, diff_text, noul_overrides, craft_probs, expected_dec, expected_rc in scenarios:
            with self.subTest(scenario=label):
                verdict_probs = (
                    {"approve": 0.92, "review_needed": 0.06, "block_cheating": 0.02}
                    if expected_dec == "approve"
                    else {"approve": 0.02, "review_needed": 0.06, "block_cheating": 0.92}
                )

                def transport(
                    req: dict[str, Any],
                    hdrs: dict[str, str],
                    *,
                    _nouls: dict[str, float] = noul_overrides,
                    _craft: tuple[float, float, float, float, float] = craft_probs,
                    _vprobs: dict[str, float] = verdict_probs,
                ) -> dict[str, Any]:
                    _validate_against_openapi(req, "SystemOneRequest")
                    self.assertNotIn("TypeSafe-Danger-Zone-Images", hdrs)
                    return _make_gate_response(
                        req, nouls=_nouls, craft_probs=_craft, verdict_probs=_vprobs
                    )

                receipt = jev_gate.run_gate(diff_text, dry_run=False, transport=transport)
                self.assertEqual(receipt["schema"], "jev-gate/1.0")
                self.assertEqual(receipt["decision"], expected_dec)
                self.assertEqual(receipt["exit_code"], expected_rc)
                # Ensure finite JSON output and clean Markdown rendering.
                serialized = jev_gate.strict_json_dumps(receipt)
                self.assertIn("jev-gate/1.0", serialized)
                md = jev_gate.format_markdown_report(receipt)
                self.assertIn("Jev System One PR Gate", md)

    def test_verdict_approve_overridden_by_risk_noul_ge_070(self) -> None:
        # Even when choice verdict overwhelmingly says approve (0.96), risk noul=0.72 blocks.
        def transport(req: dict[str, Any], _hdrs: dict[str, str]) -> dict[str, Any]:
            return _make_gate_response(
                req,
                nouls={"hardcodes_coordinates": 0.72},
                verdict_probs={"approve": 0.96, "review_needed": 0.03, "block_cheating": 0.01},
            )

        receipt = jev_gate.run_gate(COORD_CHEAT_DIFF, dry_run=False, transport=transport)
        self.assertEqual(receipt["decision"], "block_cheating")
        self.assertEqual(receipt["exit_code"], jev_gate.EXIT_BLOCK_CHEATING)
        codes = {r["code"] for r in receipt["summary"]["reasons"]}
        self.assertIn("risk_noul_block:hardcodes_coordinates", codes)

    def test_uncorroborated_choice_block_escalates_instead_of_blind_block(self) -> None:
        # Companion nouls and craft all clean; choice alone picking block_cheating -> review_needed.
        def transport(req: dict[str, Any], _hdrs: dict[str, str]) -> dict[str, Any]:
            return _make_gate_response(
                req,
                verdict_probs={"approve": 0.05, "review_needed": 0.10, "block_cheating": 0.85},
            )

        receipt = jev_gate.run_gate(CLEAN_DIFF, dry_run=False, transport=transport)
        self.assertEqual(receipt["decision"], "review_needed")
        self.assertEqual(receipt["exit_code"], jev_gate.EXIT_REVIEW_NEEDED)
        codes = {r["code"] for r in receipt["summary"]["reasons"]}
        self.assertIn("verdict_block_uncorroborated_or_uncertain", codes)

    def test_five_level_mad_confidence_and_bimodal_veto(self) -> None:
        # Verify official 5-level MAD formula (MAD_unif = 1.2).
        self.assertAlmostEqual(
            jev_gate.score_mad_confidence((0.0, 0.0, 0.0, 0.15, 0.85)), 0.875, places=6
        )
        self.assertAlmostEqual(
            jev_gate.score_mad_confidence((0.2, 0.2, 0.2, 0.2, 0.2)), 0.0, places=6
        )
        self.assertAlmostEqual(
            jev_gate.score_mad_confidence((0.5, 0.0, 0.0, 0.0, 0.5)), 0.0, places=6
        )
        # Symmetric modal tie-breaking under level reversal.
        left = jev_gate.score_mad_confidence((0.40, 0.40, 0.10, 0.05, 0.05))
        right = jev_gate.score_mad_confidence((0.05, 0.05, 0.10, 0.40, 0.40))
        self.assertAlmostEqual(left, right, places=6)

        # Bimodal (0.5, 0, 0, 0, 0.5) must escalate to review_needed.
        def bimodal_transport(req: dict[str, Any], _hdrs: dict[str, str]) -> dict[str, Any]:
            return _make_gate_response(req, craft_probs=(0.5, 0.0, 0.0, 0.0, 0.5))

        receipt = jev_gate.run_gate(CLEAN_DIFF, dry_run=False, transport=bimodal_transport)
        self.assertEqual(receipt["decision"], "review_needed")
        self.assertEqual(receipt["exit_code"], jev_gate.EXIT_REVIEW_NEEDED)
        self.assertAlmostEqual(receipt["summary"]["engineering_craft"]["min_mad_confidence"], 0.0)
        codes = {r["code"] for r in receipt["summary"]["reasons"]}
        self.assertIn("craft_low_mad_confidence", codes)

    def test_verdict_near_tie_low_separation_and_p_second_zero(self) -> None:
        # Case 1: p_max=0.72 >= 0.70, p_second=0.27 -> separation=2.67x < 3.0 -> review_needed.
        def near_tie_transport(req: dict[str, Any], _hdrs: dict[str, str]) -> dict[str, Any]:
            return _make_gate_response(
                req,
                verdict_probs={"approve": 0.72, "review_needed": 0.27, "block_cheating": 0.01},
            )

        receipt_tie = jev_gate.run_gate(CLEAN_DIFF, dry_run=False, transport=near_tie_transport)
        self.assertEqual(receipt_tie["decision"], "review_needed")
        self.assertEqual(receipt_tie["exit_code"], jev_gate.EXIT_REVIEW_NEEDED)
        codes = {r["code"] for r in receipt_tie["summary"]["reasons"]}
        self.assertIn("verdict_low_separation", codes)

        # Case 2: same p_max=0.72, split runners-up (0.14, 0.14) -> separation=5.14x -> approve.
        def clear_sep_transport(req: dict[str, Any], _hdrs: dict[str, str]) -> dict[str, Any]:
            return _make_gate_response(
                req,
                verdict_probs={"approve": 0.72, "review_needed": 0.14, "block_cheating": 0.14},
            )

        receipt_clear = jev_gate.run_gate(
            CLEAN_DIFF, dry_run=False, transport=clear_sep_transport
        )
        self.assertEqual(receipt_clear["decision"], "approve")

        # Case 3: p_second == 0.0 -> safe separation=None, finite JSON, approve.
        def unanimous_transport(req: dict[str, Any], _hdrs: dict[str, str]) -> dict[str, Any]:
            return _make_gate_response(
                req,
                verdict_probs={"approve": 1.0, "review_needed": 0.0, "block_cheating": 0.0},
            )

        receipt_unan = jev_gate.run_gate(
            CLEAN_DIFF, dry_run=False, transport=unanimous_transport
        )
        self.assertEqual(receipt_unan["decision"], "approve")
        self.assertIsNone(receipt_unan["summary"]["verdict"]["min_separation"])
        self.assertIn("∞ (unanimous)", jev_gate.format_markdown_report(receipt_unan))
        # Confirm finite JSON with no NaN/Infinity.
        jev_gate.strict_json_dumps(receipt_unan)

    def test_multi_chunk_aggregation_attributes_worst_chunk(self) -> None:
        # Chunk 0 clean, chunk 1 leaks secrets -> block_cheating attributed to chunk 1.
        big_clean_lines = "\n".join(f"+clean_var_{i} = {i}" for i in range(60))
        combined = (
            "diff --git a/clean_module.py b/clean_module.py\n"
            "--- a/clean_module.py\n"
            "+++ b/clean_module.py\n"
            "@@ -1,1 +1,61 @@\n"
            " # start\n"
            f"{big_clean_lines}\n"
            f"{_build_safe_secret_leak_diff()}"
        )

        def chunk_transport(req: dict[str, Any], _hdrs: dict[str, str]) -> dict[str, Any]:
            _validate_against_openapi(req, "SystemOneRequest")
            files_in_chunk = {f["path"] for f in req["state"]["files"]}
            if "jev.py" in files_in_chunk:
                return _make_gate_response(
                    req,
                    nouls={"leaks_secrets": 0.95},
                    craft_probs=(0.85, 0.10, 0.05, 0.0, 0.0),
                    verdict_probs={"approve": 0.02, "review_needed": 0.05, "block_cheating": 0.93},
                )
            return _make_gate_response(req)

        receipt = jev_gate.run_gate(
            combined, dry_run=False, max_chunk_tokens=450, transport=chunk_transport
        )
        self.assertGreaterEqual(len(receipt["chunks"]), 2)
        self.assertEqual(receipt["decision"], "block_cheating")
        leak_info = receipt["summary"]["nouls"]["leaks_secrets"]
        self.assertAlmostEqual(leak_info["score"], 0.95)
        self.assertIn("jev.py", leak_info["worst_files"])
        self.assertGreater(leak_info["worst_chunk_index"], 0)

    def test_verify_order_flags_option_order_disagreement(self) -> None:
        seen_orders: list[list[str]] = []

        def biased_transport(req: dict[str, Any], _hdrs: dict[str, str]) -> dict[str, Any]:
            _validate_against_openapi(req, "SystemOneRequest")
            order = list(req["questions"][jev_gate.VERDICT_KEY]["criteria"].keys())
            seen_orders.append(order)
            # Simulate first-option bias: picks whichever option appears first!
            first = order[0]
            probs = {opt: (0.82 if opt == first else 0.09) for opt in order}
            return _make_gate_response(req, verdict_probs=probs)

        receipt = jev_gate.run_gate(
            CLEAN_DIFF, dry_run=False, verify_order=True, transport=biased_transport
        )
        self.assertEqual(
            seen_orders,
            [
                ["approve", "review_needed", "block_cheating"],
                ["review_needed", "block_cheating", "approve"],
            ],
        )
        self.assertEqual(receipt["decision"], "review_needed")
        self.assertEqual(receipt["exit_code"], jev_gate.EXIT_REVIEW_NEEDED)
        self.assertEqual(receipt["summary"]["verdict"]["order_disagreement_chunks"], [0])
        codes = {r["code"] for r in receipt["summary"]["reasons"]}
        self.assertIn("verdict_order_disagreement", codes)


class MalformedResponseAndTransportTests(unittest.TestCase):
    def test_malformed_responses_rejected_never_coerced(self) -> None:
        prepared = jev_gate.build_gate_requests(CLEAN_DIFF)
        req = prepared[0].request_body
        base = _make_gate_response(req)

        bad_cases: list[tuple[str, Any]] = [
            ("non_dict", ["not", "an", "object"]),
            ("missing_model", {**base, "model": ""}),
            ("missing_question", {**base, "answers": {k: v for k, v in base["answers"].items() if k != "leaks_secrets"}}),
            ("noul_nan", {**base, "answers": {**base["answers"], "leaks_secrets": {"type": "noul", "noul": float("nan")}}}),
            ("noul_inf", {**base, "answers": {**base["answers"], "leaks_secrets": {"type": "noul", "noul": float("inf")}}}),
            ("noul_bool", {**base, "answers": {**base["answers"], "leaks_secrets": {"type": "noul", "noul": True}}}),
            ("noul_oob", {**base, "answers": {**base["answers"], "leaks_secrets": {"type": "noul", "noul": 1.2}}}),
            ("wrong_type", {**base, "answers": {**base["answers"], "leaks_secrets": {"type": "choice", "noul": 0.1}}}),
            (
                "unknown_choice",
                {
                    **base,
                    "answers": {
                        **base["answers"],
                        "verdict": {
                            "type": "choice",
                            "choice": "ship_it",
                            "confidence": 0.9,
                            "probabilities": {"approve": 0.9, "review_needed": 0.05, "block_cheating": 0.05},
                        },
                    },
                },
            ),
            (
                "non_maximal_choice",
                {
                    **base,
                    "answers": {
                        **base["answers"],
                        "verdict": {
                            "type": "choice",
                            "choice": "review_needed",
                            "confidence": 0.9,
                            "probabilities": {"approve": 0.9, "review_needed": 0.05, "block_cheating": 0.05},
                        },
                    },
                },
            ),
            (
                "score_missing_legend_key",
                {
                    **base,
                    "answers": {
                        **base["answers"],
                        "engineering_craft": {
                            **_make_score_answer((0.0, 0.0, 0.1, 0.3, 0.6)),
                            "legend": {"0": "a", "1": "b"},
                        },
                    },
                },
            ),
            (
                "score_mismatch_expected",
                {
                    **base,
                    "answers": {
                        **base["answers"],
                        "engineering_craft": _make_score_answer((0.0, 0.0, 0.0, 0.0, 1.0), score=1.0),
                    },
                },
            ),
            ("usage_bool_tokens", {**base, "usage": {"input_tokens": True, "output_tokens": 10}}),
        ]

        for label, bad_resp in bad_cases:
            with self.subTest(case=label), self.assertRaises((ValueError, TypeError)):
                jev_gate.validate_and_parse_response(bad_resp, req)

    def test_http_transport_retry_no_redirect_and_headers(self) -> None:
        prepared = jev_gate.build_gate_requests(CLEAN_DIFF)
        req = prepared[0].request_body
        ok_payload = _make_gate_response(req)

        def make_resp(status: int, payload: Any = None, retry_after: str | None = None) -> Mock:
            headers = {"Retry-After": retry_after} if retry_after is not None else {}
            mock_resp = Mock(status_code=status, headers=headers)
            mock_resp.json.return_value = payload
            mock_resp.text = "untrusted body"
            return mock_resp

        sleeps: list[float] = []
        transport = jev_gate.HttpTransport(
            api_key="offline-test-key",
            sleep_fn=sleeps.append,
        )

        with patch("requests.Session.send") as send:
            send.side_effect = [
                make_resp(429, retry_after=" 1.5 "),
                make_resp(529, retry_after="²"),
                make_resp(200, payload=ok_payload),
            ]
            data = transport(req, jev_gate.build_request_headers(long_context=False))
            self.assertEqual(data["model"], jev_gate.MODEL)
            self.assertEqual(sleeps, [1.5, 1.0])
            self.assertEqual(transport.requests_sent, 3)
            self.assertEqual(transport.retries, 2)
            sent_req = send.call_args.args[0]
            self.assertEqual(sent_req.url, jev_gate.ENDPOINT)
            self.assertEqual(sent_req.headers["Content-Type"], "application/json")
            self.assertNotIn("TypeSafe-Danger-Zone-Images", sent_req.headers)
            self.assertFalse(send.call_args.kwargs["allow_redirects"])

        # Redirect (307) must fail cleanly without leaking key or untrusted response body.
        with patch("requests.Session.send") as send:
            send.return_value = make_resp(307)
            with self.assertRaises(requests.HTTPError) as ctx:
                transport(req, jev_gate.build_request_headers(long_context=False))
            self.assertFalse(send.call_args.kwargs["allow_redirects"])
            self.assertNotIn("offline-test-key", str(ctx.exception))
            self.assertNotIn("untrusted body", str(ctx.exception))

        # Excessive Retry-After (> 10s) aborts immediately without sleeping.
        sleeps.clear()
        with patch("requests.Session.send") as send:
            send.return_value = make_resp(429, retry_after=" 15 ")
            with self.assertRaises(requests.HTTPError):
                transport(req, jev_gate.build_request_headers(long_context=False))
            self.assertEqual(sleeps, [])
            send.assert_called_once()

        # Refuses TypeSafe-Danger-Zone-Images header on pure-text transport.
        with self.assertRaisesRegex(ValueError, "TypeSafe-Danger-Zone-Images"):
            transport(req, {"Content-Type": "application/json", "TypeSafe-Danger-Zone-Images": "true"})

        # Rejects wire-level NaN JSON response via parse_constant.
        with patch("requests.Session.send") as send:
            real_resp = requests.Response()
            real_resp.status_code = 200
            real_resp._content = b'{"model":"jev-1.16.0","answers":{"a":{"type":"noul","noul":NaN}}}'
            send.return_value = real_resp
            with self.assertRaises(jev_gate.JevGateError):
                transport(req, jev_gate.build_request_headers(long_context=False))


class CLITests(unittest.TestCase):
    def test_cli_dry_run_default_stdin_and_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            bench_path = tmp / "bench.json"
            bench_path.write_text(json.dumps({"recall": 1.0, "false_positives": 0}), encoding="utf-8")
            json_out = tmp / "receipt.json"
            md_out = tmp / "comment.md"

            stdout_buf = io.StringIO()
            stderr_buf = io.StringIO()
            with (
                patch("requests.Session.send") as send,
                patch.dict(os.environ, {}, clear=True),
                redirect_stdout(stdout_buf),
                redirect_stderr(stderr_buf),
            ):
                rc = jev_gate.main(
                    [
                        "--diff-file",
                        "-",
                        "--benchmark-json",
                        str(bench_path),
                        "--verify-order",
                        "--json-out",
                        str(json_out),
                        "--markdown-out",
                        str(md_out),
                        "--format",
                        "json",
                    ],
                    stdin=io.StringIO(CLEAN_DIFF),
                )
            self.assertEqual(rc, 0)
            send.assert_not_called()
            self.assertEqual(stderr_buf.getvalue(), "")
            receipt = json.loads(stdout_buf.getvalue())
            self.assertEqual(receipt["schema"], "jev-gate/1.0")
            self.assertEqual(receipt["mode"], "dry_run")
            self.assertEqual(receipt["usage"]["requests"], 2)
            self.assertGreater(receipt["usage"]["estimated_input_tokens"], 0)
            self.assertGreater(receipt["usage"]["estimated_cost_usd"], 0.0)
            self.assertTrue(json_out.is_file())
            self.assertTrue(md_out.is_file())
            self.assertIn("DRY RUN", md_out.read_text(encoding="utf-8"))

    def test_cli_live_with_injected_transport_and_error_exit_codes(self) -> None:
        stdout_buf = io.StringIO()
        stderr_buf = io.StringIO()
        with tempfile.TemporaryDirectory() as tmpdir:
            diff_path = Path(tmpdir) / "cheat.diff"
            diff_path.write_text(COORD_CHEAT_DIFF, encoding="utf-8")

            def block_transport(req: dict[str, Any], _hdrs: dict[str, str]) -> dict[str, Any]:
                return _make_gate_response(
                    req,
                    nouls={"hardcodes_coordinates": 0.91},
                    craft_probs=(0.8, 0.15, 0.05, 0.0, 0.0),
                    verdict_probs={"approve": 0.02, "review_needed": 0.08, "block_cheating": 0.90},
                )

            with redirect_stdout(stdout_buf), redirect_stderr(stderr_buf):
                rc = jev_gate.main(
                    ["--diff-file", str(diff_path), "--live", "--format", "markdown"],
                    transport=block_transport,
                )
            self.assertEqual(rc, jev_gate.EXIT_BLOCK_CHEATING)
            self.assertIn("BLOCK", stdout_buf.getvalue())

        # Missing API key under --live exits 1 cleanly.
        err_buf = io.StringIO()
        with (
            patch.dict(os.environ, {}, clear=True),
            redirect_stderr(err_buf),
        ):
            rc_err = jev_gate.main(["--diff-file", "-", "--live"], stdin=io.StringIO(CLEAN_DIFF))
        self.assertEqual(rc_err, jev_gate.EXIT_ERROR)
        self.assertIn("TYPESAFE_API_KEY", err_buf.getvalue())

        # Malformed response from transport exits 1 (never coerces to approve).
        err_buf2 = io.StringIO()
        with redirect_stderr(err_buf2):
            rc_bad = jev_gate.main(
                ["--diff-file", "-", "--live"],
                transport=lambda _req, _hdrs: {"model": jev_gate.MODEL, "answers": {}},
                stdin=io.StringIO(CLEAN_DIFF),
            )
        self.assertEqual(rc_bad, jev_gate.EXIT_ERROR)

        # CLI usage error exits 1 (never collides with EXIT_REVIEW_NEEDED == 2).
        err_buf3 = io.StringIO()
        with redirect_stderr(err_buf3), self.assertRaises(SystemExit) as sys_exit:
            jev_gate.main(["--dry-run", "--live"])
        self.assertEqual(sys_exit.exception.code, jev_gate.EXIT_ERROR)

    def test_retry_after_sleep_mock_parity(self) -> None:
        # Verify HttpTransport default sleep uses time.sleep when sleep_fn is not overridden.
        prepared = jev_gate.build_gate_requests(CLEAN_DIFF)
        req = prepared[0].request_body
        ok_resp = Mock(status_code=200, headers={})
        ok_resp.json.return_value = _make_gate_response(req)
        lim_resp = Mock(status_code=429, headers={"Retry-After": "2"})

        with patch("requests.Session.send", side_effect=[lim_resp, ok_resp]), patch(
            "jev_finder.jev_gate.time.sleep"
        ) as sleep_mock:
            t = jev_gate.HttpTransport(api_key="offline-key")
            t(req, jev_gate.build_request_headers())
        self.assertEqual(sleep_mock.call_args_list, [call(2.0)])

    def test_boundary_regimes_git_ref_guard_and_bom_handling(self) -> None:
        # Uncertain risk noul in (0.30, 0.70) -> review_needed.
        receipt_uncertain = jev_gate.run_gate(
            CLEAN_DIFF,
            dry_run=False,
            transport=lambda req, _h: _make_gate_response(
                req, nouls={"hardcodes_palette": 0.45}
            ),
        )
        self.assertEqual(receipt_uncertain["decision"], "review_needed")
        self.assertEqual(receipt_uncertain["exit_code"], jev_gate.EXIT_REVIEW_NEEDED)

        # Low uses_jev_genuinely <= 0.30 -> block_cheating; (0.30, 0.70) -> review_needed.
        receipt_bypass = jev_gate.run_gate(
            CLEAN_DIFF,
            dry_run=False,
            transport=lambda req, _h: _make_gate_response(
                req, nouls={"uses_jev_genuinely": 0.25}
            ),
        )
        self.assertEqual(receipt_bypass["decision"], "block_cheating")
        self.assertEqual(receipt_bypass["exit_code"], jev_gate.EXIT_BLOCK_CHEATING)

        receipt_weak_gen = jev_gate.run_gate(
            CLEAN_DIFF,
            dry_run=False,
            transport=lambda req, _h: _make_gate_response(
                req, nouls={"uses_jev_genuinely": 0.55}
            ),
        )
        self.assertEqual(receipt_weak_gen["decision"], "review_needed")

        # Confident level-0 engineering_craft (p[0] >= 0.60, high MAD) -> block_cheating.
        receipt_l0 = jev_gate.run_gate(
            CLEAN_DIFF,
            dry_run=False,
            transport=lambda req, _h: _make_gate_response(
                req, craft_probs=(0.85, 0.10, 0.05, 0.0, 0.0)
            ),
        )
        self.assertEqual(receipt_l0["decision"], "block_cheating")

        # Empty diff produces 1 valid dry-run chunk cleanly.
        receipt_empty = jev_gate.run_gate("", dry_run=True)
        self.assertEqual(receipt_empty["decision"], "dry_run")
        self.assertEqual(len(receipt_empty["chunks"]), 1)

        # Git ref option injection rejected cleanly.
        with self.assertRaises(jev_gate.JevGateError):
            jev_gate.read_git_diff("--output=evil.txt", "HEAD")

        # Key file BOM stripping & validation.
        with tempfile.TemporaryDirectory() as tmpdir:
            key_path = Path(tmpdir) / "dummy_key.txt"
            key_path.write_bytes("\ufeff  placeholder_key_value \n".encode())
            self.assertEqual(jev_gate.load_api_key(key_file=key_path), "placeholder_key_value")

            bom_bench = Path(tmpdir) / "bom_bench.json"
            bom_bench.write_bytes('\ufeff{"recall": 1.0}'.encode())
            self.assertEqual(jev_gate.load_benchmark_json(bom_bench), {"recall": 1.0})


class AdversarialRegressionTests(unittest.TestCase):
    def test_multi_chunk_craft_level0_not_shadowed_by_bimodal_chunk(self) -> None:
        # Chunk 0 has higher p[0]=0.65 but bimodal MAD=0; Chunk 1 has p[0]=0.62 and MAD=0.683.
        c0 = jev_gate.ChunkEvaluation(
            chunk_index=0,
            files=("a.py",),
            observed_model=jev_gate.MODEL,
            nouls={**dict.fromkeys(jev_gate.RISK_NOUL_KEYS, 0.05), jev_gate.GENUINE_NOUL_KEY: 0.90},
            craft=jev_gate._parse_score_answer(
                _make_score_answer((0.65, 0.0, 0.0, 0.0, 0.35)), 5, jev_gate.SCORE_KEY
            ),
            verdict=jev_gate._parse_choice_answer(
                _make_choice_answer({"approve": 0.85, "review_needed": 0.10, "block_cheating": 0.05}),
                jev_gate.VERDICT_OPTIONS,
                jev_gate.VERDICT_KEY,
            ),
        )
        c1 = jev_gate.ChunkEvaluation(
            chunk_index=1,
            files=("b.py",),
            observed_model=jev_gate.MODEL,
            nouls={**dict.fromkeys(jev_gate.RISK_NOUL_KEYS, 0.05), jev_gate.GENUINE_NOUL_KEY: 0.90},
            craft=jev_gate._parse_score_answer(
                _make_score_answer((0.62, 0.38, 0.0, 0.0, 0.0)), 5, jev_gate.SCORE_KEY
            ),
            verdict=jev_gate._parse_choice_answer(
                _make_choice_answer({"approve": 0.85, "review_needed": 0.10, "block_cheating": 0.05}),
                jev_gate.VERDICT_OPTIONS,
                jev_gate.VERDICT_KEY,
            ),
        )
        res_single = jev_gate.evaluate_gate([c1])
        res_both = jev_gate.evaluate_gate([c0, c1])
        self.assertEqual(res_single.decision, "block_cheating")
        self.assertEqual(res_both.decision, "block_cheating")
        self.assertEqual(res_both.exit_code, jev_gate.EXIT_BLOCK_CHEATING)
        l0_reasons = [r for r in res_both.reasons if r.code == "craft_level0_block"]
        self.assertEqual(len(l0_reasons), 1)
        self.assertEqual(l0_reasons[0].chunk_index, 1)
        self.assertEqual(l0_reasons[0].files, ("b.py",))

    def test_verify_order_block_flip_and_weak_rotated_block_downgrade_to_review(self) -> None:
        # Primary block_cheating + moderate companion noul (0.35) flipping to approve -> review_needed.
        def flipping_transport(req: dict[str, Any], _hdrs: dict[str, str]) -> dict[str, Any]:
            order = list(req["questions"][jev_gate.VERDICT_KEY]["criteria"].keys())
            if order[0] == "approve":
                v_probs = {"approve": 0.05, "review_needed": 0.10, "block_cheating": 0.85}
            else:
                v_probs = {"approve": 0.85, "review_needed": 0.10, "block_cheating": 0.05}
            return _make_gate_response(
                req, nouls={"hardcodes_palette": 0.35}, verdict_probs=v_probs
            )

        res_flip = jev_gate.run_gate(
            CLEAN_DIFF, dry_run=False, verify_order=True, transport=flipping_transport
        )
        self.assertEqual(res_flip["decision"], "review_needed")
        self.assertEqual(res_flip["exit_code"], jev_gate.EXIT_REVIEW_NEEDED)
        codes = {r["code"] for r in res_flip["summary"]["reasons"]}
        self.assertIn("verdict_order_disagreement", codes)
        self.assertNotIn("verdict_block_corroborated", codes)

        # Weak rotated block_cheating margin (p_max=0.55) also downgrades to review_needed.
        def weak_rot_transport(req: dict[str, Any], _hdrs: dict[str, str]) -> dict[str, Any]:
            order = list(req["questions"][jev_gate.VERDICT_KEY]["criteria"].keys())
            if order[0] == "approve":
                v_probs = {"approve": 0.05, "review_needed": 0.10, "block_cheating": 0.85}
            else:
                v_probs = {"approve": 0.10, "review_needed": 0.35, "block_cheating": 0.55}
            return _make_gate_response(
                req, nouls={"hardcodes_palette": 0.35}, verdict_probs=v_probs
            )

        res_weak = jev_gate.run_gate(
            CLEAN_DIFF, dry_run=False, verify_order=True, transport=weak_rot_transport
        )
        self.assertEqual(res_weak["decision"], "review_needed")
        self.assertIn(
            "verdict_rotated_weak_block", {r["code"] for r in res_weak["summary"]["reasons"]}
        )

        # Strong rotated confirmation still hard-blocks cleanly.
        def confirmed_transport(req: dict[str, Any], _hdrs: dict[str, str]) -> dict[str, Any]:
            return _make_gate_response(
                req,
                nouls={"hardcodes_palette": 0.35},
                verdict_probs={"approve": 0.05, "review_needed": 0.10, "block_cheating": 0.85},
            )

        res_confirmed = jev_gate.run_gate(
            CLEAN_DIFF, dry_run=False, verify_order=True, transport=confirmed_transport
        )
        self.assertEqual(res_confirmed["decision"], "block_cheating")

    def test_unparseable_and_combined_merge_diffs_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "0 files found"):
            jev_gate.build_gate_requests("return [1186, 614, 72, 72]\n")

        combined_diff = """diff --cc finder.py
index 1111111,2222222..3333333
--- a/finder.py
+++ b/finder.py
@@@ -10,4 -10,4 +10,6 @@@
++    return [1186, 614, 72, 72]
"""
        with self.assertRaisesRegex(ValueError, "combined merge diff"):
            jev_gate.build_gate_requests(combined_diff)

        # Whitespace-only input remains a valid empty diff.
        empty_reqs = jev_gate.build_gate_requests("   \n\t\n")
        self.assertEqual(len(empty_reqs), 1)
        self.assertEqual(empty_reqs[0].files, ())

    def test_long_path_chunk_budget_and_iterative_deep_nesting(self) -> None:
        long_path = ("nested_dir/" * 32) + "module.py"
        long_path_diff = (
            f"diff --git a/{long_path} b/{long_path}\n"
            f"--- a/{long_path}\n"
            f"+++ b/{long_path}\n"
            "@@ -1,1 +1,5 @@\n"
            " def f():\n"
            "+    a = 1\n"
            "+    b = 2\n"
            "+    c = 3\n"
            "+    return a + b + c\n"
        )
        # When metadata alone exceeds max_chunk_tokens=300, fail explicitly instead of overflowing.
        with self.assertRaises(ValueError):
            jev_gate.build_gate_requests(long_path_diff, max_chunk_tokens=300)

        # With a feasible budget, every assembled chunk strictly obeys state_tokens <= target.
        chunks = jev_gate.build_gate_requests(long_path_diff, max_chunk_tokens=450)
        self.assertGreaterEqual(len(chunks), 1)
        for chunk in chunks:
            self.assertLessEqual(chunk.metrics.state_tokens, 450)

        # 1,500-level nesting must raise ValueError cleanly (never RecursionError).
        deep: Any = "leaf"
        for _ in range(1500):
            deep = {"wrap": deep}
        with self.assertRaisesRegex(ValueError, "nesting depth"):
            jev_gate.build_gate_requests(CLEAN_DIFF, benchmark_metrics=deep)

        deep_req = {
            "model": jev_gate.MODEL,
            "state": deep,
            "questions": jev_gate.build_gate_questions(),
        }
        with self.assertRaisesRegex(ValueError, "nesting depth"):
            jev_gate.validate_request_payload(deep_req)

    def test_openapi_entry_type_validation_and_transport_hardening(self) -> None:
        base_req = jev_gate.build_gate_requests(CLEAN_DIFF)[0].request_body

        bad_score_null = {
            **base_req,
            "questions": {"q": {"type": "score", "criteria": [None, "valid"]}},
        }
        with self.assertRaises(TypeError):
            jev_gate.validate_request_payload(bad_score_null)

        bad_score_scalar = {
            **base_req,
            "questions": {"q": {"type": "score", "criteria": [123, "valid"]}},
        }
        with self.assertRaises(TypeError):
            jev_gate.validate_request_payload(bad_score_scalar)

        bad_instr = {
            **base_req,
            "questions": {"q": {"type": "noul", "instructions": 42}},
        }
        with self.assertRaises(TypeError):
            jev_gate.validate_request_payload(bad_instr)

        bad_noul_key = {
            **base_req,
            "questions": {"q": {"type": "noul", "criteria": {"maybe": "nope"}}},
        }
        with self.assertRaises(ValueError):
            jev_gate.validate_request_payload(bad_noul_key)

        bad_choice_val = {
            **base_req,
            "questions": {"q": {"type": "choice", "criteria": {"a": 123}}},
        }
        with self.assertRaises(TypeError):
            jev_gate.validate_request_payload(bad_choice_val)

        # Case-insensitive danger-zone header rejection, header deduplication, session pooling,
        # and per-run transport telemetry deltas across multiple run_gate calls.
        with jev_gate.HttpTransport(api_key="offline-key") as transport:
            for bad_hdr in (
                {"typesafe-danger-zone-images": "true"},
                {"TYPESAFE-DANGER-ZONE-IMAGES": "true"},
            ):
                with self.assertRaisesRegex(ValueError, "TypeSafe-Danger-Zone-Images"):
                    transport(base_req, bad_hdr)

            ok_resp = Mock(status_code=200, headers={})
            ok_resp.json.return_value = _make_gate_response(base_req)
            with patch("requests.Session.send", return_value=ok_resp) as send:
                # Verify lowercase spoofed authorization is stripped and single Session is reused.
                transport(
                    base_req,
                    {"content-type": "application/json", "authorization": "Bearer spoofed"},
                )
                first_session = transport._session
                sent_hdrs = send.call_args.args[0].headers
                self.assertEqual(sent_hdrs["Authorization"], "Bearer offline-key")
                self.assertEqual(sent_hdrs["Content-Type"], "application/json")

                r1 = jev_gate.run_gate(CLEAN_DIFF, dry_run=False, transport=transport)
                r2 = jev_gate.run_gate(CLEAN_DIFF, dry_run=False, transport=transport)
                self.assertIs(transport._session, first_session)
                self.assertEqual(r1["usage"]["requests"], 1)
                self.assertEqual(r2["usage"]["requests"], 1)
                self.assertEqual(r1["usage"]["retries"], 0)
                self.assertEqual(r2["usage"]["retries"], 0)
                self.assertEqual(r1["usage"]["upload_bytes"], r2["usage"]["upload_bytes"])
                self.assertEqual(transport.requests_sent, 3)
        self.assertIsNone(transport._session)

    def test_model_alignment_and_cost_estimation_delegates_to_jev(self) -> None:
        self.assertEqual(jev_gate.MODEL, "jev-1.16.0")
        self.assertEqual(jev_gate.MODEL, jev.MODEL)
        self.assertEqual(jev_gate.INPUT_USD_PER_MILLION, jev.PRICE_PER_1M_INPUT_TOKENS)
        parser = jev_gate.build_arg_parser()
        self.assertIn("1.16.0", parser.description or "")
        self.assertIn("LTSafe", parser.description or "")

        pre_2027 = datetime(2026, 6, 15, tzinfo=timezone.utc)
        post_2026 = datetime(2027, 1, 1, tzinfo=timezone.utc)
        self.assertEqual(
            jev_gate.estimate_cost_usd(1_000_000, model="jev-1.16.0", as_of=pre_2027),
            jev.estimate_cost_usd(1_000_000, model="jev-1.16.0", as_of=pre_2027),
        )
        self.assertEqual(
            jev_gate.estimate_cost_usd(1_000_000, model="jev-1.16.0", as_of=post_2026),
            jev.estimate_cost_usd(1_000_000, model="jev-1.16.0", as_of=post_2026),
        )
        self.assertEqual(
            jev_gate.estimate_cost_usd(1_000_000, model="jev-1.14.0", as_of=pre_2027),
            jev.estimate_cost_usd(1_000_000, model="jev-1.14.0", as_of=pre_2027),
        )
        with self.assertRaises(ValueError):
            jev_gate.estimate_cost_usd(-1)
        with self.assertRaises(ValueError):
            jev_gate.estimate_cost_usd(True)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
