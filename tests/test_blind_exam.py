"""Offline verification tests for the committed blind_exam/ protocol."""

from __future__ import annotations

import importlib
import io
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from contextlib import contextmanager, redirect_stdout
from hashlib import sha256
from pathlib import Path
from unittest.mock import Mock, patch

REPO_ROOT = Path(__file__).resolve().parent.parent
BLIND_EXAM_DIR = REPO_ROOT / "blind_exam"

_BLIND_EXAM_MODULES = (
    "compare",
    "control",
    "deal",
    "orchard",
    "predict",
    "radial",
    "replay_veto",
    "score",
    "viewer",
)

EXPECTED_PROTOCOL_FILES = frozenset(
    {
        "control.py",
        "deal.py",
        "frozen.json",
        "orchard.py",
        "predict.py",
        "radial.py",
        "score.py",
        "viewer.py",
    }
)

EXPECTED_SOLVER_SOURCES = frozenset(
    {"finder.py", "imaging.py", "jev.py", "pyramid.py", "windows.py"}
)

HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def _strict_json_loads(raw: bytes) -> object:
    def _reject_constant(token: str) -> object:
        raise ValueError(f"Non-standard JSON constant: {token}")

    return json.loads(raw.decode("utf-8"), parse_constant=_reject_constant)


@contextmanager
def _blind_exam_modules(*names: str):
    """Import blind_exam modules without permanently mutating sys.path or sys.modules."""
    old_path = list(sys.path)
    saved_modules = {
        name: sys.modules[name] for name in _BLIND_EXAM_MODULES if name in sys.modules
    }
    try:
        for name in _BLIND_EXAM_MODULES:
            sys.modules.pop(name, None)
        sys.path.insert(0, str(BLIND_EXAM_DIR))
        loaded = tuple(importlib.import_module(name) for name in names)
        yield loaded
    finally:
        sys.path[:] = old_path
        for name in _BLIND_EXAM_MODULES:
            if name in saved_modules:
                sys.modules[name] = saved_modules[name]
            else:
                sys.modules.pop(name, None)


class BlindExamArtifactsTests(unittest.TestCase):
    def test_protocol_sha256_matches_all_committed_files_verbatim(self) -> None:
        manifest = BLIND_EXAM_DIR / "protocol.sha256"
        self.assertTrue(manifest.is_file())
        entries: dict[str, str] = {}
        for line in manifest.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            parts = stripped.split()
            self.assertEqual(len(parts), 2, f"Malformed digest line: {line!r}")
            expected_digest, filename = parts
            self.assertRegex(expected_digest, HEX64_RE)
            self.assertNotIn(filename, entries, f"Duplicate entry: {filename}")
            entries[filename] = expected_digest

        self.assertEqual(set(entries), EXPECTED_PROTOCOL_FILES)
        for filename, expected_digest in entries.items():
            target = BLIND_EXAM_DIR / filename
            self.assertTrue(target.is_file(), f"Missing file: {filename}")
            actual_digest = sha256(target.read_bytes()).hexdigest()
            self.assertEqual(
                actual_digest,
                expected_digest,
                f"SHA-256 mismatch for blind_exam/{filename}",
            )

    def test_frozen_json_structure_and_digests(self) -> None:
        frozen = _strict_json_loads((BLIND_EXAM_DIR / "frozen.json").read_bytes())
        self.assertIsInstance(frozen, dict)
        assert isinstance(frozen, dict)

        sources = frozen.get("sources")
        self.assertIsInstance(sources, dict)
        assert isinstance(sources, dict)
        self.assertEqual(set(sources), EXPECTED_SOLVER_SOURCES)
        for name, digest in sources.items():
            self.assertIsInstance(digest, str, name)
            self.assertRegex(digest, HEX64_RE, name)

        methods = frozen.get("methods")
        self.assertIsInstance(methods, dict)
        assert isinstance(methods, dict)
        self.assertEqual(set(methods), {"local", "wide"})
        for method_name, cfg in methods.items():
            self.assertIsInstance(cfg, dict, method_name)
            threshold = cfg["threshold"]
            self.assertIsInstance(threshold, float)
            self.assertTrue(math.isfinite(threshold))
            self.assertGreater(threshold, 0.0)
            self.assertLess(threshold, 1.0)
            self.assertEqual(cfg["dev_present"], 18)
            self.assertEqual(cfg["dev_absent"], 10)
            self.assertGreaterEqual(cfg["dev_hits"], 0)
            self.assertLessEqual(cfg["dev_hits"], cfg["dev_present"])
            self.assertGreaterEqual(cfg["dev_rejections"], 0)
            self.assertLessEqual(cfg["dev_rejections"], cfg["dev_absent"])

    def test_commitment_txt_structure(self) -> None:
        lines = [
            line.strip()
            for line in (BLIND_EXAM_DIR / "commitment.txt")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
        self.assertEqual(len(lines), 3)
        self.assertEqual(lines[0], "Questions 144")

        manifest_prefix = "Manifest SHA256 "
        key_prefix = "Key SHA256 "
        self.assertTrue(lines[1].startswith(manifest_prefix))
        self.assertTrue(lines[2].startswith(key_prefix))
        self.assertRegex(lines[1][len(manifest_prefix) :], HEX64_RE)
        self.assertRegex(lines[2][len(key_prefix) :], HEX64_RE)

    def test_round1_summary_json_invariants(self) -> None:
        for filename in ("local-summary.json", "wide-summary.json"):
            data = _strict_json_loads((BLIND_EXAM_DIR / filename).read_bytes())
            self.assertIsInstance(data, dict)
            assert isinstance(data, dict)
            self.assertEqual(set(data), {"all", "Orchard", "Radial"})

            all_row = data["all"]
            orchard = data["Orchard"]
            radial = data["Radial"]
            self.assertEqual(all_row["boards"], 48)
            self.assertEqual(all_row["present"], 96)
            self.assertEqual(all_row["absent"], 48)
            self.assertEqual(all_row["error"], 0)
            self.assertEqual(all_row["present_in_pool"], 96)

            for section in (all_row, orchard, radial):
                self.assertEqual(
                    section["hit"]
                    + section["wrong_location"]
                    + section["abstained_present"],
                    section["present"],
                )
                self.assertEqual(
                    section["false_alarm"] + section["correct_rejection"],
                    section["absent"],
                )
                self.assertLessEqual(section["clean_boards"], section["boards"])

            for field in (
                "hit",
                "wrong_location",
                "abstained_present",
                "false_alarm",
                "correct_rejection",
                "error",
                "boards",
                "clean_boards",
                "present",
                "absent",
                "present_in_pool",
                "present_ranked_first",
            ):
                self.assertEqual(
                    orchard[field] + radial[field], all_row[field], f"{filename}:{field}"
                )

    def test_readme_relative_links_resolve(self) -> None:
        readme = BLIND_EXAM_DIR / "README.md"
        text = readme.read_text(encoding="utf-8")
        checked = 0
        for link in re.findall(r"\]\(([^)]+)\)", text):
            if link.startswith(("https://", "http://", "#")):
                continue
            target = (readme.parent / link.split("#", 1)[0]).resolve()
            self.assertTrue(
                target.is_relative_to(REPO_ROOT),
                f"blind_exam/README.md link escapes repo root: {link!r}",
            )
            self.assertTrue(
                target.exists(), f"blind_exam/README.md has a broken link to {link!r}"
            )
            checked += 1
        self.assertGreater(checked, 0)

        commitment_lines = [
            line.strip()
            for line in (BLIND_EXAM_DIR / "commitment.txt")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
        manifest_sha = commitment_lines[1].removeprefix("Manifest SHA256 ")
        key_sha = commitment_lines[2].removeprefix("Key SHA256 ")
        self.assertIn(manifest_sha, text)
        self.assertIn(key_sha, text)


class BlindExamProtocolBehaviorTests(unittest.TestCase):
    def test_module_loader_does_not_leak_sys_path_or_sys_modules(self) -> None:
        before_path = list(sys.path)
        before_loaded = {
            name for name in _BLIND_EXAM_MODULES if name in sys.modules
        }
        with _blind_exam_modules("score", "predict") as (score_mod, predict_mod):
            self.assertTrue(hasattr(score_mod, "outcome"))
            self.assertTrue(hasattr(predict_mod, "run"))
        self.assertEqual(sys.path, before_path)
        after_loaded = {
            name for name in _BLIND_EXAM_MODULES if name in sys.modules
        }
        self.assertEqual(after_loaded, before_loaded)

    def test_outcome_classifications_and_validation(self) -> None:
        with _blind_exam_modules("score") as (score_mod,):
            outcome = score_mod.outcome
            truth = [10, 20, 10, 10]

            self.assertEqual(
                outcome(truth, {"status": "found", "prediction": [10, 20, 5, 10]}),
                "hit",
            )
            self.assertEqual(
                outcome(truth, {"status": "found", "prediction": [10, 20, 4, 10]}),
                "wrong_location",
            )
            self.assertEqual(
                outcome(truth, {"status": "abstain", "prediction": None}),
                "abstained_present",
            )
            self.assertEqual(
                outcome(None, {"status": "found", "prediction": [0, 0, 5, 5]}),
                "false_alarm",
            )
            self.assertEqual(
                outcome(None, {"status": "uncertain", "prediction": None}),
                "correct_rejection",
            )
            self.assertEqual(
                outcome(None, {"status": "no_candidates", "prediction": None}),
                "correct_rejection",
            )
            self.assertEqual(
                outcome(truth, {"status": "error", "prediction": None}),
                "error",
            )
            self.assertEqual(
                outcome(None, {"status": "error", "prediction": None}),
                "error",
            )

            invalid_rows = [
                {"status": "found", "prediction": None},
                {"status": "abstain", "prediction": [0, 0, 5, 5]},
                {"status": "uncertain", "prediction": [0, 0, 5, 5]},
                {"status": "bogus", "prediction": None},
                {"status": "found", "prediction": [0, 0, 5]},
                {"status": "found", "prediction": [-1, 0, 5, 5]},
                {"status": "found", "prediction": [0, 0, 0, 5]},
                {"status": "found", "prediction": [0, 0, 5, float("nan")]},
                {"status": "found", "prediction": [0, 0, True, 5]},
            ]
            for row in invalid_rows:
                with self.subTest(row=row), self.assertRaises(ValueError):
                    outcome(truth, row)

    def test_run_opt_in_and_predict_routing(self) -> None:
        with _blind_exam_modules("predict") as (predict_mod,):
            for method in ("jev-screen", "jev-auto"):
                with self.assertRaises(ValueError):
                    predict_mod.run(None, None, None, method, live=False)
            for method in ("local", "wide"):
                with self.assertRaises(ValueError):
                    predict_mod.run(None, None, None, method, live=True)

            env_without_key = dict(os.environ)
            env_without_key.pop("TYPESAFE_API_KEY", None)
            with (
                patch.dict(os.environ, env_without_key, clear=True),
                self.assertRaisesRegex(ValueError, "TYPESAFE_API_KEY"),
            ):
                predict_mod.run(None, None, None, "jev-screen", live=True)

            finder_screen = Mock()
            finder_screen.find.return_value = {
                "box_xywh": None,
                "status": "uncertain",
            }
            screen_row = predict_mod.predict(
                finder_screen, "board", "ref", "jev-screen", None, "mock-key"
            )
            finder_screen.find.assert_called_once_with(
                "board", "ref", key="mock-key", screen=12
            )
            self.assertIsNone(screen_row["prediction"])
            self.assertEqual(screen_row["status"], "uncertain")

            finder_auto = Mock()
            finder_auto.find.return_value = {
                "box_xywh": [1, 2, 3, 4],
                "status": "found",
            }
            auto_row = predict_mod.predict(
                finder_auto, "board", "ref", "jev-auto", None, "mock-key"
            )
            finder_auto.find.assert_called_once_with(
                "board", "ref", key="mock-key", mode="auto"
            )
            self.assertEqual(auto_row["prediction"], [1, 2, 3, 4])
            self.assertEqual(auto_row["status"], "found")

            for bad_trace in (
                {"box_xywh": None, "status": "found"},
                {"box_xywh": [1, 2, 3, 4], "status": "uncertain"},
                {"box_xywh": None, "status": "unknown_status"},
            ):
                bad_finder = Mock()
                bad_finder.find.return_value = bad_trace
                with self.subTest(bad_trace=bad_trace), self.assertRaises(ValueError):
                    predict_mod.predict(
                        bad_finder, "board", "ref", "jev-screen", None, "mock-key"
                    )

    def test_synthetic_mini_deal_score_compare_and_viewer_round_trip(self) -> None:
        with (
            _blind_exam_modules("compare", "deal", "predict", "score") as (
                compare_mod,
                deal_mod,
                predict_mod,
                score_mod,
            ),
            tempfile.TemporaryDirectory() as tmp,
        ):
            tmp_path = Path(tmp)
            round_dir = tmp_path / "mini_round"
            repeat_dir = tmp_path / "mini_round_repeat"

            buf1 = io.StringIO()
            with redirect_stdout(buf1):
                deal_mod.deal(round_dir, groups=1, seed=42)
            out1 = buf1.getvalue()
            self.assertIn("Questions 18", out1)

            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                deal_mod.deal(repeat_dir, groups=1, seed=42)
            self.assertEqual(out1, buf2.getvalue())

            manifest_bytes = (round_dir / "inputs" / "questions.json").read_bytes()
            key_bytes = (round_dir / "KEY.json").read_bytes()
            self.assertEqual(
                manifest_bytes, (repeat_dir / "inputs" / "questions.json").read_bytes()
            )
            self.assertEqual(key_bytes, (repeat_dir / "KEY.json").read_bytes())

            questions = json.loads(manifest_bytes)
            key_data = json.loads(key_bytes)
            self.assertEqual(len(questions), 18)
            self.assertEqual(key_data["manifest"], sha256(manifest_bytes).hexdigest())
            self.assertEqual(len(key_data["answers"]), 18)

            by_id = {}
            for q in questions:
                self.assertEqual(
                    q["id"], sha256((q["board"] + q["reference"]).encode()).hexdigest()
                )
                board_img = predict_mod.read(round_dir / "inputs", q["board"])
                ref_img = predict_mod.read(round_dir / "inputs", q["reference"])
                self.assertEqual(board_img.ndim, 3)
                self.assertEqual(ref_img.ndim, 3)
                by_id[q["id"]] = q

            for kind in ("board", "reference"):
                counts: Counter[tuple[str, int, str, bool]] = Counter()
                for qid, ans in key_data["answers"].items():
                    counts[
                        ans["family"],
                        ans["group"],
                        by_id[qid][kind],
                        ans["truth"] is None,
                    ] += 1
                self.assertEqual(len(counts), 12)
                for (*_, absent), count in counts.items():
                    self.assertEqual(count, 1 if absent else 2)

            frozen_bytes = (BLIND_EXAM_DIR / "frozen.json").read_bytes()
            frozen = json.loads(frozen_bytes)
            frozen_digest = sha256(frozen_bytes).hexdigest()

            def write_predictions(
                out_path: Path, method: str, flaw_absent_id: str | None = None
            ) -> list[str]:
                meta = {
                    "method": method,
                    "threshold": frozen["methods"][method]["threshold"],
                    "manifest": key_data["manifest"],
                    "solver": frozen["sources"],
                    "control": frozen_digest,
                }
                lines = [json.dumps(meta)]
                for q in questions:
                    truth = key_data["answers"][q["id"]]["truth"]
                    if truth is not None:
                        row = {
                            "id": q["id"],
                            "top": truth,
                            "pool": [truth, [0, 0, 12, 12]],
                            "score": 0.99,
                            "prediction": truth,
                            "status": "found",
                            "ms": 1.0,
                        }
                    elif q["id"] == flaw_absent_id:
                        decoy = [0, 0, 20, 20]
                        row = {
                            "id": q["id"],
                            "top": decoy,
                            "pool": [decoy],
                            "score": 0.98,
                            "prediction": decoy,
                            "status": "found",
                            "ms": 1.0,
                        }
                    else:
                        row = {
                            "id": q["id"],
                            "top": [0, 0, 20, 20],
                            "pool": [[0, 0, 20, 20]],
                            "score": 0.50,
                            "prediction": None,
                            "status": "abstain",
                            "ms": 1.0,
                        }
                    lines.append(json.dumps(row))
                out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
                return lines

            local_path = tmp_path / "mini-local.jsonl"
            local_lines = write_predictions(local_path, "local")
            meta, rows, totals = score_mod.score(round_dir, local_path)
            self.assertEqual(len(rows), 18)
            self.assertEqual(totals["all"]["boards"], 6)
            self.assertEqual(totals["all"]["clean_boards"], 6)
            self.assertEqual(totals["all"]["hit"], 12)
            self.assertEqual(totals["all"]["correct_rejection"], 6)
            self.assertEqual(totals["all"]["false_alarm"], 0)
            self.assertEqual(totals["all"]["error"], 0)
            self.assertEqual(totals["all"]["present_in_pool"], 12)
            self.assertEqual(totals["all"]["present_ranked_first"], 12)
            self.assertEqual(totals["Orchard"]["clean_boards"], 3)
            self.assertEqual(totals["Radial"]["clean_boards"], 3)

            first_absent_id = next(
                q["id"]
                for q in questions
                if key_data["answers"][q["id"]]["truth"] is None
            )
            wide_path = tmp_path / "mini-wide.jsonl"
            wide_lines = write_predictions(
                wide_path, "wide", flaw_absent_id=first_absent_id
            )
            _, _, wide_totals = score_mod.score(round_dir, wide_path)
            self.assertEqual(wide_totals["all"]["clean_boards"], 5)
            self.assertEqual(wide_totals["all"]["false_alarm"], 1)

            diff = compare_mod.compare(round_dir, local_path, wide_path)
            self.assertEqual(diff["first"], "local")
            self.assertEqual(diff["second"], "wide")
            self.assertIsNone(diff["same_pool_verified_queries"])
            self.assertEqual(diff["boards"]["both passed"], 5)
            self.assertEqual(diff["boards"]["second regressed"], 1)
            self.assertEqual(
                diff["questions"]["correct_rejection -> false_alarm"], 1
            )

            wide_pools = {
                row["id"]: row["pool"]
                for row in (json.loads(line) for line in wide_lines[1:])
            }

            def write_jev_screen(
                out_path: Path,
                *,
                drop_tokens_on: str | None = None,
                corrupt_pool_on: str | None = None,
                empty_pool_on: str | None = None,
            ) -> None:
                jev_meta = {
                    "method": "jev-screen",
                    "threshold": None,
                    "manifest": key_data["manifest"],
                    "solver": frozen["sources"],
                    "control": frozen_digest,
                }
                jev_lines = [json.dumps(jev_meta)]
                for q in questions:
                    qid = q["id"]
                    truth = key_data["answers"][qid]["truth"]
                    pool_boxes = list(reversed(wide_pools[qid]))
                    if qid == corrupt_pool_on:
                        pool_boxes = [[1, 1, 9, 9]]
                    elif qid == empty_pool_on:
                        pool_boxes = []
                    metrics: dict[str, int | None] = {"requests": 1}
                    if qid != drop_tokens_on:
                        metrics["input_tokens"] = 500
                    row = {
                        "id": qid,
                        "prediction": truth,
                        "status": "found" if truth is not None else "uncertain",
                        "trace": {
                            "screen": [{"box_xywh": box} for box in pool_boxes],
                            "metrics": metrics,
                        },
                        "ms": 10.0,
                    }
                    jev_lines.append(json.dumps(row))
                out_path.write_text("\n".join(jev_lines) + "\n", encoding="utf-8")

            jev_path = tmp_path / "mini-jev.jsonl"
            write_jev_screen(jev_path)
            _, _, jev_totals = score_mod.score(round_dir, jev_path)
            self.assertEqual(jev_totals["all"]["clean_boards"], 6)
            self.assertEqual(jev_totals["all"]["requests"], 18)
            self.assertEqual(jev_totals["all"]["input_tokens"], 9000)
            self.assertEqual(jev_totals["Orchard"]["requests"], 9)
            self.assertEqual(jev_totals["Radial"]["requests"], 9)

            same_pool_diff = compare_mod.compare(round_dir, wide_path, jev_path)
            self.assertEqual(same_pool_diff["same_pool_verified_queries"], 18)
            self.assertEqual(same_pool_diff["boards"]["both passed"], 5)
            self.assertEqual(same_pool_diff["boards"]["second fixed"], 1)
            self.assertEqual(
                same_pool_diff["questions"]["false_alarm -> correct_rejection"], 1
            )

            reverse_diff = compare_mod.compare(round_dir, jev_path, wide_path)
            self.assertEqual(reverse_diff["same_pool_verified_queries"], 18)
            self.assertEqual(reverse_diff["boards"]["second regressed"], 1)

            jev_missing_tokens = tmp_path / "mini-jev-missing-tokens.jsonl"
            write_jev_screen(jev_missing_tokens, drop_tokens_on=questions[0]["id"])
            _, _, missing_totals = score_mod.score(round_dir, jev_missing_tokens)
            self.assertEqual(missing_totals["all"]["requests"], 18)
            self.assertIsNone(missing_totals["all"]["input_tokens"])

            for label, kwargs in (
                ("corrupt", {"corrupt_pool_on": questions[0]["id"]}),
                ("empty", {"empty_pool_on": questions[0]["id"]}),
            ):
                bad_jev = tmp_path / f"mini-jev-{label}.jsonl"
                write_jev_screen(bad_jev, **kwargs)
                with (
                    self.subTest(pool_case=label),
                    self.assertRaisesRegex(
                        ValueError, "Cannot establish matching proposals"
                    ),
                ):
                    compare_mod.compare(round_dir, wide_path, bad_jev)

            html_path = tmp_path / "mini-viewer.html"
            score_mod.view(round_dir, html_path, meta, rows)
            html = html_path.read_text(encoding="utf-8")
            self.assertIn("Content-Security-Policy", html)
            self.assertIn("data:image/png;base64,", html)
            self.assertNotIn("__RUN__", html)

            tampered = tmp_path / "tampered.jsonl"
            bad_meta = json.loads(local_lines[0])
            bad_meta["threshold"] = 0.01
            bad_manifest = json.loads(local_lines[0])
            bad_manifest["manifest"] = "0" * 64
            for broken in (
                local_lines[:-1],
                local_lines[:2] + local_lines[1:],
                [json.dumps(bad_meta)] + local_lines[1:],
                [json.dumps(bad_manifest)] + local_lines[1:],
            ):
                tampered.write_text("\n".join(broken) + "\n", encoding="utf-8")
                with self.assertRaises((KeyError, ValueError)):
                    score_mod.score(round_dir, tampered)

    def test_standalone_test_protocol_passes(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-m", "unittest", "test_protocol", "-v"],
            cwd=str(BLIND_EXAM_DIR),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            msg=f"Standalone blind_exam/test_protocol.py failed:\n{proc.stdout}\n{proc.stderr}",
        )
        for test_name in (
            "test_protocol_sha256_digests",
            "test_absent_is_not_an_exception",
            "test_explicit_opt_in_and_routing",
        ):
            self.assertRegex(
                proc.stderr,
                rf"(?m)^{re.escape(test_name)} \([^)]+\) \.\.\. ok$",
                f"Expected {test_name} to pass (not skip) in standalone run",
            )


if __name__ == "__main__":
    unittest.main()
