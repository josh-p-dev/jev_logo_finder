"""Tests for complementary repository hygiene and example telemetry checks."""

from __future__ import annotations

import importlib.util
import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "check_repo_hygiene.py"


def _load_hygiene_module():
    spec = importlib.util.spec_from_file_location("check_repo_hygiene", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


hygiene = _load_hygiene_module()


def _write(root: Path, rel: str, content: str) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def _valid_run_payload() -> dict:
    return {
        "size_wh": [1671, 941],
        "proposals": 1486,
        "candidates": [{"correlation": 0.95, "box_xywh": [1176, 599, 21, 30]}],
        "local_ms": 82.0,
        "mode": "live",
        "model": "jev-1.14.0",
        "calls": [
            {
                "elapsed_ms": 266,
                "usage": {"input_tokens": 1430, "output_tokens": 84},
            }
        ],
        "presence": 0.93,
        "status": "found",
        "search_ms": 415.0,
        "box_xywh": [1176, 599, 21, 30],
        "center_xy": [1186, 614],
    }


class RepoHygieneTests(unittest.TestCase):
    def test_current_repository_passes(self) -> None:
        findings, stats = hygiene.run_checks(REPO_ROOT)
        self.assertEqual(
            findings,
            [],
            msg="Unexpected hygiene findings:\n"
            + "\n".join(f.format() for f in findings),
        )
        self.assertGreaterEqual(stats["example_json"], 5)

    def test_catches_forbidden_paths_in_walk_and_git_repo(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root, ".local/scratch.txt", "scratch\n")
            _write(root, ".env", "FOO=bar\n")
            _write(root, ".env.local", "FOO=baz\n")
            _write(root, ".envrc", "export FOO=1\n")
            _write(root, "typesafeAPI_key.txt", "placeholder\n")
            _write(root, "backup_API_key_dev.txt", "placeholder\n")
            _write(root, "certs/server.pem", "cert\n")
            _write(root, "keys/service.key", "key\n")

            findings, _ = hygiene.run_checks(root)
            flagged = {f.path for f in findings if f.check == "forbidden-path"}
            self.assertEqual(
                flagged,
                {
                    ".local/scratch.txt",
                    ".env",
                    ".env.local",
                    ".envrc",
                    "typesafeAPI_key.txt",
                    "backup_API_key_dev.txt",
                    "certs/server.pem",
                    "keys/service.key",
                },
            )

            # Git-tracked mode catches force-added forbidden files and ignores untracked ones.
            subprocess.run(["git", "-C", str(root), "init", "-q"], check=True)
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(root),
                    "add",
                    "-f",
                    ".local/scratch.txt",
                    "typesafeAPI_key.txt",
                ],
                check=True,
            )
            git_findings, _ = hygiene.run_checks(root)
            git_flagged = {f.path for f in git_findings if f.check == "forbidden-path"}
            self.assertEqual(git_flagged, {".local/scratch.txt", "typesafeAPI_key.txt"})

    def test_catches_secret_patterns_and_allows_safe_placeholders(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            safe_doc = (
                "Send `Authorization: Bearer <API_KEY>`.\n"
                "Authorization: Bearer YOUR_API_KEY_HERE_1234\n"
                "TYPESAFE_API_KEY=your_api_key_placeholder\n"
                "ts_ms = 42\n"
            )
            _write(root, "README.md", safe_doc)

            findings, _ = hygiene.run_checks(root)
            self.assertEqual(findings, [])

            # Construct synthetic leak fixtures dynamically so this test file stays clean.
            leaks = "\n".join(
                [
                    "key1 = '" + "ts" + "_live_1234567890abcdef'",
                    "key2 = '" + "sk" + "-proj-abcdef1234567890abcd'",
                    "key3 = '" + "gh" + "o_1234567890abcdefghij1234'",
                    "header = 'Bearer " + "9f8e7d6c5b4a3210fedcba9876'",
                    "TYPESAFE_API_KEY=" + "real9876543210secretval",
                    "-----" + "BEGIN RSA PRIVATE " + "KEY-----",
                ]
            )
            _write(root, "leaked.txt", leaks + "\n")
            leak_findings, _ = hygiene.run_checks(root)
            secret_lines = sorted(
                f.line
                for f in leak_findings
                if f.path == "leaked.txt" and f.check == "secrets"
            )
            self.assertEqual(secret_lines, [1, 2, 3, 4, 5, 6])

    def test_example_json_telemetry_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root, "example/run.json", json.dumps(_valid_run_payload()))

            absent = _valid_run_payload()
            absent["status"] = "uncertain"
            absent["presence"] = 0.11
            absent["box_xywh"] = None
            absent.pop("center_xy")
            _write(root, "example/absent.json", json.dumps(absent))

            trials = [
                {
                    "mode": "auto",
                    "trial": 1,
                    "ms": 361.1,
                    "requests": 1,
                    "retries": 0,
                    "upload_bytes": 46855,
                    "input_tokens": 955,
                    "waves": 1,
                    "box": [1176, 599, 21, 30],
                    "iou": 1.0,
                }
            ]
            _write(root, "example/trials.json", json.dumps(trials))

            findings, _ = hygiene.run_checks(root)
            self.assertEqual(findings, [])

            _write(root, "example/broken.json", "{not valid json")
            _write(root, "example/nan.json", '{"status": "found", "search_ms": NaN}')

            bad = _valid_run_payload()
            bad["status"] = "bogus"
            bad["search_ms"] = -5.0
            bad["presence"] = 1.5
            bad["box_xywh"] = [1660, 930, 50, 50]
            bad["calls"][0]["usage"]["input_tokens"] = True
            _write(root, "example/bad.json", json.dumps(bad))

            missing_box = _valid_run_payload()
            missing_box["box_xywh"] = None
            _write(root, "example/null_box.json", json.dumps(missing_box))

            # Absent/uncertain status must not carry a non-null box_xywh.
            absent_with_box = _valid_run_payload()
            absent_with_box["status"] = "uncertain"
            _write(root, "example/absent_with_box.json", json.dumps(absent_with_box))

            # Adaptive/pure telemetry fields (screen, initial_pair, regions, checks).
            bad_adaptive = _valid_run_payload()
            bad_adaptive["screen"] = [{"box_xywh": [1665, 10, 20, 20], "score": 1.2}]
            bad_adaptive["initial_pair"] = [{"box_xywh": [10, 10, 0, 10], "score": -0.1}]
            bad_adaptive["regions"] = [
                {
                    "box_xywh": [0, 0, 200, 200],
                    "proposal": [1660, 930, 40, 40],
                    "score": 0.5,
                    "confidence": 1.5,
                }
            ]
            bad_adaptive["checks"] = [
                {
                    "box_xywh": [10, 10, 30, 30],
                    "coarse": [10, 10, 30, 30],
                    "proposal": [10, 10, 30, 30],
                    "estimate": [1660, 10, 50, 10],
                    "support": -1,
                    "score": 0.8,
                    "hidden": 1.3,
                    "overlap": -0.2,
                }
            ]
            _write(root, "example/bad_adaptive.json", json.dumps(bad_adaptive))

            bad_findings, _ = hygiene.run_checks(root)
            by_file: dict[str, list[str]] = {}
            for f in bad_findings:
                by_file.setdefault(f.path, []).append(f.message)

            self.assertIn("example/broken.json", by_file)
            self.assertIn("example/nan.json", by_file)
            self.assertIn("example/null_box.json", by_file)
            self.assertIn("example/absent_with_box.json", by_file)
            self.assertIn("example/bad.json", by_file)
            self.assertIn("example/bad_adaptive.json", by_file)
            self.assertGreaterEqual(len(by_file["example/bad.json"]), 5)
            self.assertGreaterEqual(len(by_file["example/bad_adaptive.json"]), 10)

    def test_cli_exit_codes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root, "README.md", "# Clean\n")
            out = io.StringIO()
            err = io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                code = hygiene.main(["--root", str(root)])
            self.assertEqual(code, 0)
            self.assertIn("OK:", out.getvalue())

            _write(root, ".env.local", "SECRET=1\n")
            out = io.StringIO()
            err = io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                code = hygiene.main(["--root", str(root)])
            self.assertEqual(code, 1)
            self.assertIn(".env.local", err.getvalue())


if __name__ == "__main__":
    unittest.main()
