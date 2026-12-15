"""Tests for repository hygiene, telemetry, OpenAPI, and link checks."""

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


def _valid_openapi_payload() -> dict:
    return {
        "openapi": "3.1.0",
        "info": {
            "title": "TypeSafe",
            "description": "Use Authorization: Bearer <API_KEY>.",
            "version": "0.2.0",
        },
        "paths": {
            "/v1/systemone": {
                "post": {
                    "summary": "System One",
                    "responses": {"200": {"description": "OK"}},
                }
            }
        },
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
        self.assertGreaterEqual(stats["example_json"], 2)
        self.assertGreaterEqual(stats["markdown"], 1)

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

            # Verify git-tracked mode catches force-added forbidden files and ignores untracked ones.
            subprocess.run(["git", "-C", str(root), "init", "-q"], check=True)
            subprocess.run(
                ["git", "-C", str(root), "add", "-f", ".local/scratch.txt", "typesafeAPI_key.txt"],
                check=True,
            )
            git_findings, _ = hygiene.run_checks(root)
            git_flagged = {f.path for f in git_findings if f.check == "forbidden-path"}
            self.assertEqual(git_flagged, {".local/scratch.txt", "typesafeAPI_key.txt"})

    def test_catches_secret_patterns_and_allows_safe_placeholders(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            safe_doc = "\n".join(
                [
                    "Send `Authorization: Bearer <API_KEY>`.",
                    "Authorization: Bearer YOUR_API_KEY_HERE_1234",
                    "TYPESAFE_API_KEY=your_api_key_placeholder",
                    "ts_ms = 42",
                ]
            )
            _write(root, "README.md", safe_doc + "\n")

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
                f.line for f in leak_findings if f.path == "leaked.txt" and f.check == "secrets"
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

            # Invalid JSON syntax.
            _write(root, "example/broken.json", "{not valid json")
            # Non-standard NaN constant.
            _write(root, "example/nan.json", '{"status": "found", "search_ms": NaN}')
            # Negative timing, out-of-bounds box, boolean token count, invalid status.
            bad = _valid_run_payload()
            bad["status"] = "bogus"
            bad["search_ms"] = -5.0
            bad["presence"] = 1.5
            bad["box_xywh"] = [1660, 930, 50, 50]
            bad["calls"][0]["usage"]["input_tokens"] = True
            _write(root, "example/bad.json", json.dumps(bad))

            # Found status with null box.
            missing_box = _valid_run_payload()
            missing_box["box_xywh"] = None
            _write(root, "example/null_box.json", json.dumps(missing_box))

            bad_findings, _ = hygiene.run_checks(root)
            by_file: dict[str, list[str]] = {}
            for f in bad_findings:
                by_file.setdefault(f.path, []).append(f.message)

            self.assertIn("example/broken.json", by_file)
            self.assertIn("example/nan.json", by_file)
            self.assertIn("example/null_box.json", by_file)
            self.assertIn("example/bad.json", by_file)
            self.assertGreaterEqual(len(by_file["example/bad.json"]), 5)

    def test_openapi_json_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Absent OpenAPI file is allowed.
            findings, _ = hygiene.run_checks(root)
            self.assertEqual(findings, [])

            # Valid OpenAPI 3.1.0 with /v1/systemone POST passes.
            _write(root, "docs/jev/openapi.json", json.dumps(_valid_openapi_payload()))
            findings, _ = hygiene.run_checks(root)
            self.assertEqual(findings, [])

            # Missing /v1/systemone fails.
            bad_spec = _valid_openapi_payload()
            bad_spec["paths"] = {"/v1/models": {"get": {}}}
            _write(root, "docs/jev/openapi.json", json.dumps(bad_spec))
            findings, _ = hygiene.run_checks(root)
            self.assertTrue(
                any(f.check == "openapi" and "/v1/systemone" in f.message for f in findings)
            )

            # /v1/systemone without POST fails.
            bad_spec["paths"] = {"/v1/systemone": {"get": {}}}
            _write(root, "docs/jev/openapi.json", json.dumps(bad_spec))
            findings, _ = hygiene.run_checks(root)
            self.assertTrue(
                any(f.check == "openapi" and "post" in f.message for f in findings)
            )

    def test_markdown_relative_links(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root, "docs/guide.md", "# Guide\n")
            _write(root, "docs/diagram.png", "fake-png")
            _write(root, "docs/space file.md", "# Space\n")
            _write(root, "untracked.md", "# Untracked\n")
            readme = "\n".join(
                [
                    "# Demo",
                    "[Guide](docs/guide.md#intro \"Guide Title\")",
                    "[![Img](docs/diagram.png?raw=1)](https://example.com)",
                    "[Space](docs/space%20file.md)",
                    "[External](https://docs.typesafe.ai) [Mail](mailto:dev@example.com) [Anchor](#demo)",
                    "Inline code ignored: `[nope](missing.md)`",
                    "```markdown",
                    "[fenced](also_missing.md)",
                    "```",
                    "~~~",
                    "![tilde_fenced](still_missing.png)",
                    "~~~",
                ]
            )
            _write(root, "README.md", readme + "\n")

            findings, _ = hygiene.run_checks(root)
            self.assertEqual(findings, [])

            # Add broken link and root-escape link.
            broken = readme + "\n[Missing](docs/nope.md)\n[Escape](../../outside.txt)\n"
            _write(root, "README.md", broken)
            findings, _ = hygiene.run_checks(root)
            md_findings = [f for f in findings if f.check == "markdown-link"]
            self.assertEqual([f.line for f in md_findings], [13, 14])

            # Verify git-tracked mode rejects links to existing but untracked files.
            _write(root, "README.md", "[LocalOnly](untracked.md)\n")
            subprocess.run(["git", "-C", str(root), "init", "-q"], check=True)
            subprocess.run(["git", "-C", str(root), "add", "README.md"], check=True)
            git_findings, _ = hygiene.run_checks(root)
            self.assertEqual(len(git_findings), 1)
            self.assertEqual(git_findings[0].check, "markdown-link")
            self.assertEqual(git_findings[0].line, 1)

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

            _write(root, "README.md", "[Broken](missing.md)\n")
            out = io.StringIO()
            err = io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                code = hygiene.main(["--root", str(root)])
            self.assertEqual(code, 1)
            self.assertIn("missing.md", err.getvalue())


if __name__ == "__main__":
    unittest.main()
