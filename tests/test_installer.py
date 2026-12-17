"""Offline tests for packaging metadata, cross-platform installers, and release bundling."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"
REQUIREMENTS_PATH = REPO_ROOT / "requirements.txt"
PS1_PATH = REPO_ROOT / "install-and-run.ps1"
SH_PATH = REPO_ROOT / "install-and-run.sh"
BAT_PATH = REPO_ROOT / "run-windows.bat"
BUNDLER_PATH = REPO_ROOT / "scripts" / "build_release_bundle.py"

PERSONAL_PATH_PATTERNS = (
    re.compile(r"[A-Za-z]:\\Users\\[A-Za-z0-9._-]+", re.IGNORECASE),
    re.compile(r"D:\\find_typesafe_logo", re.IGNORECASE),
    re.compile(r"/Users/[A-Za-z0-9._-]+"),
    re.compile(r"/home/[A-Za-z0-9._-]+"),
)


def _load_bundler_module():
    spec = importlib.util.spec_from_file_location("build_release_bundle", BUNDLER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


bundler = _load_bundler_module()


def _parse_pyproject_toml(path: Path) -> dict:
    raw_text = path.read_text(encoding="utf-8")
    try:
        import tomllib

        return tomllib.loads(raw_text)
    except ModuleNotFoundError:
        pass
    try:
        import tomli  # type: ignore[import-not-found]

        return tomli.loads(raw_text)
    except ModuleNotFoundError:
        pass

    # Minimal stdlib fallback for Python 3.10 environments without tomli.
    root: dict = {}
    current = root
    lines = raw_text.splitlines()
    idx = 0
    while idx < len(lines):
        line = lines[idx].strip()
        idx += 1
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            header = line[1:-1].strip()
            target = root
            for part in header.split("."):
                target = target.setdefault(part.strip(), {})
            current = target
            continue
        if "=" not in line:
            continue
        key, val = (part.strip() for part in line.split("=", 1))
        if val.startswith("[") and not val.endswith("]"):
            buf = [val]
            while idx < len(lines):
                nxt = lines[idx].strip()
                idx += 1
                buf.append(nxt)
                if nxt.endswith("]"):
                    break
            val = " ".join(buf)
        if val == "true":
            current[key] = True
        elif val == "false":
            current[key] = False
        elif val.startswith('"') and val.endswith('"'):
            current[key] = val[1:-1]
        elif val.startswith("[") and val.endswith("]"):
            current[key] = re.findall(r'"([^"]*)"', val)
        else:
            current[key] = val
    return root


def _read_requirements(path: Path) -> list[str]:
    reqs: list[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        reqs.append(line)
    return reqs


def _find_powershell() -> str | None:
    for name in ("powershell", "pwsh"):
        found = shutil.which(name)
        if found:
            return found
    win_ps = Path(os.environ.get("SystemRoot", r"C:\Windows")) / (
        r"System32\WindowsPowerShell\v1.0\powershell.exe"
    )
    if win_ps.is_file():
        return str(win_ps)
    return None


def _find_working_bash() -> str | None:
    candidates: list[str] = []
    if sys.platform == "win32":
        git_exe = shutil.which("git")
        if git_exe:
            git_root = Path(git_exe).resolve().parent.parent
            for rel in ("bin/bash.exe", "usr/bin/bash.exe"):
                cand = git_root / rel
                if cand.is_file():
                    candidates.append(str(cand))
        for fixed in (
            r"C:\Program Files\Git\bin\bash.exe",
            r"C:\Program Files\Git\usr\bin\bash.exe",
        ):
            if Path(fixed).is_file():
                candidates.append(fixed)
    else:
        found = shutil.which("bash")
        if found:
            candidates.append(found)

    for cand in candidates:
        try:
            proc = subprocess.run(
                [cand, "-c", "exit 0"],
                check=False,
                capture_output=True,
                text=True,
                timeout=10,
            )
            if proc.returncode == 0:
                return cand
        except (OSError, subprocess.SubprocessError):
            continue
    return None


def _write_bytes(root: Path, rel: str, payload: bytes) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return path


def _make_synthetic_git_repo(root: Path, *, include_launcher: bool = True) -> None:
    _write_bytes(root, "run-windows.bat", BAT_PATH.read_bytes())
    _write_bytes(root, "install-and-run.ps1", PS1_PATH.read_bytes())
    _write_bytes(root, "install-and-run.sh", SH_PATH.read_bytes())
    _write_bytes(root, "pyproject.toml", PYPROJECT_PATH.read_bytes())
    _write_bytes(root, "requirements.txt", REQUIREMENTS_PATH.read_bytes())
    _write_bytes(root, "finder.py", b"def main():\n    return 0\n")
    _write_bytes(root, "jev_finder/__init__.py", b'__version__ = "1.2.1"\n')
    _write_bytes(root, "jev_finder/finder.py", b"def main():\n    return 0\n")
    _write_bytes(root, "assets/logo.png", b"\x89PNG\r\n\x1a\n")
    _write_bytes(
        root,
        "example/run.json",
        json.dumps(
            {
                "status": "found",
                "size_wh": [640, 480],
                "box_xywh": [10, 20, 30, 40],
                "presence": 0.9,
            }
        ).encode("utf-8"),
    )
    if include_launcher:
        _write_bytes(root, "launch.py", b"def main():\n    return 0\n")
        _write_bytes(root, "jev_finder/launch.py", b"def main():\n    return 0\n")
        _write_bytes(root, "jev_finder/tui/__init__.py", b"__all__ = []\n")

    subprocess.run(["git", "-C", str(root), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(root), "add", "-A"], check=True)


class InstallerTests(unittest.TestCase):
    def test_pyproject_toml_metadata_and_requirements_parity(self) -> None:
        self.assertTrue(PYPROJECT_PATH.is_file(), "pyproject.toml must exist")
        data = _parse_pyproject_toml(PYPROJECT_PATH)

        build_system = data.get("build-system", {})
        self.assertEqual(build_system.get("build-backend"), "hatchling.build")
        self.assertTrue(
            any("hatchling" in req for req in build_system.get("requires", [])),
            f"Unexpected build requires: {build_system}",
        )

        project = data.get("project", {})
        self.assertEqual(project.get("name"), "typesafe-logo-finder")
        version = project.get("version", "")
        self.assertRegex(version, r"^\d+\.\d+\.\d+")
        import jev_finder

        self.assertEqual(jev_finder.__version__, version)
        expected_zip = f"typesafe-logo-finder-v{version}.zip"
        self.assertIn(expected_zip, PS1_PATH.read_text(encoding="ascii"))
        self.assertIn(expected_zip, SH_PATH.read_text(encoding="utf-8"))
        self.assertEqual(bundler.DEFAULT_VERSION, version)
        self.assertIn("3.10", project.get("requires-python", ""))

        expected_deps = _read_requirements(REQUIREMENTS_PATH)
        self.assertEqual(project.get("dependencies"), expected_deps)

        scripts = project.get("scripts", {})
        self.assertEqual(scripts.get("typesafe-logo-finder"), "jev_finder.launch:main")
        self.assertEqual(scripts.get("jev-logo-finder"), "jev_finder.finder:main")

        hatch_wheel = (
            data.get("tool", {})
            .get("hatch", {})
            .get("build", {})
            .get("targets", {})
            .get("wheel", {})
        )
        self.assertTrue(hatch_wheel.get("bypass-selection"))
        wheel_inc = set(hatch_wheel.get("include", []))
        for required_glob in (
            "/jev_finder/**",
            "/assets/**",
            "/example/**",
            "/blind_exam/*-summary.json",
        ):
            self.assertIn(required_glob, wheel_inc)
        self.assertNotIn("/*.py", wheel_inc)
        self.assertNotIn("/tui/**", wheel_inc)
        wheel_exc = set(hatch_wheel.get("exclude", []))
        for secret_glob in (
            "/**/*.dll",
            "/**/*.so",
            "/**/*.dylib",
            "/.local",
            "/.venv",
            "/.env*",
            "/typesafeAPI_key.txt",
            "/assets/readme/**",
        ):
            self.assertIn(secret_glob, wheel_exc)

        hatch_sdist = (
            data.get("tool", {})
            .get("hatch", {})
            .get("build", {})
            .get("targets", {})
            .get("sdist", {})
        )
        sdist_inc = set(hatch_sdist.get("include", []))
        for req_sdist in ("/jev_finder/**", "/finder.py", "/launch.py", "/blind_exam/*-summary.json"):
            self.assertIn(req_sdist, sdist_inc)
        self.assertIn("/assets/readme/**", set(hatch_sdist.get("exclude", [])))

    def test_powershell_installer_parses_with_zero_errors(self) -> None:
        self.assertTrue(PS1_PATH.is_file(), "install-and-run.ps1 must exist")
        raw = PS1_PATH.read_bytes()
        # Pure ASCII avoids PowerShell 5.1 UTF-8-without-BOM mojibake.
        text = raw.decode("ascii")

        for pat in PERSONAL_PATH_PATTERNS:
            self.assertIsNone(
                pat.search(text), f"Personal path leaked in install-and-run.ps1: {pat.pattern}"
            )

        for expected in (
            "Invoke-WebRequest",
            "UseBasicParsing",
            "Tls12",
            "$ProgressPreference = 'SilentlyContinue'",
            "requirements.txt",
            ".venv",
            "launch.py",
            "winget install",
            "https://www.python.org/downloads/",
            "TYPESAFE_LOGO_FINDER_NO_LAUNCH",
            "josh-p-dev",
            "jev_logo_finder",
        ):
            self.assertIn(expected, text)

        ps_exe = _find_powershell()
        if ps_exe is None:
            if sys.platform == "win32":
                self.fail("PowerShell executable not found on Windows.")
            # Minimal Linux runner without pwsh: verify balanced braces/parens.
            self.assertEqual(text.count("{"), text.count("}"))
            self.assertEqual(text.count("("), text.count(")"))
            return

        parse_cmd = (
            "$tokens = $null; $errors = $null; "
            "[void][System.Management.Automation.Language.Parser]::ParseFile("
            "$env:TARGET_PS1, [ref]$tokens, [ref]$errors); "
            "if ($errors -and $errors.Count -gt 0) { "
            "  $errors | ForEach-Object { [Console]::Error.WriteLine($_.ToString()) }; "
            "  exit 1 "
            "} "
            "Write-Output ('OK:' + $tokens.Count)"
        )
        env = dict(os.environ)
        env["TARGET_PS1"] = str(PS1_PATH)
        proc = subprocess.run(
            [ps_exe, "-NoLogo", "-NoProfile", "-Command", parse_cmd],
            check=False,
            capture_output=True,
            text=True,
            env=env,
            timeout=30,
        )
        self.assertEqual(
            proc.returncode,
            0,
            msg=f"PowerShell parse error:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}",
        )
        self.assertIn("OK:", proc.stdout)

    def test_bash_installer_lf_and_syntax_clean(self) -> None:
        self.assertTrue(SH_PATH.is_file(), "install-and-run.sh must exist")
        raw = SH_PATH.read_bytes()
        self.assertNotIn(b"\r", raw, "install-and-run.sh must have LF line endings only")

        text = raw.decode("utf-8")
        self.assertTrue(text.startswith("#!/usr/bin/env bash\n"))
        self.assertIn("set -euo pipefail", text)

        for pat in PERSONAL_PATH_PATTERNS:
            self.assertIsNone(
                pat.search(text), f"Personal path leaked in install-and-run.sh: {pat.pattern}"
            )

        for expected in (
            "curl",
            "wget",
            "requirements.txt",
            ".venv",
            "launch.py",
            "/dev/tty",
            "${BASH_SOURCE[0]:-}",
            "TYPESAFE_LOGO_FINDER_NO_LAUNCH",
            "josh-p-dev",
            "jev_logo_finder",
        ):
            self.assertIn(expected, text)

        bash_exe = _find_working_bash()
        if bash_exe is None:
            self.skipTest("No working bash binary found on PATH")

        proc = subprocess.run(
            [bash_exe, "-n", str(SH_PATH)],
            check=False,
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(
            proc.returncode,
            0,
            msg=f"bash -n failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}",
        )

    def test_windows_batch_crlf_and_clean_flow(self) -> None:
        self.assertTrue(BAT_PATH.is_file(), "run-windows.bat must exist")
        raw = BAT_PATH.read_bytes()
        text = raw.decode("ascii")

        self.assertIn(b"\r\n", raw, "run-windows.bat must use CRLF line endings")
        stripped_crlf = raw.replace(b"\r\n", b"")
        self.assertNotIn(b"\n", stripped_crlf, "run-windows.bat contains bare LF bytes")
        self.assertNotIn(b"\r", stripped_crlf, "run-windows.bat contains bare CR bytes")

        self.assertTrue(text.startswith("@echo off\r\n"))
        for expected in (
            "setlocal EnableExtensions",
            "install-and-run.ps1",
            "-NoLogo -NoProfile -ExecutionPolicy Bypass -File",
            "%*",
            "exit /b %EXIT_CODE%",
        ):
            self.assertIn(expected, text)

        for pat in PERSONAL_PATH_PATTERNS:
            self.assertIsNone(
                pat.search(text), f"Personal path leaked in run-windows.bat: {pat.pattern}"
            )

    def test_forbidden_archive_path_classifier(self) -> None:
        forbidden = (
            ".git/config",
            ".local/day2-swarm/release/out.zip",
            ".venv/Scripts/python.exe",
            "jev_finder/tui/__pycache__/app.cpython-313.pyc",
            ".env",
            ".env.local",
            "typesafeAPI_key.txt",
            "backup_API_key.txt",
            "certs/dev.pem",
            "keys/service.key",
            "assets/contest_tweet.jpg",
            "rust/jev_fast/target/release/jev_fast.dll",
            "rust/jev_fast/target/debug/libjev_fast.so",
            "rust/jev_fast/Cargo.lock",
            "jev_fast.pdb",
            "jev_fast.exp",
            "jev_fast.lib",
            "../escape.txt",
            "/etc/passwd",
            r"win\backslash.py",
        )
        for path in forbidden:
            self.assertIsNotNone(
                bundler.is_forbidden_archive_path(path),
                f"Expected forbidden archive path: {path}",
            )

        allowed = (
            "run-windows.bat",
            "install-and-run.ps1",
            "install-and-run.sh",
            "pyproject.toml",
            "requirements.txt",
            "launch.py",
            "jev_finder/__init__.py",
            "jev_finder/finder.py",
            "jev_finder/launch.py",
            "jev_finder/tui/compositor.py",
            "finder.py",
            "assets/typesafeLogo.png",
            "example/rank.json",
            "rust/jev_fast/Cargo.toml",
            "rust/jev_fast/src/lib.rs",
            "jev_fast.dll",
            "libjev_fast.so",
            "libjev_fast.dylib",
        )
        for path in allowed:
            self.assertIsNone(
                bundler.is_forbidden_archive_path(path),
                f"Unexpectedly rejected valid archive path: {path}",
            )

    def test_build_release_bundle_excludes_untracked_and_blocks_tracked_secrets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            repo = tmp_path / "repo"
            out_dir = tmp_path / "out"
            _make_synthetic_git_repo(repo, include_launcher=True)

            # Drop untracked secret/cache files on disk — bundler must ignore them.
            _write_bytes(repo, "typesafeAPI_key.txt", b"placeholder_secret\n")
            _write_bytes(repo, ".env", b"TYPESAFE_API_KEY=placeholder\n")
            _write_bytes(repo, ".env.local", b"SECRET=1\n")
            _write_bytes(repo, ".local/scratch.txt", b"private\n")
            _write_bytes(repo, "__pycache__/finder.cpython-313.pyc", b"\x00\x01")
            _write_bytes(repo, ".venv/pyvenv.cfg", b"home = /usr/bin\n")

            report_a = bundler.build_release_bundle(
                repo,
                version="1.2.1",
                out_dir=out_dir / "run1",
                require_launcher=True,
            )
            report_b = bundler.build_release_bundle(
                repo,
                version="1.2.1",
                out_dir=out_dir / "run2",
                require_launcher=True,
            )

            self.assertTrue(report_a.archive_path.is_file())
            self.assertEqual(report_a.archive_path.name, "typesafe-logo-finder-v1.2.1.zip")
            self.assertEqual(
                report_a.sha256,
                report_b.sha256,
                "Release bundle must be byte-for-byte deterministic",
            )
            self.assertEqual(
                report_a.archive_path.read_bytes(),
                report_b.archive_path.read_bytes(),
            )
            self.assertTrue(report_a.has_launcher)
            self.assertTrue(report_a.has_tui)
            self.assertIsNotNone(report_a.checksum_path)
            assert report_a.checksum_path is not None
            self.assertEqual(
                report_a.checksum_path.read_text(encoding="utf-8"),
                f"{report_a.sha256}  {report_a.archive_path.name}\n",
            )

            with zipfile.ZipFile(report_a.archive_path, "r") as zf:
                self.assertIsNone(zf.testzip())
                names = zf.namelist()
                self.assertEqual(names, sorted(names))
                for required in (
                    "run-windows.bat",
                    "install-and-run.ps1",
                    "install-and-run.sh",
                    "launch.py",
                    "jev_finder/__init__.py",
                    "jev_finder/finder.py",
                    "jev_finder/launch.py",
                    "jev_finder/tui/__init__.py",
                    "finder.py",
                    "assets/logo.png",
                    "example/run.json",
                    "requirements.txt",
                    "pyproject.toml",
                ):
                    self.assertIn(required, names)

                for name in names:
                    self.assertIsNone(bundler.is_forbidden_archive_path(name))

                sh_info = zf.getinfo("install-and-run.sh")
                self.assertEqual(sh_info.date_time, bundler.DETERMINISTIC_ZIP_DATE)
                self.assertEqual((sh_info.external_attr >> 16) & 0o777, 0o755)
                self.assertNotIn(b"\r", zf.read("install-and-run.sh"))

            # Force-tracking a secret file must abort packaging and create no zip.
            subprocess.run(
                ["git", "-C", str(repo), "add", "-f", "typesafeAPI_key.txt"],
                check=True,
            )
            blocked_zip = out_dir / "blocked" / "should-not-exist.zip"
            out = io.StringIO()
            err = io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                code = bundler.main(
                    ["--root", str(repo), "--output", str(blocked_zip)]
                )
            self.assertEqual(code, 1)
            self.assertIn("ERROR:", err.getvalue())
            self.assertFalse(blocked_zip.exists())

    def test_require_launcher_flag_rejects_missing_launcher(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            repo = tmp_path / "repo_no_launcher"
            _make_synthetic_git_repo(repo, include_launcher=False)

            with self.assertRaises(ValueError) as ctx:
                bundler.build_release_bundle(
                    repo,
                    out_dir=tmp_path / "out",
                    require_launcher=True,
                )
            self.assertIn("launch.py", str(ctx.exception))
            self.assertIn("jev_finder/tui/", str(ctx.exception))

    def test_rust_lib_bundling_modes_and_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            repo = tmp_path / "repo_rust"
            _make_synthetic_git_repo(repo, include_launcher=True)

            # Explicit --rust-lib places allowed native shared library at archive root.
            fake_dll = tmp_path / "prebuilt" / "jev_fast.dll"
            fake_dll.parent.mkdir(parents=True, exist_ok=True)
            fake_dll.write_bytes(b"MZ_FAKE_DLL_BYTES")

            report = bundler.build_release_bundle(
                repo,
                out_dir=tmp_path / "out_prebuilt",
                rust_mode="none",
                rust_libs=[fake_dll],
            )
            self.assertEqual(report.rust_libs, ("jev_fast.dll",))
            with zipfile.ZipFile(report.archive_path, "r") as zf:
                names = zf.namelist()
                self.assertEqual(names, sorted(names))
                self.assertIn("jev_fast.dll", names)
                self.assertEqual(zf.read("jev_fast.dll"), b"MZ_FAKE_DLL_BYTES")
                dll_info = zf.getinfo("jev_fast.dll")
                self.assertEqual(dll_info.date_time, bundler.DETERMINISTIC_ZIP_DATE)
                self.assertEqual((dll_info.external_attr >> 16) & 0o777, 0o755)

            # Unsupported shared-library filename must be rejected.
            bad_dll = tmp_path / "prebuilt" / "untrusted.dll"
            bad_dll.write_bytes(b"NOPE")
            with self.assertRaises(ValueError):
                bundler.build_release_bundle(
                    repo,
                    out_dir=tmp_path / "out_bad_name",
                    rust_mode="none",
                    rust_libs=[bad_dll],
                )

            # --with-rust must fail loudly when rust/jev_fast/Cargo.toml is absent.
            with self.assertRaises(ValueError):
                bundler.build_release_bundle(
                    repo,
                    out_dir=tmp_path / "out_missing_manifest",
                    rust_mode="require",
                )

            # Untracked rust/jev_fast/target/ artifacts must never enter the archive.
            _write_bytes(repo, "rust/jev_fast/target/release/jev_fast.dll", b"UNTRACKED")
            _write_bytes(repo, "rust/jev_fast/Cargo.lock", b"# lock\n")
            no_rust_report = bundler.build_release_bundle(
                repo,
                out_dir=tmp_path / "out_no_rust",
                rust_mode="none",
            )
            self.assertEqual(no_rust_report.rust_libs, ())
            with zipfile.ZipFile(no_rust_report.archive_path, "r") as zf:
                self.assertFalse(
                    any("target/" in n or n.endswith(".dll") for n in zf.namelist())
                )

            # Force-tracked compiled binary in git must be rejected.
            _write_bytes(repo, "jev_fast.dll", b"TRACKED_BINARY")
            subprocess.run(
                ["git", "-C", str(repo), "add", "-f", "jev_fast.dll"], check=True
            )
            with self.assertRaises(ValueError):
                bundler.build_release_bundle(
                    repo,
                    out_dir=tmp_path / "out_tracked_dll",
                    rust_mode="none",
                )

    def test_build_release_bundle_real_repo_is_clean_and_deterministic(self) -> None:
        if not (REPO_ROOT / ".git").exists():
            self.skipTest("Running outside a git checkout (e.g. extracted release archive).")

        # Ensure installer files are tracked before running live-repo packaging check.
        tracked = {rel for rel, _ in bundler.list_git_tracked_files(REPO_ROOT)}
        missing_tracked = [f for f in bundler.CORE_REQUIRED_FILES if f not in tracked]
        if missing_tracked:
            self.skipTest(f"Core files not yet git-tracked in working tree: {missing_tracked}")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            r1 = bundler.build_release_bundle(
                REPO_ROOT, out_dir=tmp_path / "a", rust_mode="none"
            )
            r2 = bundler.build_release_bundle(
                REPO_ROOT, out_dir=tmp_path / "b", rust_mode="none"
            )

            self.assertEqual(r1.sha256, r2.sha256)
            self.assertEqual(r1.rust_libs, ())
            self.assertEqual(
                hashlib.sha256(r1.archive_path.read_bytes()).hexdigest(), r1.sha256
            )

            with zipfile.ZipFile(r1.archive_path, "r") as zf:
                self.assertIsNone(zf.testzip())
                names = zf.namelist()
                self.assertEqual(names, sorted(names))
                for required in bundler.CORE_REQUIRED_FILES:
                    self.assertIn(required, names)
                self.assertTrue(any(n.startswith("jev_finder/") for n in names))
                self.assertTrue(any(n.startswith("jev_finder/tui/") for n in names))
                self.assertTrue(any(n.startswith("assets/") for n in names))
                self.assertTrue(any(n.startswith("example/") for n in names))
                for name in names:
                    self.assertIsNone(
                        bundler.is_forbidden_archive_path(name),
                        f"Forbidden file entered real release bundle: {name}",
                    )

            # When cargo and rust/jev_fast exist, verify auto Rust bundling + extracted load.
            manifest = REPO_ROOT / "rust" / "jev_fast" / "Cargo.toml"
            if manifest.is_file() and shutil.which("cargo") is not None:
                rust_r1 = bundler.build_release_bundle(
                    REPO_ROOT, out_dir=tmp_path / "rust_a", rust_mode="auto"
                )
                rust_r2 = bundler.build_release_bundle(
                    REPO_ROOT, out_dir=tmp_path / "rust_b", rust_mode="auto"
                )
                expected_lib = bundler.host_rust_lib_name()
                self.assertEqual(rust_r1.rust_libs, (expected_lib,))
                self.assertEqual(rust_r1.sha256, rust_r2.sha256)

                extracted = tmp_path / "extracted_rust"
                with zipfile.ZipFile(rust_r1.archive_path, "r") as zf:
                    self.assertIsNone(zf.testzip())
                    rnames = zf.namelist()
                    self.assertEqual(rnames, sorted(rnames))
                    self.assertIn(expected_lib, rnames)
                    self.assertFalse(
                        any(n.startswith("rust/jev_fast/target/") for n in rnames)
                    )
                    zf.extract(expected_lib, extracted)
                    zf.extract("jev_finder/__init__.py", extracted)
                    zf.extract("jev_finder/jev_fast.py", extracted)

                # Load jev_fast from the extracted root in an isolated subprocess.
                sub_env = dict(os.environ)
                sub_env.pop("JEV_DISABLE_RUST", None)
                sub_env.pop("JEV_RUST_LIB", None)
                probe = subprocess.run(
                    [
                        sys.executable,
                        "-c",
                        (
                            "import pathlib, sys; "
                            "root = pathlib.Path(sys.argv[1]).resolve(); "
                            "sys.path.insert(0, str(root)); "
                            "from jev_finder import jev_fast; "
                            "assert jev_fast.available(), 'jev_fast did not load'; "
                            "assert jev_fast.library_path().resolve().parent == root"
                        ),
                        str(extracted),
                    ],
                    check=False,
                    capture_output=True,
                    text=True,
                    env=sub_env,
                    timeout=30,
                )
                self.assertEqual(
                    probe.returncode,
                    0,
                    msg=(
                        "Extracted release ZIP failed to load bundled Rust library:\n"
                        f"STDOUT: {probe.stdout}\nSTDERR: {probe.stderr}"
                    ),
                )


if __name__ == "__main__":
    unittest.main()
