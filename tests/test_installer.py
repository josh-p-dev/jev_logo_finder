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
import tarfile
import tempfile
import threading
import unittest
import zipfile
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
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
                timeout=30,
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
    _write_bytes(root, "jev_finder/__init__.py", b'__version__ = "1.3.0"\n')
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


def _make_synthetic_bundle_zip(zip_path: Path, *, version: str = "1.3.0") -> tuple[bytes, str]:
    """Create a minimal valid installer bundle ZIP and return (requirements_bytes, sha256)."""
    req_bytes = b"# synthetic offline installer test requirements\n"
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("requirements.txt", req_bytes)
        zf.writestr("launch.py", "def main():\n    return 0\n")
        zf.writestr("finder.py", "def main():\n    return 0\n")
        zf.writestr("jev_finder/__init__.py", f'__version__ = "{version}"\n')
    digest = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    return req_bytes, digest


def _preseed_venv(install_dir: Path, req_bytes: bytes, *, windows: bool) -> None:
    """Pre-seed .venv + .deps.sha256 so positive installer tests stay 100% offline and fast."""
    venv_dir = install_dir / ".venv"
    py_rel = Path("Scripts/python.exe") if windows else Path("bin/python")
    py_path = venv_dir / py_rel
    py_path.parent.mkdir(parents=True, exist_ok=True)
    py_path.write_bytes(b"#!/bin/sh\nexit 0\n")
    py_path.chmod(0o755)
    req_hash = hashlib.sha256(req_bytes).hexdigest()
    (venv_dir / ".deps.sha256").write_text(req_hash, encoding="ascii")


@contextmanager
def _serve_directory(directory: Path):
    """Serve ``directory`` over localhost HTTP on an ephemeral port with quiet logging."""

    class _QuietHandler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(directory), **kwargs)

        def log_message(self, format: str, *args) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _QuietHandler)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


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
        expected_zip_url_suffix = f"/releases/download/v{version}/{expected_zip}"
        expected_sums_url_suffix = f"/releases/download/v{version}/SHA256SUMS.txt"
        ps1_text = PS1_PATH.read_text(encoding="ascii")
        sh_text = SH_PATH.read_text(encoding="utf-8")
        self.assertIn(expected_zip, ps1_text)
        self.assertIn(expected_zip, sh_text)
        self.assertIn(expected_zip_url_suffix, ps1_text)
        self.assertIn(expected_zip_url_suffix, sh_text)
        self.assertIn(expected_sums_url_suffix, ps1_text)
        self.assertIn(expected_sums_url_suffix, sh_text)
        self.assertNotIn("/releases/latest/download/", ps1_text)
        self.assertNotIn("/releases/latest/download/", sh_text)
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
            "/.agents/**",
            "/.codex/**",
            "/.ops/**",
            "/.local",
            "/.venv",
            "/.env*",
            "/typesafeAPI_key.txt",
            "/assets/readme/**",
            "/jev_finder/ecoc.py",
            "/jev_finder/jev_metacog.py",
        ):
            self.assertIn(secret_glob, wheel_exc)
        self.assertNotIn("/jev_finder/jev_gate.py", wheel_exc)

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
        sdist_exc = set(hatch_sdist.get("exclude", []))
        for req_sdist_exc in (
            "/.agents/**",
            "/.codex/**",
            "/.ops/**",
            "/assets/readme/**",
            "/jev_finder/ecoc.py",
            "/jev_finder/jev_metacog.py",
        ):
            self.assertIn(req_sdist_exc, sdist_exc)
        self.assertNotIn("/jev_finder/jev_gate.py", sdist_exc)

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
            timeout=45,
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
                version="1.3.0",
                out_dir=out_dir / "run1",
                require_launcher=True,
            )
            report_b = bundler.build_release_bundle(
                repo,
                version="1.3.0",
                out_dir=out_dir / "run2",
                require_launcher=True,
            )

            self.assertTrue(report_a.archive_path.is_file())
            self.assertEqual(report_a.archive_path.name, "typesafe-logo-finder-v1.3.0.zip")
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
                    self.assertFalse(
                        bundler.is_excluded_bundle_path(name),
                        f"Internal org path leaked into release bundle: {name}",
                    )
                self.assertNotIn("jev_finder/windows.py", names)
                self.assertNotIn("assets/readme/live-studio-demo.webp", names)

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

    def test_build_release_bundle_omits_internal_org_dirs_and_writes_sha256sums(self) -> None:
        self.assertTrue(bundler.is_excluded_bundle_path(".agents/plugins/foo/SKILL.md"))
        self.assertTrue(bundler.is_excluded_bundle_path(".codex/config.toml"))
        self.assertTrue(bundler.is_excluded_bundle_path(".ops/CURRENT.md"))
        self.assertFalse(bundler.is_excluded_bundle_path("jev_finder/finder.py"))

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            repo = tmp_path / "repo_with_org"
            _make_synthetic_git_repo(repo, include_launcher=True)

            # Track internal org directories — bundler must succeed while omitting them.
            _write_bytes(repo, ".agents/plugins/demo/SKILL.md", b"# org skill\n")
            _write_bytes(repo, ".codex/config.toml", b"model = 'demo'\n")
            _write_bytes(repo, ".ops/CURRENT.md", b"# current mission\n")
            _write_bytes(repo, ".ops/MISSION.json", b'{"status":"active"}\n')
            subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)

            extra_whl = tmp_path / "assets_out" / "z_extra.whl"
            extra_dll = tmp_path / "assets_out" / "a_native.dll"
            extra_whl.parent.mkdir(parents=True, exist_ok=True)
            extra_whl.write_bytes(b"FAKE_WHEEL_CONTENT")
            extra_dll.write_bytes(b"FAKE_DLL_CONTENT")

            out_dir = tmp_path / "release_out"
            out_buf = io.StringIO()
            err_buf = io.StringIO()
            with redirect_stdout(out_buf), redirect_stderr(err_buf):
                rc = bundler.main(
                    [
                        "--root",
                        str(repo),
                        "--out-dir",
                        str(out_dir),
                        "--no-rust",
                        "--sha256sums",
                        "--sha256sums-assets",
                        str(extra_whl),
                        str(extra_dll),
                    ]
                )
            self.assertEqual(rc, 0, msg=f"CLI failed: {err_buf.getvalue()}")
            zip_path = out_dir / "typesafe-logo-finder-v1.3.0.zip"
            self.assertTrue(zip_path.is_file())
            self.assertTrue((out_dir / "typesafe-logo-finder-v1.3.0.zip.sha256").is_file())
            sums_path = out_dir / "SHA256SUMS.txt"
            self.assertTrue(sums_path.is_file())

            with zipfile.ZipFile(zip_path, "r") as zf:
                names = zf.namelist()
                self.assertIn("jev_finder/finder.py", names)
                for forbidden_prefix in (".agents/", ".codex/", ".ops/"):
                    self.assertFalse(
                        any(n.startswith(forbidden_prefix) for n in names),
                        f"Org dir {forbidden_prefix} leaked into ZIP",
                    )

            sums_raw = sums_path.read_bytes()
            self.assertNotIn(b"\r", sums_raw, "SHA256SUMS.txt must use LF only")
            sums_lines = sums_raw.decode("utf-8").splitlines()
            expected_entries = sorted(
                [
                    (extra_dll.name, hashlib.sha256(extra_dll.read_bytes()).hexdigest()),
                    (zip_path.name, hashlib.sha256(zip_path.read_bytes()).hexdigest()),
                    (extra_whl.name, hashlib.sha256(extra_whl.read_bytes()).hexdigest()),
                ],
                key=lambda item: item[0],
            )
            self.assertEqual(
                sums_lines,
                [f"{digest}  {name}" for name, digest in expected_entries],
            )

            # Determinism across input orderings.
            sums_a = bundler.write_sha256sums(
                tmp_path / "det_a", [extra_whl, zip_path, extra_dll]
            )
            sums_b = bundler.write_sha256sums(
                tmp_path / "det_b", [extra_dll, extra_whl, zip_path]
            )
            self.assertEqual(sums_a.read_bytes(), sums_b.read_bytes())

            # Error cases: empty, non-existent, directory, duplicate basename, bad filename.
            with self.assertRaises(ValueError):
                bundler.write_sha256sums(tmp_path / "err", [])
            with self.assertRaises(ValueError):
                bundler.write_sha256sums(tmp_path / "err", [tmp_path / "missing.zip"])
            with self.assertRaises(ValueError):
                bundler.write_sha256sums(tmp_path / "err", [out_dir])
            dup_dir = tmp_path / "dup"
            dup_file = dup_dir / extra_whl.name
            dup_dir.mkdir(parents=True, exist_ok=True)
            dup_file.write_bytes(b"OTHER")
            with self.assertRaises(ValueError):
                bundler.write_sha256sums(tmp_path / "err", [extra_whl, dup_file])
            with self.assertRaises(ValueError):
                bundler.write_sha256sums(tmp_path / "err", [extra_whl], filename="../bad.txt")
            # Destination collision: output manifest colliding with an input asset must raise
            # (including filesystem aliases like case-variants or Windows trailing-dot/space names).
            with self.assertRaises(ValueError):
                bundler.write_sha256sums(out_dir, [sums_path, extra_whl])
            if sys.platform == "win32":
                for alias_name in (f"{extra_whl.name}.", f"{extra_whl.name} ", extra_whl.name.upper()):
                    with self.assertRaises(ValueError):
                        bundler.write_sha256sums(
                            extra_whl.parent, [extra_whl], filename=alias_name
                        )

            # Tracked generic native binary (.dll/.so/.dylib) even inside .ops/ must hard-fail.
            for bad_bin in ("extra.dll", ".ops/libhidden.so", "jev_finder/other.dylib"):
                self.assertIsNotNone(bundler.is_forbidden_archive_path(bad_bin))
            _write_bytes(repo, ".ops/native_leak.dll", b"MZ\x90\x00")
            subprocess.run(
                ["git", "-C", str(repo), "add", "-f", ".ops/native_leak.dll"], check=True
            )
            with self.assertRaises(ValueError):
                bundler.build_release_bundle(
                    repo, out_dir=tmp_path / "blocked_dll", rust_mode="none"
                )
            subprocess.run(
                ["git", "-C", str(repo), "rm", "-f", ".ops/native_leak.dll"],
                check=True,
                capture_output=True,
            )

            # Real secret tracked even inside .ops/ must STILL hard-fail packaging.
            _write_bytes(repo, ".ops/.env", b"TYPESAFE_API_KEY=placeholder\n")
            subprocess.run(["git", "-C", str(repo), "add", "-f", ".ops/.env"], check=True)
            with self.assertRaises(ValueError):
                bundler.build_release_bundle(
                    repo, out_dir=tmp_path / "blocked_secret", rust_mode="none"
                )

    def test_wheel_build_excludes_retired_unwired_and_org_files_and_keeps_jev_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wheel_dir = Path(tmp) / "wheelhouse"
            wheel_dir.mkdir(parents=True, exist_ok=True)

            has_hatchling = importlib.util.find_spec("hatchling") is not None
            uv_exe = shutil.which("uv")
            if has_hatchling:
                cmd = [
                    sys.executable,
                    "-m",
                    "pip",
                    "wheel",
                    "--no-deps",
                    "--no-build-isolation",
                    "-w",
                    str(wheel_dir),
                    str(REPO_ROOT),
                ]
            elif uv_exe is not None:
                cmd = [
                    uv_exe,
                    "build",
                    "--wheel",
                    "--out-dir",
                    str(wheel_dir),
                    str(REPO_ROOT),
                ]
            else:
                cmd = [
                    sys.executable,
                    "-m",
                    "pip",
                    "wheel",
                    "--no-deps",
                    "-w",
                    str(wheel_dir),
                    str(REPO_ROOT),
                ]

            proc = subprocess.run(
                cmd,
                cwd=str(REPO_ROOT),
                check=False,
                capture_output=True,
                text=True,
                timeout=120,
            )
            if proc.returncode != 0 and not has_hatchling:
                combined = f"{proc.stdout}\n{proc.stderr}".lower()
                if any(
                    tok in combined
                    for tok in (
                        "failed to download",
                        "connection",
                        "could not find a version",
                        "temporary failure in name resolution",
                        "no matching distribution",
                    )
                ):
                    self.skipTest(f"hatchling build backend unavailable offline: {proc.stderr.strip()}")
            self.assertEqual(
                proc.returncode,
                0,
                msg=f"Wheel build failed:\nCMD: {cmd}\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}",
            )

            wheels = list(wheel_dir.glob("typesafe_logo_finder-*.whl"))
            self.assertEqual(len(wheels), 1, f"Expected 1 wheel, got {wheels}")
            self.assertIn("1.3.0", wheels[0].name)

            with zipfile.ZipFile(wheels[0], "r") as zf:
                names = set(zf.namelist())
                self.assertIn("jev_finder/jev_gate.py", names)
                self.assertIn("jev_finder/__init__.py", names)
                self.assertIn("jev_finder/finder.py", names)
                self.assertIn("jev_finder/fast_cv.py", names)
                self.assertIn("jev_finder/proof.py", names)
                self.assertNotIn("jev_finder/windows.py", names)
                self.assertNotIn("jev_finder/ecoc.py", names)
                self.assertNotIn("jev_finder/jev_metacog.py", names)
                for bad_prefix in (".agents/", ".codex/", ".ops/", "assets/readme/"):
                    self.assertFalse(
                        any(n.startswith(bad_prefix) for n in names),
                        f"Unexpected {bad_prefix} entry in built wheel",
                    )
                self.assertFalse(
                    any(n.endswith((".dll", ".so", ".dylib")) for n in names),
                    "Native binary leaked into pure-Python wheel",
                )

            # When uv is available, also verify the sdist tarball applies the same exclusions.
            if uv_exe is not None:
                sdist_dir = Path(tmp) / "sdist"
                sdist_dir.mkdir(parents=True, exist_ok=True)
                sdist_proc = subprocess.run(
                    [uv_exe, "build", "--sdist", "--out-dir", str(sdist_dir), str(REPO_ROOT)],
                    cwd=str(REPO_ROOT),
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=120,
                )
                self.assertEqual(
                    sdist_proc.returncode,
                    0,
                    msg=f"Sdist build failed:\nSTDOUT: {sdist_proc.stdout}\nSTDERR: {sdist_proc.stderr}",
                )
                sdists = list(sdist_dir.glob("typesafe_logo_finder-*.tar.gz"))
                self.assertEqual(len(sdists), 1, f"Expected 1 sdist, got {sdists}")
                with tarfile.open(sdists[0], "r:gz") as tf:
                    rel_names = {
                        m.name.split("/", 1)[1]
                        for m in tf.getmembers()
                        if "/" in m.name and m.isfile()
                    }
                    self.assertIn("jev_finder/jev_gate.py", rel_names)
                    self.assertNotIn("jev_finder/windows.py", rel_names)
                    self.assertNotIn("jev_finder/ecoc.py", rel_names)
                    self.assertNotIn("jev_finder/jev_metacog.py", rel_names)
                    for bad_prefix in (".agents/", ".codex/", ".ops/", "assets/readme/"):
                        self.assertFalse(
                            any(n.startswith(bad_prefix) for n in rel_names),
                            f"Unexpected {bad_prefix} entry in built sdist",
                        )

    def _run_ps1_installer(
        self,
        ps_exe: str,
        script_copy: Path,
        cwd: Path,
        env_overrides: dict[str, str],
        dedicated_tmp: Path,
    ) -> subprocess.CompletedProcess[str]:
        env = dict(os.environ)
        for key in (
            "TYPESAFE_LOGO_FINDER_DIR",
            "TYPESAFE_LOGO_FINDER_ARCHIVE_URL",
            "TYPESAFE_LOGO_FINDER_EXPECTED_SHA256",
            "TYPESAFE_LOGO_FINDER_SHA256SUMS_URL",
            "TYPESAFE_LOGO_FINDER_ALLOW_UNVERIFIED_MAIN",
            "TYPESAFE_LOGO_FINDER_UPDATE",
            "TYPESAFE_LOGO_FINDER_REINSTALL",
            "TYPESAFE_LOGO_FINDER_NO_LAUNCH",
        ):
            env.pop(key, None)
        env["TEMP"] = str(dedicated_tmp)
        env["TMP"] = str(dedicated_tmp)
        env["TYPESAFE_LOGO_FINDER_NO_LAUNCH"] = "1"
        env.update(env_overrides)
        return subprocess.run(
            [
                ps_exe,
                "-NoLogo",
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(script_copy),
            ],
            cwd=str(cwd),
            env=env,
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )

    def _run_sh_installer(
        self,
        bash_exe: str,
        script_copy: Path,
        cwd: Path,
        env_overrides: dict[str, str],
        dedicated_tmp: Path,
    ) -> subprocess.CompletedProcess[str]:
        env = dict(os.environ)
        for key in (
            "TYPESAFE_LOGO_FINDER_DIR",
            "TYPESAFE_LOGO_FINDER_ARCHIVE_URL",
            "TYPESAFE_LOGO_FINDER_EXPECTED_SHA256",
            "TYPESAFE_LOGO_FINDER_SHA256SUMS_URL",
            "TYPESAFE_LOGO_FINDER_ALLOW_UNVERIFIED_MAIN",
            "TYPESAFE_LOGO_FINDER_UPDATE",
            "TYPESAFE_LOGO_FINDER_REINSTALL",
            "TYPESAFE_LOGO_FINDER_NO_LAUNCH",
        ):
            env.pop(key, None)
        env["TMPDIR"] = dedicated_tmp.as_posix()
        env["TEMP"] = str(dedicated_tmp)
        env["TMP"] = str(dedicated_tmp)
        env["TYPESAFE_LOGO_FINDER_NO_LAUNCH"] = "1"
        env.update(env_overrides)
        return subprocess.run(
            [bash_exe, script_copy.as_posix()],
            cwd=str(cwd),
            env=env,
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )

    def test_powershell_installer_sha256_verification_positive_and_fail_closed(self) -> None:
        ps_exe = _find_powershell()
        if ps_exe is None:
            if sys.platform == "win32":
                self.fail("PowerShell executable not found on Windows.")
            self.skipTest("PowerShell not available on this platform")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            runner_dir = tmp_path / "runner"
            runner_dir.mkdir()
            ps1_copy = runner_dir / "install-and-run.ps1"
            ps1_copy.write_bytes(PS1_PATH.read_bytes())

            serve_dir = tmp_path / "serve"
            archive_name = "typesafe-logo-finder-v1.3.0.zip"
            bundle_path = serve_dir / archive_name
            req_bytes, good_sha = _make_synthetic_bundle_zip(bundle_path)
            # Test comments, blank lines, uppercase hex, and *./ filename normalization.
            (serve_dir / "SHA256SUMS.txt").write_text(
                f"# Release checksums\n\n"
                f"{'0' * 64}  other-asset.whl\n"
                f"{good_sha.upper()}  *./{archive_name}\n",
                encoding="utf-8",
                newline="\n",
            )

            with _serve_directory(serve_dir) as base_url:
                archive_url = f"{base_url}/{archive_name}"

                # 1. Positive: HTTP archive + sibling SHA256SUMS.txt auto-probe.
                install_ok = tmp_path / "install_http_ok"
                _preseed_venv(install_ok, req_bytes, windows=True)
                tmp_ok = tmp_path / "tmp_ok"
                tmp_ok.mkdir()
                proc = self._run_ps1_installer(
                    ps_exe,
                    ps1_copy,
                    runner_dir,
                    {
                        "TYPESAFE_LOGO_FINDER_DIR": str(install_ok),
                        "TYPESAFE_LOGO_FINDER_ARCHIVE_URL": archive_url,
                    },
                    tmp_ok,
                )
                self.assertEqual(
                    proc.returncode,
                    0,
                    msg=f"PS1 positive SHA256SUMS test failed:\n{proc.stdout}\n{proc.stderr}",
                )
                self.assertIn("Verified SHA-256", proc.stdout)
                self.assertTrue((install_ok / "launch.py").is_file())
                self.assertEqual(list(tmp_ok.iterdir()), [])

                # 2. Positive: file:// URI + sibling <archive>.sha256 fallback (no SHA256SUMS.txt).
                local_dir = tmp_path / "local_single"
                local_zip = local_dir / archive_name
                req_local, local_sha = _make_synthetic_bundle_zip(local_zip)
                (local_dir / f"{archive_name}.sha256").write_text(
                    f"{local_sha}  {archive_name}\n", encoding="utf-8", newline="\n"
                )
                install_local = tmp_path / "install_local_ok"
                _preseed_venv(install_local, req_local, windows=True)
                tmp_local = tmp_path / "tmp_local"
                tmp_local.mkdir()
                proc_local = self._run_ps1_installer(
                    ps_exe,
                    ps1_copy,
                    runner_dir,
                    {
                        "TYPESAFE_LOGO_FINDER_DIR": str(install_local),
                        "TYPESAFE_LOGO_FINDER_ARCHIVE_URL": local_zip.as_uri(),
                    },
                    tmp_local,
                )
                self.assertEqual(
                    proc_local.returncode,
                    0,
                    msg=f"PS1 file:// sibling .sha256 test failed:\n{proc_local.stdout}\n{proc_local.stderr}",
                )
                self.assertTrue((install_local / "launch.py").is_file())

                # 3. Positive: direct TYPESAFE_LOGO_FINDER_EXPECTED_SHA256 override (no manifest).
                no_manifest_dir = tmp_path / "no_manifest"
                bare_zip = no_manifest_dir / archive_name
                req_bare, bare_sha = _make_synthetic_bundle_zip(bare_zip)
                install_direct = tmp_path / "install_direct_ok"
                _preseed_venv(install_direct, req_bare, windows=True)
                tmp_direct = tmp_path / "tmp_direct"
                tmp_direct.mkdir()
                proc_direct = self._run_ps1_installer(
                    ps_exe,
                    ps1_copy,
                    runner_dir,
                    {
                        "TYPESAFE_LOGO_FINDER_DIR": str(install_direct),
                        "TYPESAFE_LOGO_FINDER_ARCHIVE_URL": str(bare_zip),
                        "TYPESAFE_LOGO_FINDER_EXPECTED_SHA256": bare_sha.upper(),
                    },
                    tmp_direct,
                )
                self.assertEqual(
                    proc_direct.returncode,
                    0,
                    msg=f"PS1 direct EXPECTED_SHA256 test failed:\n{proc_direct.stdout}\n{proc_direct.stderr}",
                )
                self.assertTrue((install_direct / "launch.py").is_file())

                # 4. Negative: tampered archive byte -> fail closed, delete temp, never extract.
                tampered_bytes = bytearray(bundle_path.read_bytes())
                tampered_bytes[-1] ^= 0xFF
                tampered_zip = serve_dir / "tampered.zip"
                tampered_zip.write_bytes(bytes(tampered_bytes))
                tampered_actual = hashlib.sha256(bytes(tampered_bytes)).hexdigest()
                tampered_sums = serve_dir / "tampered-sums.txt"
                tampered_sums.write_text(
                    f"{good_sha}  tampered.zip\n", encoding="utf-8", newline="\n"
                )
                install_bad = tmp_path / "install_tampered"
                tmp_bad = tmp_path / "tmp_tampered"
                tmp_bad.mkdir()
                proc_bad = self._run_ps1_installer(
                    ps_exe,
                    ps1_copy,
                    runner_dir,
                    {
                        "TYPESAFE_LOGO_FINDER_DIR": str(install_bad),
                        "TYPESAFE_LOGO_FINDER_ARCHIVE_URL": f"{base_url}/tampered.zip",
                        "TYPESAFE_LOGO_FINDER_SHA256SUMS_URL": f"{base_url}/tampered-sums.txt",
                    },
                    tmp_bad,
                )
                self.assertNotEqual(proc_bad.returncode, 0)
                combined_bad = proc_bad.stdout + proc_bad.stderr
                self.assertIn(good_sha, combined_bad)
                self.assertIn(tampered_actual, combined_bad)
                self.assertFalse(install_bad.exists(), "Tampered archive must never extract")
                self.assertEqual(
                    list(tmp_bad.iterdir()), [], "Unverified temp files must be deleted"
                )

                # 5. Negative: missing archive entry in SHA256SUMS.txt -> fail closed.
                missing_entry_sums = serve_dir / "missing-entry-sums.txt"
                missing_entry_sums.write_text(
                    f"{good_sha}  unrelated-file.zip\n", encoding="utf-8", newline="\n"
                )
                install_missing_entry = tmp_path / "install_missing_entry"
                tmp_me = tmp_path / "tmp_me"
                tmp_me.mkdir()
                proc_me = self._run_ps1_installer(
                    ps_exe,
                    ps1_copy,
                    runner_dir,
                    {
                        "TYPESAFE_LOGO_FINDER_DIR": str(install_missing_entry),
                        "TYPESAFE_LOGO_FINDER_ARCHIVE_URL": archive_url,
                        "TYPESAFE_LOGO_FINDER_SHA256SUMS_URL": f"{base_url}/missing-entry-sums.txt",
                    },
                    tmp_me,
                )
                self.assertNotEqual(proc_me.returncode, 0)
                self.assertIn("does not contain an entry", proc_me.stdout + proc_me.stderr)
                self.assertFalse(install_missing_entry.exists())
                self.assertEqual(list(tmp_me.iterdir()), [])

                # 6. Negative: missing checksum manifest without ALLOW_UNVERIFIED_MAIN=1 -> fail closed.
                install_no_sums = tmp_path / "install_no_sums"
                tmp_ns = tmp_path / "tmp_ns"
                tmp_ns.mkdir()
                proc_ns = self._run_ps1_installer(
                    ps_exe,
                    ps1_copy,
                    runner_dir,
                    {
                        "TYPESAFE_LOGO_FINDER_DIR": str(install_no_sums),
                        "TYPESAFE_LOGO_FINDER_ARCHIVE_URL": str(bare_zip),
                    },
                    tmp_ns,
                )
                self.assertNotEqual(proc_ns.returncode, 0)
                self.assertFalse(install_no_sums.exists())
                self.assertEqual(list(tmp_ns.iterdir()), [])

                # 7. Negative: malformed EXPECTED_SHA256 and malformed manifest line -> fail closed.
                install_malformed = tmp_path / "install_malformed"
                tmp_mf = tmp_path / "tmp_mf"
                tmp_mf.mkdir()
                proc_mf = self._run_ps1_installer(
                    ps_exe,
                    ps1_copy,
                    runner_dir,
                    {
                        "TYPESAFE_LOGO_FINDER_DIR": str(install_malformed),
                        "TYPESAFE_LOGO_FINDER_ARCHIVE_URL": archive_url,
                        "TYPESAFE_LOGO_FINDER_EXPECTED_SHA256": "not-a-valid-sha256",
                    },
                    tmp_mf,
                )
                self.assertNotEqual(proc_mf.returncode, 0)
                self.assertFalse(install_malformed.exists())
                self.assertEqual(list(tmp_mf.iterdir()), [])

                malformed_sums = serve_dir / "malformed-sums.txt"
                malformed_sums.write_text(
                    f"NOT_A_64_HEX_HASH  {archive_name}\n", encoding="utf-8", newline="\n"
                )
                install_mal_line = tmp_path / "install_mal_line"
                tmp_ml = tmp_path / "tmp_ml"
                tmp_ml.mkdir()
                proc_ml = self._run_ps1_installer(
                    ps_exe,
                    ps1_copy,
                    runner_dir,
                    {
                        "TYPESAFE_LOGO_FINDER_DIR": str(install_mal_line),
                        "TYPESAFE_LOGO_FINDER_ARCHIVE_URL": archive_url,
                        "TYPESAFE_LOGO_FINDER_SHA256SUMS_URL": f"{base_url}/malformed-sums.txt",
                    },
                    tmp_ml,
                )
                self.assertNotEqual(proc_ml.returncode, 0)
                self.assertIn("Malformed SHA-256", proc_ml.stdout + proc_ml.stderr)
                self.assertFalse(install_mal_line.exists())
                self.assertEqual(list(tmp_ml.iterdir()), [])

                # 8. Negative: conflicting duplicate entries in SHA256SUMS.txt -> fail closed.
                conflict_sums = serve_dir / "conflict-sums.txt"
                other_sha = "0" * 64 if good_sha != "0" * 64 else "f" * 64
                conflict_sums.write_text(
                    f"{good_sha}  {archive_name}\n{other_sha}  {archive_name}\n",
                    encoding="utf-8",
                    newline="\n",
                )
                install_conflict = tmp_path / "install_conflict"
                tmp_cf = tmp_path / "tmp_cf"
                tmp_cf.mkdir()
                proc_cf = self._run_ps1_installer(
                    ps_exe,
                    ps1_copy,
                    runner_dir,
                    {
                        "TYPESAFE_LOGO_FINDER_DIR": str(install_conflict),
                        "TYPESAFE_LOGO_FINDER_ARCHIVE_URL": archive_url,
                        "TYPESAFE_LOGO_FINDER_SHA256SUMS_URL": f"{base_url}/conflict-sums.txt",
                    },
                    tmp_cf,
                )
                self.assertNotEqual(proc_cf.returncode, 0)
                self.assertIn("Conflicting SHA-256 entries", proc_cf.stdout + proc_cf.stderr)
                self.assertFalse(install_conflict.exists())
                self.assertEqual(list(tmp_cf.iterdir()), [])

                # 9. Negative: PowerShell ordinal matching rejects soft-hyphen filename spoof in manifest.
                soft_hyphen_sums = serve_dir / "soft-hyphen-sums.txt"
                spoofed_name = archive_name.replace(".zip", "\u00ad.zip")
                soft_hyphen_sums.write_text(
                    f"{good_sha}  {spoofed_name}\n", encoding="utf-8", newline="\n"
                )
                install_shyphen = tmp_path / "install_shyphen"
                tmp_shyphen = tmp_path / "tmp_shyphen"
                tmp_shyphen.mkdir()
                proc_shyphen = self._run_ps1_installer(
                    ps_exe,
                    ps1_copy,
                    runner_dir,
                    {
                        "TYPESAFE_LOGO_FINDER_DIR": str(install_shyphen),
                        "TYPESAFE_LOGO_FINDER_ARCHIVE_URL": archive_url,
                        "TYPESAFE_LOGO_FINDER_SHA256SUMS_URL": f"{base_url}/soft-hyphen-sums.txt",
                    },
                    tmp_shyphen,
                )
                self.assertNotEqual(proc_shyphen.returncode, 0)
                self.assertIn(
                    "does not contain an entry", proc_shyphen.stdout + proc_shyphen.stderr
                )
                self.assertFalse(install_shyphen.exists())
                self.assertEqual(list(tmp_shyphen.iterdir()), [])

                # 10. Positive: BOM-less UTF-8 manifest + non-ASCII filename ("café.zip") passes in PS 5.1+.
                utf8_dir = tmp_path / "utf8_local"
                utf8_zip = utf8_dir / "caf\u00e9.zip"
                req_utf8, utf8_sha = _make_synthetic_bundle_zip(utf8_zip)
                utf8_sums = utf8_dir / "SHA256SUMS.txt"
                utf8_sums.write_bytes(f"{utf8_sha}  caf\u00e9.zip\n".encode())
                install_utf8 = tmp_path / "install_utf8"
                _preseed_venv(install_utf8, req_utf8, windows=True)
                tmp_utf8 = tmp_path / "tmp_utf8"
                tmp_utf8.mkdir()
                proc_utf8 = self._run_ps1_installer(
                    ps_exe,
                    ps1_copy,
                    runner_dir,
                    {
                        "TYPESAFE_LOGO_FINDER_DIR": str(install_utf8),
                        "TYPESAFE_LOGO_FINDER_ARCHIVE_URL": str(utf8_zip),
                    },
                    tmp_utf8,
                )
                self.assertEqual(
                    proc_utf8.returncode,
                    0,
                    msg=f"PS1 UTF-8 manifest install failed:\nSTDOUT:\n{proc_utf8.stdout}\nSTDERR:\n{proc_utf8.stderr}",
                )
                self.assertTrue((install_utf8 / "launch.py").is_file())
                self.assertEqual(list(tmp_utf8.iterdir()), [])

    def test_bash_installer_sha256_verification_positive_and_fail_closed(self) -> None:
        bash_exe = _find_working_bash()
        if bash_exe is None:
            self.skipTest("No working bash binary found on PATH")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            runner_dir = tmp_path / "runner"
            runner_dir.mkdir()
            sh_copy = runner_dir / "install-and-run.sh"
            sh_copy.write_bytes(SH_PATH.read_bytes())
            sh_copy.chmod(0o755)

            serve_dir = tmp_path / "serve"
            archive_name = "typesafe-logo-finder-v1.3.0.zip"
            bundle_path = serve_dir / archive_name
            req_bytes, good_sha = _make_synthetic_bundle_zip(bundle_path)
            (serve_dir / "SHA256SUMS.txt").write_text(
                f"# Release checksums\n\n"
                f"{'0' * 64}  other-asset.whl\n"
                f"{good_sha.upper()}  *./{archive_name}\n",
                encoding="utf-8",
                newline="\n",
            )

            with _serve_directory(serve_dir) as base_url:
                archive_url = f"{base_url}/{archive_name}"

                # 1. Positive: HTTP archive + sibling SHA256SUMS.txt auto-probe.
                install_ok = tmp_path / "install_sh_ok"
                _preseed_venv(install_ok, req_bytes, windows=False)
                tmp_ok = tmp_path / "tmp_sh_ok"
                tmp_ok.mkdir()
                proc = self._run_sh_installer(
                    bash_exe,
                    sh_copy,
                    runner_dir,
                    {
                        "TYPESAFE_LOGO_FINDER_DIR": install_ok.as_posix(),
                        "TYPESAFE_LOGO_FINDER_ARCHIVE_URL": archive_url,
                    },
                    tmp_ok,
                )
                self.assertEqual(
                    proc.returncode,
                    0,
                    msg=f"Bash positive SHA256SUMS test failed:\n{proc.stdout}\n{proc.stderr}",
                )
                self.assertIn("Verified SHA-256", proc.stdout)
                self.assertTrue((install_ok / "launch.py").is_file())
                self.assertEqual(list(tmp_ok.iterdir()), [])

                # 2. Positive: file:// URI + sibling <archive>.sha256 fallback.
                local_dir = tmp_path / "local_sh_single"
                local_zip = local_dir / archive_name
                req_local, local_sha = _make_synthetic_bundle_zip(local_zip)
                (local_dir / f"{archive_name}.sha256").write_text(
                    f"{local_sha}  {archive_name}\n", encoding="utf-8", newline="\n"
                )
                install_local = tmp_path / "install_sh_local"
                _preseed_venv(install_local, req_local, windows=False)
                tmp_local = tmp_path / "tmp_sh_local"
                tmp_local.mkdir()
                proc_local = self._run_sh_installer(
                    bash_exe,
                    sh_copy,
                    runner_dir,
                    {
                        "TYPESAFE_LOGO_FINDER_DIR": install_local.as_posix(),
                        "TYPESAFE_LOGO_FINDER_ARCHIVE_URL": local_zip.as_uri(),
                    },
                    tmp_local,
                )
                self.assertEqual(
                    proc_local.returncode,
                    0,
                    msg=f"Bash file:// sibling .sha256 test failed:\n{proc_local.stdout}\n{proc_local.stderr}",
                )
                self.assertTrue((install_local / "launch.py").is_file())

                # 2b. Positive: direct TYPESAFE_LOGO_FINDER_EXPECTED_SHA256 override.
                bare_ok_dir = tmp_path / "bare_sh_ok"
                bare_ok_zip = bare_ok_dir / archive_name
                req_bare_ok, bare_ok_sha = _make_synthetic_bundle_zip(bare_ok_zip)
                install_direct = tmp_path / "install_sh_direct"
                _preseed_venv(install_direct, req_bare_ok, windows=False)
                tmp_direct = tmp_path / "tmp_sh_direct"
                tmp_direct.mkdir()
                proc_direct = self._run_sh_installer(
                    bash_exe,
                    sh_copy,
                    runner_dir,
                    {
                        "TYPESAFE_LOGO_FINDER_DIR": install_direct.as_posix(),
                        "TYPESAFE_LOGO_FINDER_ARCHIVE_URL": bare_ok_zip.as_posix(),
                        "TYPESAFE_LOGO_FINDER_EXPECTED_SHA256": bare_ok_sha.upper(),
                    },
                    tmp_direct,
                )
                self.assertEqual(
                    proc_direct.returncode,
                    0,
                    msg=f"Bash direct EXPECTED_SHA256 test failed:\n{proc_direct.stdout}\n{proc_direct.stderr}",
                )
                self.assertTrue((install_direct / "launch.py").is_file())

                # 3. Negative: tampered archive byte -> fail closed, delete temp, never extract.
                tampered_bytes = bytearray(bundle_path.read_bytes())
                tampered_bytes[-1] ^= 0xFF
                tampered_zip = serve_dir / "tampered.zip"
                tampered_zip.write_bytes(bytes(tampered_bytes))
                tampered_actual = hashlib.sha256(bytes(tampered_bytes)).hexdigest()
                tampered_sums = serve_dir / "tampered-sums.txt"
                tampered_sums.write_text(
                    f"{good_sha}  tampered.zip\n", encoding="utf-8", newline="\n"
                )
                install_bad = tmp_path / "install_sh_tampered"
                tmp_bad = tmp_path / "tmp_sh_tampered"
                tmp_bad.mkdir()
                proc_bad = self._run_sh_installer(
                    bash_exe,
                    sh_copy,
                    runner_dir,
                    {
                        "TYPESAFE_LOGO_FINDER_DIR": install_bad.as_posix(),
                        "TYPESAFE_LOGO_FINDER_ARCHIVE_URL": f"{base_url}/tampered.zip",
                        "TYPESAFE_LOGO_FINDER_SHA256SUMS_URL": f"{base_url}/tampered-sums.txt",
                    },
                    tmp_bad,
                )
                self.assertNotEqual(proc_bad.returncode, 0)
                combined_bad = proc_bad.stdout + proc_bad.stderr
                self.assertIn(good_sha, combined_bad)
                self.assertIn(tampered_actual, combined_bad)
                self.assertFalse(install_bad.exists(), "Tampered archive must never extract")
                self.assertEqual(list(tmp_bad.iterdir()), [])

                # 4. Negative: missing archive entry in SHA256SUMS.txt -> fail closed.
                missing_sums = serve_dir / "missing-entry-sums.txt"
                missing_sums.write_text(
                    f"{good_sha}  other.zip\n", encoding="utf-8", newline="\n"
                )
                install_me = tmp_path / "install_sh_me"
                tmp_me = tmp_path / "tmp_sh_me"
                tmp_me.mkdir()
                proc_me = self._run_sh_installer(
                    bash_exe,
                    sh_copy,
                    runner_dir,
                    {
                        "TYPESAFE_LOGO_FINDER_DIR": install_me.as_posix(),
                        "TYPESAFE_LOGO_FINDER_ARCHIVE_URL": archive_url,
                        "TYPESAFE_LOGO_FINDER_SHA256SUMS_URL": f"{base_url}/missing-entry-sums.txt",
                    },
                    tmp_me,
                )
                self.assertNotEqual(proc_me.returncode, 0)
                self.assertIn("does not contain an entry", proc_me.stdout + proc_me.stderr)
                self.assertFalse(install_me.exists())
                self.assertEqual(list(tmp_me.iterdir()), [])

                # 5. Negative: missing checksum manifest without ALLOW_UNVERIFIED_MAIN=1 -> fail closed.
                bare_dir = tmp_path / "bare_sh"
                bare_zip = bare_dir / archive_name
                _make_synthetic_bundle_zip(bare_zip)
                install_ns = tmp_path / "install_sh_ns"
                tmp_ns = tmp_path / "tmp_sh_ns"
                tmp_ns.mkdir()
                proc_ns = self._run_sh_installer(
                    bash_exe,
                    sh_copy,
                    runner_dir,
                    {
                        "TYPESAFE_LOGO_FINDER_DIR": install_ns.as_posix(),
                        "TYPESAFE_LOGO_FINDER_ARCHIVE_URL": bare_zip.as_posix(),
                    },
                    tmp_ns,
                )
                self.assertNotEqual(proc_ns.returncode, 0)
                self.assertFalse(install_ns.exists())
                self.assertEqual(list(tmp_ns.iterdir()), [])

                # 6. Negative: malformed manifest entry -> fail closed.
                malformed_sums = serve_dir / "malformed-sh-sums.txt"
                malformed_sums.write_text(
                    f"BADHEX  {archive_name}\n", encoding="utf-8", newline="\n"
                )
                install_ml = tmp_path / "install_sh_ml"
                tmp_ml = tmp_path / "tmp_sh_ml"
                tmp_ml.mkdir()
                proc_ml = self._run_sh_installer(
                    bash_exe,
                    sh_copy,
                    runner_dir,
                    {
                        "TYPESAFE_LOGO_FINDER_DIR": install_ml.as_posix(),
                        "TYPESAFE_LOGO_FINDER_ARCHIVE_URL": archive_url,
                        "TYPESAFE_LOGO_FINDER_SHA256SUMS_URL": f"{base_url}/malformed-sh-sums.txt",
                    },
                    tmp_ml,
                )
                self.assertNotEqual(proc_ml.returncode, 0)
                self.assertIn("Malformed SHA-256", proc_ml.stdout + proc_ml.stderr)
                self.assertFalse(install_ml.exists())
                self.assertEqual(list(tmp_ml.iterdir()), [])

                # 7. Negative: conflicting duplicate entries in SHA256SUMS.txt -> fail closed.
                conflict_sh_sums = serve_dir / "conflict-sh-sums.txt"
                other_sha_sh = "0" * 64 if good_sha != "0" * 64 else "f" * 64
                conflict_sh_sums.write_text(
                    f"{good_sha}  {archive_name}\n{other_sha_sh}  {archive_name}\n",
                    encoding="utf-8",
                    newline="\n",
                )
                install_sh_cf = tmp_path / "install_sh_cf"
                tmp_sh_cf = tmp_path / "tmp_sh_cf"
                tmp_sh_cf.mkdir()
                proc_sh_cf = self._run_sh_installer(
                    bash_exe,
                    sh_copy,
                    runner_dir,
                    {
                        "TYPESAFE_LOGO_FINDER_DIR": install_sh_cf.as_posix(),
                        "TYPESAFE_LOGO_FINDER_ARCHIVE_URL": archive_url,
                        "TYPESAFE_LOGO_FINDER_SHA256SUMS_URL": f"{base_url}/conflict-sh-sums.txt",
                    },
                    tmp_sh_cf,
                )
                self.assertNotEqual(proc_sh_cf.returncode, 0)
                self.assertIn("Conflicting SHA-256 entries", proc_sh_cf.stdout + proc_sh_cf.stderr)
                self.assertFalse(install_sh_cf.exists())
                self.assertEqual(list(tmp_sh_cf.iterdir()), [])

                # 8. Unit-level bash checks: download_file propagates cp failure and cleans partial dest;
                # resolve_venv_python supports both POSIX bin/python and Windows Scripts/python.exe.
                sh_funcs_only = tmp_path / "sh_funcs.sh"
                sh_source = SH_PATH.read_text(encoding="utf-8")
                marker = '\nmain "$@"'
                self.assertIn(marker, sh_source)
                sh_funcs_only.write_text(
                    sh_source.split(marker, 1)[0] + "\n", encoding="utf-8", newline="\n"
                )
                probe_dir = tmp_path / "bash_probes"
                probe_dir.mkdir()
                src_manifest = probe_dir / "src.txt"
                src_manifest.write_text("partial-content\n", encoding="utf-8")
                dst_manifest = probe_dir / "dst.txt"
                win_venv = probe_dir / "win_venv"
                (win_venv / "Scripts").mkdir(parents=True)
                win_py = win_venv / "Scripts" / "python.exe"
                win_py.write_text("#!/usr/bin/env sh\nexit 0\n", encoding="utf-8", newline="\n")
                win_py.chmod(0o755)
                posix_venv = probe_dir / "posix_venv"
                (posix_venv / "bin").mkdir(parents=True)
                posix_py = posix_venv / "bin" / "python"
                posix_py.write_text("#!/usr/bin/env sh\nexit 0\n", encoding="utf-8", newline="\n")
                posix_py.chmod(0o755)

                probe_script = (
                    f'source "{sh_funcs_only.as_posix()}"\n'
                    f'cp_calls=0\n'
                    f'cp() {{ cp_calls=$((cp_calls + 1)); printf "partial" > "$2"; return 1; }}\n'
                    f'if download_file "{src_manifest.as_posix()}" "{dst_manifest.as_posix()}"; then exit 11; fi\n'
                    f'if [ -e "{dst_manifest.as_posix()}" ]; then exit 12; fi\n'
                    f'if download_file "file://{src_manifest.as_posix()}" "{dst_manifest.as_posix()}"; then exit 13; fi\n'
                    f'if [ -e "{dst_manifest.as_posix()}" ]; then exit 14; fi\n'
                    f'[ "$cp_calls" -eq 2 ] || exit 17\n'
                    f'unset -f cp\n'
                    f'wpy="$(resolve_venv_python "{win_venv.as_posix()}")"\n'
                    f'[ "$wpy" = "{win_py.as_posix()}" ] || exit 15\n'
                    f'ppy="$(resolve_venv_python "{posix_venv.as_posix()}")"\n'
                    f'[ "$ppy" = "{posix_py.as_posix()}" ] || exit 16\n'
                )
                probe_proc = subprocess.run(
                    [bash_exe, "-c", probe_script],
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                self.assertEqual(
                    probe_proc.returncode,
                    0,
                    msg=f"Bash helper probes failed ({probe_proc.returncode}):\n{probe_proc.stdout}\n{probe_proc.stderr}",
                )


if __name__ == "__main__":
    unittest.main()
