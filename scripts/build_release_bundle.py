"""Deterministically package a clean, self-contained release zip from tracked git files.

Outputs ``typesafe-logo-finder-v<version>.zip`` (defaulting to
``.local/day2-swarm/release/`` — never tracked in git) containing ONLY git-tracked
repository files verified against ``scripts/check_repo_hygiene.py`` and an explicit
defense-in-depth secret/cache denylist, plus the optionally compiled native Rust
accelerator library (``jev_fast.dll`` / ``libjev_fast.so`` / ``libjev_fast.dylib``)
placed at the archive root when ``rust/jev_fast/Cargo.toml`` and ``cargo`` are present.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

DETERMINISTIC_ZIP_DATE = (2026, 1, 1, 0, 0, 0)
BUNDLE_NAME_PREFIX = "typesafe-logo-finder"
DEFAULT_VERSION = "1.3.0"
SHA256SUMS_FILENAME = "SHA256SUMS.txt"

# Internal repo-scoped org directories tracked in git (PR #145) that must be
# cleanly omitted from end-user release ZIPs without failing packaging.
EXCLUDED_BUNDLE_DIR_NAMES = frozenset({".agents", ".codex", ".ops"})

RUST_MANIFEST_REL = PurePosixPath("rust/jev_fast/Cargo.toml")
ALLOWED_RUST_LIB_NAMES = frozenset(
    {
        "jev_fast.dll",
        "libjev_fast.so",
        "libjev_fast.dylib",
    }
)
VALID_RUST_MODES = frozenset({"auto", "require", "none"})

FORBIDDEN_DIR_NAMES = frozenset(
    {
        ".git",
        ".local",
        ".venv",
        "__pycache__",
        ".ruff_cache",
        ".pytest_cache",
        "dist",
        "build",
        "results",
    }
)

FORBIDDEN_FILE_NAMES = frozenset(
    {
        "typesafeapi_key.txt",
        "id_rsa",
        "id_ed25519",
    }
)

FORBIDDEN_SUFFIXES = (
    ".pem",
    ".key",
    ".p12",
    ".pfx",
    ".pyc",
    ".pyo",
    ".pdb",
    ".exp",
    ".lib",
)
NATIVE_LIB_SUFFIXES = (".dll", ".so", ".dylib")

FORBIDDEN_EXACT_PATHS = frozenset(
    {
        "assets/contest_tweet.jpg",
        "rust/jev_fast/cargo.lock",
    }
)

CORE_REQUIRED_FILES = (
    "run-windows.bat",
    "install-and-run.ps1",
    "install-and-run.sh",
    "finder.py",
    "jev_finder/__init__.py",
    "jev_finder/finder.py",
    "requirements.txt",
    "pyproject.toml",
)

_VERSION_LINE_RE = re.compile(
    r'^\s*version\s*=\s*["\']([0-9A-Za-z._+-]+)["\']\s*$', re.MULTILINE
)


@dataclass(frozen=True)
class BundleReport:
    archive_path: Path
    checksum_path: Path | None
    version: str
    file_count: int
    size_bytes: int
    sha256: str
    has_launcher: bool
    has_tui: bool
    rust_libs: tuple[str, ...] = ()
    sha256sums_path: Path | None = None


def host_rust_lib_name(platform: str | None = None) -> str:
    """Return the expected compiled ``jev_fast`` shared library filename for ``platform``."""
    plat = sys.platform if platform is None else platform
    if plat == "win32":
        return "jev_fast.dll"
    if plat == "darwin":
        return "libjev_fast.dylib"
    return "libjev_fast.so"


def _load_hygiene_module(root: Path):
    hygiene_path = root / "scripts" / "check_repo_hygiene.py"
    if not hygiene_path.is_file():
        hygiene_path = Path(__file__).resolve().parent / "check_repo_hygiene.py"
    spec = importlib.util.spec_from_file_location("_bundle_repo_hygiene", hygiene_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load hygiene checker at {hygiene_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def read_project_version(root: Path) -> str:
    """Read [project].version from pyproject.toml when available."""
    pyproject = root / "pyproject.toml"
    if not pyproject.is_file():
        return DEFAULT_VERSION
    raw = pyproject.read_bytes()
    try:
        import tomllib
    except ModuleNotFoundError:
        match = _VERSION_LINE_RE.search(raw.decode("utf-8", errors="replace"))
        return match.group(1) if match else DEFAULT_VERSION
    data = tomllib.loads(raw.decode("utf-8"))
    project = data.get("project")
    if isinstance(project, dict) and isinstance(project.get("version"), str):
        version = project["version"].strip()
        if version:
            return version
    return DEFAULT_VERSION


def is_excluded_bundle_path(rel: str) -> bool:
    """Return True if tracked ``rel`` belongs to internal org dirs omitted from release ZIPs."""
    if not rel or rel.startswith("/") or "\\" in rel:
        return False
    parts = PurePosixPath(rel).parts
    return any(part.lower() in EXCLUDED_BUNDLE_DIR_NAMES for part in parts)


def _sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(65536)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest().lower()


def write_sha256sums(
    out_dir: Path,
    asset_paths: Sequence[Path],
    *,
    filename: str = SHA256SUMS_FILENAME,
) -> Path:
    """Atomically write a deterministic ``SHA256SUMS.txt`` sorted by asset filename.

    Format: ``<64-lowercase-hex-sha256>  <filename>\\n`` (UTF-8, LF).
    Rejects empty inputs, missing/non-file paths, and duplicate basenames.
    """
    if not asset_paths:
        raise ValueError("write_sha256sums requires at least one asset path.")
    if (
        not filename
        or "/" in filename
        or "\\" in filename
        or filename in (".", "..")
    ):
        raise ValueError(f"Invalid SHA256SUMS manifest filename: {filename!r}")

    target_dir = Path(out_dir).resolve()
    target_path = target_dir / filename

    entries: dict[str, str] = {}
    for raw_asset in asset_paths:
        asset = Path(raw_asset)
        if not asset.exists() or not asset.is_file():
            raise ValueError(f"Release asset does not exist or is not a file: {raw_asset}")
        name = asset.name
        if not name or any(ch in name for ch in ("\r", "\n")):
            raise ValueError(f"Invalid asset filename for SHA256SUMS: {name!r}")
        if (
            asset.resolve() == target_path
            or name == filename
            or (target_path.exists() and asset.samefile(target_path))
        ):
            raise ValueError(
                f"SHA256SUMS manifest destination collides with input asset: {raw_asset}"
            )
        if name in entries:
            raise ValueError(
                f"Duplicate asset filename in SHA256SUMS manifest: {name!r}"
            )
        entries[name] = _sha256_file(asset)

    lines = [f"{digest}  {name}\n" for name, digest in sorted(entries.items())]
    payload = "".join(lines).encode("utf-8")

    target_dir.mkdir(parents=True, exist_ok=True)

    fd, tmp_name = tempfile.mkstemp(
        prefix=".sha256sums-", suffix=".tmp", dir=str(target_dir)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
        os.replace(tmp_path, target_path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return target_path


def is_forbidden_archive_path(rel: str) -> str | None:
    """Return a reason string if ``rel`` must never enter a release zip."""
    if not rel or rel.startswith("/") or "\\" in rel:
        return f"Non-POSIX or absolute archive path: {rel!r}"
    posix = PurePosixPath(rel)
    parts = posix.parts
    if not parts or any(part in ("", ".", "..") for part in parts):
        return f"Unsafe path traversal component in {rel!r}"
    if rel.lower() in FORBIDDEN_EXACT_PATHS:
        return f"Explicitly excluded path: {rel}"
    if (
        len(parts) >= 2
        and parts[0].lower() == "rust"
        and any(part.lower() == "target" for part in parts[1:])
    ):
        return f"Forbidden Rust build directory 'target' in {rel}"
    for part in parts[:-1]:
        if part.lower() in FORBIDDEN_DIR_NAMES:
            return f"Forbidden directory '{part}' in {rel}"
    name = parts[-1]
    name_lower = name.lower()
    if name_lower in FORBIDDEN_DIR_NAMES:
        return f"Forbidden path name '{name}' in {rel}"
    if name_lower.startswith(".env"):
        return f"Forbidden environment file: {rel}"
    if name_lower.endswith(NATIVE_LIB_SUFFIXES) and not (
        len(parts) == 1 and name_lower in ALLOWED_RUST_LIB_NAMES
    ):
        return f"Forbidden native binary archive path: {rel}"
    if (
        name_lower in FORBIDDEN_FILE_NAMES
        or name_lower.endswith(FORBIDDEN_SUFFIXES)
        or ("api_key" in name_lower and name_lower.endswith(".txt"))
    ):
        return f"Forbidden credential or compiled artifact: {rel}"
    return None


def list_git_tracked_files(root: Path) -> list[tuple[str, str]]:
    """Return sorted ``(posix_path, git_mode)`` pairs from ``git ls-files --stage``."""
    root = root.resolve()
    try:
        top_proc = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--show-toplevel"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError(f"Not a valid git repository: {root}") from exc

    if Path(top_proc.stdout.strip()).resolve() != root:
        raise ValueError(f"Root must be the git repository top-level: {root}")

    proc = subprocess.run(
        ["git", "-C", str(root), "ls-files", "--stage", "-z"],
        check=True,
        capture_output=True,
    )
    raw = proc.stdout.decode("utf-8", errors="surrogateescape")
    entries: dict[str, str] = {}
    for record in raw.split("\0"):
        if not record:
            continue
        meta, sep, path = record.partition("\t")
        if not sep or not path:
            raise ValueError(f"Unexpected git ls-files record: {record!r}")
        mode = meta.split()[0]
        if mode == "120000":
            raise ValueError(f"Tracked symlink is not allowed in release bundle: {path}")
        if mode == "160000":
            raise ValueError(f"Tracked gitlink/submodule is not supported: {path}")
        entries[path] = mode
    return sorted(entries.items(), key=lambda pair: pair[0])


def _validate_launcher_line_endings(root: Path, tracked_set: set[str]) -> None:
    if "install-and-run.sh" in tracked_set:
        sh_bytes = (root / "install-and-run.sh").read_bytes()
        if b"\r" in sh_bytes:
            raise ValueError("install-and-run.sh must use LF line endings (found CR byte).")
    if "run-windows.bat" in tracked_set:
        bat_bytes = (root / "run-windows.bat").read_bytes()
        if b"\n" not in bat_bytes or b"\n" in bat_bytes.replace(b"\r\n", b""):
            raise ValueError("run-windows.bat must use CRLF line endings.")


def build_rust_accelerator(root: Path) -> Path:
    """Compile ``rust/jev_fast`` in release mode and return the built shared library path."""
    manifest = root / Path(*RUST_MANIFEST_REL.parts)
    if not manifest.is_file():
        raise ValueError(f"Rust manifest not found: {manifest}")
    cargo_exe = shutil.which("cargo")
    if cargo_exe is None:
        raise ValueError(
            "Rust build requested (--with-rust), but 'cargo' was not found on PATH."
        )
    proc = subprocess.run(
        [cargo_exe, "build", "--release", "--manifest-path", str(manifest)],
        cwd=str(root),
        check=False,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        details = (proc.stderr or proc.stdout).strip()
        raise RuntimeError(
            f"cargo build --release failed (exit {proc.returncode}):\n{details}"
        )
    lib_name = host_rust_lib_name()
    env_target = os.environ.get("CARGO_TARGET_DIR", "").strip()
    target_dir = Path(env_target).resolve() if env_target else manifest.parent / "target"
    built = target_dir / "release" / lib_name
    if not built.is_file():
        raise RuntimeError(
            f"cargo build succeeded but expected native library was missing: {built}"
        )
    return built


def _resolve_rust_libraries(
    root: Path,
    *,
    rust_mode: str,
    extra_rust_libs: Sequence[Path],
) -> list[tuple[str, Path]]:
    if rust_mode not in VALID_RUST_MODES:
        raise ValueError(
            f"Invalid rust_mode {rust_mode!r}; expected one of {sorted(VALID_RUST_MODES)}."
        )

    selected: dict[str, Path] = {}
    for raw_path in extra_rust_libs:
        lib_path = raw_path.resolve()
        if not lib_path.is_file() or lib_path.is_symlink():
            raise ValueError(f"Specified --rust-lib is missing or invalid: {raw_path}")
        if lib_path.name not in ALLOWED_RUST_LIB_NAMES:
            raise ValueError(
                f"Unsupported --rust-lib filename {lib_path.name!r}; "
                f"expected one of {sorted(ALLOWED_RUST_LIB_NAMES)}."
            )
        selected[lib_path.name] = lib_path

    if rust_mode == "none":
        return sorted(selected.items(), key=lambda pair: pair[0])

    manifest = root / Path(*RUST_MANIFEST_REL.parts)
    host_name = host_rust_lib_name()
    if host_name in selected:
        return sorted(selected.items(), key=lambda pair: pair[0])

    if rust_mode == "require" or (
        manifest.is_file() and shutil.which("cargo") is not None
    ):
        built = build_rust_accelerator(root)
        selected[built.name] = built

    return sorted(selected.items(), key=lambda pair: pair[0])


def build_release_bundle(
    root: Path,
    *,
    version: str | None = None,
    out_dir: Path | None = None,
    output_path: Path | None = None,
    write_sha256: bool = True,
    write_sha256sums_manifest: bool = False,
    sha256sums_assets: Sequence[Path] = (),
    require_launcher: bool = False,
    rust_mode: str = "auto",
    rust_libs: Sequence[Path] = (),
) -> BundleReport:
    """Build a deterministic, hygiene-verified release ZIP from git-tracked files."""
    root = root.resolve()
    bundle_version = (version or read_project_version(root)).lstrip("v")
    if not bundle_version or not re.fullmatch(r"[0-9A-Za-z._+-]+", bundle_version):
        raise ValueError(f"Invalid release version string: {version!r}")

    tracked = list_git_tracked_files(root)
    if not tracked:
        raise ValueError(f"No git-tracked files found in {root}")

    # Enforce strict repository hygiene before packing a single byte.
    hygiene = _load_hygiene_module(root)
    findings, _ = hygiene.run_checks(root)
    if findings:
        details = "\n".join(f.format() for f in findings)
        raise ValueError(
            f"Repository hygiene check failed ({len(findings)} issue(s)):\n{details}"
        )

    # Defense-in-depth denylist check on every tracked path.
    forbidden_hits: list[str] = []
    for rel, _mode in tracked:
        reason = is_forbidden_archive_path(rel)
        if reason is not None:
            forbidden_hits.append(reason)
        elif PurePosixPath(rel).name.lower().endswith(NATIVE_LIB_SUFFIXES):
            forbidden_hits.append(
                f"Tracked native binary must not be committed in git: {rel}"
            )
    if forbidden_hits:
        raise ValueError(
            "Refusing to bundle forbidden tracked file(s):\n"
            + "\n".join(forbidden_hits)
        )

    bundle_tracked = [
        (rel, git_mode)
        for rel, git_mode in tracked
        if not is_excluded_bundle_path(rel)
    ]

    tracked_set = {rel for rel, _ in bundle_tracked}
    missing_core = [req for req in CORE_REQUIRED_FILES if req not in tracked_set]
    if missing_core:
        raise ValueError(
            "Missing required core tracked file(s): " + ", ".join(missing_core)
        )

    has_launcher = "launch.py" in tracked_set and "jev_finder/launch.py" in tracked_set
    has_tui = any(rel.startswith("jev_finder/tui/") for rel in tracked_set)
    if require_launcher:
        missing_launcher: list[str] = []
        if not has_launcher:
            if "launch.py" not in tracked_set:
                missing_launcher.append("launch.py")
            if "jev_finder/launch.py" not in tracked_set:
                missing_launcher.append("jev_finder/launch.py")
        if not has_tui:
            missing_launcher.append("jev_finder/tui/")
        if missing_launcher:
            raise ValueError(
                "Missing required launcher file(s): " + ", ".join(missing_launcher)
            )

    _validate_launcher_line_endings(root, tracked_set)

    bundled_rust = _resolve_rust_libraries(
        root, rust_mode=rust_mode, extra_rust_libs=rust_libs
    )

    # Build a single deterministically sorted list of (archive_rel, disk_path, unix_mode).
    archive_entries: list[tuple[str, Path, int]] = []
    for rel, git_mode in bundle_tracked:
        full_path = root / PurePosixPath(rel)
        if not full_path.is_file() or full_path.is_symlink():
            raise ValueError(f"Tracked file missing or is a symlink on disk: {rel}")
        resolved_file = full_path.resolve()
        try:
            resolved_file.relative_to(root)
        except ValueError as exc:
            raise ValueError(f"Tracked file escapes repository root: {rel}") from exc
        unix_mode = (
            0o100755 if (git_mode == "100755" or rel.endswith(".sh")) else 0o100644
        )
        archive_entries.append((rel, full_path, unix_mode))

    for lib_name, lib_path in bundled_rust:
        archive_entries.append((lib_name, lib_path, 0o100755))

    archive_entries.sort(key=lambda item: item[0])

    if output_path is not None:
        final_zip = output_path.resolve()
    else:
        target_dir = (
            out_dir.resolve()
            if out_dir is not None
            else (root / ".local" / "day2-swarm" / "release").resolve()
        )
        final_zip = target_dir / f"{BUNDLE_NAME_PREFIX}-v{bundle_version}.zip"

    final_zip.parent.mkdir(parents=True, exist_ok=True)

    fd, tmp_name = tempfile.mkstemp(
        prefix=".bundle-", suffix=".zip.tmp", dir=str(final_zip.parent)
    )
    os.close(fd)
    tmp_zip = Path(tmp_name)

    try:
        with zipfile.ZipFile(
            tmp_zip,
            mode="w",
            compression=zipfile.ZIP_DEFLATED,
            compresslevel=9,
        ) as zf:
            for rel, full_path, unix_mode in archive_entries:
                data = full_path.read_bytes()
                info = zipfile.ZipInfo(filename=rel, date_time=DETERMINISTIC_ZIP_DATE)
                info.compress_type = zipfile.ZIP_DEFLATED
                info.create_system = 3  # Unix permissions preserved on macOS/Linux
                info.external_attr = unix_mode << 16
                zf.writestr(
                    info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9
                )

        with zipfile.ZipFile(tmp_zip, mode="r") as check_zf:
            bad_entry = check_zf.testzip()
            if bad_entry is not None:
                raise RuntimeError(f"ZIP integrity check failed on entry: {bad_entry}")

        digest = hashlib.sha256(tmp_zip.read_bytes()).hexdigest()
        size_bytes = tmp_zip.stat().st_size
        os.replace(tmp_zip, final_zip)
    except BaseException:
        if tmp_zip.exists():
            tmp_zip.unlink()
        raise

    checksum_path: Path | None = None
    if write_sha256:
        checksum_path = final_zip.with_name(final_zip.name + ".sha256")
        checksum_path.write_text(
            f"{digest}  {final_zip.name}\n", encoding="utf-8", newline="\n"
        )

    sha256sums_path: Path | None = None
    if write_sha256sums_manifest or sha256sums_assets:
        sha256sums_path = write_sha256sums(
            final_zip.parent, [final_zip, *sha256sums_assets]
        )

    return BundleReport(
        archive_path=final_zip,
        checksum_path=checksum_path,
        version=bundle_version,
        file_count=len(archive_entries),
        size_bytes=size_bytes,
        sha256=digest,
        has_launcher=has_launcher,
        has_tui=has_tui,
        rust_libs=tuple(name for name, _ in bundled_rust),
        sha256sums_path=sha256sums_path,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Git repository root directory (default: repo root).",
    )
    parser.add_argument(
        "--version",
        type=str,
        default=None,
        help="Release version without leading 'v' (default: pyproject.toml version).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory (default: <root>/.local/day2-swarm/release).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Explicit output zip file path (overrides --out-dir).",
    )
    parser.add_argument(
        "--no-sha256",
        action="store_true",
        help="Skip writing the companion .sha256 file.",
    )
    parser.add_argument(
        "--sha256sums",
        action="store_true",
        help=(
            "Write a deterministic SHA256SUMS.txt manifest in the output directory "
            "covering the built release ZIP (and any --sha256sums-assets paths)."
        ),
    )
    parser.add_argument(
        "--sha256sums-assets",
        "--sha256sums-asset",
        dest="sha256sums_assets",
        action="extend",
        nargs="+",
        type=Path,
        default=[],
        help=(
            "Additional release asset path(s) (e.g., .whl, .tar.gz, jev_fast.dll) to "
            "include in SHA256SUMS.txt alongside the built release ZIP (implies --sha256sums)."
        ),
    )
    parser.add_argument(
        "--require-launcher",
        action="store_true",
        help="Fail if launch.py or jev_finder/tui/ is not yet tracked in git.",
    )
    rust_group = parser.add_mutually_exclusive_group()
    rust_group.add_argument(
        "--with-rust",
        dest="rust_mode",
        action="store_const",
        const="require",
        help="Require building and bundling the native Rust accelerator library.",
    )
    rust_group.add_argument(
        "--no-rust",
        dest="rust_mode",
        action="store_const",
        const="none",
        help="Skip compiling/bundling the native Rust accelerator library.",
    )
    parser.set_defaults(rust_mode="auto")
    parser.add_argument(
        "--rust-lib",
        dest="rust_libs",
        action="append",
        type=Path,
        default=[],
        help=(
            "Explicit prebuilt jev_fast shared library path to place at archive root "
            "(repeatable for cross-platform bundles)."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        report = build_release_bundle(
            args.root,
            version=args.version,
            out_dir=args.out_dir,
            output_path=args.output,
            write_sha256=not args.no_sha256,
            write_sha256sums_manifest=args.sha256sums,
            sha256sums_assets=args.sha256sums_assets,
            require_launcher=args.require_launcher,
            rust_mode=args.rust_mode,
            rust_libs=args.rust_libs,
        )
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    size_kib = report.size_bytes / 1024.0
    rust_label = ",".join(report.rust_libs) if report.rust_libs else "none"
    print(f"OK: built {report.archive_path}")
    print(
        f"    version={report.version} files={report.file_count} "
        f"size={size_kib:.1f} KiB sha256={report.sha256}"
    )
    print(
        f"    launcher={report.has_launcher} tui={report.has_tui} "
        f"rust_libs={rust_label}"
    )
    if report.checksum_path is not None:
        print(f"    checksum={report.checksum_path}")
    if report.sha256sums_path is not None:
        print(f"    sha256sums={report.sha256sums_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
