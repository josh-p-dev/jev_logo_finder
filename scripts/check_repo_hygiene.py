"""Repository hygiene, telemetry, OpenAPI, and documentation link checks."""

from __future__ import annotations

import argparse
import json
import math
import posixpath
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import unquote

BINARY_EXTENSIONS = frozenset(
    {
        ".bmp",
        ".gif",
        ".gz",
        ".ico",
        ".jpeg",
        ".jpg",
        ".pdf",
        ".png",
        ".pyc",
        ".tar",
        ".tif",
        ".tiff",
        ".webp",
        ".woff",
        ".woff2",
        ".zip",
    }
)

WALK_SKIP_DIRS = frozenset({".git", "__pycache__", ".ruff_cache", ".venv"})

FORBIDDEN_FILENAMES = frozenset({"typesafeapi_key.txt", "id_rsa", "id_ed25519"})
FORBIDDEN_SUFFIXES = (".pem", ".key", ".p12", ".pfx")

VALID_STATUSES = frozenset(
    {"found", "uncertain", "absent", "proposal", "empty", "no_candidates"}
)

EXTERNAL_SCHEMES = ("http://", "https://", "mailto:", "tel:", "data:", "ftp://", "javascript:")

PLACEHOLDER_TOKEN_RE = re.compile(
    r"^(?:"
    r"your[_-]?.*|example[_-]?.*|dummy[_-]?.*|fake[_-]?.*|test[_-]?.*|"
    r"sample[_-]?.*|redacted.*|placeholder.*|api[_-]?key|token|secret|"
    r"changeme|replace[_-]?me|x+"
    r")$",
    re.IGNORECASE,
)

# Build token prefixes indirectly so this checker never matches its own source.
_TS_PREFIX = "ts" + "_"
_SK_PREFIX = "sk" + "-"
_GH_PREFIXES = ("gh" + "p_", "gh" + "o_", "gh" + "u_", "gh" + "s_", "gh" + "r_")
_GHPAT_PREFIX = "github" + "_pat_"
_AWS_PREFIX = "AK" + "IA"
_PEM_BEGIN = "-----" + "BEGIN "
_PEM_END = "PRIVATE " + "KEY-----"

SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "typesafe_token",
        re.compile(
            r"(?:^|[^A-Za-z0-9_])("
            + _TS_PREFIX
            + r"(?:(?:live|test|prod|dev)_[A-Za-z0-9_-]{8,}|[A-Za-z0-9_-]{16,}))"
        ),
    ),
    (
        "sk_token",
        re.compile(
            r"(?:^|[^A-Za-z0-9_-])("
            + _SK_PREFIX
            + r"(?:proj-|ant-)?[A-Za-z0-9_-]{16,})"
        ),
    ),
    (
        "github_token",
        re.compile(
            r"(?:^|[^A-Za-z0-9_])((?:"
            + "|".join(_GH_PREFIXES)
            + r")[A-Za-z0-9]{20,}|"
            + _GHPAT_PREFIX
            + r"[A-Za-z0-9_]{20,})"
        ),
    ),
    (
        "aws_access_key",
        re.compile(r"(?:^|[^A-Za-z0-9_])(" + _AWS_PREFIX + r"[0-9A-Z]{16})(?:[^A-Za-z0-9_]|$)"),
    ),
    (
        "private_key_block",
        re.compile(_PEM_BEGIN + r"(?:[A-Z0-9 ]+ )?" + _PEM_END),
    ),
    (
        "bearer_token",
        re.compile(r"\bBearer[ \t]+([A-Za-z0-9._~+/=-]{20,})"),
    ),
    (
        "api_key_assignment",
        re.compile(
            r"\b(?:TYPESAFE_API_KEY|API_KEY)\s*=\s*[\"']?([A-Za-z0-9._~+/=-]{12,})[\"']?"
        ),
    ),
)

FENCE_RE = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})")
INLINE_CODE_RE = re.compile(r"(`+)([^`]*?)\1")
MARKDOWN_IMAGE_RE = re.compile(r"!\[[^\[\]]*\]\(([^)\r\n]+)\)")
MARKDOWN_LINK_RE = re.compile(r"\[[^\[\]]*\]\(([^)\r\n]+)\)")


@dataclass(frozen=True, order=True)
class Finding:
    path: str
    line: int
    check: str
    message: str

    def format(self) -> str:
        loc = f"{self.path}:{self.line}" if self.line > 0 else self.path
        return f"{loc}: [{self.check}] {self.message}"


def _is_git_root(root: Path) -> bool:
    if not (root / ".git").exists():
        return False
    try:
        proc = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--show-toplevel"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return Path(proc.stdout.strip()).resolve() == root.resolve()


def list_tracked_files(root: Path) -> tuple[list[str], bool]:
    """Return sorted relative POSIX paths and whether git tracking was used."""
    if _is_git_root(root):
        proc = subprocess.run(
            ["git", "-C", str(root), "ls-files", "-z"],
            check=True,
            capture_output=True,
        )
        raw = proc.stdout.decode("utf-8", errors="surrogateescape")
        paths = sorted(p for p in raw.split("\0") if p)
        return paths, True

    paths: list[str] = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(root)
        if any(part in WALK_SKIP_DIRS for part in rel.parts[:-1]):
            continue
        paths.append(rel.as_posix())
    return sorted(paths), False


def _is_binary_file(path: Path) -> bool:
    if path.suffix.lower() in BINARY_EXTENSIONS:
        return True
    try:
        with path.open("rb") as handle:
            sample = handle.read(8192)
    except OSError:
        return True
    return b"\x00" in sample


def _is_placeholder(value: str) -> bool:
    stripped = value.strip()
    if not stripped:
        return True
    if PLACEHOLDER_TOKEN_RE.match(stripped):
        return True
    return len(set(stripped.lower())) <= 2


def check_forbidden_paths(tracked_files: list[str]) -> list[Finding]:
    findings: list[Finding] = []
    for rel in tracked_files:
        parts = PurePosixPath(rel).parts
        name = parts[-1] if parts else rel
        name_lower = name.lower()
        if any(part.lower() == ".local" for part in parts[:-1]) or name_lower == ".local":
            findings.append(
                Finding(rel, 0, "forbidden-path", "Tracked path under .local/ is forbidden.")
            )
            continue
        if name_lower.startswith(".env"):
            findings.append(
                Finding(rel, 0, "forbidden-path", "Tracked .env* file is forbidden.")
            )
            continue
        if (
            name_lower in FORBIDDEN_FILENAMES
            or name_lower.endswith(FORBIDDEN_SUFFIXES)
            or ("api_key" in name_lower and name_lower.endswith(".txt"))
        ):
            findings.append(
                Finding(
                    rel,
                    0,
                    "forbidden-path",
                    f"Tracked credential/key file '{name}' is forbidden.",
                )
            )
    return findings


def check_secrets(root: Path, tracked_files: list[str]) -> list[Finding]:
    findings: list[Finding] = []
    for rel in tracked_files:
        full_path = root / PurePosixPath(rel)
        if not full_path.is_file() or _is_binary_file(full_path):
            continue
        try:
            text = full_path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            findings.append(Finding(rel, 0, "secrets", f"Unreadable file: {exc}"))
            continue
        for line_no, line in enumerate(text.splitlines(), start=1):
            for label, pattern in SECRET_PATTERNS:
                for match in pattern.finditer(line):
                    captured = match.group(1) if match.lastindex else match.group(0)
                    if label != "private_key_block" and _is_placeholder(captured):
                        continue
                    findings.append(
                        Finding(
                            rel,
                            line_no,
                            "secrets",
                            f"Potential leaked credential ({label}).",
                        )
                    )
                    break
    return findings


def _strict_json_loads(text: str) -> Any:
    def reject_constant(token: str) -> Any:
        raise ValueError(f"Non-standard JSON constant: {token}")

    return json.loads(text, parse_constant=reject_constant)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _validate_box(
    box: Any,
    size_wh: tuple[int, int] | None,
    label: str,
    rel: str,
    findings: list[Finding],
) -> None:
    if not isinstance(box, list) or len(box) != 4 or not all(_is_number(v) for v in box):
        findings.append(
            Finding(rel, 0, "example-json", f"{label} must be a 4-number [x, y, w, h] list.")
        )
        return
    x, y, w, h = box
    if x < 0 or y < 0 or w <= 0 or h <= 0:
        findings.append(
            Finding(
                rel,
                0,
                "example-json",
                f"{label} must have x>=0, y>=0, w>0, h>0 (got {box}).",
            )
        )
        return
    if size_wh is not None:
        bw, bh = size_wh
        if x + w > bw or y + h > bh:
            findings.append(
                Finding(
                    rel,
                    0,
                    "example-json",
                    f"{label} {box} exceeds board size_wh {list(size_wh)}.",
                )
            )


def _validate_non_negative_numbers(
    obj: dict[str, Any], keys: tuple[str, ...], rel: str, prefix: str, findings: list[Finding]
) -> None:
    for key in keys:
        if key not in obj or obj[key] is None:
            continue
        value = obj[key]
        if not _is_number(value) or value < 0:
            findings.append(
                Finding(
                    rel,
                    0,
                    "example-json",
                    f"{prefix}{key} must be a non-negative finite number (got {value!r}).",
                )
            )


def _validate_non_negative_ints(
    obj: dict[str, Any], keys: tuple[str, ...], rel: str, prefix: str, findings: list[Finding]
) -> None:
    for key in keys:
        if key not in obj or obj[key] is None:
            continue
        value = obj[key]
        if not _is_int(value) or value < 0:
            findings.append(
                Finding(
                    rel,
                    0,
                    "example-json",
                    f"{prefix}{key} must be a non-negative integer (got {value!r}).",
                )
            )


def _validate_run_dict(data: dict[str, Any], rel: str, findings: list[Finding]) -> None:
    status = data.get("status")
    if not isinstance(status, str) or status not in VALID_STATUSES:
        findings.append(
            Finding(
                rel,
                0,
                "example-json",
                f"Invalid or missing 'status': {status!r}.",
            )
        )

    size_wh: tuple[int, int] | None = None
    if "size_wh" in data and data["size_wh"] is not None:
        raw_size = data["size_wh"]
        if (
            isinstance(raw_size, list)
            and len(raw_size) == 2
            and all(_is_int(v) and v > 0 for v in raw_size)
        ):
            size_wh = (raw_size[0], raw_size[1])
        else:
            findings.append(
                Finding(
                    rel,
                    0,
                    "example-json",
                    f"size_wh must be two positive integers (got {raw_size!r}).",
                )
            )

    _validate_non_negative_numbers(
        data, ("local_ms", "search_ms", "elapsed_ms", "ms"), rel, "", findings
    )
    _validate_non_negative_ints(data, ("proposals",), rel, "", findings)

    if "presence" in data and data["presence"] is not None:
        pres = data["presence"]
        if not _is_number(pres) or not (0.0 <= pres <= 1.0):
            findings.append(
                Finding(
                    rel,
                    0,
                    "example-json",
                    f"presence must be in [0, 1] (got {pres!r}).",
                )
            )

    if "box_xywh" in data:
        box = data["box_xywh"]
        if status == "found" and box is None:
            findings.append(
                Finding(rel, 0, "example-json", "status='found' requires non-null box_xywh.")
            )
        elif box is not None:
            _validate_box(box, size_wh, "box_xywh", rel, findings)
    elif status == "found":
        findings.append(
            Finding(rel, 0, "example-json", "status='found' requires box_xywh.")
        )

    if "center_xy" in data and data["center_xy"] is not None:
        center = data["center_xy"]
        if (
            not isinstance(center, list)
            or len(center) != 2
            or not all(_is_number(v) and v >= 0 for v in center)
        ):
            findings.append(
                Finding(
                    rel,
                    0,
                    "example-json",
                    f"center_xy must be two non-negative numbers (got {center!r}).",
                )
            )
        elif size_wh is not None and (center[0] > size_wh[0] or center[1] > size_wh[1]):
            findings.append(
                Finding(
                    rel,
                    0,
                    "example-json",
                    f"center_xy {center} exceeds board size_wh {list(size_wh)}.",
                )
            )

    if "candidates" in data:
        cands = data["candidates"]
        if not isinstance(cands, list):
            findings.append(Finding(rel, 0, "example-json", "candidates must be a list."))
        else:
            for idx, cand in enumerate(cands):
                if not isinstance(cand, dict):
                    findings.append(
                        Finding(rel, 0, "example-json", f"candidates[{idx}] must be an object.")
                    )
                    continue
                if "box_xywh" in cand and cand["box_xywh"] is not None:
                    _validate_box(
                        cand["box_xywh"], size_wh, f"candidates[{idx}].box_xywh", rel, findings
                    )

    if "calls" in data:
        calls = data["calls"]
        if not isinstance(calls, list):
            findings.append(Finding(rel, 0, "example-json", "calls must be a list."))
        else:
            for idx, call in enumerate(calls):
                if not isinstance(call, dict):
                    findings.append(
                        Finding(rel, 0, "example-json", f"calls[{idx}] must be an object.")
                    )
                    continue
                _validate_non_negative_numbers(
                    call, ("elapsed_ms",), rel, f"calls[{idx}].", findings
                )
                usage = call.get("usage")
                if usage is not None:
                    if not isinstance(usage, dict):
                        findings.append(
                            Finding(
                                rel,
                                0,
                                "example-json",
                                f"calls[{idx}].usage must be an object.",
                            )
                        )
                    else:
                        _validate_non_negative_ints(
                            usage,
                            ("input_tokens", "output_tokens", "total_tokens"),
                            rel,
                            f"calls[{idx}].usage.",
                            findings,
                        )

    if "metrics" in data and data["metrics"] is not None:
        metrics = data["metrics"]
        if not isinstance(metrics, dict):
            findings.append(Finding(rel, 0, "example-json", "metrics must be an object."))
        else:
            _validate_non_negative_ints(
                metrics,
                (
                    "requests",
                    "retries",
                    "upload_bytes",
                    "input_tokens",
                    "output_tokens",
                    "waves",
                ),
                rel,
                "metrics.",
                findings,
            )


def _validate_trials_list(data: list[Any], rel: str, findings: list[Finding]) -> None:
    if not data:
        findings.append(Finding(rel, 0, "example-json", "Trial list must not be empty."))
        return
    for idx, item in enumerate(data):
        if not isinstance(item, dict):
            findings.append(
                Finding(rel, 0, "example-json", f"Entry [{idx}] must be an object.")
            )
            continue
        prefix = f"[{idx}]."
        _validate_non_negative_numbers(
            item, ("ms", "elapsed_ms", "local_ms", "search_ms"), rel, prefix, findings
        )
        _validate_non_negative_ints(
            item,
            (
                "trial",
                "requests",
                "retries",
                "upload_bytes",
                "input_tokens",
                "output_tokens",
                "waves",
            ),
            rel,
            prefix,
            findings,
        )
        if "iou" in item and item["iou"] is not None:
            iou = item["iou"]
            if not _is_number(iou) or not (0.0 <= iou <= 1.0):
                findings.append(
                    Finding(
                        rel,
                        0,
                        "example-json",
                        f"{prefix}iou must be in [0, 1] (got {iou!r}).",
                    )
                )
        for box_key in ("box", "box_xywh"):
            if box_key in item and item[box_key] is not None:
                _validate_box(item[box_key], None, f"{prefix}{box_key}", rel, findings)


def check_example_json(root: Path, tracked_files: list[str]) -> list[Finding]:
    findings: list[Finding] = []
    for rel in tracked_files:
        parts = PurePosixPath(rel).parts
        if len(parts) < 2 or parts[0] != "example" or not rel.endswith(".json"):
            continue
        full_path = root / PurePosixPath(rel)
        if not full_path.is_file():
            findings.append(Finding(rel, 0, "example-json", "Tracked JSON file missing on disk."))
            continue
        try:
            data = _strict_json_loads(full_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            findings.append(Finding(rel, 0, "example-json", f"Invalid JSON: {exc}"))
            continue
        if isinstance(data, dict):
            _validate_run_dict(data, rel, findings)
        elif isinstance(data, list):
            _validate_trials_list(data, rel, findings)
        else:
            findings.append(
                Finding(
                    rel,
                    0,
                    "example-json",
                    "Top-level example JSON must be an object or array.",
                )
            )
    return findings


def check_openapi_json(root: Path, tracked_files: list[str]) -> list[Finding]:
    rel = "docs/jev/openapi.json"
    if rel not in tracked_files:
        return []
    full_path = root / PurePosixPath(rel)
    if not full_path.is_file():
        return [Finding(rel, 0, "openapi", "Tracked OpenAPI file missing on disk.")]
    try:
        data = _strict_json_loads(full_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return [Finding(rel, 0, "openapi", f"Invalid OpenAPI JSON: {exc}")]

    findings: list[Finding] = []
    if not isinstance(data, dict):
        return [Finding(rel, 0, "openapi", "OpenAPI document must be a JSON object.")]

    version = data.get("openapi")
    if not isinstance(version, str) or not version.startswith("3."):
        findings.append(
            Finding(rel, 0, "openapi", f"Expected OpenAPI 3.x version (got {version!r}).")
        )
    info = data.get("info")
    if not isinstance(info, dict) or not info.get("title") or not info.get("version"):
        findings.append(
            Finding(rel, 0, "openapi", "OpenAPI document requires info.title and info.version.")
        )
    paths = data.get("paths")
    if not isinstance(paths, dict) or "/v1/systemone" not in paths:
        findings.append(
            Finding(rel, 0, "openapi", "OpenAPI paths must define '/v1/systemone'.")
        )
    else:
        endpoint = paths["/v1/systemone"]
        if not isinstance(endpoint, dict) or "post" not in endpoint:
            findings.append(
                Finding(
                    rel,
                    0,
                    "openapi",
                    "OpenAPI '/v1/systemone' path must define a 'post' operation.",
                )
            )
    return findings


def _extract_link_target(raw_target: str) -> str:
    target = raw_target.strip()
    if target.startswith("<"):
        end = target.find(">")
        if end != -1:
            return target[1:end].strip()
    # Strip optional title (`path "title"` or `path 'title'`).
    parts = target.split(None, 1)
    return parts[0] if parts else ""


def check_markdown_links(
    root: Path, tracked_files: list[str], *, git_tracked: bool
) -> list[Finding]:
    findings: list[Finding] = []
    tracked_set = set(tracked_files)
    tracked_dirs: set[str] = set()
    for rel in tracked_files:
        parent = posixpath.dirname(rel)
        while parent:
            tracked_dirs.add(parent)
            parent = posixpath.dirname(parent)

    for rel in tracked_files:
        if not rel.lower().endswith(".md"):
            continue
        full_path = root / PurePosixPath(rel)
        if not full_path.is_file():
            continue
        try:
            lines = full_path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError as exc:
            findings.append(Finding(rel, 0, "markdown-link", f"Unreadable file: {exc}"))
            continue

        in_fence_char = ""
        in_fence_len = 0
        md_dir = posixpath.dirname(rel)

        for line_no, line in enumerate(lines, start=1):
            fence_match = FENCE_RE.match(line)
            if fence_match:
                marker = fence_match.group(1)
                if not in_fence_char:
                    in_fence_char = marker[0]
                    in_fence_len = len(marker)
                    continue
                if (
                    marker[0] == in_fence_char
                    and len(marker) >= in_fence_len
                    and not line[fence_match.end() :].strip()
                ):
                    in_fence_char = ""
                    in_fence_len = 0
                    continue
            if in_fence_char:
                continue

            scrubbed = INLINE_CODE_RE.sub("", line)
            raw_targets = [m.group(1) for m in MARKDOWN_IMAGE_RE.finditer(scrubbed)]
            without_images = MARKDOWN_IMAGE_RE.sub("IMG", scrubbed)
            raw_targets.extend(m.group(1) for m in MARKDOWN_LINK_RE.finditer(without_images))
            for raw_target in raw_targets:
                target = _extract_link_target(raw_target)
                if not target or target.startswith("#"):
                    continue
                if target.lower().startswith(EXTERNAL_SCHEMES):
                    continue

                path_part = target.split("#", 1)[0].split("?", 1)[0]
                if not path_part:
                    continue
                path_part = unquote(path_part)
                if path_part.startswith("/"):
                    normalized = posixpath.normpath(path_part.lstrip("/"))
                else:
                    joined = posixpath.join(md_dir, path_part) if md_dir else path_part
                    normalized = posixpath.normpath(joined)

                if normalized == ".." or normalized.startswith("../"):
                    findings.append(
                        Finding(
                            rel,
                            line_no,
                            "markdown-link",
                            f"Relative link escapes repository root: '{target}'.",
                        )
                    )
                    continue

                if normalized == ".":
                    continue

                target_full = root / PurePosixPath(normalized)
                in_manifest = normalized in tracked_set or normalized in tracked_dirs
                if not in_manifest or not target_full.exists():
                    kind = "Broken or untracked" if git_tracked else "Broken"
                    findings.append(
                        Finding(
                            rel,
                            line_no,
                            "markdown-link",
                            f"{kind} relative link: '{target}' -> '{normalized}'.",
                        )
                    )
                    continue
                try:
                    resolved = target_full.resolve()
                except OSError:
                    resolved = None
                if resolved is None or not resolved.is_relative_to(root):
                    findings.append(
                        Finding(
                            rel,
                            line_no,
                            "markdown-link",
                            f"Relative link resolves outside repository root: '{target}'.",
                        )
                    )
    return findings


def run_checks(root: Path) -> tuple[list[Finding], dict[str, int]]:
    root = root.resolve()
    tracked_files, git_tracked = list_tracked_files(root)
    findings: list[Finding] = []
    findings.extend(check_forbidden_paths(tracked_files))
    findings.extend(check_secrets(root, tracked_files))
    findings.extend(check_example_json(root, tracked_files))
    findings.extend(check_openapi_json(root, tracked_files))
    findings.extend(check_markdown_links(root, tracked_files, git_tracked=git_tracked))
    findings.sort()
    stats = {
        "files": len(tracked_files),
        "example_json": sum(
            1
            for f in tracked_files
            if len(PurePosixPath(f).parts) >= 2
            and PurePosixPath(f).parts[0] == "example"
            and f.endswith(".json")
        ),
        "markdown": sum(1 for f in tracked_files if f.lower().endswith(".md")),
    }
    return findings, stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Repository root directory to check.",
    )
    args = parser.parse_args(argv)
    if not args.root.is_dir():
        print(f"Error: root directory does not exist: {args.root}", file=sys.stderr)
        return 2

    findings, stats = run_checks(args.root)
    if findings:
        for finding in findings:
            print(finding.format(), file=sys.stderr)
        print(
            f"FAILED: {len(findings)} hygiene issue(s) across {stats['files']} files.",
            file=sys.stderr,
        )
        return 1

    print(
        f"OK: checked {stats['files']} files "
        f"({stats['example_json']} example JSON, {stats['markdown']} Markdown)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
