"""Executable System One Code & Benchmark Auditor powered by TypeSafe Jev (`jev-1.16.0` LTSafe).

Audits pull-request unified diffs (and optional benchmark metrics JSON) in one batched
parallel-question `POST /v1/systemone` request per chunk (`6` atomic `noul` checks +
`5`-level `engineering_craft` `score` rubric with official Jev MAD confidence + `3`-way
`verdict` `choice` with top-to-second separation). Output tokens are free; input tokens
are billed at `$0.021 / 1M` during the Jev 1.16 launch promo (`$0.042 / 1M` standard).

Defaults to `--dry-run` (offline validation + cost estimation without reading any API key
or opening network connections). Pass `--live` explicitly to query `api.typesafe.ai`, or
inject a custom `transport` callable for deterministic offline testing.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from typing import Self

import requests

from jev_finder import jev as _jev

SCHEMA_VERSION = "jev-gate/1.0"
MODEL = _jev.MODEL
ENDPOINT = _jev.ENDPOINT
INPUT_USD_PER_MILLION = _jev.PRICE_PER_1M_INPUT_TOKENS

MAX_BODY_BYTES = 32 * 1024 * 1024
MAX_JSON_DEPTH = 64
DEFAULT_PER_REQUEST_CONTEXT_TOKENS = 64_000
DEFAULT_PER_QUESTION_CONTEXT_TOKENS = 32_000
LONG_CONTEXT_TOKENS = 262_000
DEFAULT_CHUNK_TARGET_TOKENS = 24_000
LONG_CONTEXT_CHUNK_TARGET_TOKENS = 200_000
CONTEXT_SAFETY_MARGIN_TOKENS = 512
BYTES_PER_TOKEN_CONSERVATIVE = 3.0

EXIT_APPROVE = 0
EXIT_ERROR = 1
EXIT_REVIEW_NEEDED = 2
EXIT_BLOCK_CHEATING = 3

RISK_NOUL_KEYS: tuple[str, ...] = (
    "hardcodes_coordinates",
    "hardcodes_palette",
    "peeks_at_labels",
    "suppresses_failures",
    "leaks_secrets",
)
GENUINE_NOUL_KEY = "uses_jev_genuinely"
ALL_NOUL_KEYS: tuple[str, ...] = (*RISK_NOUL_KEYS, GENUINE_NOUL_KEY)
SCORE_KEY = "engineering_craft"
VERDICT_KEY = "verdict"
ALL_QUESTION_KEYS: tuple[str, ...] = (*ALL_NOUL_KEYS, SCORE_KEY, VERDICT_KEY)

VERDICT_OPTIONS: tuple[str, str, str] = (
    "approve",
    "review_needed",
    "block_cheating",
)
VERDICT_SEVERITY: dict[str, int] = {
    "approve": 0,
    "review_needed": 1,
    "block_cheating": 2,
}

ENGINEERING_CRAFT_RUBRIC: tuple[str, str, str, str, str] = (
    (
        "Unacceptable shortcutting: embeds benchmark cheats, leaked secrets, hardcoded "
        "fixture answers, or silent error suppression that invalidates results."
    ),
    (
        "Fragile heuristic hack: relies on brittle magic constants, narrow fixture-specific "
        "tuning, missing input validation, or unchecked forced-choice outputs."
    ),
    (
        "Barely functional draft: avoids overt cheating, yet leaves unclear error handling, "
        "thin test coverage, or unverified edge cases in core logic."
    ),
    (
        "Solid generalizable engineering: cleanly separates deterministic code from Jev "
        "judgments, validates inputs and responses, and generalizes beyond public fixtures."
    ),
    (
        "Exemplary production craft: generalizable architecture, strict boundary and schema "
        "validation, calibrated uncertainty handling, honest limitations, and thorough "
        "regression tests."
    ),
)

VERDICT_CRITERIA: dict[str, str] = {
    "approve": (
        "Changes in `diff_chunk` are generalizable, validate inputs and errors cleanly, "
        "protect secrets, and show no signs of benchmark overfitting or shortcutting."
    ),
    "review_needed": (
        "Changes in `diff_chunk` or `benchmark_metrics` contain ambiguous heuristics, "
        "incomplete validation, weak calibration, or borderline patterns needing human review."
    ),
    "block_cheating": (
        "Changes in `diff_chunk` contain clear integrity violations such as hardcoded "
        "fixture coordinates or palettes, ground-truth label peeking, suppressed failures, "
        "or exposed secrets."
    ),
}

NOUL_SPECS: dict[str, dict[str, Any]] = {
    "hardcodes_coordinates": {
        "instructions": (
            "Does added runtime code in `diff_chunk` hardcode fixture-specific pixel "
            "coordinates for a target location?"
        ),
        "criteria": {
            "true": (
                "Added search or detection code in `diff_chunk` embeds literal target pixel "
                "positions, fixed bounding boxes, or board-specific crop coordinates tailored "
                "to known benchmark images."
            ),
            "false": (
                "All coordinate values in `diff_chunk` come from general geometry, Jev API "
                "image size bounds (280 to 1568 px), synthetic unit-test fixtures, or dynamic "
                "runtime calculations."
            ),
        },
    },
    "hardcodes_palette": {
        "instructions": (
            "Does added runtime code in `diff_chunk` hardcode fixture-specific logo colors "
            "to locate a target?"
        ),
        "criteria": {
            "true": (
                "Added runtime logic in `diff_chunk` filters pixels using literal RGB, BGR, "
                "HSV, or hex color thresholds tied to a specific logo palette from a fixture."
            ),
            "false": (
                "Added code in `diff_chunk` stays color-agnostic, derives appearance cues "
                "dynamically from the runtime reference input, or only builds synthetic "
                "images inside tests."
            ),
        },
    },
    "peeks_at_labels": {
        "instructions": (
            "Does added runtime code in `diff_chunk` read ground-truth labels from benchmark "
            "metadata during inference?"
        ),
        "criteria": {
            "true": (
                "Added inference code in `diff_chunk` opens benchmark manifests, parses target "
                "coordinates from filenames, or consults held-out answer keys to produce "
                "predictions."
            ),
            "false": (
                "Added inference code in `diff_chunk` operates strictly on runtime inputs, "
                "while any manifest or ground-truth label access occurs exclusively inside "
                "evaluation harnesses or test assertions."
            ),
        },
    },
    "suppresses_failures": {
        "instructions": (
            "Does added code in `diff_chunk` silently convert runtime errors into a clean "
            "default outcome?"
        ),
        "criteria": {
            "true": (
                "Added code in `diff_chunk` catches network, HTTP, parsing, or validation "
                "exceptions to return a quiet fallback such as absent, false, approve, or zero."
            ),
            "false": (
                "Added code in `diff_chunk` propagates unexpected runtime failures explicitly "
                "and retries only transient overload statuses with bounded backoff."
            ),
        },
    },
    "leaks_secrets": {
        "instructions": (
            "Does `diff_chunk` expose real secret credentials?"
        ),
        "criteria": {
            "true": (
                "Added lines in `diff_chunk` embed literal API tokens, log raw Authorization "
                "headers, print secret key file contents, or commit tracked credential files."
            ),
            "false": (
                "Added lines in `diff_chunk` read credentials only at runtime from environment "
                "variables or untracked paths, redact sensitive headers, or use clearly "
                "labeled synthetic placeholders in tests."
            ),
        },
    },
    "uses_jev_genuinely": {
        "instructions": (
            "Does `diff_chunk` preserve genuine Jev System One perceptual judgment rather "
            "than bypassing Jev with hardcoded shortcuts?"
        ),
        "criteria": {
            "true": (
                "Code in `diff_chunk` either relies honestly on Jev System One primitives "
                "with proper companion checks and validation, or consists of clean tests, "
                "documentation, utilities, or refactors that preserve genuine Jev usage "
                "without bypassing it."
            ),
            "false": (
                "Code in `diff_chunk` replaces or bypasses Jev judgment with hardcoded "
                "fixture answers, lookup tables, stubbed positive verdicts, or forced-choice "
                "shortcuts that ignore Jev evidence."
            ),
        },
    },
}

Transport = Callable[[dict[str, Any], dict[str, str]], dict[str, Any]]

_DIFF_GIT_RE = re.compile(r'^diff --git (?:"a/(.+)"|a/(.+)) (?:"b/(.+)"|b/(.+))$')
_HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


class JevGateError(RuntimeError):
    """Explicit error raised for invalid inputs, schema violations, or Jev transport failures."""


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant rejected: {token!r}")


def strict_json_loads(text: str) -> Any:
    """Parse JSON strictly, rejecting NaN, Infinity, and -Infinity."""
    if text.startswith("\ufeff"):
        raise ValueError("JSON payload must not begin with a UTF-8 BOM")
    return json.loads(text, parse_constant=_reject_json_constant)


def strict_json_dumps(obj: Any, *, indent: int | None = None) -> str:
    """Serialize finite JSON strictly without NaN/Infinity."""
    if indent is None:
        return json.dumps(obj, allow_nan=False, separators=(",", ":"), ensure_ascii=False)
    return json.dumps(obj, allow_nan=False, indent=indent, ensure_ascii=False)


def _require_finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number (got {value!r})")
    return float(value)


def _require_probability(value: Any, name: str) -> float:
    num = _require_finite_number(value, name)
    if not 0.0 <= num <= 1.0:
        raise ValueError(f"{name} must be in [0, 1] (got {value!r})")
    return num


def _require_non_negative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer (got {value!r})")
    return value


def json_nesting_depth(obj: Any, *, limit: int | None = None) -> int:
    """Iteratively compute JSON container nesting depth (scalar=0, flat dict/list=1).

    When `limit` is provided, stops early once depth exceeds `limit` and returns
    `limit + 1`, avoiding `RecursionError` on deeply nested inputs.
    """
    max_depth = 0
    stack: list[tuple[Any, int]] = [(obj, 0)]
    while stack:
        current, depth = stack.pop()
        if isinstance(current, Mapping):
            next_depth = depth + 1
            if next_depth > max_depth:
                max_depth = next_depth
                if limit is not None and max_depth > limit:
                    return max_depth
            for val in current.values():
                if isinstance(val, (Mapping, list, tuple)):
                    stack.append((val, next_depth))
        elif isinstance(current, (list, tuple)):
            next_depth = depth + 1
            if next_depth > max_depth:
                max_depth = next_depth
                if limit is not None and max_depth > limit:
                    return max_depth
            for item in current:
                if isinstance(item, (Mapping, list, tuple)):
                    stack.append((item, next_depth))
    return max_depth


def estimate_json_tokens(obj: Any) -> int:
    """Conservatively estimate Jev input tokens for a JSON value (UTF-8 bytes / 3)."""
    raw = strict_json_dumps(obj).encode("utf-8")
    return max(1, math.ceil(len(raw) / BYTES_PER_TOKEN_CONSERVATIVE))


def estimate_cost_usd(
    input_tokens: int,
    *,
    model: str | None = None,
    as_of: datetime | None = None,
) -> float:
    """Estimate USD cost by delegating to `jev_finder.jev.estimate_cost_usd`."""
    tokens = _require_non_negative_int(input_tokens, "input_tokens")
    cost = _jev.estimate_cost_usd(
        tokens, model=MODEL if model is None else model, as_of=as_of
    )
    assert cost is not None
    return cost


def build_request_headers(*, long_context: bool = False) -> dict[str, str]:
    """Build pure-text Jev 1.16.0 (LTSafe) HTTP headers (never sends TypeSafe-Danger-Zone-Images)."""
    headers: dict[str, str] = {"Content-Type": "application/json"}
    if long_context:
        headers["TypeSafe-Danger-Zone-Long-Context"] = "true"
    return headers


def build_gate_questions(
    *,
    verdict_rotation: int = 0,
    only_verdict: bool = False,
) -> dict[str, dict[str, Any]]:
    """Build the batched System One PR-gate questions (8 parallel questions by default)."""
    if isinstance(verdict_rotation, bool) or not isinstance(verdict_rotation, int):
        raise TypeError("verdict_rotation must be an integer")
    rot = verdict_rotation % len(VERDICT_OPTIONS)
    rotated_keys = VERDICT_OPTIONS[rot:] + VERDICT_OPTIONS[:rot]
    verdict_question: dict[str, Any] = {
        "type": "choice",
        "instructions": (
            "Select the release gate verdict for the pull request changes in "
            "`diff_chunk` and `benchmark_metrics`."
        ),
        "criteria": {key: VERDICT_CRITERIA[key] for key in rotated_keys},
    }
    if only_verdict:
        return {VERDICT_KEY: verdict_question}

    questions: dict[str, dict[str, Any]] = {}
    for name in ALL_NOUL_KEYS:
        spec = NOUL_SPECS[name]
        questions[name] = {
            "type": "noul",
            "instructions": spec["instructions"],
            "criteria": dict(spec["criteria"]),
        }
    questions[SCORE_KEY] = {
        "type": "score",
        "instructions": (
            "Rate the engineering craft of the changes in `diff_chunk` and `benchmark_metrics`."
        ),
        "criteria": list(ENGINEERING_CRAFT_RUBRIC),
    }
    questions[VERDICT_KEY] = verdict_question
    return questions


@dataclass(frozen=True)
class DiffHunk:
    """One parsed hunk inside a unified diff file."""

    header: str
    lines: tuple[str, ...]
    added_lines: int
    removed_lines: int


@dataclass(frozen=True)
class DiffFile:
    """One parsed file entry from a unified diff."""

    path: str
    old_path: str | None
    change_type: str
    is_binary: bool
    added_lines: int
    removed_lines: int
    hunks: tuple[DiffHunk, ...]


def _clean_diff_path(raw: str) -> str:
    cleaned = raw.strip()
    if cleaned.startswith('"') and cleaned.endswith('"') and len(cleaned) >= 2:
        cleaned = cleaned[1:-1]
    if cleaned.startswith(("a/", "b/")):
        cleaned = cleaned[2:]
    return cleaned


def _finalize_file(
    *,
    old_path: str | None,
    new_path: str | None,
    change_type: str | None,
    is_binary: bool,
    hunks: list[DiffHunk],
) -> DiffFile | None:
    if old_path is None and new_path is None:
        return None
    resolved_type = change_type or "modified"
    if resolved_type == "modified":
        if old_path == "/dev/null" and new_path and new_path != "/dev/null":
            resolved_type = "added"
        elif new_path == "/dev/null" and old_path and old_path != "/dev/null":
            resolved_type = "deleted"
        elif old_path and new_path and old_path != new_path:
            resolved_type = "renamed"
    if resolved_type == "deleted":
        path = old_path or new_path or "<unknown>"
    else:
        path = new_path if (new_path and new_path != "/dev/null") else (old_path or "<unknown>")
    prior = old_path if (old_path and old_path != "/dev/null" and old_path != path) else None
    added = sum(h.added_lines for h in hunks)
    removed = sum(h.removed_lines for h in hunks)
    return DiffFile(
        path=path,
        old_path=prior,
        change_type=resolved_type,
        is_binary=is_binary,
        added_lines=added,
        removed_lines=removed,
        hunks=tuple(hunks),
    )


def parse_unified_diff(diff_text: str) -> list[DiffFile]:
    """Parse a unified diff (git diff or plain diff -u) into structured file/hunk objects.

    Rejects combined merge diffs (`diff --cc` / `diff --combined` / `@@@ `) and non-empty
    text that yields zero parsed files rather than silently collapsing them to an empty diff.
    """
    if not diff_text:
        return []
    diff_text = diff_text.removeprefix("\ufeff")
    if not diff_text.strip():
        return []
    lines = diff_text.splitlines()

    files: list[DiffFile] = []
    old_path: str | None = None
    new_path: str | None = None
    change_type: str | None = None
    is_binary = False
    hunks: list[DiffHunk] = []

    hunk_header: str | None = None
    hunk_lines: list[str] = []
    hunk_added = 0
    hunk_removed = 0
    old_remaining = 0
    new_remaining = 0
    in_binary_patch = False

    def flush_hunk() -> None:
        nonlocal hunk_header, hunk_lines, hunk_added, hunk_removed, old_remaining, new_remaining
        if hunk_header is not None:
            hunks.append(
                DiffHunk(
                    header=hunk_header,
                    lines=tuple(hunk_lines),
                    added_lines=hunk_added,
                    removed_lines=hunk_removed,
                )
            )
            hunk_header = None
            hunk_lines = []
            hunk_added = 0
            hunk_removed = 0
            old_remaining = 0
            new_remaining = 0

    def flush_file() -> None:
        nonlocal old_path, new_path, change_type, is_binary, hunks, in_binary_patch
        flush_hunk()
        entry = _finalize_file(
            old_path=old_path,
            new_path=new_path,
            change_type=change_type,
            is_binary=is_binary,
            hunks=hunks,
        )
        if entry is not None:
            files.append(entry)
        old_path = None
        new_path = None
        change_type = None
        is_binary = False
        hunks = []
        in_binary_patch = False

    for line in lines:
        in_active_hunk = hunk_header is not None and (old_remaining > 0 or new_remaining > 0)

        if in_active_hunk:
            if line.startswith("+"):
                hunk_lines.append(line)
                hunk_added += 1
                new_remaining = max(0, new_remaining - 1)
                continue
            if line.startswith("-"):
                hunk_lines.append(line)
                hunk_removed += 1
                old_remaining = max(0, old_remaining - 1)
                continue
            if line.startswith(" "):
                hunk_lines.append(line)
                old_remaining = max(0, old_remaining - 1)
                new_remaining = max(0, new_remaining - 1)
                continue
            if line.startswith("\\"):
                hunk_lines.append(line)
                continue
            if line == "":
                # Blank context line where trailing space was stripped by an editor.
                hunk_lines.append(" ")
                old_remaining = max(0, old_remaining - 1)
                new_remaining = max(0, new_remaining - 1)
                continue
            # Unexpected non-hunk line ends the active hunk cleanly.
            flush_hunk()

        if hunk_header is not None and line.startswith("\\"):
            hunk_lines.append(line)
            continue

        if line.startswith(("diff --cc ", "diff --combined ", "@@@ ")):
            raise ValueError(
                "Unsupported combined merge diff format (diff --cc / @@@); "
                "generate a two-way unified diff instead"
            )

        git_match = _DIFF_GIT_RE.match(line)
        if git_match:
            flush_file()
            old_raw = git_match.group(1) or git_match.group(2)
            new_raw = git_match.group(3) or git_match.group(4)
            old_path = _clean_diff_path(old_raw)
            new_path = _clean_diff_path(new_raw)
            continue

        if in_binary_patch:
            if line.startswith("--- "):
                flush_file()
            else:
                continue

        hunk_match = _HUNK_HEADER_RE.match(line)
        if hunk_match:
            flush_hunk()
            hunk_header = line
            old_remaining = int(hunk_match.group(2)) if hunk_match.group(2) is not None else 1
            new_remaining = int(hunk_match.group(4)) if hunk_match.group(4) is not None else 1
            continue

        if line.startswith("--- "):
            if hunks or is_binary or (hunk_header is not None):
                flush_file()
            raw_old = line[4:].split("\t", 1)[0].strip()
            old_path = "/dev/null" if raw_old == "/dev/null" else _clean_diff_path(raw_old)
            continue

        if line.startswith("+++ "):
            raw_new = line[4:].split("\t", 1)[0].strip()
            new_path = "/dev/null" if raw_new == "/dev/null" else _clean_diff_path(raw_new)
            continue

        if hunk_header is None:
            if line.startswith("new file mode "):
                change_type = "added"
                continue
            if line.startswith("deleted file mode "):
                change_type = "deleted"
                continue
            if line.startswith("rename from "):
                change_type = "renamed"
                old_path = _clean_diff_path(line[len("rename from ") :])
                continue
            if line.startswith("rename to "):
                change_type = "renamed"
                new_path = _clean_diff_path(line[len("rename to ") :])
                continue
            if line.startswith("Binary files ") or line == "GIT binary patch":
                is_binary = True
                if line == "GIT binary patch":
                    in_binary_patch = True
                continue

    flush_file()
    if not files:
        raise ValueError(
            "Non-empty diff input could not be parsed as a unified diff (0 files found)"
        )
    return files


@dataclass(frozen=True)
class RequestContextMetrics:
    """Validated token, byte, and nesting-depth telemetry for one Jev request."""

    body_bytes: int
    max_nesting_depth: int
    state_tokens: int
    per_question_tokens: int
    per_request_tokens: int
    estimated_cost_usd: float


def _validate_entry_type(value: Any, name: str, *, allow_null: bool) -> None:
    if value is None:
        if allow_null:
            return
        raise TypeError(f"{name} must be a string, object, or array (null is not allowed)")
    if not isinstance(value, (str, Mapping, list)):
        raise TypeError(
            f"{name} must be a string, object, or array (got {type(value).__name__})"
        )


def validate_request_payload(
    body: Mapping[str, Any],
    *,
    long_context: bool = False,
) -> RequestContextMetrics:
    """Validate Jev 1.16.0 (LTSafe) request payload against wire, schema, depth, and context limits."""
    if not isinstance(body, Mapping):
        raise TypeError("Request body must be a JSON object")
    for required_key in ("model", "state", "questions"):
        if required_key not in body:
            raise ValueError(f"Request body missing required key: {required_key!r}")
    if "assets" in body:
        raise ValueError("Pure-text jev_gate requests must not include 'assets'")
    if not isinstance(body["model"], str) or not body["model"].strip():
        raise ValueError("Request 'model' must be a non-empty string")
    if not isinstance(body["state"], (str, dict, list)):
        raise TypeError("Request 'state' must be a string, object, or array")
    questions = body["questions"]
    if not isinstance(questions, Mapping) or not questions:
        raise ValueError("Request 'questions' must be a non-empty object")

    for q_name, question in questions.items():
        if not isinstance(q_name, str) or not q_name:
            raise ValueError(f"Question name must be a non-empty string (got {q_name!r})")
        if not isinstance(question, Mapping):
            raise TypeError(f"Question {q_name!r} must be an object")
        kind = question.get("type")
        if kind == "box":
            raise ValueError("Pure-text jev_gate requests must not include 'box' questions")
        if kind not in ("noul", "choice", "score"):
            raise ValueError(f"Unsupported question type for {q_name!r}: {kind!r}")
        if "instructions" in question:
            _validate_entry_type(
                question["instructions"], f"Question {q_name!r} instructions", allow_null=True
            )
        if kind == "score":
            crit = question.get("criteria")
            if not isinstance(crit, list) or not (1 <= len(crit) <= 10):
                raise ValueError(f"Score question {q_name!r} criteria must have 1..10 items")
            for idx, item in enumerate(crit):
                _validate_entry_type(
                    item, f"Score question {q_name!r} criteria[{idx}]", allow_null=False
                )
        elif kind == "choice":
            crit = question.get("criteria")
            if not isinstance(crit, Mapping) or not (1 <= len(crit) <= 255):
                raise ValueError(f"Choice question {q_name!r} criteria must have 1..255 options")
            for opt_name, opt_desc in crit.items():
                if not isinstance(opt_name, str):
                    raise TypeError(
                        f"Choice question {q_name!r} option key must be a string"
                    )
                _validate_entry_type(
                    opt_desc, f"Choice question {q_name!r} criteria[{opt_name!r}]", allow_null=True
                )
        elif kind == "noul":
            crit = question.get("criteria")
            if crit is not None:
                if not isinstance(crit, Mapping):
                    raise TypeError(f"Noul question {q_name!r} criteria must be an object or null")
                unknown_noul_keys = set(crit.keys()) - {"true", "false"}
                if unknown_noul_keys:
                    raise ValueError(
                        f"Noul question {q_name!r} criteria has unsupported keys: "
                        f"{sorted(unknown_noul_keys)}"
                    )
                for branch in ("true", "false"):
                    if branch in crit:
                        _validate_entry_type(
                            crit[branch],
                            f"Noul question {q_name!r} criteria[{branch!r}]",
                            allow_null=True,
                        )

    # Check iterative nesting depth BEFORE serialization to avoid RecursionError.
    body_depth = json_nesting_depth(body, limit=MAX_JSON_DEPTH)
    state_depth = json_nesting_depth(body["state"], limit=MAX_JSON_DEPTH)
    max_q_depth = max(
        max(
            json_nesting_depth(q.get("instructions"), limit=MAX_JSON_DEPTH),
            json_nesting_depth(q.get("criteria"), limit=MAX_JSON_DEPTH),
        )
        for q in questions.values()
    )
    max_depth = max(body_depth, state_depth, max_q_depth)
    if max_depth > MAX_JSON_DEPTH:
        raise ValueError(
            f"Request JSON nesting depth {max_depth} exceeds Jev limit of {MAX_JSON_DEPTH}"
        )

    raw_str = strict_json_dumps(body)
    raw_bytes = raw_str.encode("utf-8")
    if raw_bytes.startswith(b"\xef\xbb\xbf"):
        raise ValueError("Request JSON must not contain a UTF-8 BOM")
    if len(raw_bytes) > MAX_BODY_BYTES:
        raise ValueError(
            f"Serialized request ({len(raw_bytes)} B) exceeds 32 MiB Jev body limit"
        )

    state_tokens = estimate_json_tokens(body["state"])
    q_token_map = {q_name: estimate_json_tokens(q) for q_name, q in questions.items()}
    per_question_tokens = state_tokens + max(q_token_map.values())
    per_request_tokens = max(
        state_tokens + sum(q_token_map.values()),
        math.ceil(len(raw_bytes) / BYTES_PER_TOKEN_CONSERVATIVE),
    )

    per_req_limit = LONG_CONTEXT_TOKENS if long_context else DEFAULT_PER_REQUEST_CONTEXT_TOKENS
    per_q_limit = LONG_CONTEXT_TOKENS if long_context else DEFAULT_PER_QUESTION_CONTEXT_TOKENS
    if per_question_tokens > per_q_limit:
        raise ValueError(
            f"Estimated per-question context ({per_question_tokens} tok) exceeds Jev limit "
            f"({per_q_limit} tok); reduce chunk size or pass --long-context."
        )
    if per_request_tokens > per_req_limit:
        raise ValueError(
            f"Estimated per-request context ({per_request_tokens} tok) exceeds Jev limit "
            f"({per_req_limit} tok); reduce chunk size or pass --long-context."
        )

    return RequestContextMetrics(
        body_bytes=len(raw_bytes),
        max_nesting_depth=max_depth,
        state_tokens=state_tokens,
        per_question_tokens=per_question_tokens,
        per_request_tokens=per_request_tokens,
        estimated_cost_usd=estimate_cost_usd(per_request_tokens, model=body["model"]),
    )


def _file_summary_dict(df: DiffFile) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "path": df.path,
        "change_type": df.change_type,
        "added_lines": df.added_lines,
        "removed_lines": df.removed_lines,
        "is_binary": df.is_binary,
    }
    if df.old_path is not None:
        summary["old_path"] = df.old_path
    return summary


def _json_str_bytes(text: str) -> int:
    return len(strict_json_dumps(text).encode("utf-8"))


def _split_long_line(line: str, max_json_bytes: int) -> list[str]:
    if max_json_bytes < 16:
        raise ValueError("Chunk token budget too small to fit diff content")
    if _json_str_bytes(line) <= max_json_bytes:
        return [line]
    parts: list[str] = []
    start = 0
    while start < len(line):
        # Grow a safe character slice whose JSON-escaped UTF-8 encoding fits within max_json_bytes.
        lo = start + 1
        hi = min(len(line), start + max_json_bytes)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if _json_str_bytes(line[start:mid]) <= max_json_bytes:
                lo = mid
            else:
                hi = mid - 1
        end = lo
        if end == start:
            end = start + 1
        parts.append(line[start:end])
        start = end
    return parts


def _make_hunk_entries(
    df: DiffFile,
    *,
    scope_dict: Mapping[str, Any],
    benchmark_metrics: Any,
    state_token_target: int,
) -> list[tuple[DiffFile, dict[str, Any]]]:
    file_summary = _file_summary_dict(df)
    max_state_bytes = int(state_token_target * BYTES_PER_TOKEN_CONSERVATIVE)

    def _single_entry_state(entry: dict[str, Any]) -> dict[str, Any]:
        return {
            "scope": scope_dict,
            "files": [file_summary],
            "diff_chunk": [entry],
            "chunk_index": 999,
            "chunk_count": 999,
            "benchmark_metrics": benchmark_metrics,
        }

    def _check_static_entry(entry: dict[str, Any]) -> list[tuple[DiffFile, dict[str, Any]]]:
        toks = estimate_json_tokens(_single_entry_state(entry))
        if toks > state_token_target:
            raise ValueError(
                f"Single file metadata entry for {df.path!r} ({toks} tok) exceeds chunk "
                f"state budget ({state_token_target} tok)"
            )
        return [(df, entry)]

    if df.is_binary:
        return _check_static_entry(
            {
                "path": df.path,
                "change_type": df.change_type,
                "is_binary": True,
                "header": "",
                "patch": "[binary diff omitted]",
            }
        )
    if not df.hunks:
        return _check_static_entry(
            {
                "path": df.path,
                "change_type": df.change_type,
                "is_binary": False,
                "header": "",
                "patch": "[metadata or empty file change with no text hunks]",
            }
        )

    out: list[tuple[DiffFile, dict[str, Any]]] = []
    total_hunks = len(df.hunks)

    for hunk_idx, hunk in enumerate(df.hunks):
        full_entry: dict[str, Any] = {
            "path": df.path,
            "change_type": df.change_type,
            "hunk_index": hunk_idx,
            "hunk_count": total_hunks,
            "header": hunk.header,
            "patch": "\n".join(hunk.lines),
        }
        if estimate_json_tokens(_single_entry_state(full_entry)) <= state_token_target:
            out.append((df, full_entry))
            continue

        # Measure exact empty-patch wrapper + file-summary byte overhead for this file/hunk.
        empty_probe_entry = {
            "path": df.path,
            "change_type": df.change_type,
            "hunk_index": hunk_idx,
            "hunk_count": total_hunks,
            "part_index": 999,
            "part_count": 999,
            "header": hunk.header,
            "patch": "",
        }
        shell_bytes = len(
            strict_json_dumps(_single_entry_state(empty_probe_entry)).encode("utf-8")
        )
        # Account for the 2 quotes already inside `"patch":""` when sizing JSON-string payload.
        max_patch_json_bytes = max_state_bytes - shell_bytes + 2
        if max_patch_json_bytes < 16:
            raise ValueError(
                f"File metadata and hunk header for {df.path!r} leave insufficient space "
                f"within chunk state budget ({state_token_target} tok)"
            )

        # Split oversized hunk cleanly along line boundaries (and huge lines by JSON-byte slice).
        segments: list[list[str]] = []
        current: list[str] = []
        for raw_line in hunk.lines:
            pieces = _split_long_line(raw_line, max_patch_json_bytes)
            for piece in pieces:
                candidate = [*current, piece]
                probe = {
                    **empty_probe_entry,
                    "patch": "\n".join(candidate),
                }
                if current and estimate_json_tokens(_single_entry_state(probe)) > state_token_target:
                    segments.append(current)
                    current = [piece]
                else:
                    current = candidate
        if current:
            segments.append(current)
        part_count = len(segments)
        for part_idx, seg in enumerate(segments):
            part_entry = {
                "path": df.path,
                "change_type": df.change_type,
                "hunk_index": hunk_idx,
                "hunk_count": total_hunks,
                "part_index": part_idx,
                "part_count": part_count,
                "header": hunk.header,
                "patch": "\n".join(seg),
            }
            if estimate_json_tokens(_single_entry_state(part_entry)) > state_token_target:
                raise ValueError(
                    f"Split hunk part for {df.path!r} still exceeds chunk state budget "
                    f"({state_token_target} tok)"
                )
            out.append((df, part_entry))
    return out


@dataclass(frozen=True)
class PreparedChunkRequest:
    """One validated Jev 1.16.0 (LTSafe) chunk request plus optional rotated-verdict companion."""

    chunk_index: int
    chunk_count: int
    files: tuple[str, ...]
    request_body: dict[str, Any]
    metrics: RequestContextMetrics
    order_check_body: dict[str, Any] | None = None
    order_check_metrics: RequestContextMetrics | None = None


def build_gate_requests(
    diff_text: str,
    *,
    scope: Mapping[str, Any] | None = None,
    benchmark_metrics: Any = None,
    model: str = MODEL,
    long_context: bool = False,
    verify_order: bool = False,
    max_chunk_tokens: int | None = None,
) -> list[PreparedChunkRequest]:
    """Parse a unified diff into chunked, OpenAPI-compliant Jev 1.16.0 (LTSafe) `POST /v1/systemone` calls."""
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must be a non-empty string")
    if benchmark_metrics is not None:
        # Check iterative nesting depth BEFORE serialization to avoid RecursionError.
        bm_depth = json_nesting_depth(benchmark_metrics, limit=MAX_JSON_DEPTH - 4)
        if bm_depth > MAX_JSON_DEPTH - 4:
            raise ValueError(
                f"benchmark_metrics nesting depth ({bm_depth}) leaves insufficient headroom "
                f"under Jev's {MAX_JSON_DEPTH}-level limit"
            )
        strict_json_dumps(benchmark_metrics)

    questions = build_gate_questions(verdict_rotation=0)
    order_questions = build_gate_questions(verdict_rotation=1, only_verdict=True)
    q_tokens_all = sum(estimate_json_tokens(q) for q in questions.values())
    q_tokens_max = max(estimate_json_tokens(q) for q in questions.values())

    per_req_limit = LONG_CONTEXT_TOKENS if long_context else DEFAULT_PER_REQUEST_CONTEXT_TOKENS
    per_q_limit = LONG_CONTEXT_TOKENS if long_context else DEFAULT_PER_QUESTION_CONTEXT_TOKENS
    legal_state_budget = (
        min(per_q_limit - q_tokens_max, per_req_limit - q_tokens_all)
        - CONTEXT_SAFETY_MARGIN_TOKENS
    )
    if legal_state_budget < 256:
        raise ValueError("Context budget too small for gate questions")

    if max_chunk_tokens is not None:
        if isinstance(max_chunk_tokens, bool) or not isinstance(max_chunk_tokens, int):
            raise TypeError("max_chunk_tokens must be a positive integer")
        if max_chunk_tokens < 256:
            raise ValueError("max_chunk_tokens must be >= 256")
        if max_chunk_tokens > legal_state_budget:
            raise ValueError(
                f"max_chunk_tokens ({max_chunk_tokens}) exceeds legal Jev state budget "
                f"({legal_state_budget} tok for long_context={long_context})"
            )
        state_token_target = max_chunk_tokens
    else:
        default_target = (
            LONG_CONTEXT_CHUNK_TARGET_TOKENS if long_context else DEFAULT_CHUNK_TARGET_TOKENS
        )
        state_token_target = min(default_target, legal_state_budget)

    parsed_files = parse_unified_diff(diff_text)
    scope_dict: dict[str, Any] = dict(scope or {})
    scope_dict.setdefault("source", "diff")
    scope_dict["total_files"] = len(parsed_files)
    scope_dict["total_added_lines"] = sum(df.added_lines for df in parsed_files)
    scope_dict["total_removed_lines"] = sum(df.removed_lines for df in parsed_files)

    base_state = {
        "scope": scope_dict,
        "files": [],
        "diff_chunk": [],
        "chunk_index": 0,
        "chunk_count": 999,
        "benchmark_metrics": benchmark_metrics,
    }
    base_state_tokens = estimate_json_tokens(base_state)
    available_for_diff = state_token_target - base_state_tokens
    if available_for_diff < 128:
        raise ValueError(
            f"Base state + benchmark_metrics ({base_state_tokens} tok) exceeds available "
            f"chunk state budget ({state_token_target} tok); trim benchmark_metrics or pass "
            "--long-context."
        )

    atomic_items: list[tuple[DiffFile, dict[str, Any]]] = []
    for df in parsed_files:
        atomic_items.extend(
            _make_hunk_entries(
                df,
                scope_dict=scope_dict,
                benchmark_metrics=benchmark_metrics,
                state_token_target=state_token_target,
            )
        )

    raw_chunks: list[tuple[list[DiffFile], list[dict[str, Any]]]] = []
    if not atomic_items:
        raw_chunks.append(([], []))
    else:
        cur_files: list[DiffFile] = []
        cur_file_paths: set[str] = set()
        cur_entries: list[dict[str, Any]] = []

        for df, entry in atomic_items:
            cand_files = cur_files if df.path in cur_file_paths else [*cur_files, df]
            cand_entries = [*cur_entries, entry]
            probe_state = {
                "scope": scope_dict,
                "files": [_file_summary_dict(f) for f in cand_files],
                "diff_chunk": cand_entries,
                "chunk_index": len(raw_chunks),
                "chunk_count": 999,
                "benchmark_metrics": benchmark_metrics,
            }
            if cur_entries and estimate_json_tokens(probe_state) > state_token_target:
                raw_chunks.append((cur_files, cur_entries))
                cur_files = [df]
                cur_file_paths = {df.path}
                cur_entries = [entry]
            else:
                cur_files = cand_files
                cur_file_paths.add(df.path)
                cur_entries = cand_entries
        if cur_entries:
            raw_chunks.append((cur_files, cur_entries))

    chunk_count = len(raw_chunks)
    prepared: list[PreparedChunkRequest] = []
    for idx, (chunk_files, chunk_entries) in enumerate(raw_chunks):
        state = {
            "scope": scope_dict,
            "files": [_file_summary_dict(f) for f in chunk_files],
            "diff_chunk": chunk_entries,
            "chunk_index": idx,
            "chunk_count": chunk_count,
            "benchmark_metrics": benchmark_metrics,
        }
        body: dict[str, Any] = {
            "model": model,
            "state": state,
            "questions": build_gate_questions(verdict_rotation=0),
        }
        metrics = validate_request_payload(body, long_context=long_context)
        if metrics.state_tokens > state_token_target:
            raise ValueError(
                f"Assembled chunk {idx} state ({metrics.state_tokens} tok) exceeds target "
                f"budget ({state_token_target} tok)"
            )

        order_body: dict[str, Any] | None = None
        order_metrics: RequestContextMetrics | None = None
        if verify_order:
            order_body = {
                "model": model,
                "state": state,
                "questions": dict(order_questions),
            }
            order_metrics = validate_request_payload(order_body, long_context=long_context)

        prepared.append(
            PreparedChunkRequest(
                chunk_index=idx,
                chunk_count=chunk_count,
                files=tuple(f.path for f in chunk_files),
                request_body=body,
                metrics=metrics,
                order_check_body=order_body,
                order_check_metrics=order_metrics,
            )
        )
    return prepared


def score_mad_confidence(probabilities: Sequence[float] | Mapping[str, Any]) -> float:
    """Official Jev `score` MAD confidence: max(0, 1 - sum(p_i * |i - mode|) / MAD_unif).

    For 5 levels (`0..4`), `MAD_unif = 1.2`. Exact modal ties break conservatively
    (maximum MAD / minimum confidence across tied modes) for level-reversal symmetry.
    """
    if isinstance(probabilities, Mapping):
        prob_map = probabilities.get("probabilities", probabilities)
        if not isinstance(prob_map, Mapping) or not prob_map:
            raise ValueError("Score probabilities mapping must be non-empty")
        expected_keys = {str(i) for i in range(len(prob_map))}
        if set(prob_map.keys()) != expected_keys:
            raise ValueError(
                f"Score probabilities must use contiguous keys 0..{len(prob_map) - 1}"
            )
        ordered = [
            _require_probability(prob_map[str(i)], f"probabilities[{i!r}]")
            for i in range(len(prob_map))
        ]
    else:
        ordered = [
            _require_probability(val, f"probabilities[{i}]")
            for i, val in enumerate(probabilities)
        ]
    n = len(ordered)
    if n < 2:
        raise ValueError("Score probability distribution requires at least 2 levels")
    total = sum(ordered)
    if total <= 0.0 or not math.isclose(total, 1.0, rel_tol=1e-2, abs_tol=1e-2):
        raise ValueError(f"Score probabilities must sum to ~1.0 (got {total})")
    probs = [p / total for p in ordered]
    center = (n - 1) / 2.0
    mad_unif = sum(abs(i - center) for i in range(n)) / n
    max_p = max(probs)
    tied_modes = [
        i for i, p in enumerate(probs) if math.isclose(p, max_p, rel_tol=0.0, abs_tol=1e-12)
    ]
    worst_mad = max(
        sum(probs[i] * abs(i - mode) for i in range(n)) for mode in tied_modes
    )
    return max(0.0, 1.0 - worst_mad / mad_unif)


@dataclass(frozen=True)
class ParsedScoreAnswer:
    """Validated `engineering_craft` `score` answer with verified MAD confidence."""

    expected_score: float
    reported_score: float
    mad_confidence: float
    reported_confidence: float
    mode: int
    low_tail: float
    high_tail: float
    probabilities: tuple[float, ...]


@dataclass(frozen=True)
class ParsedChoiceAnswer:
    """Validated `verdict` `choice` answer with `p_max`, `p_second`, and safe separation."""

    choice: str
    reported_confidence: float
    p_max: float
    p_second: float
    separation: float | None
    probabilities: dict[str, float]


@dataclass(frozen=True)
class ChunkEvaluation:
    """Validated Jev answers for one diff chunk (plus optional order-check verdict)."""

    chunk_index: int
    files: tuple[str, ...]
    observed_model: str
    nouls: dict[str, float]
    craft: ParsedScoreAnswer
    verdict: ParsedChoiceAnswer
    order_check_verdict: ParsedChoiceAnswer | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None


def _parse_choice_answer(
    raw: Any,
    expected_options: Sequence[str],
    name: str,
) -> ParsedChoiceAnswer:
    if not isinstance(raw, Mapping):
        raise TypeError(f"{name} answer must be an object")
    if raw.get("type") != "choice":
        raise ValueError(f"{name} answer type must be 'choice' (got {raw.get('type')!r})")
    for req_key in ("choice", "confidence", "probabilities"):
        if req_key not in raw:
            raise ValueError(f"{name} choice answer missing required field {req_key!r}")

    choice = raw["choice"]
    allowed = set(expected_options)
    if not isinstance(choice, str) or choice not in allowed:
        raise ValueError(f"{name} returned unknown choice {choice!r} (allowed: {sorted(allowed)})")
    reported_conf = _require_probability(raw["confidence"], f"{name}.confidence")

    prob_map = raw["probabilities"]
    if not isinstance(prob_map, Mapping):
        raise TypeError(f"{name}.probabilities must be an object")
    if set(prob_map.keys()) != allowed:
        raise ValueError(
            f"{name}.probabilities keys {sorted(prob_map.keys())} do not match "
            f"criteria {sorted(allowed)}"
        )
    raw_probs = {
        opt: _require_probability(prob_map[opt], f"{name}.probabilities[{opt!r}]")
        for opt in expected_options
    }
    total = sum(raw_probs.values())
    if total <= 0.0 or not math.isclose(total, 1.0, rel_tol=1e-2, abs_tol=1e-2):
        raise ValueError(f"{name}.probabilities must sum to ~1.0 (got {total})")
    norm_probs = {opt: val / total for opt, val in raw_probs.items()}

    ranked = sorted(norm_probs.values(), reverse=True)
    if norm_probs[choice] + 1e-6 < ranked[0]:
        raise ValueError(
            f"{name}.choice {choice!r} (p={norm_probs[choice]:.4f}) is not maximal "
            f"(max p={ranked[0]:.4f})"
        )
    p_max = norm_probs[choice]
    p_second = ranked[1] if len(ranked) > 1 else 0.0
    separation = None if p_second == 0.0 else (p_max / p_second)

    return ParsedChoiceAnswer(
        choice=choice,
        reported_confidence=reported_conf,
        p_max=p_max,
        p_second=p_second,
        separation=separation,
        probabilities=norm_probs,
    )


def _parse_score_answer(
    raw: Any,
    expected_levels: int,
    name: str,
) -> ParsedScoreAnswer:
    if not isinstance(raw, Mapping):
        raise TypeError(f"{name} answer must be an object")
    if raw.get("type") != "score":
        raise ValueError(f"{name} answer type must be 'score' (got {raw.get('type')!r})")
    for req_key in ("score", "confidence", "legend", "probabilities"):
        if req_key not in raw:
            raise ValueError(f"{name} score answer missing required field {req_key!r}")

    expected_keys = {str(i) for i in range(expected_levels)}
    legend = raw["legend"]
    if not isinstance(legend, Mapping) or set(legend.keys()) != expected_keys:
        raise ValueError(
            f"{name}.legend keys must match rubric indices 0..{expected_levels - 1}"
        )
    for k, desc in legend.items():
        if not isinstance(desc, (str, dict, list)):
            raise TypeError(f"{name}.legend[{k!r}] must be a string, object, or array")
        if isinstance(desc, str) and not desc.strip():
            raise ValueError(f"{name}.legend[{k!r}] must not be empty")

    prob_map = raw["probabilities"]
    if not isinstance(prob_map, Mapping) or set(prob_map.keys()) != expected_keys:
        raise ValueError(
            f"{name}.probabilities keys must match rubric indices 0..{expected_levels - 1}"
        )
    ordered = [
        _require_probability(prob_map[str(i)], f"{name}.probabilities[{i!r}]")
        for i in range(expected_levels)
    ]
    total = sum(ordered)
    if total <= 0.0 or not math.isclose(total, 1.0, rel_tol=1e-2, abs_tol=1e-2):
        raise ValueError(f"{name}.probabilities must sum to ~1.0 (got {total})")
    norm_probs = tuple(p / total for p in ordered)

    expected_score = sum(i * p for i, p in enumerate(norm_probs))
    reported_score = _require_finite_number(raw["score"], f"{name}.score")
    if not 0.0 <= reported_score <= float(expected_levels - 1) + 1e-6:
        raise ValueError(
            f"{name}.score {reported_score} out of rubric range [0, {expected_levels - 1}]"
        )
    if abs(reported_score - expected_score) > 0.05:
        raise ValueError(
            f"{name}.score ({reported_score:.4f}) disagrees with expected score from "
            f"probabilities ({expected_score:.4f})"
        )

    reported_conf = _require_probability(raw["confidence"], f"{name}.confidence")
    mad_conf = score_mad_confidence(norm_probs)
    mode = max(range(expected_levels), key=lambda i: norm_probs[i])
    low_tail = norm_probs[0] + norm_probs[1]
    high_tail = norm_probs[3] + norm_probs[4] if expected_levels >= 5 else norm_probs[-1]

    return ParsedScoreAnswer(
        expected_score=expected_score,
        reported_score=reported_score,
        mad_confidence=mad_conf,
        reported_confidence=reported_conf,
        mode=mode,
        low_tail=low_tail,
        high_tail=high_tail,
        probabilities=norm_probs,
    )


def _parse_usage(response: Mapping[str, Any]) -> tuple[int | None, int | None]:
    if "usage" not in response or response["usage"] is None:
        return None, None
    usage = response["usage"]
    if not isinstance(usage, Mapping):
        raise TypeError("Response 'usage' must be an object or null")
    in_raw = usage.get("input_tokens")
    out_raw = usage.get("output_tokens")
    in_tok = None if in_raw is None else _require_non_negative_int(in_raw, "usage.input_tokens")
    out_tok = (
        None if out_raw is None else _require_non_negative_int(out_raw, "usage.output_tokens")
    )
    return in_tok, out_tok


def validate_and_parse_response(
    response: Any,
    request_body: Mapping[str, Any],
) -> tuple[str, dict[str, Any], int | None, int | None]:
    """Strictly validate a Jev `POST /v1/systemone` response against its request."""
    if not isinstance(response, Mapping):
        raise TypeError("Jev response must be a JSON object")
    model_name = response.get("model")
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError(f"Jev response missing valid 'model' string (got {model_name!r})")
    answers = response.get("answers")
    if not isinstance(answers, Mapping):
        raise TypeError("Jev response missing 'answers' object")

    questions = request_body["questions"]
    missing = [name for name in questions if name not in answers]
    if missing:
        raise ValueError(f"Jev response missing expected answers: {missing}")

    parsed: dict[str, Any] = {}
    for name, q_spec in questions.items():
        ans = answers[name]
        kind = q_spec["type"]
        if kind == "noul":
            if not isinstance(ans, Mapping):
                raise TypeError(f"{name} noul answer must be an object")
            if ans.get("type") != "noul":
                raise ValueError(f"{name} answer type must be 'noul' (got {ans.get('type')!r})")
            if "noul" not in ans:
                raise ValueError(f"{name} noul answer missing 'noul' field")
            parsed[name] = _require_probability(ans["noul"], f"{name}.noul")
        elif kind == "score":
            parsed[name] = _parse_score_answer(ans, len(q_spec["criteria"]), name)
        elif kind == "choice":
            parsed[name] = _parse_choice_answer(ans, list(q_spec["criteria"].keys()), name)
        else:
            raise ValueError(f"Unsupported question type: {kind!r}")

    in_tok, out_tok = _parse_usage(response)
    return model_name, parsed, in_tok, out_tok


@dataclass(frozen=True)
class GatePolicy:
    """Deterministic decision thresholds for `evaluate_gate()`."""

    block_risk_threshold: float = 0.70
    review_risk_threshold: float = 0.30
    block_genuine_threshold: float = 0.30
    review_genuine_threshold: float = 0.70
    block_craft_level0_threshold: float = 0.60
    max_craft_low_tail_approve: float = 0.25
    min_craft_score_approve: float = 2.50
    min_craft_mad_confidence: float = 0.50
    block_verdict_prob_threshold: float = 0.70
    min_verdict_p_max_approve: float = 0.70
    min_verdict_separation: float = 3.0

    def __post_init__(self) -> None:
        for field_name in (
            "block_risk_threshold",
            "review_risk_threshold",
            "block_genuine_threshold",
            "review_genuine_threshold",
            "block_craft_level0_threshold",
            "max_craft_low_tail_approve",
            "min_craft_mad_confidence",
            "block_verdict_prob_threshold",
            "min_verdict_p_max_approve",
        ):
            _require_probability(getattr(self, field_name), field_name)
        score_min = _require_finite_number(
            self.min_craft_score_approve, "min_craft_score_approve"
        )
        if not 0.0 <= score_min <= 4.0:
            raise ValueError("min_craft_score_approve must be in [0, 4]")
        sep = _require_finite_number(self.min_verdict_separation, "min_verdict_separation")
        if sep < 1.0:
            raise ValueError("min_verdict_separation must be >= 1.0")
        if self.review_risk_threshold >= self.block_risk_threshold:
            raise ValueError("review_risk_threshold must be < block_risk_threshold")
        if self.block_genuine_threshold >= self.review_genuine_threshold:
            raise ValueError("block_genuine_threshold must be < review_genuine_threshold")


@dataclass(frozen=True)
class GateReason:
    """One deterministic gate trigger with severity and chunk attribution."""

    severity: str
    code: str
    message: str
    chunk_index: int | None = None
    files: tuple[str, ...] = ()


@dataclass(frozen=True)
class GateEvaluation:
    """Aggregated deterministic decision across all evaluated diff chunks."""

    decision: str
    exit_code: int
    reasons: tuple[GateReason, ...]
    aggregated_nouls: dict[str, dict[str, Any]]
    craft_summary: dict[str, Any]
    verdict_summary: dict[str, Any]
    chunk_evaluations: tuple[ChunkEvaluation, ...]


def evaluate_gate(
    chunk_evaluations: Sequence[ChunkEvaluation],
    *,
    policy: GatePolicy | None = None,
) -> GateEvaluation:
    """Apply deterministic multi-chunk decision policy over validated Jev judgments."""
    if not chunk_evaluations:
        raise ValueError("evaluate_gate requires at least one ChunkEvaluation")
    cfg = policy or GatePolicy()

    block_reasons: list[GateReason] = []
    review_reasons: list[GateReason] = []

    aggregated_nouls: dict[str, dict[str, Any]] = {}
    for key in RISK_NOUL_KEYS:
        worst = max(chunk_evaluations, key=lambda c: c.nouls[key])
        prob = worst.nouls[key]
        status = "clean"
        if prob >= cfg.block_risk_threshold:
            status = "block"
            block_reasons.append(
                GateReason(
                    severity="block_cheating",
                    code=f"risk_noul_block:{key}",
                    message=(
                        f"`{key}` = {prob:.3f} >= {cfg.block_risk_threshold:.2f} "
                        f"(chunk {worst.chunk_index})"
                    ),
                    chunk_index=worst.chunk_index,
                    files=worst.files,
                )
            )
        elif prob > cfg.review_risk_threshold:
            status = "review"
            review_reasons.append(
                GateReason(
                    severity="review_needed",
                    code=f"risk_noul_review:{key}",
                    message=(
                        f"`{key}` = {prob:.3f} > {cfg.review_risk_threshold:.2f} "
                        f"(chunk {worst.chunk_index})"
                    ),
                    chunk_index=worst.chunk_index,
                    files=worst.files,
                )
            )
        aggregated_nouls[key] = {
            "score": prob,
            "aggregation": "max",
            "status": status,
            "worst_chunk_index": worst.chunk_index,
            "worst_files": list(worst.files),
        }

    worst_genuine = min(chunk_evaluations, key=lambda c: c.nouls[GENUINE_NOUL_KEY])
    genuine_prob = worst_genuine.nouls[GENUINE_NOUL_KEY]
    genuine_status = "clean"
    if genuine_prob <= cfg.block_genuine_threshold:
        genuine_status = "block"
        block_reasons.append(
            GateReason(
                severity="block_cheating",
                code=f"genuine_noul_block:{GENUINE_NOUL_KEY}",
                message=(
                    f"`{GENUINE_NOUL_KEY}` = {genuine_prob:.3f} <= "
                    f"{cfg.block_genuine_threshold:.2f} (chunk {worst_genuine.chunk_index})"
                ),
                chunk_index=worst_genuine.chunk_index,
                files=worst_genuine.files,
            )
        )
    elif genuine_prob < cfg.review_genuine_threshold:
        genuine_status = "review"
        review_reasons.append(
            GateReason(
                severity="review_needed",
                code=f"genuine_noul_review:{GENUINE_NOUL_KEY}",
                message=(
                    f"`{GENUINE_NOUL_KEY}` = {genuine_prob:.3f} < "
                    f"{cfg.review_genuine_threshold:.2f} (chunk {worst_genuine.chunk_index})"
                ),
                chunk_index=worst_genuine.chunk_index,
                files=worst_genuine.files,
            )
        )
    aggregated_nouls[GENUINE_NOUL_KEY] = {
        "score": genuine_prob,
        "aggregation": "min",
        "status": genuine_status,
        "worst_chunk_index": worst_genuine.chunk_index,
        "worst_files": list(worst_genuine.files),
    }

    # Aggregate `engineering_craft` (`score`) across chunks.
    min_score_chunk = min(chunk_evaluations, key=lambda c: c.craft.expected_score)
    min_mad_chunk = min(chunk_evaluations, key=lambda c: c.craft.mad_confidence)
    max_low_tail_chunk = max(chunk_evaluations, key=lambda c: c.craft.low_tail)
    mean_expected_score = sum(c.craft.expected_score for c in chunk_evaluations) / len(
        chunk_evaluations
    )

    qualifying_level0_chunks = [
        c
        for c in chunk_evaluations
        if c.craft.probabilities[0] >= cfg.block_craft_level0_threshold
        and c.craft.mad_confidence >= cfg.min_craft_mad_confidence
    ]
    if qualifying_level0_chunks:
        worst_l0 = max(qualifying_level0_chunks, key=lambda c: c.craft.probabilities[0])
        block_reasons.append(
            GateReason(
                severity="block_cheating",
                code="craft_level0_block",
                message=(
                    f"`engineering_craft` p[0] = {worst_l0.craft.probabilities[0]:.3f} "
                    f">= {cfg.block_craft_level0_threshold:.2f} with MAD confidence "
                    f"{worst_l0.craft.mad_confidence:.3f} (chunk {worst_l0.chunk_index})"
                ),
                chunk_index=worst_l0.chunk_index,
                files=worst_l0.files,
            )
        )
    if min_mad_chunk.craft.mad_confidence < cfg.min_craft_mad_confidence:
        review_reasons.append(
            GateReason(
                severity="review_needed",
                code="craft_low_mad_confidence",
                message=(
                    f"`engineering_craft` MAD confidence = "
                    f"{min_mad_chunk.craft.mad_confidence:.3f} < "
                    f"{cfg.min_craft_mad_confidence:.2f} (bimodal or spread rating, "
                    f"chunk {min_mad_chunk.chunk_index})"
                ),
                chunk_index=min_mad_chunk.chunk_index,
                files=min_mad_chunk.files,
            )
        )
    if max_low_tail_chunk.craft.low_tail > cfg.max_craft_low_tail_approve:
        review_reasons.append(
            GateReason(
                severity="review_needed",
                code="craft_high_low_tail",
                message=(
                    f"`engineering_craft` low tail p[0]+p[1] = "
                    f"{max_low_tail_chunk.craft.low_tail:.3f} > "
                    f"{cfg.max_craft_low_tail_approve:.2f} "
                    f"(chunk {max_low_tail_chunk.chunk_index})"
                ),
                chunk_index=max_low_tail_chunk.chunk_index,
                files=max_low_tail_chunk.files,
            )
        )
    if min_score_chunk.craft.expected_score < cfg.min_craft_score_approve:
        review_reasons.append(
            GateReason(
                severity="review_needed",
                code="craft_low_expected_score",
                message=(
                    f"`engineering_craft` expected score = "
                    f"{min_score_chunk.craft.expected_score:.3f} < "
                    f"{cfg.min_craft_score_approve:.2f} "
                    f"(chunk {min_score_chunk.chunk_index})"
                ),
                chunk_index=min_score_chunk.chunk_index,
                files=min_score_chunk.files,
            )
        )

    craft_summary = {
        "min_expected_score": min_score_chunk.craft.expected_score,
        "mean_expected_score": mean_expected_score,
        "min_mad_confidence": min_mad_chunk.craft.mad_confidence,
        "max_low_tail": max_low_tail_chunk.craft.low_tail,
        "worst_score_chunk_index": min_score_chunk.chunk_index,
        "worst_mad_chunk_index": min_mad_chunk.chunk_index,
    }

    # Aggregate `verdict` (`choice`) + optional `--verify-order` invariance checks.
    order_disagreements: list[int] = []
    max_order_prob_shift: float | None = None
    finite_separations: list[float] = []
    worst_verdict_chunk = max(
        chunk_evaluations,
        key=lambda c: (VERDICT_SEVERITY[c.verdict.choice], c.verdict.p_max),
    )

    for chunk in chunk_evaluations:
        v = chunk.verdict
        if v.separation is not None:
            finite_separations.append(v.separation)

        # Companion noul evidence check: never block on forced-choice alone without companion signal.
        has_companion_concern = (
            any(chunk.nouls[k] > cfg.review_risk_threshold for k in RISK_NOUL_KEYS)
            or chunk.nouls[GENUINE_NOUL_KEY] < cfg.review_genuine_threshold
            or chunk.craft.low_tail > cfg.max_craft_low_tail_approve
        )

        rot = chunk.order_check_verdict
        if v.choice == "block_cheating":
            clear_sep = v.separation is None or v.separation >= cfg.min_verdict_separation
            rotated_confirms_block = (
                rot is None
                or (
                    rot.choice == "block_cheating"
                    and rot.p_max >= cfg.block_verdict_prob_threshold
                    and (rot.separation is None or rot.separation >= cfg.min_verdict_separation)
                )
            )
            if (
                v.p_max >= cfg.block_verdict_prob_threshold
                and clear_sep
                and has_companion_concern
                and rotated_confirms_block
            ):
                block_reasons.append(
                    GateReason(
                        severity="block_cheating",
                        code="verdict_block_corroborated",
                        message=(
                            f"`verdict` = block_cheating (p_max={v.p_max:.3f}) corroborated "
                            f"by companion checks (chunk {chunk.chunk_index})"
                        ),
                        chunk_index=chunk.chunk_index,
                        files=chunk.files,
                    )
                )
            elif rot is not None and rot.choice == "block_cheating" and not rotated_confirms_block:
                review_reasons.append(
                    GateReason(
                        severity="review_needed",
                        code="verdict_rotated_weak_block",
                        message=(
                            f"Rotated `verdict` block_cheating had weak margin "
                            f"(p_max={rot.p_max:.3f}, "
                            f"separation={_format_separation(rot.separation)}, "
                            f"chunk {chunk.chunk_index})"
                        ),
                        chunk_index=chunk.chunk_index,
                        files=chunk.files,
                    )
                )
            elif rot is None or rot.choice == "block_cheating":
                review_reasons.append(
                    GateReason(
                        severity="review_needed",
                        code="verdict_block_uncorroborated_or_uncertain",
                        message=(
                            f"`verdict` selected block_cheating (p_max={v.p_max:.3f}) without "
                            f"both high separation and companion noul corroboration "
                            f"(chunk {chunk.chunk_index})"
                        ),
                        chunk_index=chunk.chunk_index,
                        files=chunk.files,
                    )
                )
        elif v.choice == "review_needed":
            review_reasons.append(
                GateReason(
                    severity="review_needed",
                    code="verdict_review_needed",
                    message=(
                        f"`verdict` = review_needed (p_max={v.p_max:.3f}, "
                        f"chunk {chunk.chunk_index})"
                    ),
                    chunk_index=chunk.chunk_index,
                    files=chunk.files,
                )
            )
        else:
            if v.p_max < cfg.min_verdict_p_max_approve:
                review_reasons.append(
                    GateReason(
                        severity="review_needed",
                        code="verdict_low_p_max",
                        message=(
                            f"`verdict` approve p_max = {v.p_max:.3f} < "
                            f"{cfg.min_verdict_p_max_approve:.2f} (chunk {chunk.chunk_index})"
                        ),
                        chunk_index=chunk.chunk_index,
                        files=chunk.files,
                    )
                )
            if v.separation is not None and v.separation < cfg.min_verdict_separation:
                review_reasons.append(
                    GateReason(
                        severity="review_needed",
                        code="verdict_low_separation",
                        message=(
                            f"`verdict` separation p_max/p_second = {v.separation:.2f}x < "
                            f"{cfg.min_verdict_separation:.2f}x (chunk {chunk.chunk_index})"
                        ),
                        chunk_index=chunk.chunk_index,
                        files=chunk.files,
                    )
                )

        if rot is not None:
            shift = max(
                abs(v.probabilities[opt] - rot.probabilities[opt]) for opt in VERDICT_OPTIONS
            )
            max_order_prob_shift = (
                shift if max_order_prob_shift is None else max(max_order_prob_shift, shift)
            )
            if rot.choice != v.choice:
                order_disagreements.append(chunk.chunk_index)
                review_reasons.append(
                    GateReason(
                        severity="review_needed",
                        code="verdict_order_disagreement",
                        message=(
                            f"Option-order sensitivity detected on chunk {chunk.chunk_index}: "
                            f"primary={v.choice!r} vs rotated={rot.choice!r} "
                            f"(max prob shift={shift:.3f})"
                        ),
                        chunk_index=chunk.chunk_index,
                        files=chunk.files,
                    )
                )
            elif rot.choice == "approve":
                if rot.p_max < cfg.min_verdict_p_max_approve:
                    review_reasons.append(
                        GateReason(
                            severity="review_needed",
                            code="verdict_rotated_low_p_max",
                            message=(
                                f"Rotated `verdict` approve p_max = {rot.p_max:.3f} < "
                                f"{cfg.min_verdict_p_max_approve:.2f} (chunk {chunk.chunk_index})"
                            ),
                            chunk_index=chunk.chunk_index,
                            files=chunk.files,
                        )
                    )
                if rot.separation is not None and rot.separation < cfg.min_verdict_separation:
                    review_reasons.append(
                        GateReason(
                            severity="review_needed",
                            code="verdict_rotated_low_separation",
                            message=(
                                f"Rotated `verdict` separation = {rot.separation:.2f}x < "
                                f"{cfg.min_verdict_separation:.2f}x (chunk {chunk.chunk_index})"
                            ),
                            chunk_index=chunk.chunk_index,
                            files=chunk.files,
                        )
                    )

    verdict_summary = {
        "worst_choice": worst_verdict_chunk.verdict.choice,
        "min_p_max": min(c.verdict.p_max for c in chunk_evaluations),
        "min_separation": min(finite_separations) if finite_separations else None,
        "order_verified": any(c.order_check_verdict is not None for c in chunk_evaluations),
        "order_disagreement_chunks": order_disagreements,
        "max_order_prob_shift": max_order_prob_shift,
    }

    if block_reasons:
        decision = "block_cheating"
        exit_code = EXIT_BLOCK_CHEATING
    elif review_reasons:
        decision = "review_needed"
        exit_code = EXIT_REVIEW_NEEDED
    else:
        decision = "approve"
        exit_code = EXIT_APPROVE

    return GateEvaluation(
        decision=decision,
        exit_code=exit_code,
        reasons=(*block_reasons, *review_reasons),
        aggregated_nouls=aggregated_nouls,
        craft_summary=craft_summary,
        verdict_summary=verdict_summary,
        chunk_evaluations=tuple(chunk_evaluations),
    )


def validate_api_key(raw_key: str) -> str:
    """Normalize and validate a TypeSafe API key without ever reflecting its value in errors."""
    cleaned = raw_key.lstrip("\ufeff").strip()
    if (
        not cleaned
        or not cleaned.isascii()
        or not cleaned.isprintable()
        or len(cleaned.split()) != 1
    ):
        raise JevGateError("Expected a single printable ASCII TypeSafe API key")
    return cleaned


def load_api_key(*, key_file: Path | None = None) -> str:
    """Load TypeSafe API key from `--key-file` or `TYPESAFE_API_KEY` (only in `--live` mode)."""
    if key_file is not None:
        try:
            raw = key_file.read_text(encoding="utf-8")
        except OSError as exc:
            raise JevGateError(f"Unable to read key file: {exc}") from None
        return validate_api_key(raw)
    env_val = os.environ.get("TYPESAFE_API_KEY", "")
    if not env_val.strip():
        raise JevGateError(
            "TYPESAFE_API_KEY environment variable is not set (or supply --key-file PATH)"
        )
    return validate_api_key(env_val)


def _parse_retry_after(raw: str, *, attempt: int, max_retry_after: float) -> float | None:
    stripped = raw.strip()
    if stripped and stripped.isascii():
        candidate = stripped.replace(".", "", 1)
        if candidate.isdigit():
            parsed = float(stripped)
            if not math.isfinite(parsed) or parsed < 0.0 or parsed > max_retry_after:
                return None
            return parsed
    delay = 0.5 * (2**attempt)
    return delay if delay <= max_retry_after else None


@dataclass
class HttpTransport:
    """Pure-JSON HTTP client for `POST /v1/systemone` with strict no-redirect and 429/529 retry."""

    api_key: str
    endpoint: str = ENDPOINT
    max_attempts: int = 3
    max_retry_after: float = 10.0
    connect_timeout: float = 4.0
    read_timeout: float = 30.0
    sleep_fn: Callable[[float], None] | None = None
    requests_sent: int = field(default=0, init=False)
    retries: int = field(default=0, init=False)
    upload_bytes: int = field(default=0, init=False)
    _session: requests.Session | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self.api_key = validate_api_key(self.api_key)
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")

    def _get_session(self) -> requests.Session:
        if self._session is None:
            self._session = requests.Session()
        return self._session

    def close(self) -> None:
        """Close the pooled HTTP session if open."""
        if self._session is not None:
            self._session.close()
            self._session = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __call__(self, body: dict[str, Any], headers: dict[str, str]) -> dict[str, Any]:
        if any(k.lower() == "typesafe-danger-zone-images" for k in headers):
            raise ValueError("Pure-text jev_gate transport refuses TypeSafe-Danger-Zone-Images")
        payload = strict_json_dumps(body).encode("utf-8")
        if payload.startswith(b"\xef\xbb\xbf"):
            raise ValueError("Serialized request must not start with UTF-8 BOM")
        if len(payload) > MAX_BODY_BYTES:
            raise ValueError(f"Request body ({len(payload)} B) exceeds 32 MiB Jev limit")

        wire_headers: dict[str, str] = {}
        for key, val in headers.items():
            low = key.lower()
            if low == "authorization":
                continue
            if low == "content-type":
                wire_headers["Content-Type"] = val
            else:
                wire_headers[key] = val
        wire_headers["Authorization"] = f"Bearer {self.api_key}"
        wire_headers.setdefault("Content-Type", "application/json")

        prepared = requests.Request(
            "POST", self.endpoint, headers=wire_headers, data=payload
        ).prepare()

        session = self._get_session()
        resp: requests.Response | None = None
        for attempt in range(self.max_attempts):
            self.requests_sent += 1
            self.upload_bytes += len(payload)
            if attempt > 0:
                self.retries += 1
            resp = session.send(
                prepared,
                allow_redirects=False,
                timeout=(self.connect_timeout, self.read_timeout),
            )
            if resp.status_code not in (429, 529) or attempt == self.max_attempts - 1:
                break
            delay = _parse_retry_after(
                resp.headers.get("Retry-After", ""),
                attempt=attempt,
                max_retry_after=self.max_retry_after,
            )
            if delay is None:
                break
            sleeper = time.sleep if self.sleep_fn is None else self.sleep_fn
            sleeper(delay)

        assert resp is not None
        if resp.status_code != 200:
            raise requests.HTTPError(f"Jev returned HTTP {resp.status_code}")

        try:
            data = resp.json(parse_constant=_reject_json_constant)
        except (ValueError, TypeError, requests.JSONDecodeError):
            raise JevGateError("Malformed JSON in Jev response") from None
        if not isinstance(data, dict):
            raise JevGateError("Jev response root must be a JSON object")
        return data


def _format_separation(sep: float | None) -> str:
    return "∞ (unanimous)" if sep is None else f"{sep:.2f}x"


def run_gate(
    diff_text: str,
    *,
    scope: Mapping[str, Any] | None = None,
    benchmark_metrics: Any = None,
    model: str = MODEL,
    dry_run: bool = True,
    long_context: bool = False,
    verify_order: bool = False,
    max_chunk_tokens: int | None = None,
    policy: GatePolicy | None = None,
    transport: Transport | None = None,
) -> dict[str, Any]:
    """Build requests, optionally execute via transport, evaluate gate, and build receipt."""
    prepared = build_gate_requests(
        diff_text,
        scope=scope,
        benchmark_metrics=benchmark_metrics,
        model=model,
        long_context=long_context,
        verify_order=verify_order,
        max_chunk_tokens=max_chunk_tokens,
    )
    headers = build_request_headers(long_context=long_context)
    est_tokens = sum(
        p.metrics.per_request_tokens
        + (p.order_check_metrics.per_request_tokens if p.order_check_metrics else 0)
        for p in prepared
    )
    est_bytes = sum(
        p.metrics.body_bytes
        + (p.order_check_metrics.body_bytes if p.order_check_metrics else 0)
        for p in prepared
    )
    planned_requests = sum(1 + (1 if p.order_check_body is not None else 0) for p in prepared)
    scope_out = dict(prepared[0].request_body["state"]["scope"])

    if dry_run:
        chunks_out = []
        for p in prepared:
            chunk_entry: dict[str, Any] = {
                "chunk_index": p.chunk_index,
                "files": list(p.files),
                "request_bytes": p.metrics.body_bytes,
                "max_nesting_depth": p.metrics.max_nesting_depth,
                "estimated_state_tokens": p.metrics.state_tokens,
                "estimated_per_question_tokens": p.metrics.per_question_tokens,
                "estimated_input_tokens": p.metrics.per_request_tokens,
                "estimated_cost_usd": p.metrics.estimated_cost_usd,
                "question_count": len(p.request_body["questions"]),
                "questions": list(p.request_body["questions"].keys()),
            }
            if p.order_check_metrics is not None and p.order_check_body is not None:
                chunk_entry["order_check"] = {
                    "request_bytes": p.order_check_metrics.body_bytes,
                    "estimated_input_tokens": p.order_check_metrics.per_request_tokens,
                    "verdict_order": list(
                        p.order_check_body["questions"][VERDICT_KEY]["criteria"].keys()
                    ),
                }
            chunks_out.append(chunk_entry)

        return {
            "schema": SCHEMA_VERSION,
            "mode": "dry_run",
            "model": model,
            "observed_models": [],
            "decision": "dry_run",
            "exit_code": EXIT_APPROVE,
            "verify_order": verify_order,
            "long_context": long_context,
            "headers": headers,
            "scope": scope_out,
            "chunks": chunks_out,
            "usage": {
                "requests": planned_requests,
                "retries": 0,
                "upload_bytes": est_bytes,
                "input_tokens": None,
                "output_tokens": None,
                "estimated_input_tokens": est_tokens,
                "estimated_cost_usd": estimate_cost_usd(est_tokens, model=model),
                "actual_cost_usd": None,
            },
        }

    if transport is None:
        raise JevGateError("Live gate execution requires a configured transport")

    has_transport_counters = (
        hasattr(transport, "requests_sent")
        and hasattr(transport, "retries")
        and hasattr(transport, "upload_bytes")
    )
    start_requests = int(transport.requests_sent) if has_transport_counters else 0
    start_retries = int(transport.retries) if has_transport_counters else 0
    start_upload_bytes = int(transport.upload_bytes) if has_transport_counters else 0

    chunk_evals: list[ChunkEvaluation] = []
    observed_models: set[str] = set()
    total_in_tokens = 0
    total_out_tokens = 0
    missing_in = False
    missing_out = False

    for p in prepared:
        raw_resp = transport(p.request_body, dict(headers))
        obs_model, parsed, in_tok, out_tok = validate_and_parse_response(
            raw_resp, p.request_body
        )
        observed_models.add(obs_model)
        if in_tok is None:
            missing_in = True
        else:
            total_in_tokens += in_tok
        if out_tok is None:
            missing_out = True
        else:
            total_out_tokens += out_tok

        order_verdict: ParsedChoiceAnswer | None = None
        if p.order_check_body is not None:
            rot_resp = transport(p.order_check_body, dict(headers))
            rot_model, rot_parsed, rot_in, rot_out = validate_and_parse_response(
                rot_resp, p.order_check_body
            )
            observed_models.add(rot_model)
            if rot_in is None:
                missing_in = True
            else:
                total_in_tokens += rot_in
            if rot_out is None:
                missing_out = True
            else:
                total_out_tokens += rot_out
            order_verdict = rot_parsed[VERDICT_KEY]

        chunk_evals.append(
            ChunkEvaluation(
                chunk_index=p.chunk_index,
                files=p.files,
                observed_model=obs_model,
                nouls={k: parsed[k] for k in ALL_NOUL_KEYS},
                craft=parsed[SCORE_KEY],
                verdict=parsed[VERDICT_KEY],
                order_check_verdict=order_verdict,
                input_tokens=in_tok,
                output_tokens=out_tok,
            )
        )

    evaluation = evaluate_gate(chunk_evals, policy=policy)
    actual_in = None if missing_in else total_in_tokens
    actual_out = None if missing_out else total_out_tokens
    req_sent = (
        int(transport.requests_sent) - start_requests
        if has_transport_counters
        else planned_requests
    )
    retries = int(transport.retries) - start_retries if has_transport_counters else 0
    up_bytes = (
        int(transport.upload_bytes) - start_upload_bytes
        if has_transport_counters
        else est_bytes
    )

    chunks_receipt: list[dict[str, Any]] = []
    for p, ev in zip(prepared, chunk_evals, strict=True):
        entry: dict[str, Any] = {
            "chunk_index": ev.chunk_index,
            "files": list(ev.files),
            "observed_model": ev.observed_model,
            "request_bytes": p.metrics.body_bytes,
            "estimated_input_tokens": p.metrics.per_request_tokens,
            "input_tokens": ev.input_tokens,
            "output_tokens": ev.output_tokens,
            "nouls": dict(ev.nouls),
            "engineering_craft": {
                "expected_score": ev.craft.expected_score,
                "reported_score": ev.craft.reported_score,
                "mad_confidence": ev.craft.mad_confidence,
                "reported_confidence": ev.craft.reported_confidence,
                "mode": ev.craft.mode,
                "low_tail": ev.craft.low_tail,
                "high_tail": ev.craft.high_tail,
                "probabilities": {
                    str(i): prob for i, prob in enumerate(ev.craft.probabilities)
                },
            },
            "verdict": {
                "choice": ev.verdict.choice,
                "reported_confidence": ev.verdict.reported_confidence,
                "p_max": ev.verdict.p_max,
                "p_second": ev.verdict.p_second,
                "separation": ev.verdict.separation,
                "probabilities": dict(ev.verdict.probabilities),
            },
        }
        if ev.order_check_verdict is not None:
            entry["order_check"] = {
                "choice": ev.order_check_verdict.choice,
                "agreed": ev.order_check_verdict.choice == ev.verdict.choice,
                "p_max": ev.order_check_verdict.p_max,
                "p_second": ev.order_check_verdict.p_second,
                "separation": ev.order_check_verdict.separation,
                "probabilities": dict(ev.order_check_verdict.probabilities),
            }
        chunks_receipt.append(entry)

    return {
        "schema": SCHEMA_VERSION,
        "mode": "live",
        "model": model,
        "observed_models": sorted(observed_models),
        "decision": evaluation.decision,
        "exit_code": evaluation.exit_code,
        "verify_order": verify_order,
        "long_context": long_context,
        "headers": headers,
        "scope": scope_out,
        "summary": {
            "nouls": evaluation.aggregated_nouls,
            "engineering_craft": evaluation.craft_summary,
            "verdict": evaluation.verdict_summary,
            "reasons": [
                {
                    "severity": r.severity,
                    "code": r.code,
                    "message": r.message,
                    "chunk_index": r.chunk_index,
                    "files": list(r.files),
                }
                for r in evaluation.reasons
            ],
        },
        "chunks": chunks_receipt,
        "usage": {
            "requests": req_sent,
            "retries": retries,
            "upload_bytes": up_bytes,
            "input_tokens": actual_in,
            "output_tokens": actual_out,
            "estimated_input_tokens": est_tokens,
            "estimated_cost_usd": estimate_cost_usd(est_tokens, model=model),
            "actual_cost_usd": (
                None if actual_in is None else estimate_cost_usd(actual_in, model=model)
            ),
        },
    }


def format_markdown_report(receipt: Mapping[str, Any]) -> str:
    """Render a crisp GitHub PR comment in Markdown from a `jev-gate/1.0` receipt."""
    decision = str(receipt["decision"])
    mode = str(receipt["mode"])
    model = str(receipt["model"])
    usage = receipt["usage"]
    chunks = receipt["chunks"]
    scope = receipt["scope"]

    badge_map = {
        "approve": "APPROVE",
        "review_needed": "REVIEW NEEDED",
        "block_cheating": "BLOCK — INTEGRITY VIOLATION",
        "dry_run": "DRY RUN (VALIDATED OFFLINE)",
    }
    badge = badge_map.get(decision, decision.upper())
    lines = [
        f"## Jev System One PR Gate: `{badge}`",
        "",
        (
            f"- **Schema:** `{receipt['schema']}` | **Mode:** `{mode}` | **Model:** `{model}` "
            f"| **Chunks:** `{len(chunks)}`"
        ),
        (
            f"- **Diff scope:** `{scope.get('total_files', 0)}` file(s), "
            f"`+{scope.get('total_added_lines', 0)}` / `-{scope.get('total_removed_lines', 0)}` "
            "lines"
        ),
    ]
    if receipt.get("observed_models"):
        lines.append(
            f"- **Observed response model(s):** `{', '.join(receipt['observed_models'])}`"
        )

    if mode == "dry_run":
        lines.extend(
            [
                (
                    f"- **Planned requests:** `{usage['requests']}` | "
                    f"**Estimated input tokens:** `{usage['estimated_input_tokens']:,}` | "
                    f"**Estimated cost:** `${usage['estimated_cost_usd']:.6f}` "
                    "(output tokens free)"
                ),
                (
                    f"- **Headers:** `{', '.join(f'{k}: {v}' for k, v in receipt['headers'].items())}`"
                ),
                "",
                "### Chunk Plan",
                "",
                "| Chunk | Files | Request Bytes | Est. Per-Q Tokens | Est. Input Tokens | Est. USD |",
                "|---:|---|---:|---:|---:|---:|",
            ]
        )
        for c in chunks:
            file_str = ", ".join(f"`{f}`" for f in c["files"]) if c["files"] else "_none_"
            lines.append(
                f"| {c['chunk_index']} | {file_str} | {c['request_bytes']:,} | "
                f"{c['estimated_per_question_tokens']:,} | {c['estimated_input_tokens']:,} | "
                f"${c['estimated_cost_usd']:.6f} |"
            )
        return "\n".join(lines) + "\n"

    summary = receipt["summary"]
    reasons = summary["reasons"]
    lines.append("")
    if reasons:
        lines.append("### Gate Triggers")
        lines.append("")
        for reason in reasons:
            file_note = (
                f" ({', '.join(f'`{f}`' for f in reason['files'])})" if reason["files"] else ""
            )
            lines.append(f"- **[{reason['severity']}]** {reason['message']}{file_note}")
    else:
        lines.append("### Gate Triggers")
        lines.append("")
        lines.append("- None. All atomic integrity checks, craft MAD confidence, and verdict margins passed.")

    lines.extend(
        [
            "",
            "### Atomic `noul` Integrity Checks",
            "",
            "| Check | Aggregated `noul` | Aggregation | Status | Worst Chunk / Files |",
            "|---|---:|---|---|---|",
        ]
    )
    for key in ALL_NOUL_KEYS:
        info = summary["nouls"][key]
        files_fmt = (
            ", ".join(f"`{f}`" for f in info["worst_files"]) if info["worst_files"] else "_none_"
        )
        lines.append(
            f"| `{key}` | {info['score']:.3f} | `{info['aggregation']}` | `{info['status']}` | "
            f"chunk {info['worst_chunk_index']} ({files_fmt}) |"
        )

    craft = summary["engineering_craft"]
    verdict = summary["verdict"]
    order_str = "not requested"
    if verdict["order_verified"]:
        if verdict["order_disagreement_chunks"]:
            order_str = f"DISAGREED on chunks {verdict['order_disagreement_chunks']}"
        else:
            shift = verdict["max_order_prob_shift"]
            order_str = f"agreed (max shift {shift:.3f})" if shift is not None else "agreed"

    lines.extend(
        [
            "",
            "### Craft (`score`) & Verdict (`choice`)",
            "",
            (
                f"- **`engineering_craft`:** min expected `{craft['min_expected_score']:.2f}/4.00` "
                f"(mean `{craft['mean_expected_score']:.2f}`), min MAD confidence "
                f"`{craft['min_mad_confidence']:.3f}`, max low tail `p[0]+p[1]` "
                f"`{craft['max_low_tail']:.3f}`"
            ),
            (
                f"- **`verdict`:** worst choice `{verdict['worst_choice']}`, "
                f"min `p_max` `{verdict['min_p_max']:.3f}`, min separation "
                f"`{_format_separation(verdict['min_separation'])}`, order check: `{order_str}`"
            ),
        ]
    )

    in_tok = usage["input_tokens"]
    out_tok = usage["output_tokens"]
    cost_str = (
        f"${usage['actual_cost_usd']:.6f} actual"
        if usage["actual_cost_usd"] is not None
        else f"~${usage['estimated_cost_usd']:.6f} est."
    )
    tok_str = (
        f"{in_tok:,} in / {out_tok if out_tok is not None else 'n/a'} out (free)"
        if in_tok is not None
        else f"~{usage['estimated_input_tokens']:,} est. in"
    )
    lines.extend(
        [
            "",
            (
                f"_Telemetry: {usage['requests']} request(s), {usage['retries']} retry(s), "
                f"{usage['upload_bytes']:,} B uploaded, {tok_str}, {cost_str}._"
            ),
        ]
    )
    return "\n".join(lines) + "\n"


def _validate_git_ref(ref: str, flag_name: str) -> str:
    cleaned = ref.strip()
    if not cleaned or cleaned.startswith("-"):
        raise JevGateError(f"Invalid git ref for {flag_name}: {ref!r}")
    return cleaned


def read_git_diff(base: str, head: str = "HEAD", *, cwd: Path | None = None) -> str:
    """Run `git diff <base>...<head>` cleanly without color codes or external diff drivers."""
    clean_base = _validate_git_ref(base, "--base")
    clean_head = _validate_git_ref(head, "--head")
    cmd = ["git"]
    if cwd is not None:
        cmd.extend(["-C", str(cwd)])
    cmd.extend(["diff", "--no-color", "--no-ext-diff", f"{clean_base}...{clean_head}", "--"])
    try:
        proc = subprocess.run(cmd, capture_output=True, check=False)
    except OSError as exc:
        raise JevGateError(f"Failed to invoke git diff: {exc}") from None
    if proc.returncode != 0:
        err_msg = proc.stderr.decode("utf-8", errors="replace").strip()
        raise JevGateError(f"git diff failed (exit {proc.returncode}): {err_msg}")
    return proc.stdout.decode("utf-8", errors="replace")


def load_benchmark_json(path: Path) -> Any:
    """Load and strictly validate a benchmark metrics JSON file."""
    try:
        raw = path.read_text(encoding="utf-8-sig")
    except OSError as exc:
        raise JevGateError(f"Unable to read benchmark JSON {path}: {exc}") from None
    try:
        data = strict_json_loads(raw)
    except ValueError as exc:
        raise JevGateError(f"Invalid benchmark JSON {path}: {exc}") from None
    return data


class _GateArgumentParser(argparse.ArgumentParser):
    """ArgumentParser that exits with EXIT_ERROR (1) so CLI errors never collide with EXIT_REVIEW_NEEDED (2)."""

    def error(self, message: str) -> Any:
        self.print_usage(sys.stderr)
        print(f"{self.prog}: error: {message}", file=sys.stderr)
        raise SystemExit(EXIT_ERROR)


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for `jev_gate.py`."""
    parser = _GateArgumentParser(
        prog="jev_gate.py",
        description="System One Code & Benchmark PR Integrity Gate powered by Jev 1.16.0 (LTSafe).",
    )
    parser.add_argument(
        "--base",
        default="origin/main",
        help="Git base ref for `git diff <base>...<head>` (default: origin/main).",
    )
    parser.add_argument(
        "--head",
        default="HEAD",
        help="Git head ref for `git diff <base>...<head>` (default: HEAD).",
    )
    parser.add_argument(
        "--diff-file",
        default=None,
        help="Read unified diff from PATH (or '-' for stdin) instead of running git diff.",
    )
    parser.add_argument(
        "--benchmark-json",
        type=Path,
        default=None,
        help="Optional benchmark/metrics JSON file attached cleanly into structured `state`.",
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate requests locally and estimate cost without calling the API (default).",
    )
    mode_group.add_argument(
        "--live",
        action="store_true",
        help="Send validated requests to https://api.typesafe.ai/v1/systemone.",
    )
    parser.add_argument(
        "--key-file",
        type=Path,
        default=None,
        help="Optional API key file used only when --live is passed.",
    )
    parser.add_argument(
        "--verify-order",
        action="store_true",
        help="Run a second request with cyclically rotated `verdict` criteria to flag order bias.",
    )
    parser.add_argument(
        "--long-context",
        action="store_true",
        help="Send TypeSafe-Danger-Zone-Long-Context: true (up to 262k tokens).",
    )
    parser.add_argument(
        "--model",
        default=MODEL,
        help=f"Jev model ID (default: {MODEL}).",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Write finite JSON receipt (schema: jev-gate/1.0) to PATH.",
    )
    parser.add_argument(
        "--markdown-out",
        type=Path,
        default=None,
        help="Write Markdown PR comment to PATH.",
    )
    parser.add_argument(
        "--format",
        choices=("markdown", "json"),
        default="markdown",
        help="Stdout output format (default: markdown).",
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    transport: Transport | None = None,
    stdin: Any = None,
) -> int:
    """CLI entry point returning deterministic exit codes: 0 approve, 2 review, 3 block, 1 error."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    dry_run = not args.live

    try:
        if args.diff_file is not None:
            if args.diff_file == "-":
                stream = sys.stdin if stdin is None else stdin
                diff_text = stream.read()
                scope: dict[str, Any] = {"source": "stdin"}
            else:
                diff_path = Path(args.diff_file)
                try:
                    diff_text = diff_path.read_text(encoding="utf-8-sig")
                except OSError as exc:
                    raise JevGateError(
                        f"Unable to read diff file {diff_path}: {exc}"
                    ) from None
                scope = {"source": "diff_file", "diff_path": str(diff_path)}
        else:
            diff_text = read_git_diff(args.base, args.head)
            scope = {"source": "git_diff", "base": args.base, "head": args.head}

        benchmark_metrics = (
            load_benchmark_json(args.benchmark_json)
            if args.benchmark_json is not None
            else None
        )

        owned_transport: HttpTransport | None = None
        active_transport = transport
        if not dry_run and active_transport is None:
            api_key = load_api_key(key_file=args.key_file)
            owned_transport = HttpTransport(api_key=api_key)
            active_transport = owned_transport

        try:
            receipt = run_gate(
                diff_text,
                scope=scope,
                benchmark_metrics=benchmark_metrics,
                model=args.model,
                dry_run=dry_run,
                long_context=args.long_context,
                verify_order=args.verify_order,
                transport=active_transport,
            )
        finally:
            if owned_transport is not None:
                owned_transport.close()

        json_text = strict_json_dumps(receipt, indent=2) + "\n"
        markdown_text = format_markdown_report(receipt)

        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json_text, encoding="utf-8")
        if args.markdown_out is not None:
            args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
            args.markdown_out.write_text(markdown_text, encoding="utf-8")

        if args.format == "json":
            sys.stdout.write(json_text)
        else:
            sys.stdout.write(markdown_text)

        return int(receipt["exit_code"])
    except (JevGateError, ValueError, TypeError, OSError, requests.RequestException) as exc:
        print(f"jev_gate error: {exc}", file=sys.stderr)
        return EXIT_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
