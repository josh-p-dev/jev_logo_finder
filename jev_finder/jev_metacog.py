"""Multimodal metacognitive search controller, semantic finder, and active decoy curator.

Built for TypeSafe AI's Jev (`jev-1.16.0`) System One model (`*typesafe logo finder`,
`jev-metacog/1.0`). Demonstrates three composable System One capabilities over shared
multimodal `state`:

- **Module A — Multimodal Metacognitive Search Controller**
  (`extract_board_telemetry`, `build_route_request`, `plan_search_strategy`, `route_search`):
  Fuses board overview + reference image + OpenCV telemetry (converted to semantic buckets)
  into ONE parallel-question call (`target_present`, order-balanced `scene_regime` &
  `multiplicity`, `needs_rotation`, `cv_shortlist_reliable`, 4-level `visual_difficulty`
  with MAD confidence) and deterministically plans the search tier and cost budget.
- **Module B — Zero-Reference & Hybrid Semantic Search**
  (`build_semantic_query`, `plan_tile_grid`, `semantic_search`):
  Composable `text_only`, `reference_only`, or `hybrid` (`reference + predicate`) search
  over an adaptive overlapping-tile pyramid (`Wave 1` coarse scan + `Wave 2` 2.5x zoom
  refine & verify), strictly gated by companion `noul` and `score` MAD confidence.
- **Module C — Active Adversarial Blind-Exam Decoy Curator**
  (`generate_decoy_candidates`, `build_curate_requests`, `select_hard_negatives`,
  `curate_hard_negatives`):
  Procedurally generates structural decoy mutations (plus an exact-copy control), packs
  reference + candidates ONCE in shared `state` (50% visual token savings across the 2
  parallel questions per candidate), rejects duplicates (`is_identical > 0.15`), flags
  bimodal ratings (`MAD confidence < 0.50`), and ranks top-K hard negatives.

All network entry points accept an injectable `transport` and default to offline `--dry-run`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from typing import Self

import cv2 as cv
import numpy as np
import requests
from PIL import Image as PILImage
from PIL import ImageOps

from jev_finder.imaging import read_image

MODEL = "jev-1.16.0"
ENDPOINT = "https://api.typesafe.ai/v1/systemone"
USER_AGENT = "jev-metacog/1.0"

MIN_SIDE = 280
MAX_SIDE = 1568
MIN_PIXELS = MIN_SIDE * MIN_SIDE
MAX_PIXELS = MAX_SIDE * MAX_SIDE
MAX_SINGLE_FILE_BYTES = 16 * 1024 * 1024
MAX_BODY_BYTES = 32 * 1024 * 1024
MAX_JSON_DEPTH = 64
MAX_REF_KEY_BYTES = 1024
MAX_ALL_REF_KEYS_BYTES = 65_536

DEFAULT_PER_REQUEST_CONTEXT_TOKENS = 64_000
DEFAULT_PER_QUESTION_CONTEXT_TOKENS = 32_000
LONG_CONTEXT_TOKENS = 262_000

# Calibrated against recorded `jev-1.14.0` telemetry (`example/run.json`):
# 280x280 -> 256 visual tokens; 560x560 -> 1,024 visual tokens.
VISUAL_PIXEL_DIVISOR = 306.25
INPUT_USD_PER_MILLION = 0.021

IMAGES_HEADER_NAME = "TypeSafe-Danger-Zone-Images"
LONG_CONTEXT_HEADER_NAME = "TypeSafe-Danger-Zone-Long-Context"

SCENE_REGIMES: tuple[str, ...] = (
    "clean_isolated_icons",
    "dense_or_touching",
    "noisy_gradient_or_cluttered",
    "extreme_scale_or_tiny",
)

MULTIPLICITY_CHOICES: tuple[str, ...] = ("none", "one", "several")

STRATEGIES: tuple[str, ...] = (
    "early_abstain_verify",
    "single_call_clean",
    "fano7_ecc",
    "singer13_ecc",
    "pure_jev_fovea",
    "multi_target_recursive_split",
)

VISUAL_DIFFICULTY_RUBRIC: tuple[str, str, str, str] = (
    (
        "Effortless search: large, sharp, well-separated icons on a flat background "
        "where candidate matching is immediate."
    ),
    (
        "Moderate search: distinct isolated icons with some lookalike decoys or mild "
        "blur requiring structured candidate verification."
    ),
    (
        "Hard search: dense crowding, strong near-miss decoys, rotation, or partial "
        "clutter where single-pass screening risks error."
    ),
    (
        "Extreme search: tiny blurred marks, severe background clutter, or merged "
        "components requiring dense overlapping tile inspection."
    ),
)

SEMANTIC_MATCH_RUBRIC: tuple[str, str, str, str] = (
    (
        "No matching symbol: every shape in the image has an unrelated silhouette "
        "and structure compared to `target`."
    ),
    (
        "Near-miss decoy: a shape resembles the outer outline of `target` but "
        "disagrees on internal stroke topology, hole count, or semantic predicate."
    ),
    (
        "Degraded structural match: a symbol satisfies `target` structurally despite "
        "blur, compression, rotation, or partial occlusion."
    ),
    (
        "Crisp unmistakable match: a clear symbol satisfies every structural and "
        "semantic detail of `target`."
    ),
)

DECOY_SIMILARITY_RUBRIC: tuple[str, str, str, str] = (
    (
        "Completely unrelated shape whose outline and internal structure look "
        "nothing like `reference` even at a quick glance."
    ),
    (
        "Loosely similar scale or symmetry to `reference`, with an obviously "
        "different outer silhouette and stroke pattern."
    ),
    (
        "Strong lookalike sharing the gross silhouette of `reference`, with clear "
        "structural or stroke differences on closer inspection."
    ),
    (
        "Extremely deceptive near-miss closely mimicking `reference` in outer "
        "contour and visual weight, differing only in subtle topology or chirality."
    ),
)


# ---------------------------------------------------------------------------
# 0. Strict Validation, Math, Image Preparation, Coordinate Unmapping & Wire
# ---------------------------------------------------------------------------


def _require_finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number (got {value!r})")
    return float(value)


def _require_probability(value: Any, name: str) -> float:
    num = _require_finite_number(value, name)
    if not 0.0 <= num <= 1.0:
        raise ValueError(f"{name} must be in [0, 1] (got {value!r})")
    return num


def _require_non_neg_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer (got {value!r})")
    return value


def _require_pos_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer (got {value!r})")
    return value


def validate_image_dimensions(width: int, height: int) -> None:
    """Enforce Jev 1.14 inclusive image side [280, 1568] and pixel area bounds."""
    w = _require_pos_int(width, "width")
    h = _require_pos_int(height, "height")
    if min(w, h) < MIN_SIDE or max(w, h) > MAX_SIDE:
        raise ValueError(
            f"Image dimensions {w}x{h} violate Jev [{MIN_SIDE}, {MAX_SIDE}] px side bounds."
        )
    pixels = w * h
    if pixels < MIN_PIXELS or pixels > MAX_PIXELS:
        raise ValueError(
            f"Image area {pixels} px violates Jev [{MIN_PIXELS}, {MAX_PIXELS}] pixel bounds."
        )


def estimate_visual_tokens(width: int, height: int) -> int:
    """Estimate billed Jev 1.14 visual input tokens for a valid image size."""
    validate_image_dimensions(width, height)
    return round((width * height) / VISUAL_PIXEL_DIVISOR)


def estimate_cost_usd(input_tokens: int) -> float:
    """Calculate exact USD cost at Jev 1.16 pricing ($0.021/M promo; $0.042/M standard; output free)."""
    tok = _require_non_neg_int(input_tokens, "input_tokens")
    return round(tok * INPUT_USD_PER_MILLION / 1_000_000.0, 8)


def _estimate_text_tokens(obj: Any) -> int:
    raw = json.dumps(obj, allow_nan=False, separators=(",", ":")).encode("utf-8")
    # Conservative 3 bytes/token estimate for structured JSON keys and prompts.
    return max(1, math.ceil(len(raw) / 3))


def _composite_alpha_bgr(color_bgr: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Composite BGRA onto a contrasting flat matte (matching `imaging.read_image`)."""
    if alpha.min() == 255:
        return color_bgr
    gray = cv.cvtColor(color_bgr, cv.COLOR_BGR2GRAY)
    weight = alpha.astype(np.uint16)
    total_w = int(weight.sum())
    dark = int((weight * gray).sum()) < 128 * total_w if total_w > 0 else False
    matte = 255 if dark else 0
    opacity = weight[:, :, None]
    return ((color_bgr.astype(np.uint16) * opacity + matte * (255 - opacity) + 127) // 255).astype(
        np.uint8
    )


def normalize_bgr(image: np.ndarray | PILImage.Image | str | Path) -> np.ndarray:
    """Return an upright, 3-channel uint8 BGR image with alpha matte compositing."""
    if isinstance(image, (str, Path)):
        path = Path(image)
        if not path.is_file():
            raise ValueError(f"Image file not found: {path}")
        loaded = read_image(path)
        return np.ascontiguousarray(loaded, dtype=np.uint8)

    if isinstance(image, PILImage.Image):
        upright = ImageOps.exif_transpose(image)
        if upright.mode.startswith("I;16"):
            gray = (np.asarray(upright) >> 8).astype(np.uint8)
            return np.ascontiguousarray(cv.cvtColor(gray, cv.COLOR_GRAY2BGR))
        rgba = np.asarray(upright.convert("RGBA"))
        color = cv.cvtColor(rgba, cv.COLOR_RGBA2BGR)
        return np.ascontiguousarray(_composite_alpha_bgr(color, rgba[:, :, 3]))

    if isinstance(image, np.ndarray):
        if image.size == 0:
            raise ValueError("Image array must be non-empty")
        if image.dtype != np.uint8:
            raise ValueError(f"Image array must have dtype uint8 (got {image.dtype})")
        if image.ndim == 2:
            return np.ascontiguousarray(cv.cvtColor(image, cv.COLOR_GRAY2BGR))
        if image.ndim == 3 and image.shape[2] == 3:
            return np.ascontiguousarray(image)
        if image.ndim == 3 and image.shape[2] == 4:
            return np.ascontiguousarray(_composite_alpha_bgr(image[:, :, :3], image[:, :, 3]))
        raise ValueError(f"Unsupported image array shape: {image.shape}")

    raise ValueError(f"Unsupported image type: {type(image).__name__}")


@dataclass(frozen=True)
class PreparedImage:
    """Encoded Jev 1.14 image guaranteed inside [280, 1568] px and <= 16 MiB."""

    data: bytes
    mime: str
    width: int
    height: int
    frame: tuple[float, float, float, float]
    orig_wh: tuple[int, int]
    estimated_visual_tokens: int


def prepare_image(
    image: np.ndarray | PILImage.Image | str | Path,
    *,
    max_side: int = MAX_SIDE,
    upscale_to: int | None = None,
    pad_color: tuple[int, int, int] = (0, 0, 0),
    fmt: str = "PNG",
) -> PreparedImage:
    """Prepare any image strictly upright into Jev [280, 1568] px PNG or baseline JPEG.

    Records exact normalized content `frame = (fx, fy, fw, fh)` inside any padded
    canvas so `unmap_box` recovers exact original pixel coordinates.
    """
    max_s = _require_pos_int(max_side, "max_side")
    if not MIN_SIDE <= max_s <= MAX_SIDE:
        raise ValueError(f"max_side must be in [{MIN_SIDE}, {MAX_SIDE}] (got {max_s})")
    if upscale_to is not None:
        up_s = _require_pos_int(upscale_to, "upscale_to")
        if not MIN_SIDE <= up_s <= max_s:
            raise ValueError(f"upscale_to must be in [{MIN_SIDE}, {max_s}] (got {up_s})")
    else:
        up_s = None

    fmt_key = fmt.strip().upper()
    if fmt_key not in ("PNG", "JPEG", "JPG"):
        raise ValueError(f"Unsupported image format: {fmt!r} (use 'PNG' or 'JPEG')")
    if len(pad_color) != 3 or any(
        isinstance(c, bool) or not isinstance(c, int) or not 0 <= c <= 255 for c in pad_color
    ):
        raise ValueError(f"pad_color must be 3 ints in 0..255 (got {pad_color!r})")

    bgr = normalize_bgr(image)
    oh, ow = bgr.shape[:2]
    if ow < 1 or oh < 1:
        raise ValueError(f"Image has degenerate dimensions: {ow}x{oh}")

    work = bgr
    w, h = ow, oh

    if up_s is not None and max(w, h) < up_s:
        scale = up_s / max(w, h)
        nw = max(1, min(max_s, round(w * scale)))
        nh = max(1, min(max_s, round(h * scale)))
        work = cv.resize(work, (nw, nh), interpolation=cv.INTER_CUBIC)
        h, w = work.shape[:2]

    if max(w, h) > max_s:
        scale = max_s / max(w, h)
        nw = max(1, min(max_s, round(w * scale)))
        nh = max(1, min(max_s, round(h * scale)))
        work = cv.resize(work, (nw, nh), interpolation=cv.INTER_AREA)
        h, w = work.shape[:2]

    frame = (0.0, 0.0, 1.0, 1.0)
    if min(w, h) < MIN_SIDE:
        cw, ch = max(w, MIN_SIDE), max(h, MIN_SIDE)
        canvas = np.empty((ch, cw, 3), dtype=np.uint8)
        canvas[:, :] = pad_color
        ox, oy = (cw - w) // 2, (ch - h) // 2
        canvas[oy : oy + h, ox : ox + w] = work
        frame = (ox / cw, oy / ch, w / cw, h / ch)
        work = canvas
        h, w = ch, cw

    validate_image_dimensions(w, h)

    if fmt_key in ("JPEG", "JPG"):
        ok, encoded = cv.imencode(
            ".jpg",
            work,
            [cv.IMWRITE_JPEG_QUALITY, 90, cv.IMWRITE_JPEG_PROGRESSIVE, 0],
        )
        mime = "image/jpeg"
    else:
        ok, encoded = cv.imencode(".png", work, [cv.IMWRITE_PNG_COMPRESSION, 1])
        mime = "image/png"

    if not ok:
        raise ValueError(f"Failed to encode image as {fmt_key}")
    raw = encoded.tobytes()
    if len(raw) > MAX_SINGLE_FILE_BYTES:
        raise ValueError(
            f"Encoded image ({len(raw)} B) exceeds 16 MiB single-file Jev limit"
        )
    return PreparedImage(
        data=raw,
        mime=mime,
        width=w,
        height=h,
        frame=frame,
        orig_wh=(ow, oh),
        estimated_visual_tokens=estimate_visual_tokens(w, h),
    )


def _validate_box_dict(box: Mapping[str, Any], name: str = "box") -> tuple[float, float, float, float]:
    if not isinstance(box, Mapping):
        raise TypeError(f"{name} must be a mapping")
    for key in ("left", "top", "right", "bottom"):
        if key not in box:
            raise ValueError(f"{name} missing required key {key!r}")
    left = _require_probability(box["left"], f"{name}.left")
    top = _require_probability(box["top"], f"{name}.top")
    right = _require_probability(box["right"], f"{name}.right")
    bottom = _require_probability(box["bottom"], f"{name}.bottom")
    if right < left or bottom < top:
        raise ValueError(
            f"Inverted {name}: left={left}, right={right}, top={top}, bottom={bottom}"
        )
    return left, top, right, bottom


def unmap_box(
    box: Mapping[str, Any],
    frame: tuple[float, float, float, float],
    region: Mapping[str, Any],
) -> dict[str, float] | None:
    """Map a normalized Jev `box` through canvas `frame` into `region`.

    Returns `None` if the predicted box misses the content frame or has zero area.
    """
    left, top, right, bottom = _validate_box_dict(box, "box")
    if len(frame) != 4:
        raise ValueError(f"frame must have 4 elements (got {len(frame)})")
    fx, fy, fw, fh = (
        _require_finite_number(frame[0], "frame.fx"),
        _require_finite_number(frame[1], "frame.fy"),
        _require_finite_number(frame[2], "frame.fw"),
        _require_finite_number(frame[3], "frame.fh"),
    )
    if fx < 0.0 or fy < 0.0 or fw <= 0.0 or fh <= 0.0 or fx + fw > 1.0 + 1e-9 or fy + fh > 1.0 + 1e-9:
        raise ValueError(f"Invalid normalized content frame: {frame!r}")

    if not isinstance(region, Mapping):
        raise TypeError("region must be a mapping")
    for key in ("left", "top", "right", "bottom"):
        if key not in region:
            raise ValueError(f"region missing required key {key!r}")
    r_left = _require_finite_number(region["left"], "region.left")
    r_top = _require_finite_number(region["top"], "region.top")
    r_right = _require_finite_number(region["right"], "region.right")
    r_bottom = _require_finite_number(region["bottom"], "region.bottom")
    rw = r_right - r_left
    rh = r_bottom - r_top
    if rw <= 0.0 or rh <= 0.0:
        raise ValueError("region must have positive width and height")

    clamped_l = max(left, fx)
    clamped_r = min(right, fx + fw)
    clamped_t = max(top, fy)
    clamped_b = min(bottom, fy + fh)
    if clamped_r <= clamped_l or clamped_b <= clamped_t:
        return None

    return {
        "left": r_left + ((clamped_l - fx) / fw) * rw,
        "top": r_top + ((clamped_t - fy) / fh) * rh,
        "right": r_left + ((clamped_r - fx) / fw) * rw,
        "bottom": r_top + ((clamped_b - fy) / fh) * rh,
    }


def unmap_box_xywh(
    box: Mapping[str, Any],
    frame: tuple[float, float, float, float],
    region_xywh: tuple[int, int, int, int],
    *,
    board_wh: tuple[int, int] | None = None,
) -> tuple[int, int, int, int] | None:
    """Map normalized Jev `box` + padding `frame` + crop `region_xywh` to board `[x, y, w, h]`."""
    rx, ry, rw, rh = region_xywh
    if rw <= 0 or rh <= 0:
        raise ValueError(f"region_xywh must have positive w, h (got {region_xywh!r})")
    mapped = unmap_box(
        box,
        frame,
        {"left": float(rx), "top": float(ry), "right": float(rx + rw), "bottom": float(ry + rh)},
    )
    if mapped is None:
        return None
    x0 = round(mapped["left"])
    y0 = round(mapped["top"])
    x1 = round(mapped["right"])
    y1 = round(mapped["bottom"])
    if board_wh is not None:
        bw, bh = _require_pos_int(board_wh[0], "board_w"), _require_pos_int(board_wh[1], "board_h")
        x0 = max(0, min(bw, x0))
        x1 = max(0, min(bw, x1))
        y0 = max(0, min(bh, y0))
        y1 = max(0, min(bh, y1))
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1 - x0, y1 - y0)


def box_iou_xywh(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    """Intersection-over-Union of two `[x, y, w, h]` boxes."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    if aw <= 0 or ah <= 0 or bw <= 0 or bh <= 0:
        return 0.0
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return float(inter / union) if union > 0 else 0.0


def _json_depth(obj: Any, *, max_depth: int = MAX_JSON_DEPTH) -> int:
    """Iteratively compute JSON container nesting depth, short-circuiting past `max_depth`."""
    stack: list[tuple[Any, int]] = [(obj, 0)]
    deepest = 0
    while stack:
        node, depth = stack.pop()
        if isinstance(node, dict):
            next_depth = depth + 1
            if next_depth > deepest:
                deepest = next_depth
                if deepest > max_depth:
                    return deepest
            for val in node.values():
                if isinstance(val, (dict, list, tuple)):
                    stack.append((val, next_depth))
        elif isinstance(node, (list, tuple)):
            next_depth = depth + 1
            if next_depth > deepest:
                deepest = next_depth
                if deepest > max_depth:
                    return deepest
            for item in node:
                if isinstance(item, (dict, list, tuple)):
                    stack.append((item, next_depth))
    return deepest


def _validate_entry_type(value: Any, name: str, *, allow_null: bool = True) -> None:
    """Enforce OpenAPI `EntryType` (`string | object | array`, optional `null`)."""
    if value is None:
        if not allow_null:
            raise ValueError(f"{name} cannot be null")
        return
    if not isinstance(value, (str, dict, list)):
        raise TypeError(
            f"{name} must be a string, object, or array (got {type(value).__name__})"
        )


def _iter_visible_strings(obj: Any) -> list[str]:
    """Collect model-visible JSON string values (ignoring object keys)."""
    out: list[str] = []
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, dict):
        for value in obj.values():
            out.extend(_iter_visible_strings(value))
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            out.extend(_iter_visible_strings(item))
    return out


@dataclass(frozen=True)
class PreparedRequest:
    """Validated, OpenAPI-compliant Jev 1.14 request envelope + multipart images."""

    body: dict[str, Any]
    headers: dict[str, str]
    images: dict[str, PreparedImage]
    part_names: dict[str, str]
    uses_by_ref: dict[str, int]
    wire_bytes: int
    expanded_bytes: int
    estimated_per_request_tokens: int
    estimated_per_question_tokens: int
    estimated_cost_usd: float

    def summary(self) -> dict[str, Any]:
        """Return a JSON-serializable, secret-free summary of this request."""
        return {
            "model": self.body["model"],
            "headers": dict(self.headers),
            "question_names": list(self.body["questions"].keys()),
            "question_count": len(self.body["questions"]),
            "asset_count": len(self.images),
            "uses_by_ref": dict(self.uses_by_ref),
            "wire_bytes": self.wire_bytes,
            "expanded_bytes": self.expanded_bytes,
            "estimated_per_request_tokens": self.estimated_per_request_tokens,
            "estimated_per_question_tokens": self.estimated_per_question_tokens,
            "estimated_cost_usd": self.estimated_cost_usd,
        }


def build_multipart_parts(req: PreparedRequest) -> list[tuple[str, tuple[str | None, bytes, str]]]:
    """Build exact `requests` multipart parts (`request` first, then 1-to-1 image parts)."""
    payload = json.dumps(req.body, allow_nan=False, separators=(",", ":")).encode("utf-8")
    parts: list[tuple[str, tuple[str | None, bytes, str]]] = [
        ("request", (None, payload, "application/json"))
    ]
    for ref_key, image in req.images.items():
        part_name = req.part_names[ref_key]
        ext = "jpg" if image.mime == "image/jpeg" else "png"
        parts.append((part_name, (f"{part_name}.{ext}", image.data, image.mime)))
    return parts


def prepare_request(
    *,
    state: Any,
    questions: dict[str, dict[str, Any]],
    images: Mapping[str, PreparedImage] | None = None,
    part_names: Mapping[str, str] | None = None,
    model: str = MODEL,
    allow_long_context: bool = False,
) -> PreparedRequest:
    """Assemble and strictly validate a Jev 1.14 System One request before sending."""
    if not isinstance(model, str):
        raise TypeError("model must be a string")
    if not model.strip():
        raise ValueError("model must be a non-empty string")
    if not isinstance(state, (str, dict, list)):
        raise TypeError("state must be a string, JSON object, or JSON array")
    if not isinstance(questions, dict) or not questions:
        raise ValueError("questions must be a non-empty dict")

    has_box = False
    for q_name, q in questions.items():
        if not isinstance(q_name, str) or not q_name:
            raise ValueError(f"Invalid question name: {q_name!r}")
        if not isinstance(q, dict) or "type" not in q:
            raise ValueError(f"Question {q_name!r} must be a dict with a 'type'")
        if "instructions" in q:
            _validate_entry_type(q["instructions"], f"{q_name}.instructions", allow_null=True)
        kind = q["type"]
        if kind not in ("noul", "choice", "score", "box"):
            raise ValueError(f"Unsupported question type {kind!r} on {q_name!r}")
        if kind == "box":
            has_box = True
            if "criteria" in q:
                raise ValueError(f"Box question {q_name!r} must not include 'criteria'")
        elif kind == "choice":
            crit = q.get("criteria")
            if not isinstance(crit, dict) or not 1 <= len(crit) <= 255:
                raise ValueError(f"Choice question {q_name!r} requires 1..255 criteria keys")
            for opt_k, opt_v in crit.items():
                if not isinstance(opt_k, str) or not opt_k:
                    raise ValueError(f"Invalid choice option key on {q_name!r}: {opt_k!r}")
                _validate_entry_type(opt_v, f"{q_name}.criteria[{opt_k!r}]", allow_null=True)
        elif kind == "score":
            crit = q.get("criteria")
            if not isinstance(crit, list) or not 1 <= len(crit) <= 10:
                raise ValueError(f"Score question {q_name!r} requires 1..10 criteria levels")
            for idx, item in enumerate(crit):
                _validate_entry_type(item, f"{q_name}.criteria[{idx}]", allow_null=False)
        elif kind == "noul" and q.get("criteria") is not None:
            crit = q["criteria"]
            if not isinstance(crit, dict) or not set(crit.keys()).issubset({"true", "false"}):
                raise ValueError(f"Noul question {q_name!r} criteria keys must be true/false")
            for branch_k, branch_v in crit.items():
                _validate_entry_type(branch_v, f"{q_name}.criteria[{branch_k!r}]", allow_null=True)

    img_map = dict(images or {})
    if has_box and not img_map:
        raise ValueError("Box questions require at least one image asset")

    resolved_parts: dict[str, str] = {}
    assets: dict[str, dict[str, str]] = {}
    if img_map:
        keys = list(img_map.keys())
        total_key_bytes = 0
        for ref_key in keys:
            if not isinstance(ref_key, str) or not ref_key.strip():
                raise ValueError(f"Image ref key must be non-empty non-whitespace (got {ref_key!r})")
            kb = len(ref_key.encode("utf-8"))
            if kb > MAX_REF_KEY_BYTES:
                raise ValueError(f"Image ref key {ref_key!r} exceeds 1024 UTF-8 bytes")
            total_key_bytes += kb
        if total_key_bytes > MAX_ALL_REF_KEYS_BYTES:
            raise ValueError("Combined image reference keys exceed 65,536 UTF-8 bytes")
        if any(a in b for a in keys for b in keys if a != b):
            raise ValueError("Overlapping image reference keys detected")

        used_part_names: set[str] = set()
        for idx, (ref_key, prep_img) in enumerate(img_map.items()):
            validate_image_dimensions(prep_img.width, prep_img.height)
            if len(prep_img.data) > MAX_SINGLE_FILE_BYTES:
                raise ValueError(f"Asset {ref_key!r} exceeds 16 MiB single-file limit")
            pname = (
                part_names[ref_key]
                if part_names is not None and ref_key in part_names
                else f"img_part_{idx:03d}"
            )
            if not isinstance(pname, str) or not pname.strip() or pname == "request":
                raise ValueError(f"Invalid or reserved multipart part name: {pname!r}")
            if pname in used_part_names:
                raise ValueError(f"Duplicate multipart part name: {pname!r}")
            used_part_names.add(pname)
            resolved_parts[ref_key] = pname
            assets[ref_key] = {"type": "image", "part": pname}

    body: dict[str, Any] = {
        "model": model,
        "state": state,
        "questions": questions,
    }
    if assets:
        body["assets"] = assets

    # Enforce JSON depth <= 64 and finite numbers (`allow_nan=False`).
    if _json_depth(body) > MAX_JSON_DEPTH:
        raise ValueError(f"Request JSON nesting depth exceeds {MAX_JSON_DEPTH}")
    for section_name, section in (("state", state), ("questions", questions)):
        if _json_depth(section) > MAX_JSON_DEPTH:
            raise ValueError(f"Request {section_name} nesting depth exceeds {MAX_JSON_DEPTH}")
    payload_bytes = json.dumps(body, allow_nan=False, separators=(",", ":")).encode("utf-8")

    # Count occurrences in model-visible string values only.
    state_strings = _iter_visible_strings(state)
    q_strings_map: dict[str, list[str]] = {
        q_name: _iter_visible_strings((q.get("instructions"), q.get("criteria")))
        for q_name, q in questions.items()
    }

    uses_by_ref: dict[str, int] = {}
    state_uses_by_ref: dict[str, int] = {}
    q_uses_by_ref: dict[str, dict[str, int]] = {q_name: {} for q_name in questions}

    total_unique_image_bytes = 0
    expanded_bytes = len(payload_bytes)
    for ref_key, prep_img in img_map.items():
        s_uses = sum(text.count(ref_key) for text in state_strings)
        state_uses_by_ref[ref_key] = s_uses
        q_total = 0
        for q_name, q_strs in q_strings_map.items():
            cnt = sum(text.count(ref_key) for text in q_strs)
            q_uses_by_ref[q_name][ref_key] = cnt
            q_total += cnt
        total_uses = s_uses + q_total
        if total_uses < 1:
            raise ValueError(f"Unused image asset placeholder: {ref_key!r}")
        uses_by_ref[ref_key] = total_uses
        total_unique_image_bytes += len(prep_img.data)
        expanded_bytes += total_uses * len(prep_img.data)

    if total_unique_image_bytes > MAX_BODY_BYTES:
        raise ValueError(
            f"Combined image bytes ({total_unique_image_bytes} B) exceed 32 MiB limit"
        )
    if expanded_bytes > MAX_BODY_BYTES:
        raise ValueError(f"Expanded request ({expanded_bytes} B) exceeds 32 MiB limit")

    # Estimate per-request and per-question token budgets.
    state_vis_tokens = sum(
        state_uses_by_ref[k] * img_map[k].estimated_visual_tokens for k in img_map
    )
    state_txt_tokens = _estimate_text_tokens(state)
    per_q_totals: list[int] = []
    sum_q_tokens = 0
    for q_name, q in questions.items():
        q_vis = sum(
            q_uses_by_ref[q_name][k] * img_map[k].estimated_visual_tokens for k in img_map
        )
        q_txt = _estimate_text_tokens(q)
        per_q_totals.append(state_vis_tokens + state_txt_tokens + q_vis + q_txt)
        sum_q_tokens += q_vis + q_txt

    est_per_q = max(per_q_totals)
    est_per_req = state_vis_tokens + state_txt_tokens + sum_q_tokens

    needs_long_ctx = (
        est_per_req > DEFAULT_PER_REQUEST_CONTEXT_TOKENS
        or est_per_q > DEFAULT_PER_QUESTION_CONTEXT_TOKENS
    )
    if needs_long_ctx and not allow_long_context:
        raise ValueError(
            f"Estimated context ({est_per_req} req / {est_per_q} per-q tokens) exceeds "
            f"default {DEFAULT_PER_REQUEST_CONTEXT_TOKENS}/{DEFAULT_PER_QUESTION_CONTEXT_TOKENS} "
            "limits without TypeSafe-Danger-Zone-Long-Context"
        )
    if est_per_req > LONG_CONTEXT_TOKENS or est_per_q > LONG_CONTEXT_TOKENS:
        raise ValueError(
            f"Estimated context ({est_per_req} req / {est_per_q} per-q tokens) exceeds "
            f"maximum {LONG_CONTEXT_TOKENS} long-context cap"
        )

    headers: dict[str, str] = {"User-Agent": USER_AGENT}
    if img_map or has_box:
        headers[IMAGES_HEADER_NAME] = "true"
    if needs_long_ctx and allow_long_context:
        headers[LONG_CONTEXT_HEADER_NAME] = "true"

    # Measure exact multipart framing size (or JSON size if pure text).
    if img_map:
        # Compute exact multipart wire bytes with standard boundary framing.
        draft = PreparedRequest(
            body=body,
            headers=headers,
            images=img_map,
            part_names=resolved_parts,
            uses_by_ref=uses_by_ref,
            wire_bytes=0,
            expanded_bytes=expanded_bytes,
            estimated_per_request_tokens=est_per_req,
            estimated_per_question_tokens=est_per_q,
            estimated_cost_usd=estimate_cost_usd(est_per_req),
        )
        prepared_http = requests.Request(
            "POST", ENDPOINT, headers=headers, files=build_multipart_parts(draft)
        ).prepare()
        wire_bytes = len(prepared_http.body) if prepared_http.body is not None else len(payload_bytes)
    else:
        wire_bytes = len(payload_bytes)

    if wire_bytes > MAX_BODY_BYTES:
        raise ValueError(f"Wire request body ({wire_bytes} B) exceeds 32 MiB limit")

    return PreparedRequest(
        body=body,
        headers=headers,
        images=img_map,
        part_names=resolved_parts,
        uses_by_ref=uses_by_ref,
        wire_bytes=wire_bytes,
        expanded_bytes=expanded_bytes,
        estimated_per_request_tokens=est_per_req,
        estimated_per_question_tokens=est_per_q,
        estimated_cost_usd=estimate_cost_usd(est_per_req),
    )


def _extract_score_probs(raw: Sequence[float] | Mapping[str, Any]) -> tuple[float, ...]:
    if isinstance(raw, Mapping):
        prob_map = raw.get("probabilities", raw)
        if not isinstance(prob_map, Mapping) or not prob_map:
            raise ValueError("Score answer missing non-empty 'probabilities' mapping")
        expected_keys = {str(i) for i in range(len(prob_map))}
        if set(prob_map.keys()) != expected_keys:
            raise ValueError(
                f"Score probabilities must have contiguous string keys 0..{len(prob_map) - 1}"
            )
        ordered = [
            _require_probability(prob_map[str(i)], f"probabilities[{i!r}]")
            for i in range(len(prob_map))
        ]
    else:
        ordered = [
            _require_probability(v, f"probabilities[{i}]")
            for i, v in enumerate(raw)
        ]
    if len(ordered) < 2:
        raise ValueError("Score probability distribution requires at least 2 levels")
    total = sum(ordered)
    if total <= 0.0 or not math.isclose(total, 1.0, rel_tol=1e-2, abs_tol=1e-2):
        raise ValueError(f"Score probabilities must sum to ~1.0 (got {total})")
    return tuple(p / total for p in ordered)


def score_mad_confidence(probabilities: Sequence[float] | Mapping[str, Any]) -> float:
    """Official Jev `score` MAD confidence: max(0, 1 - sum p_i |i - mode| / MAD_unif).

    Breaks exact modal ties conservatively (maximum MAD / minimum confidence across
    tied modes) so confidence is symmetric under level reversal.
    """
    probs = _extract_score_probs(probabilities)
    n = len(probs)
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


def expected_score(probabilities: Sequence[float] | Mapping[str, Any]) -> float:
    """Probability-weighted expected rubric score sum(i * p_i)."""
    probs = _extract_score_probs(probabilities)
    return sum(i * p for i, p in enumerate(probs))


@dataclass(frozen=True)
class ChoiceSummary:
    """Calibrated summary of a `choice` posterior (JSON-safe, finite)."""

    choice: str
    p_max: float
    p_second: float
    separation_ratio: float | None
    confidence: float
    probabilities: dict[str, float]


def summarize_choice_probs(probabilities: Mapping[str, float]) -> ChoiceSummary:
    """Compute top choice, runner-up probability, separation ratio, and choice confidence.

    Per TypeSafe confidence guidelines, `separation_ratio` is `p_max / p_second` only
    when a runner-up exists with nonzero probability; otherwise `None` (never `inf`).
    """
    if not isinstance(probabilities, Mapping) or not probabilities:
        raise ValueError("Choice probabilities must be a non-empty mapping")
    cleaned: dict[str, float] = {}
    for k, v in probabilities.items():
        if not isinstance(k, str) or not k:
            raise ValueError(f"Invalid choice key: {k!r}")
        cleaned[k] = _require_probability(v, f"probabilities[{k!r}]")
    total = sum(cleaned.values())
    if total <= 0.0 or not math.isclose(total, 1.0, rel_tol=2e-2, abs_tol=2e-2):
        raise ValueError(f"Choice probabilities must sum to ~1.0 (got {total})")
    normed = {k: v / total for k, v in cleaned.items()}
    ranked = sorted(normed.items(), key=lambda kv: (-kv[1], kv[0]))
    top_k, p_max = ranked[0]
    p_second = ranked[1][1] if len(ranked) > 1 else 0.0
    sep_ratio = (p_max / p_second) if (len(ranked) > 1 and p_second > 0.0) else None
    n = len(normed)
    conf = ((p_max - 1.0 / n) / (1.0 - 1.0 / n)) if n >= 2 else 1.0
    conf = max(0.0, min(1.0, conf))
    return ChoiceSummary(
        choice=top_k,
        p_max=p_max,
        p_second=p_second,
        separation_ratio=sep_ratio,
        confidence=conf,
        probabilities=normed,
    )


def validate_systemone_response(
    response: Any, questions: Mapping[str, Mapping[str, Any]]
) -> dict[str, Any]:
    """Strictly validate a Jev `/v1/systemone` response; never coerce errors."""
    if not isinstance(response, Mapping):
        raise TypeError("Jev response must be a JSON object")
    model_val = response.get("model")
    if not isinstance(model_val, str) or not model_val.strip():
        raise ValueError("Jev response missing non-empty string 'model'")
    if "answers" not in response or not isinstance(response["answers"], Mapping):
        raise ValueError("Jev response missing 'answers' object")
    answers = response["answers"]

    for q_name, q in questions.items():
        if q_name not in answers:
            raise ValueError(f"Jev response missing answer for question {q_name!r}")
        ans = answers[q_name]
        if not isinstance(ans, Mapping):
            raise TypeError(f"Answer for {q_name!r} must be an object")
        expected_type = q["type"]
        if ans.get("type") != expected_type:
            raise ValueError(
                f"Answer type mismatch for {q_name!r}: expected {expected_type!r}, "
                f"got {ans.get('type')!r}"
            )
        if expected_type == "noul":
            if "noul" not in ans:
                raise ValueError(f"Noul answer {q_name!r} missing 'noul' field")
            _require_probability(ans["noul"], f"{q_name}.noul")
        elif expected_type == "choice":
            criteria = q["criteria"]
            choice_val = ans.get("choice")
            if not isinstance(choice_val, str) or choice_val not in criteria:
                raise ValueError(f"Unknown or missing choice for {q_name!r}: {choice_val!r}")
            if "confidence" not in ans:
                raise ValueError(f"Choice answer {q_name!r} missing 'confidence'")
            _require_probability(ans["confidence"], f"{q_name}.confidence")
            probs = ans.get("probabilities")
            if not isinstance(probs, Mapping) or set(probs.keys()) != set(criteria.keys()):
                raise ValueError(
                    f"Choice probabilities keys mismatch for {q_name!r}"
                )
            summary = summarize_choice_probs(probs)
            reported_p = summary.probabilities[choice_val]
            if reported_p + 1e-6 < summary.p_max:
                raise ValueError(
                    f"Choice {choice_val!r} (p={reported_p:.6f}) is not maximal for {q_name!r} "
                    f"(max is {summary.choice!r} with p={summary.p_max:.6f})"
                )
        elif expected_type == "score":
            levels = q["criteria"]
            n_levels = len(levels)
            if "score" not in ans:
                raise ValueError(f"Score answer {q_name!r} missing 'score'")
            sc = _require_finite_number(ans["score"], f"{q_name}.score")
            if not 0.0 <= sc <= max(0, n_levels - 1) + 1e-6:
                raise ValueError(f"Score out of range [0, {n_levels - 1}] for {q_name!r}: {sc}")
            if "confidence" not in ans:
                raise ValueError(f"Score answer {q_name!r} missing 'confidence'")
            _require_probability(ans["confidence"], f"{q_name}.confidence")
            probs_map = ans.get("probabilities")
            if not isinstance(probs_map, Mapping):
                raise ValueError(f"Score answer {q_name!r} missing 'probabilities'")
            if len(probs_map) != n_levels:
                raise ValueError(
                    f"Score answer {q_name!r} has {len(probs_map)} levels, expected {n_levels}"
                )
            legend = ans.get("legend")
            expected_keys = {str(i) for i in range(n_levels)}
            if not isinstance(legend, Mapping) or set(legend.keys()) != expected_keys:
                raise ValueError(
                    f"Score answer {q_name!r} requires 'legend' with keys 0..{n_levels - 1}"
                )
            norm_probs = _extract_score_probs(probs_map)
            exp_sc = sum(i * p for i, p in enumerate(norm_probs))
            if abs(sc - exp_sc) > 0.05:
                raise ValueError(
                    f"Score answer {q_name!r} reported score={sc:.4f} disagrees with "
                    f"expected score={exp_sc:.4f} from probabilities"
                )
        elif expected_type == "box":
            if "box" not in ans:
                raise ValueError(f"Box answer {q_name!r} missing 'box'")
            _validate_box_dict(ans["box"], f"{q_name}.box")
            if "confidence" not in ans:
                raise ValueError(f"Box answer {q_name!r} missing 'confidence'")
            if ans["confidence"] is not None:
                _require_probability(ans["confidence"], f"{q_name}.confidence")

    usage = response.get("usage")
    if usage is not None:
        if not isinstance(usage, Mapping):
            raise TypeError("Jev response 'usage' must be an object")
        for tok_field in ("input_tokens", "output_tokens"):
            if tok_field in usage and usage[tok_field] is not None:
                _require_non_neg_int(usage[tok_field], f"usage.{tok_field}")

    return dict(response)


Transport = Callable[[PreparedRequest], dict[str, Any]]


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant in Jev response: {token!r}")


def read_api_key(key_file: Path | None = None) -> str:
    """Read TypeSafe API key ONLY when explicitly invoked for live calls.

    When `key_file` is explicitly provided, read that file directly (taking precedence
    over `TYPESAFE_API_KEY`). Otherwise check `TYPESAFE_API_KEY` (stripping BOM and
    whitespace), falling back to `typesafeAPI_key.txt`.
    """
    if key_file is not None:
        path = Path(key_file)
        if not path.is_file():
            raise ValueError(f"Specified TypeSafe API key file not found: {path}")
        key = path.read_text(encoding="utf-8-sig").strip()
        if not key:
            raise ValueError(f"Empty TypeSafe API key file: {path}")
        return key

    env_key = os.getenv("TYPESAFE_API_KEY", "").lstrip("\ufeff").strip()
    if env_key:
        return env_key
    default_path = Path("typesafeAPI_key.txt")
    if not default_path.is_file():
        raise ValueError(
            "Missing TypeSafe API key: set TYPESAFE_API_KEY or pass --key-file (or use --dry-run)."
        )
    key = default_path.read_text(encoding="utf-8-sig").strip()
    if not key:
        raise ValueError("Empty TypeSafe API key file.")
    return key


class LiveJevTransport:
    """Live HTTP transport for `POST /v1/systemone` with pooled session and retry on 429/529."""

    def __init__(
        self,
        api_key: str,
        *,
        endpoint: str = ENDPOINT,
        timeout: tuple[float, float] = (4.0, 20.0),
        max_retries: int = 3,
    ) -> None:
        if (
            not isinstance(api_key, str)
            or not api_key
            or not api_key.isascii()
            or not api_key.isprintable()
            or len(api_key.split()) != 1
        ):
            raise ValueError("Expected a single printable ASCII TypeSafe API key")
        self._api_key = api_key
        self._endpoint = endpoint
        self._timeout = timeout
        self._max_retries = _require_pos_int(max_retries, "max_retries")
        self._session = requests.Session()
        self.requests_sent = 0
        self.retries = 0
        self.upload_bytes = 0
        self.input_tokens = 0
        self.output_tokens = 0

    def close(self) -> None:
        self._session.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __call__(self, req: PreparedRequest) -> dict[str, Any]:
        headers = {**req.headers, "Authorization": f"Bearer {self._api_key}"}
        if req.images:
            prepared = requests.Request(
                "POST",
                self._endpoint,
                headers=headers,
                files=build_multipart_parts(req),
            ).prepare()
        else:
            payload = json.dumps(req.body, allow_nan=False, separators=(",", ":")).encode("utf-8")
            headers["Content-Type"] = "application/json"
            prepared = requests.Request(
                "POST",
                self._endpoint,
                headers=headers,
                data=payload,
            ).prepare()

        body_len = len(prepared.body) if prepared.body is not None else 0
        if body_len > MAX_BODY_BYTES:
            raise ValueError(f"Prepared HTTP body ({body_len} B) exceeds 32 MiB Jev limit")

        resp: requests.Response | None = None
        for attempt in range(self._max_retries):
            self.requests_sent += 1
            self.upload_bytes += body_len
            if attempt > 0:
                self.retries += 1
            resp = self._session.send(prepared, allow_redirects=False, timeout=self._timeout)
            if resp.status_code not in (429, 529) or attempt == self._max_retries - 1:
                break
            raw_retry = resp.headers.get("Retry-After", "").strip()
            if raw_retry:
                if not (raw_retry.isascii() and raw_retry.replace(".", "", 1).isdigit()):
                    break
                delay = float(raw_retry)
                if not math.isfinite(delay) or delay < 0.0 or delay > 15.0:
                    break
            else:
                delay = 0.5 * (2**attempt)
            time.sleep(delay)

        assert resp is not None
        if resp.status_code != 200:
            raise requests.HTTPError(f"Jev API returned HTTP {resp.status_code}")

        try:
            data = resp.json(parse_constant=_reject_json_constant)
        except ValueError as exc:
            raise ValueError(f"Malformed or non-standard JSON in Jev API response: {exc}") from None

        validated = validate_systemone_response(data, req.body["questions"])
        usage = validated.get("usage") or {}
        self.input_tokens += int(usage.get("input_tokens") or 0)
        self.output_tokens += int(usage.get("output_tokens") or 0)
        return validated


# ---------------------------------------------------------------------------
# Module A — Multimodal Metacognitive Search Controller
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BoardTelemetry:
    """Deterministic OpenCV telemetry fused into Module A's multimodal `state`."""

    board_wh: tuple[int, int]
    ref_wh: tuple[int, int]
    proposals: int
    median_px: float
    top_corr: float
    second_corr: float
    corr_margin: float
    bg_uniformity: float
    component_merge_ratio: float

    def semantic_summary(self) -> dict[str, str]:
        """Convert raw numbers to semantic buckets so Jev never compares floats."""
        if self.proposals == 0:
            density = "empty"
        elif self.proposals <= 12:
            density = "sparse"
        elif self.proposals <= 60:
            density = "moderate"
        elif self.proposals <= 200:
            density = "dense"
        else:
            density = "very_dense"

        if self.median_px < 16.0:
            scale_bucket = "tiny"
        elif self.median_px < 36.0:
            scale_bucket = "small"
        elif self.median_px <= 96.0:
            scale_bucket = "medium"
        else:
            scale_bucket = "large"

        if self.top_corr <= 0.0:
            corr_strength = "none"
        elif self.top_corr < 0.45:
            corr_strength = "weak"
        elif self.top_corr <= 0.72:
            corr_strength = "moderate"
        else:
            corr_strength = "strong"

        if self.corr_margin < 0.03:
            corr_sep = "none"
        elif self.corr_margin <= 0.10:
            corr_sep = "narrow"
        else:
            corr_sep = "clear"

        if self.bg_uniformity < 0.55:
            bg_clean = "cluttered_or_gradient"
        elif self.bg_uniformity <= 0.82:
            bg_clean = "moderately_textured"
        else:
            bg_clean = "uniform_clean"

        if self.component_merge_ratio < 0.12:
            merging = "isolated"
        elif self.component_merge_ratio <= 0.35:
            merging = "some_touching"
        else:
            merging = "heavily_merged"

        return {
            "proposal_density": density,
            "icon_scale_bucket": scale_bucket,
            "correlation_strength": corr_strength,
            "correlation_separation": corr_sep,
            "background_cleanliness": bg_clean,
            "component_merging": merging,
        }

    def to_state_dict(self) -> dict[str, Any]:
        """JSON-safe telemetry dictionary for Jev multimodal `state`."""
        return {
            "metrics": {
                "board_wh": list(self.board_wh),
                "ref_wh": list(self.ref_wh),
                "proposals": self.proposals,
                "median_px": round(self.median_px, 2),
                "top_corr": round(self.top_corr, 3),
                "corr_margin": round(self.corr_margin, 3),
                "bg_uniformity": round(self.bg_uniformity, 3),
                "component_merge_ratio": round(self.component_merge_ratio, 3),
            },
            "semantic_summary": self.semantic_summary(),
        }


def _foreground_contrast(image_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Polarity-agnostic foreground ink map and binary mask."""

    def _contrast(bg_bgr: tuple[int, int, int]) -> tuple[np.ndarray, float, np.ndarray]:
        diff = cv.absdiff(image_bgr, bg_bgr)
        b, g, r = cv.split(diff)
        ink = cv.max(cv.max(b, g), r)
        cut, binary = cv.threshold(ink, 0, 255, cv.THRESH_OTSU)
        return ink, float(cut), binary

    sample = cv.resize(image_bgr, (64, 64), interpolation=cv.INTER_NEAREST).reshape(-1, 3)
    mode_bg = (
        int(np.bincount(sample[:, 0]).argmax()),
        int(np.bincount(sample[:, 1]).argmax()),
        int(np.bincount(sample[:, 2]).argmax()),
    )
    ink, cut, binary = _contrast(mode_bg)
    if cv.countNonZero(binary) > ink.size / 2:
        med = np.median(sample, axis=0)
        ink, cut, _ = _contrast((int(med[0]), int(med[1]), int(med[2])))
    noise = float(cv.mean(ink, cv.compare(ink, int(cut), cv.CMP_LE))[0])
    thresh = round((noise + cut) / 2.0)
    mask = cv.compare(ink, thresh, cv.CMP_GT)
    return cv.subtract(ink, int(noise)), mask


def _fit_gray_descriptor(patch: np.ndarray, side: int = 24, margin: int = 1) -> np.ndarray:
    h, w = patch.shape[:2]
    scale = (side - 2 * margin) / max(1, h, w)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    ox, oy = (side - nw) // 2, (side - nh) // 2
    canvas = np.zeros((side, side), dtype=np.uint8)
    method = cv.INTER_AREA if scale < 1.0 else cv.INTER_LINEAR
    canvas[oy : oy + nh, ox : ox + nw] = cv.resize(patch, (nw, nh), interpolation=method)
    return cv.GaussianBlur(canvas, (3, 3), 0).astype(np.float32)


def extract_board_telemetry(
    board: np.ndarray | PILImage.Image | str | Path,
    reference: np.ndarray | PILImage.Image | str | Path,
) -> BoardTelemetry:
    """Extract deterministic OpenCV telemetry from any board + reference image pair."""
    board_bgr = normalize_bgr(board)
    ref_bgr = normalize_bgr(reference)
    bh, bw = board_bgr.shape[:2]
    rh, rw = ref_bgr.shape[:2]

    ink, mask = _foreground_contrast(board_bgr)
    ref_ink, ref_mask = _foreground_contrast(ref_bgr)
    rx, ry, rbw, rbh = cv.boundingRect(ref_mask)
    ref_crop = ref_ink if rbw <= 0 or rbh <= 0 else ref_ink[ry : ry + rbh, rx : rx + rbw]

    bg_mask = mask == 0
    if int(np.count_nonzero(bg_mask)) >= 16:
        bg_pixels = board_bgr[bg_mask].astype(np.float32)
        bg_std = float(np.mean(np.std(bg_pixels, axis=0)))
    else:
        bg_std = float(np.mean(np.std(board_bgr.astype(np.float32).reshape(-1, 3), axis=0)))
    bg_uniformity = max(0.0, min(1.0, 1.0 - bg_std / 64.0))

    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    boxes = [b for b in map(cv.boundingRect, contours) if min(b[2], b[3]) >= 3]

    if not boxes:
        return BoardTelemetry(
            board_wh=(bw, bh),
            ref_wh=(rw, rh),
            proposals=0,
            median_px=0.0,
            top_corr=0.0,
            second_corr=0.0,
            corr_margin=0.0,
            bg_uniformity=bg_uniformity,
            component_merge_ratio=0.0,
        )

    sides = [float(max(b[2], b[3])) for b in boxes]
    areas = [float(b[2] * b[3]) for b in boxes]
    median_px = float(np.median(sides))
    median_area = max(1.0, float(np.median(areas)))
    board_area = float(bw * bh)

    merged_count = 0
    for _bx, _by, w, h in boxes:
        area = float(w * h)
        aspect = max(w, h) / max(1.0, float(min(w, h)))
        is_oversized = area > 3.0 * median_area or area > 0.15 * board_area
        is_elongated = aspect > 2.6
        if is_oversized or is_elongated:
            merged_count += 1
    merge_ratio = merged_count / len(boxes)

    # Score up to 4096 proposals directly; if an extreme noisy board exceeds 4096,
    # retain proposals closest in log-area to median icon scale rather than giant blobs.
    max_scored_boxes = 4096
    scored_boxes = (
        boxes
        if len(boxes) <= max_scored_boxes
        else sorted(
            boxes,
            key=lambda b: abs(math.log(max(1.0, float(b[2] * b[3])) / median_area)),
        )[:max_scored_boxes]
    )
    patches = [ink[y : y + h, x : x + w] for x, y, w, h in scored_boxes]
    templates = [np.rot90(ref_crop, k) for k in range(4)]
    descs = np.stack([_fit_gray_descriptor(p) for p in patches + templates])
    rows = descs.reshape(len(descs), -1)
    rows -= rows.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    rows /= np.clip(norms, 1e-6, None)
    n = len(patches)
    sim_matrix = np.einsum("ij,kj->ik", rows[:n], rows[n:])
    best_per_box = np.sort(sim_matrix.max(axis=1))[::-1]
    top_corr = float(max(0.0, min(1.0, best_per_box[0])))
    second_corr = float(max(0.0, min(1.0, best_per_box[1]))) if len(best_per_box) >= 2 else 0.0
    corr_margin = max(0.0, top_corr - second_corr)

    return BoardTelemetry(
        board_wh=(bw, bh),
        ref_wh=(rw, rh),
        proposals=len(boxes),
        median_px=median_px,
        top_corr=top_corr,
        second_corr=second_corr,
        corr_margin=corr_margin,
        bg_uniformity=bg_uniformity,
        component_merge_ratio=merge_ratio,
    )


def build_route_request(
    board: np.ndarray | PILImage.Image | str | Path,
    reference: np.ndarray | PILImage.Image | str | Path,
    telemetry: BoardTelemetry | None = None,
    *,
    overview_max_side: int = 896,
    ref_side: int = MIN_SIDE,
    balance_choice_order: bool = True,
) -> tuple[PreparedRequest, BoardTelemetry]:
    """Build ONE multimodal shared-state Jev 1.14 request for Module A search routing."""
    board_bgr = normalize_bgr(board)
    ref_bgr = normalize_bgr(reference)
    tel = telemetry if telemetry is not None else extract_board_telemetry(board_bgr, ref_bgr)

    overview_img = prepare_image(board_bgr, max_side=overview_max_side, fmt="JPEG")
    ref_img = prepare_image(ref_bgr, max_side=ref_side, upscale_to=ref_side, fmt="PNG")

    board_ref = "<img:board_overview>"
    target_ref = "<img:reference>"

    scene_criteria: dict[str, str] = {
        "clean_isolated_icons": (
            "Well-separated icons on a mostly uniform background where individual "
            "shapes stand apart cleanly."
        ),
        "dense_or_touching": (
            "Many tightly packed, overlapping, touching, or merged icons where "
            "adjacent contours blend together."
        ),
        "noisy_gradient_or_cluttered": (
            "Textured, noisy, patterned, or strong-gradient background with visual "
            "clutter surrounding the icons."
        ),
        "extreme_scale_or_tiny": (
            "Very small, low-resolution, or extreme-scale icons where fine stroke "
            "details are barely legible in the overview."
        ),
    }

    mult_criteria: dict[str, str] = {
        "none": "Zero copies of `reference` appear anywhere in `board_overview`.",
        "one": "Exactly one copy of `reference` appears in `board_overview`.",
        "several": "Two or more copies of `reference` appear in `board_overview`.",
    }

    questions: dict[str, dict[str, Any]] = {
        "target_present": {
            "type": "noul",
            "instructions": (
                "Does `board_overview` contain at least one icon matching `reference`?"
            ),
            "criteria": {
                "true": (
                    "At least one visible icon in `board_overview` matches `reference` "
                    "in overall silhouette and stroke layout, allowing for blur or rotation."
                ),
                "false": (
                    "Every visible icon in `board_overview` has a different symbol "
                    "structure from `reference`, or the board is empty."
                ),
            },
        },
        "scene_regime": {
            "type": "choice",
            "instructions": (
                "Which single visual regime best describes `board_overview` and "
                "`cv_telemetry.semantic_summary` for locating `reference`?"
            ),
            "criteria": scene_criteria,
        },
        "multiplicity": {
            "type": "choice",
            "instructions": (
                "How many copies of `reference` appear in `board_overview`?"
            ),
            "criteria": mult_criteria,
        },
        "needs_rotation": {
            "type": "noul",
            "instructions": (
                "Are icons in `board_overview` rotated away from the upright "
                "orientation of `reference`?"
            ),
            "criteria": {
                "true": (
                    "Visible icons in `board_overview` appear turned sideways, upside "
                    "down, or tilted relative to `reference`."
                ),
                "false": (
                    "Visible icons in `board_overview` sit upright in the same "
                    "orientation as `reference`."
                ),
            },
        },
        "cv_shortlist_reliable": {
            "type": "noul",
            "instructions": (
                "Can foreground contour segmentation cleanly isolate single icons in "
                "`board_overview` given `cv_telemetry.semantic_summary`?"
            ),
            "criteria": {
                "true": (
                    "Icons have clear contrast, minimal merging, and legible pixel "
                    "size so contour boxes isolate single symbols reliably."
                ),
                "false": (
                    "Heavy background clutter, touching shapes, or tiny icon scale "
                    "prevent contour boxes from isolating single symbols reliably."
                ),
            },
        },
        "visual_difficulty": {
            "type": "score",
            "instructions": (
                "Rate the visual search difficulty of locating `reference` inside "
                "`board_overview` given icon clarity, crowding, and background complexity."
            ),
            "criteria": list(VISUAL_DIFFICULTY_RUBRIC),
        },
    }

    if balance_choice_order:
        # Output tokens are free and `state` is paid once: reversed-order duplicates
        # measure and neutralize choice option-order bias with zero extra latency.
        questions["scene_regime_rev"] = {
            "type": "choice",
            "instructions": questions["scene_regime"]["instructions"],
            "criteria": dict(reversed(list(scene_criteria.items()))),
        }
        questions["multiplicity_rev"] = {
            "type": "choice",
            "instructions": questions["multiplicity"]["instructions"],
            "criteria": dict(reversed(list(mult_criteria.items()))),
        }

    state = {
        "board_overview": board_ref,
        "reference": target_ref,
        "cv_telemetry": tel.to_state_dict(),
    }
    req = prepare_request(
        state=state,
        questions=questions,
        images={board_ref: overview_img, target_ref: ref_img},
        part_names={board_ref: "part_board_overview", target_ref: "part_reference"},
    )
    return req, tel


@dataclass(frozen=True)
class SearchPlan:
    """Deterministic search execution plan chosen from calibrated Jev posteriors."""

    strategy: str
    enable_rotation_search: bool
    escalated_for_uncertainty: bool
    estimated_calls: int
    estimated_input_tokens: int
    estimated_cost_usd: float
    target_present: float
    scene_regime: str
    scene_regime_p_max: float
    scene_regime_separation_ratio: float | None
    multiplicity: str
    multiplicity_p_max: float
    multiplicity_separation_ratio: float | None
    needs_rotation: float
    cv_shortlist_reliable: float
    visual_difficulty_score: float
    visual_difficulty_mad_confidence: float
    order_disagreement: bool
    reasoning_trace: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _merge_balanced_choice(
    answers: Mapping[str, Any], primary_key: str, reverse_key: str, allowed_keys: Sequence[str]
) -> tuple[ChoiceSummary, bool]:
    primary_ans = answers.get(primary_key)
    if not isinstance(primary_ans, Mapping) or primary_ans.get("type") != "choice":
        raise ValueError(f"Missing or invalid choice answer {primary_key!r}")
    p_probs = primary_ans.get("probabilities")
    if not isinstance(p_probs, Mapping) or set(p_probs.keys()) != set(allowed_keys):
        raise ValueError(f"Choice answer {primary_key!r} probabilities keys mismatch")
    fwd = summarize_choice_probs(p_probs)

    if reverse_key not in answers:
        return fwd, False

    rev_ans = answers[reverse_key]
    if not isinstance(rev_ans, Mapping) or rev_ans.get("type") != "choice":
        raise ValueError(f"Invalid reversed choice answer {reverse_key!r}")
    r_probs = rev_ans.get("probabilities")
    if not isinstance(r_probs, Mapping) or set(r_probs.keys()) != set(allowed_keys):
        raise ValueError(f"Choice answer {reverse_key!r} probabilities keys mismatch")
    rev = summarize_choice_probs(r_probs)

    averaged = {
        k: 0.5 * (fwd.probabilities[k] + rev.probabilities[k]) for k in allowed_keys
    }
    return summarize_choice_probs(averaged), (fwd.choice != rev.choice)


def _estimate_strategy_budget(
    strategy: str, board_wh: tuple[int, int], route_tokens: int = 1_900
) -> tuple[int, int, float]:
    """Estimate total Jev calls, input tokens, and USD cost for each strategy."""
    if strategy == "early_abstain_verify":
        calls = 2
        tokens = route_tokens + 1_650
    elif strategy == "single_call_clean":
        calls = 2
        tokens = route_tokens + 1_450
    elif strategy == "fano7_ecc":
        # 1 route + 7 concurrent PG(2,2) pools (840x280 + 280x280 ref each).
        calls = 8
        tokens = route_tokens + 7 * (256 + 768 + 180)
    elif strategy == "singer13_ecc":
        # 1 route + 13 concurrent PG(2,3) pools (560x560 + 280x280 ref each).
        calls = 14
        tokens = route_tokens + 13 * (256 + 1024 + 210)
    elif strategy == "pure_jev_fovea":
        tiles = plan_tile_grid(board_wh, max_tile_side=640, overlap=0.25, max_tiles=12)
        calls = 1 + len(tiles) + 2
        tokens = route_tokens + len(tiles) * (256 + 1024 + 160) + 2 * (256 + 1024 + 160)
    elif strategy == "multi_target_recursive_split":
        # Route + 4 quadrant scans + up to 4 masked IOR zoom checks.
        calls = 9
        tokens = route_tokens + 4 * (256 + 1280 + 180) + 4 * (256 + 1024 + 180)
    else:
        raise ValueError(f"Unknown strategy: {strategy!r}")
    return calls, tokens, estimate_cost_usd(tokens)


def plan_search_strategy(
    answers: Mapping[str, Any],
    telemetry: BoardTelemetry,
    *,
    route_input_tokens: int = 1_900,
    min_mad_conf: float = 0.50,
    min_choice_sep: float = 1.50,
) -> SearchPlan:
    """Deterministically map calibrated Module A posteriors to an exact `SearchPlan`."""
    if not isinstance(answers, Mapping):
        raise TypeError("answers must be a mapping")
    min_mad = _require_probability(min_mad_conf, "min_mad_conf")
    min_sep = _require_finite_number(min_choice_sep, "min_choice_sep")
    if min_sep < 1.0:
        raise ValueError("min_choice_sep must be >= 1.0")

    for noul_key in ("target_present", "needs_rotation", "cv_shortlist_reliable"):
        ans = answers.get(noul_key)
        if not isinstance(ans, Mapping) or ans.get("type") != "noul" or "noul" not in ans:
            raise ValueError(f"Missing or invalid noul answer {noul_key!r}")

    p_present = _require_probability(answers["target_present"]["noul"], "target_present.noul")
    p_rotation = _require_probability(answers["needs_rotation"]["noul"], "needs_rotation.noul")
    p_cv_reliable = _require_probability(
        answers["cv_shortlist_reliable"]["noul"], "cv_shortlist_reliable.noul"
    )

    regime, regime_disagree = _merge_balanced_choice(
        answers, "scene_regime", "scene_regime_rev", SCENE_REGIMES
    )
    mult, mult_disagree = _merge_balanced_choice(
        answers, "multiplicity", "multiplicity_rev", MULTIPLICITY_CHOICES
    )
    order_disagreement = regime_disagree or mult_disagree

    diff_ans = answers.get("visual_difficulty")
    if not isinstance(diff_ans, Mapping) or diff_ans.get("type") != "score":
        raise ValueError("Missing or invalid score answer 'visual_difficulty'")
    diff_probs = _extract_score_probs(diff_ans)
    if len(diff_probs) != 4:
        raise ValueError(f"visual_difficulty requires 4 levels (got {len(diff_probs)})")
    diff_score = sum(i * p for i, p in enumerate(diff_probs))
    diff_mad = score_mad_confidence(diff_probs)
    diff_hard_tail = diff_probs[2] + diff_probs[3]

    trace: list[str] = [
        (
            f"posteriors: target_present={p_present:.3f}, "
            f"scene_regime={regime.choice} (p={regime.p_max:.3f}, sep={regime.separation_ratio}), "
            f"multiplicity={mult.choice} (p={mult.p_max:.3f}, sep={mult.separation_ratio}), "
            f"needs_rotation={p_rotation:.3f}, cv_shortlist_reliable={p_cv_reliable:.3f}, "
            f"visual_difficulty={diff_score:.2f} (MAD={diff_mad:.3f}, hard_tail={diff_hard_tail:.3f})"
        )
    ]

    uncertainty_reasons: list[str] = []
    if diff_mad < min_mad:
        uncertainty_reasons.append(f"visual_difficulty MAD confidence {diff_mad:.3f} < {min_mad:.2f}")
    if regime.p_max < 0.55 or (
        regime.separation_ratio is not None and regime.separation_ratio < min_sep
    ):
        uncertainty_reasons.append(
            f"weak scene_regime separation (p_max={regime.p_max:.3f}, sep={regime.separation_ratio})"
        )
    if mult.p_max < 0.55 or (
        mult.separation_ratio is not None and mult.separation_ratio < min_sep
    ):
        uncertainty_reasons.append(
            f"weak multiplicity separation (p_max={mult.p_max:.3f}, sep={mult.separation_ratio})"
        )
    if order_disagreement:
        uncertainty_reasons.append("forward vs reversed choice order disagreement detected")
    if 0.30 < p_present < 0.70:
        uncertainty_reasons.append(f"borderline target_present={p_present:.3f} in (0.30, 0.70)")
    if (p_present >= 0.70 and mult.choice == "none") or (
        p_present <= 0.25 and mult.choice in ("one", "several")
    ):
        uncertainty_reasons.append(
            f"companion noul ({p_present:.3f}) conflicts with multiplicity ({mult.choice})"
        )

    escalated = bool(uncertainty_reasons)
    if escalated:
        trace.append("uncertainty_triggers: " + "; ".join(uncertainty_reasons))

    enable_rotation = p_rotation >= 0.45
    if enable_rotation:
        trace.append(f"rotation search enabled (needs_rotation={p_rotation:.3f} >= 0.45)")

    buckets = telemetry.semantic_summary()
    overview_blind_risk = (
        regime.choice in ("extreme_scale_or_tiny", "noisy_gradient_or_cluttered")
        or buckets["icon_scale_bucket"] == "tiny"
    )

    # Strategy decision tree (strictly companion-noul gated, uncertainty escalates upward).
    if (
        p_present <= 0.25
        and mult.choice == "none"
        and mult.p_max >= 0.70
        and not escalated
        and not overview_blind_risk
        and diff_score < 2.2
    ):
        strategy = "early_abstain_verify"
        trace.append(
            "selected early_abstain_verify: companion target_present <= 0.25 agrees with "
            "multiplicity=none on legible board"
        )
    elif p_present >= 0.50 and mult.choice == "several" and mult.p_max >= 0.60:
        strategy = "multi_target_recursive_split"
        trace.append(
            "selected multi_target_recursive_split: companion target_present >= 0.50 and "
            "multiplicity=several"
        )
    elif (
        telemetry.proposals == 0
        or regime.choice in ("noisy_gradient_or_cluttered", "extreme_scale_or_tiny")
        or p_cv_reliable < 0.35
        or diff_score >= 2.35
        or (diff_hard_tail >= 0.80 and p_cv_reliable < 0.55)
    ):
        strategy = "pure_jev_fovea"
        trace.append(
            "selected pure_jev_fovea: CV shortlist unreliable, zero proposals, or extreme/cluttered regime"
        )
    elif (
        regime.choice == "dense_or_touching"
        or diff_score >= 1.45
        or p_cv_reliable < 0.65
        or escalated
    ):
        strategy = "singer13_ecc"
        reason = (
            "escalated for posterior uncertainty"
            if escalated
            else "dense/touching regime or elevated visual difficulty"
        )
        trace.append(f"selected singer13_ecc (PG(2,3) 2-error-correcting): {reason}")
    elif (
        diff_score >= 0.65
        or telemetry.corr_margin < 0.08
        or telemetry.top_corr < 0.75
        or telemetry.proposals > 16
    ):
        strategy = "fano7_ecc"
        trace.append(
            "selected fano7_ecc (PG(2,2) 1-error-correcting): moderate difficulty or "
            "non-trivial candidate pool"
        )
    else:
        strategy = "single_call_clean"
        trace.append(
            "selected single_call_clean: isolated clean regime, high CV reliability, "
            "high MAD confidence, and clear correlation margin"
        )

    calls, tokens, cost = _estimate_strategy_budget(
        strategy, telemetry.board_wh, route_tokens=route_input_tokens
    )
    return SearchPlan(
        strategy=strategy,
        enable_rotation_search=enable_rotation,
        escalated_for_uncertainty=escalated,
        estimated_calls=calls,
        estimated_input_tokens=tokens,
        estimated_cost_usd=cost,
        target_present=p_present,
        scene_regime=regime.choice,
        scene_regime_p_max=regime.p_max,
        scene_regime_separation_ratio=regime.separation_ratio,
        multiplicity=mult.choice,
        multiplicity_p_max=mult.p_max,
        multiplicity_separation_ratio=mult.separation_ratio,
        needs_rotation=p_rotation,
        cv_shortlist_reliable=p_cv_reliable,
        visual_difficulty_score=diff_score,
        visual_difficulty_mad_confidence=diff_mad,
        order_disagreement=order_disagreement,
        reasoning_trace=tuple(trace),
    )


def route_search(
    board: np.ndarray | PILImage.Image | str | Path,
    reference: np.ndarray | PILImage.Image | str | Path,
    *,
    transport: Transport | None = None,
    telemetry: BoardTelemetry | None = None,
    overview_max_side: int = 896,
    balance_choice_order: bool = True,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run Module A multimodal metacognitive routing (dry-run or via injected transport)."""
    req, tel = build_route_request(
        board,
        reference,
        telemetry=telemetry,
        overview_max_side=overview_max_side,
        balance_choice_order=balance_choice_order,
    )
    if dry_run or transport is None:
        return {
            "module": "route",
            "mode": "dry_run",
            "model": MODEL,
            "telemetry": tel.to_state_dict(),
            "request_summary": req.summary(),
            "request_body": req.body,
            "plan": None,
        }

    raw_response = transport(req)
    validated = validate_systemone_response(raw_response, req.body["questions"])
    usage = validated.get("usage") or {}
    actual_tokens = usage.get("input_tokens")
    plan = plan_search_strategy(
        validated["answers"],
        tel,
        route_input_tokens=(
            int(actual_tokens) if actual_tokens is not None else req.estimated_per_request_tokens
        ),
    )
    return {
        "module": "route",
        "mode": "executed",
        "model": validated.get("model", MODEL),
        "telemetry": tel.to_state_dict(),
        "request_summary": req.summary(),
        "plan": plan.to_dict(),
        "usage": {
            "estimated_route_input_tokens": req.estimated_per_request_tokens,
            "actual_route_input_tokens": actual_tokens,
            "estimated_route_cost_usd": req.estimated_cost_usd,
            "actual_route_cost_usd": (
                estimate_cost_usd(int(actual_tokens)) if actual_tokens is not None else None
            ),
        },
    }


# ---------------------------------------------------------------------------
# Module B — Zero-Reference & Hybrid Semantic Search
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SemanticQuery:
    """Composable semantic search specification supporting text-only, ref-only, or hybrid."""

    mode: str
    query: str | None
    where: str | None
    reference_image: PreparedImage | None
    reference_tag: str | None

    def to_state_target(self) -> dict[str, Any]:
        target: dict[str, Any] = {"mode": self.mode}
        if self.reference_tag is not None:
            target["reference_image"] = self.reference_tag
        if self.query is not None:
            target["description"] = self.query
        if self.where is not None:
            target["semantic_predicate"] = self.where
        return target


def build_semantic_query(
    *,
    query: str | None = None,
    reference_image: np.ndarray | PILImage.Image | str | Path | None = None,
    where: str | None = None,
    ref_side: int = MIN_SIDE,
) -> SemanticQuery:
    """Build a validated `SemanticQuery` in `text_only`, `reference_only`, or `hybrid` mode."""
    clean_query = query.strip() if isinstance(query, str) else None
    if clean_query == "":
        clean_query = None
    clean_where = where.strip() if isinstance(where, str) else None
    if clean_where == "":
        clean_where = None

    if query is not None and not isinstance(query, str):
        raise ValueError("query must be a string or None")
    if where is not None and not isinstance(where, str):
        raise ValueError("where must be a string or None")

    if reference_image is None:
        if clean_query is None:
            raise ValueError(
                "Provide a non-empty `query` for zero-reference search, or pass `reference_image`."
            )
        return SemanticQuery(
            mode="text_only",
            query=clean_query,
            where=clean_where,
            reference_image=None,
            reference_tag=None,
        )

    prep_ref = prepare_image(reference_image, max_side=ref_side, upscale_to=ref_side, fmt="PNG")
    ref_tag = "<img:query_reference>"
    mode = "hybrid" if (clean_query is not None or clean_where is not None) else "reference_only"
    return SemanticQuery(
        mode=mode,
        query=clean_query,
        where=clean_where,
        reference_image=prep_ref,
        reference_tag=ref_tag,
    )


def _axis_spans(length: int, count: int, overlap: float) -> list[tuple[int, int]]:
    if count <= 1:
        return [(0, length)]
    stride_factor = 1.0 - overlap
    span = min(length, math.ceil(length / (1.0 + stride_factor * (count - 1))))
    if span >= length:
        return [(0, length)]
    return [
        (round(i * (length - span) / (count - 1)), span)
        for i in range(count)
    ]


def plan_tile_grid(
    board_wh: tuple[int, int],
    *,
    max_tile_side: int = 640,
    overlap: float = 0.25,
    max_tiles: int = 16,
) -> list[tuple[int, int, int, int]]:
    """Compute an adaptive overlapping tile grid covering `(0, 0, bw, bh)` end-to-end."""
    bw = _require_pos_int(board_wh[0], "board_w")
    bh = _require_pos_int(board_wh[1], "board_h")
    tile_cap = _require_pos_int(max_tile_side, "max_tile_side")
    if not MIN_SIDE <= tile_cap <= MAX_SIDE:
        raise ValueError(f"max_tile_side must be in [{MIN_SIDE}, {MAX_SIDE}]")
    ov = _require_finite_number(overlap, "overlap")
    if not 0.0 <= ov < 0.75:
        raise ValueError("overlap must be in [0.0, 0.75)")
    tile_limit = _require_pos_int(max_tiles, "max_tiles")

    stride_factor = 1.0 - ov

    def _needed(length: int, cap: int) -> int:
        if length <= cap:
            return 1
        return max(2, math.ceil((length / cap - ov) / stride_factor))

    nx = _needed(bw, tile_cap)
    ny = _needed(bh, tile_cap)
    while nx * ny > tile_limit and (nx > 1 or ny > 1):
        if nx >= ny and nx > 1:
            nx -= 1
        elif ny > 1:
            ny -= 1

    xs = _axis_spans(bw, nx, ov)
    ys = _axis_spans(bh, ny, ov)
    return [(x, y, w, h) for y, h in ys for x, w in xs]


def build_wave1_tile_request(
    board_bgr: np.ndarray,
    region_xywh: tuple[int, int, int, int],
    semantic_query: SemanticQuery,
    *,
    tile_idx: int,
    tile_max_side: int = 896,
) -> tuple[PreparedRequest, PreparedImage]:
    """Build ONE shared-state Wave-1 request (`present` + `locate` + `match_quality`)."""
    rx, ry, rw, rh = region_xywh
    crop = board_bgr[ry : ry + rh, rx : rx + rw]
    tile_img = prepare_image(crop, max_side=tile_max_side, upscale_to=MIN_SIDE, fmt="JPEG")
    tile_tag = f"<img:tile_{tile_idx:02d}>"

    images: dict[str, PreparedImage] = {tile_tag: tile_img}
    part_names: dict[str, str] = {tile_tag: f"part_tile_{tile_idx:02d}"}
    if semantic_query.reference_image is not None and semantic_query.reference_tag is not None:
        images[semantic_query.reference_tag] = semantic_query.reference_image
        part_names[semantic_query.reference_tag] = "part_query_reference"

    state = {
        "tile": tile_tag,
        "target": semantic_query.to_state_target(),
    }
    questions: dict[str, dict[str, Any]] = {
        "present": {
            "type": "noul",
            "instructions": "Does `tile` contain an icon matching `target`?",
            "criteria": {
                "true": (
                    "At least one icon inside `tile` matches the shape and any semantic "
                    "predicate specified in `target`."
                ),
                "false": (
                    "Every shape inside `tile` is an unrelated symbol, a near-miss decoy, "
                    "or empty background."
                ),
            },
        },
        "locate": {
            "type": "box",
            "instructions": "Bound the single icon in `tile` that matches `target`.",
        },
        "match_quality": {
            "type": "score",
            "instructions": (
                "Rate how closely the best matching icon in `tile` satisfies `target`."
            ),
            "criteria": list(SEMANTIC_MATCH_RUBRIC),
        },
    }
    req = prepare_request(state=state, questions=questions, images=images, part_names=part_names)
    return req, tile_img


def _compute_zoom_region(
    box_xywh: tuple[int, int, int, int],
    board_wh: tuple[int, int],
    *,
    zoom_factor: float = 2.5,
    min_side_floor: int = 64,
) -> tuple[int, int, int, int]:
    """Compute a padded 2.5x zoom region clamped cleanly to board bounds."""
    bx, by, bw, bh = box_xywh
    board_w, board_h = board_wh
    target_w = min(board_w, max(min_side_floor, round(zoom_factor * max(bw, bh))))
    target_h = min(board_h, max(min_side_floor, round(zoom_factor * max(bw, bh))))
    cx = bx + bw / 2.0
    cy = by + bh / 2.0
    left = max(0, min(board_w - target_w, round(cx - target_w / 2.0)))
    top = max(0, min(board_h - target_h, round(cy - target_h / 2.0)))
    return (left, top, target_w, target_h)


def build_wave2_refine_request(
    board_bgr: np.ndarray,
    zoom_region_xywh: tuple[int, int, int, int],
    semantic_query: SemanticQuery,
    *,
    cand_idx: int,
    zoom_upscale_side: int = 560,
    zoom_max_side: int = 672,
) -> tuple[PreparedRequest, PreparedImage]:
    """Build ONE shared-state Wave-2 zoom-refine request (`present` + `locate` + `match_quality`)."""
    zx, zy, zw, zh = zoom_region_xywh
    crop = board_bgr[zy : zy + zh, zx : zx + zw]
    zoom_img = prepare_image(
        crop,
        max_side=zoom_max_side,
        upscale_to=min(zoom_upscale_side, zoom_max_side),
        fmt="PNG",
    )
    zoom_tag = f"<img:zoom_{cand_idx:02d}>"

    images: dict[str, PreparedImage] = {zoom_tag: zoom_img}
    part_names: dict[str, str] = {zoom_tag: f"part_zoom_{cand_idx:02d}"}
    if semantic_query.reference_image is not None and semantic_query.reference_tag is not None:
        images[semantic_query.reference_tag] = semantic_query.reference_image
        part_names[semantic_query.reference_tag] = "part_query_reference"

    state = {
        "zoom_crop": zoom_tag,
        "target": semantic_query.to_state_target(),
    }
    questions: dict[str, dict[str, Any]] = {
        "present": {
            "type": "noul",
            "instructions": "Does `zoom_crop` contain a complete icon matching `target`?",
            "criteria": {
                "true": (
                    "A complete icon inside `zoom_crop` matches the structural details "
                    "and any semantic predicate specified in `target`."
                ),
                "false": (
                    "The shapes inside `zoom_crop` are near-miss decoys, broken "
                    "fragments, or unrelated symbols."
                ),
            },
        },
        "locate": {
            "type": "box",
            "instructions": "Tightly bound the icon in `zoom_crop` that matches `target`.",
        },
        "match_quality": {
            "type": "score",
            "instructions": (
                "Rate how closely the icon in `zoom_crop` satisfies every detail of `target`."
            ),
            "criteria": list(SEMANTIC_MATCH_RUBRIC),
        },
    }
    req = prepare_request(state=state, questions=questions, images=images, part_names=part_names)
    return req, zoom_img


def semantic_search(
    board: np.ndarray | PILImage.Image | str | Path,
    semantic_query: SemanticQuery,
    *,
    transport: Transport | None = None,
    max_tile_side: int = 640,
    overlap: float = 0.25,
    max_tiles: int = 16,
    top_k: int = 3,
    wave1_noul_threshold: float = 0.45,
    final_noul_threshold: float = 0.70,
    final_mad_threshold: float = 0.50,
    final_match_tail_threshold: float = 0.65,
    zoom_factor: float = 2.5,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run 2-wave semantic search (Wave 1 coarse overlapping scan -> Wave 2 2.5x zoom refine)."""
    _require_pos_int(top_k, "top_k")
    _require_probability(wave1_noul_threshold, "wave1_noul_threshold")
    _require_probability(final_noul_threshold, "final_noul_threshold")
    _require_probability(final_mad_threshold, "final_mad_threshold")
    _require_probability(final_match_tail_threshold, "final_match_tail_threshold")
    zf = _require_finite_number(zoom_factor, "zoom_factor")
    if zf < 1.2:
        raise ValueError("zoom_factor must be >= 1.2")

    board_bgr = normalize_bgr(board)
    bh, bw = board_bgr.shape[:2]
    tiles = plan_tile_grid((bw, bh), max_tile_side=max_tile_side, overlap=overlap, max_tiles=max_tiles)

    wave1_prepared: list[tuple[tuple[int, int, int, int], PreparedRequest, PreparedImage]] = []
    for idx, region in enumerate(tiles):
        req, prep_img = build_wave1_tile_request(
            board_bgr,
            region,
            semantic_query,
            tile_idx=idx,
            tile_max_side=max_tile_side,
        )
        wave1_prepared.append((region, req, prep_img))

    if dry_run or transport is None:
        sample_zoom = _compute_zoom_region(tiles[0], (bw, bh), zoom_factor=zf)
        sample_w2_req, _ = build_wave2_refine_request(
            board_bgr, sample_zoom, semantic_query, cand_idx=0
        )
        est_w1_tokens = sum(req.estimated_per_request_tokens for _, req, _ in wave1_prepared)
        est_w2_tokens = min(top_k, len(tiles)) * sample_w2_req.estimated_per_request_tokens
        return {
            "module": "semantic",
            "mode": "dry_run",
            "query_mode": semantic_query.mode,
            "model": MODEL,
            "board_wh": [bw, bh],
            "tile_count": len(tiles),
            "tiles_xywh": [list(t) for t in tiles],
            "wave1_requests_summary": [req.summary() for _, req, _ in wave1_prepared],
            "sample_wave1_request_body": wave1_prepared[0][1].body,
            "sample_wave2_request_body": sample_w2_req.body,
            "estimated_wave1_tokens": est_w1_tokens,
            "estimated_worst_case_total_tokens": est_w1_tokens + est_w2_tokens,
            "estimated_worst_case_cost_usd": estimate_cost_usd(est_w1_tokens + est_w2_tokens),
            "status": "dry_run",
            "box_xywh": None,
        }

    wave1_records: list[dict[str, Any]] = []
    survivors: list[dict[str, Any]] = []
    models_seen: list[str] = []
    total_actual_tokens = 0
    all_have_usage = True
    total_est_tokens = 0
    total_calls = 0

    for idx, (region, req, prep_img) in enumerate(wave1_prepared):
        raw_resp = transport(req)
        validated = validate_systemone_response(raw_resp, req.body["questions"])
        obs_model = validated["model"]
        if obs_model not in models_seen:
            models_seen.append(obs_model)
        total_calls += 1
        total_est_tokens += req.estimated_per_request_tokens
        usage_tok = (validated.get("usage") or {}).get("input_tokens")
        if usage_tok is not None:
            total_actual_tokens += int(usage_tok)
        else:
            all_have_usage = False

        ans = validated["answers"]
        p_present = _require_probability(ans["present"]["noul"], "wave1.present.noul")
        q_probs = _extract_score_probs(ans["match_quality"])
        q_exp = sum(i * p for i, p in enumerate(q_probs))
        q_mad = score_mad_confidence(q_probs)
        mapped = unmap_box_xywh(
            ans["locate"]["box"], prep_img.frame, region, board_wh=(bw, bh)
        )
        rank_score = p_present * (0.5 + 0.5 * (q_exp / 3.0)) * (0.5 + 0.5 * q_mad)
        rec = {
            "tile_idx": idx,
            "tile_xywh": list(region),
            "present": p_present,
            "match_score": q_exp,
            "mad_confidence": q_mad,
            "box_confidence": ans["locate"]["confidence"],
            "proposed_box_xywh": list(mapped) if mapped is not None else None,
            "rank_score": rank_score,
            "survived": bool(p_present >= wave1_noul_threshold and mapped is not None),
        }
        wave1_records.append(rec)
        if rec["survived"]:
            survivors.append(rec)

    # Companion `noul` hard gate: if zero tiles survive, abstain cleanly and skip Wave 2.
    if not survivors:
        return {
            "module": "semantic",
            "mode": "executed",
            "query_mode": semantic_query.mode,
            "model": models_seen[-1] if models_seen else MODEL,
            "models_seen": models_seen,
            "board_wh": [bw, bh],
            "status": "absent",
            "box_xywh": None,
            "best_proposal_xywh": None,
            "reason": "no_wave1_tile_passed_companion_noul",
            "waves": 1,
            "calls": total_calls,
            "wave1": wave1_records,
            "wave2": [],
            "usage": {
                "estimated_input_tokens": total_est_tokens,
                "actual_input_tokens": total_actual_tokens if all_have_usage else None,
                "estimated_cost_usd": estimate_cost_usd(total_est_tokens),
                "actual_cost_usd": (
                    estimate_cost_usd(total_actual_tokens) if all_have_usage else None
                ),
            },
        }

    # Deduplicate overlapping Wave-1 proposals before Wave-2 zoom-refine.
    deduped: list[dict[str, Any]] = []
    for cand in sorted(survivors, key=lambda r: (-r["rank_score"], r["tile_idx"])):
        cbox = tuple(cand["proposed_box_xywh"])
        if any(box_iou_xywh(tuple(kept["proposed_box_xywh"]), cbox) >= 0.35 for kept in deduped):
            continue
        deduped.append(cand)
        if len(deduped) >= top_k:
            break

    wave2_records: list[dict[str, Any]] = []
    for c_idx, cand in enumerate(deduped):
        coarse_box = tuple(cand["proposed_box_xywh"])
        zoom_region = _compute_zoom_region(coarse_box, (bw, bh), zoom_factor=zf)
        req, prep_img = build_wave2_refine_request(
            board_bgr, zoom_region, semantic_query, cand_idx=c_idx
        )
        raw_resp = transport(req)
        validated = validate_systemone_response(raw_resp, req.body["questions"])
        obs_model = validated["model"]
        if obs_model not in models_seen:
            models_seen.append(obs_model)
        total_calls += 1
        total_est_tokens += req.estimated_per_request_tokens
        usage_tok = (validated.get("usage") or {}).get("input_tokens")
        if usage_tok is not None:
            total_actual_tokens += int(usage_tok)
        else:
            all_have_usage = False

        ans = validated["answers"]
        p_present = _require_probability(ans["present"]["noul"], "wave2.present.noul")
        q_probs = _extract_score_probs(ans["match_quality"])
        q_exp = sum(i * p for i, p in enumerate(q_probs))
        q_mad = score_mad_confidence(q_probs)
        match_tail = q_probs[2] + q_probs[3]
        refined_box = unmap_box_xywh(
            ans["locate"]["box"], prep_img.frame, zoom_region, board_wh=(bw, bh)
        )
        accepted = bool(
            refined_box is not None
            and p_present >= final_noul_threshold
            and q_mad >= final_mad_threshold
            and match_tail >= final_match_tail_threshold
            and q_exp >= 1.80
        )
        wave2_records.append(
            {
                "cand_idx": c_idx,
                "coarse_box_xywh": list(coarse_box),
                "zoom_region_xywh": list(zoom_region),
                "present": p_present,
                "match_score": q_exp,
                "mad_confidence": q_mad,
                "match_tail": match_tail,
                "box_confidence": ans["locate"]["confidence"],
                "refined_box_xywh": list(refined_box) if refined_box is not None else None,
                "accepted": accepted,
                "composite_rank": p_present * (0.4 + 0.6 * (q_exp / 3.0)) * (0.4 + 0.6 * q_mad),
            }
        )

    wave2_ranked = sorted(
        wave2_records,
        key=lambda r: (r["accepted"], r["composite_rank"], -r["cand_idx"]),
        reverse=True,
    )
    best = wave2_ranked[0]
    if best["accepted"]:
        status = "found"
        final_box = best["refined_box_xywh"]
        reason = "passed_wave2_noul_and_mad_score_gate"
    elif all(r["present"] < 0.35 and r["match_tail"] <= 0.30 for r in wave2_records):
        status = "absent"
        final_box = None
        reason = "all_wave2_survivors_rejected"
    else:
        status = "uncertain"
        final_box = None
        if best["refined_box_xywh"] is None:
            reason = "wave2_box_missed_content_frame"
        elif best["mad_confidence"] < final_mad_threshold:
            reason = "wave2_bimodal_or_low_mad_confidence"
        else:
            reason = "wave2_below_acceptance_thresholds"

    return {
        "module": "semantic",
        "mode": "executed",
        "query_mode": semantic_query.mode,
        "model": models_seen[-1] if models_seen else MODEL,
        "models_seen": models_seen,
        "board_wh": [bw, bh],
        "status": status,
        "box_xywh": final_box,
        "best_proposal_xywh": best["refined_box_xywh"],
        "presence": best["present"],
        "match_score": best["match_score"],
        "mad_confidence": best["mad_confidence"],
        "reason": reason,
        "waves": 2,
        "calls": total_calls,
        "wave1": wave1_records,
        "wave2": wave2_records,
        "usage": {
            "estimated_input_tokens": total_est_tokens,
            "actual_input_tokens": total_actual_tokens if all_have_usage else None,
            "estimated_cost_usd": estimate_cost_usd(total_est_tokens),
            "actual_cost_usd": (
                estimate_cost_usd(total_actual_tokens) if all_have_usage else None
            ),
        },
    }


# ---------------------------------------------------------------------------
# Module C — Active Adversarial Blind-Exam Decoy Curator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DecoyCandidate:
    """One candidate decoy image with deterministic mutation provenance."""

    candidate_id: str
    mutation_type: str
    description: str
    is_control_duplicate: bool
    image_bgr: np.ndarray
    pixel_diff_l1: float


def _dominant_bg_fg_colors(ref_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate background color, foreground ink color, and foreground binary mask."""
    h, w = ref_bgr.shape[:2]
    corners = np.array(
        [ref_bgr[0, 0], ref_bgr[0, w - 1], ref_bgr[h - 1, 0], ref_bgr[h - 1, w - 1]],
        dtype=np.uint8,
    )
    bg_color = np.median(corners, axis=0).astype(np.uint8)
    diff = np.max(np.abs(ref_bgr.astype(np.int16) - bg_color.astype(np.int16)), axis=2).astype(
        np.uint8
    )
    _, mask = cv.threshold(diff, 0, 255, cv.THRESH_BINARY | cv.THRESH_OTSU)
    fg_pixels = ref_bgr[mask > 0]
    if len(fg_pixels) > 0:
        fg_color = np.median(fg_pixels, axis=0).astype(np.uint8)
    else:
        fg_color = (255 - bg_color).astype(np.uint8)
    return bg_color, fg_color, mask


def generate_decoy_candidates(
    reference: np.ndarray | PILImage.Image | str | Path,
    *,
    seed: int = 20261215,
    include_exact_control: bool = True,
) -> list[DecoyCandidate]:
    """Procedurally generate structural decoy mutations of any reference logo.

    Deterministic for a fixed `seed`. Includes an explicit `exact_copy_control`
    when `include_exact_control=True` to verify duplicate rejection (`is_identical > 0.15`).
    """
    ref_bgr = normalize_bgr(reference)
    h, w = ref_bgr.shape[:2]
    rng = np.random.default_rng(seed)
    bg_color, fg_color, mask = _dominant_bg_fg_colors(ref_bgr)
    bg_tuple = (int(bg_color[0]), int(bg_color[1]), int(bg_color[2]))
    fg_tuple = (int(fg_color[0]), int(fg_color[1]), int(fg_color[2]))

    x, y, bw, bh = cv.boundingRect(mask)
    if bw <= 4 or bh <= 4:
        x, y, bw, bh = max(0, w // 8), max(0, h // 8), max(8, 3 * w // 4), max(8, 3 * h // 4)
    cx, cy = x + bw // 2, y + bh // 2

    specs: list[tuple[str, str, bool, np.ndarray]] = []

    if include_exact_control:
        specs.append(
            (
                "exact_copy_control",
                "Unmodified exact copy of the reference logo (control duplicate).",
                True,
                ref_bgr.copy(),
            )
        )

    # 1. Interior hole fill: fills an enclosed interior void with foreground ink.
    hole_img = ref_bgr.copy()
    contours, hierarchy = cv.findContours(mask, cv.RETR_CCOMP, cv.CHAIN_APPROX_SIMPLE)
    filled_hole = False
    if hierarchy is not None:
        hole_indices = [
            idx
            for idx, h_row in enumerate(hierarchy[0])
            if h_row[3] != -1 and cv.contourArea(contours[idx]) >= 6.0
        ]
        if hole_indices:
            hole_indices.sort(key=lambda idx: cv.contourArea(contours[idx]), reverse=True)
            pick = hole_indices[int(rng.integers(0, min(2, len(hole_indices))))]
            cv.drawContours(hole_img, contours, pick, fg_tuple, thickness=-1)
            filled_hole = True
    if not filled_hole:
        r_fill = max(3, min(bw, bh) // 7)
        cv.circle(hole_img, (cx, cy), r_fill, fg_tuple, thickness=-1)
    specs.append(
        (
            "interior_hole_fill",
            "Fills an interior structural void with foreground ink (topological near-miss).",
            False,
            hole_img,
        )
    )

    # 2. Stroke break: carves a crisp gap through a primary internal stroke.
    break_img = ref_bgr.copy()
    gap_half = max(3, min(bw, bh) // 10)
    offset_y = int(rng.integers(-max(1, bh // 8), max(2, bh // 8)))
    cv.rectangle(
        break_img,
        (max(0, cx - gap_half), max(0, cy + offset_y - gap_half)),
        (min(w - 1, cx + gap_half), min(h - 1, cy + offset_y + gap_half)),
        bg_tuple,
        thickness=-1,
    )
    specs.append(
        (
            "stroke_break",
            "Carves a clean discontinuity through a central logo stroke.",
            False,
            break_img,
        )
    )

    # 3. Partial occlusion: geometric corner notch removing ~18% of one structural quadrant.
    occ_img = ref_bgr.copy()
    nw = max(4, round(bw * 0.36))
    nh = max(4, round(bh * 0.36))
    cv.rectangle(occ_img, (x, y), (min(w - 1, x + nw), min(h - 1, y + nh)), bg_tuple, -1)
    specs.append(
        (
            "partial_occlusion",
            "Occludes the upper-left corner of the symbol silhouette with background.",
            False,
            occ_img,
        )
    )

    # 4. Outer corner chamfer: bevels opposing extreme foreground contour vertices.
    chamfer_img = ref_bgr.copy()
    fg_ys, fg_xs = np.where(mask > 0)
    cs = max(4, round(min(bw, bh) * 0.16))
    if len(fg_xs) >= 3:
        # Pick the two extreme foreground points along the main diagonal (x + y).
        diag = fg_xs.astype(np.int32) + fg_ys.astype(np.int32)
        p_min_idx = int(np.argmin(diag))
        p_max_idx = int(np.argmax(diag))
        for px, py in (
            (int(fg_xs[p_min_idx]), int(fg_ys[p_min_idx])),
            (int(fg_xs[p_max_idx]), int(fg_ys[p_max_idx])),
        ):
            cv.circle(chamfer_img, (px, py), cs, bg_tuple, thickness=-1)
    else:
        tri_tl = np.array([[x, y], [x + cs, y], [x, y + cs]], dtype=np.int32)
        tri_br = np.array(
            [[x + bw, y + bh], [x + bw - cs, y + bh], [x + bw, y + bh - cs]], dtype=np.int32
        )
        cv.fillConvexPoly(chamfer_img, tri_tl, bg_tuple)
        cv.fillConvexPoly(chamfer_img, tri_br, bg_tuple)
    specs.append(
        (
            "outer_corner_chamfer",
            "Chamfers opposing extreme outer vertices to perturb the silhouette hull.",
            False,
            chamfer_img,
        )
    )

    # 5. Orthogonal bar perturbation: adds an extra crisp internal/side bar in foreground ink.
    bar_img = ref_bgr.copy()
    bar_thick = max(2, min(bw, bh) // 14)
    bar_y = max(y, min(y + bh - bar_thick, cy - bh // 5))
    cv.rectangle(
        bar_img,
        (x + bw // 6, bar_y),
        (x + 5 * bw // 6, min(h - 1, bar_y + bar_thick)),
        fg_tuple,
        thickness=-1,
    )
    specs.append(
        (
            "orthogonal_bar_perturbation",
            "Inserts an extra horizontal crossbar across the logo body.",
            False,
            bar_img,
        )
    )

    # 6. Aspect shear: deterministic affine shear distorting geometric angles.
    shear = float(rng.choice([-0.24, 0.24]))
    shift_x = -shear * (h / 2.0)
    mat = np.array([[1.0, shear, shift_x], [0.0, 1.0, 0.0]], dtype=np.float32)
    shear_img = cv.warpAffine(
        ref_bgr,
        mat,
        (w, h),
        flags=cv.INTER_LINEAR,
        borderMode=cv.BORDER_CONSTANT,
        borderValue=bg_tuple,
    )
    specs.append(
        (
            "aspect_shear",
            f"Applies deterministic horizontal affine shear (s={shear:+.2f}).",
            False,
            shear_img,
        )
    )

    # 7. Horizontal mirror flip (falls back to 90-deg turn + shift if strictly LR-symmetric).
    mirror_h = cv.flip(ref_bgr, 1)
    if float(np.mean(np.abs(mirror_h.astype(np.float32) - ref_bgr.astype(np.float32)))) < 1.0:
        mirror_h = cv.rotate(ref_bgr, cv.ROTATE_90_CLOCKWISE)
        if mirror_h.shape[:2] != (h, w):
            mirror_h = cv.resize(mirror_h, (w, h), interpolation=cv.INTER_AREA)
    specs.append(
        (
            "horizontal_mirror",
            "Mirrors the reference horizontally (or rotates 90 deg if left-right symmetric).",
            False,
            mirror_h,
        )
    )

    # 8. Vertical mirror + morphological stroke perturbation.
    mirror_v = cv.flip(ref_bgr, 0)
    ksize = max(3, (min(bw, bh) // 24) | 1)
    kernel = np.ones((ksize, ksize), dtype=np.uint8)
    # Apply dilation/erosion in mask space so foreground thickens slightly.
    mv_mask = cv.flip(mask, 0)
    dilated = cv.dilate(mv_mask, kernel, iterations=1)
    added = (dilated > 0) & (mv_mask == 0)
    mirror_v[added] = fg_color
    specs.append(
        (
            "vertical_mirror_thickened",
            "Vertically mirrors the symbol and slightly thickens stroke edges.",
            False,
            mirror_v,
        )
    )

    candidates: list[DecoyCandidate] = []
    ref_f = ref_bgr.astype(np.float32)
    for idx, (mtype, desc, is_ctrl, img) in enumerate(specs):
        l1 = float(np.mean(np.abs(img.astype(np.float32) - ref_f))) / 255.0
        candidates.append(
            DecoyCandidate(
                candidate_id=f"cand_{idx:02d}",
                mutation_type=mtype,
                description=desc,
                is_control_duplicate=is_ctrl,
                image_bgr=np.ascontiguousarray(img, dtype=np.uint8),
                pixel_diff_l1=round(l1, 5),
            )
        )
    return candidates


@dataclass(frozen=True)
class CurateBatchRequest:
    """One shared-state batched curation request covering a chunk of decoy candidates."""

    chunk_idx: int
    candidate_ids: tuple[str, ...]
    request: PreparedRequest
    shared_state_visual_tokens: int
    naive_instructions_visual_tokens: int

    @property
    def visual_tokens_saved(self) -> int:
        return max(0, self.naive_instructions_visual_tokens - self.shared_state_visual_tokens)


def build_curate_requests(
    reference: np.ndarray | PILImage.Image | str | Path,
    candidates: Sequence[DecoyCandidate],
    *,
    ref_side: int = MIN_SIDE,
    cand_side: int = MIN_SIDE,
    allow_long_context: bool = False,
) -> list[CurateBatchRequest]:
    """Build shared-state batched curation request(s) obeying the Shared-State Packing Law.

    Places `reference` and every candidate ONCE inside `state` so each candidate image
    is encoded exactly ONCE across its 2 parallel questions (`is_identical__<k>` and
    `silhouette_similarity__<k>`), saving 50% visual tokens and avoiding 2x expanded
    body multiplication. Automatically chunks if needed to stay strictly within Jev
    token (`64k/32k` or `262k`) and `32 MiB` wire/expanded budgets.
    """
    if not candidates:
        raise ValueError("At least one decoy candidate is required")

    seen_ids: set[str] = set()
    for c in candidates:
        if not c.candidate_id or not c.candidate_id.replace("_", "").isalnum():
            raise ValueError(f"Invalid candidate_id: {c.candidate_id!r}")
        if c.candidate_id in seen_ids:
            raise ValueError(f"Duplicate candidate_id: {c.candidate_id!r}")
        seen_ids.add(c.candidate_id)

    ref_img = prepare_image(reference, max_side=ref_side, upscale_to=ref_side, fmt="PNG")
    prep_cands: list[tuple[DecoyCandidate, PreparedImage]] = [
        (c, prepare_image(c.image_bgr, max_side=cand_side, upscale_to=cand_side, fmt="PNG"))
        for c in candidates
    ]

    max_req_tok = LONG_CONTEXT_TOKENS if allow_long_context else DEFAULT_PER_REQUEST_CONTEXT_TOKENS
    max_q_tok = LONG_CONTEXT_TOKENS if allow_long_context else DEFAULT_PER_QUESTION_CONTEXT_TOKENS
    # Keep safe headroom for multipart boundaries and JSON metadata inside 32 MiB cap.
    safe_bytes_cap = 28 * 1024 * 1024
    # Measure exact template text tokens per candidate so chunking matches `prepare_request`.
    sample_id = "cand_000"
    sample_q_ident = {
        "type": "noul",
        "instructions": f"Is `candidates.{sample_id}` an exact structural duplicate of `reference`?",
        "criteria": {
            "true": (
                f"`candidates.{sample_id}` has the exact same silhouette, orientation, "
                "and internal stroke layout as `reference`."
            ),
            "false": (
                f"`candidates.{sample_id}` differs structurally from `reference` in "
                "silhouette, orientation, chirality, internal stroke layout, hole count, or occlusion."
            ),
        },
    }
    sample_q_sim = {
        "type": "score",
        "instructions": (
            f"Rate how visually deceptive `candidates.{sample_id}` is as a near-miss "
            "lookalike decoy compared to `reference`."
        ),
        "criteria": list(DECOY_SIMILARITY_RUBRIC),
    }
    single_max_q_txt = max(
        _estimate_text_tokens(sample_q_ident), _estimate_text_tokens(sample_q_sim)
    )
    pair_q_txt = _estimate_text_tokens(sample_q_ident) + _estimate_text_tokens(sample_q_sim) + 8
    est_state_overhead_tok = 48

    batches: list[list[tuple[DecoyCandidate, PreparedImage]]] = []
    cur_batch: list[tuple[DecoyCandidate, PreparedImage]] = []
    cur_vis_tok = ref_img.estimated_visual_tokens
    cur_bytes = len(ref_img.data)
    cur_id_extra_tok = 0

    for item in prep_cands:
        cand_obj, c_img = item
        id_extra = max(0, len(cand_obj.candidate_id.encode("utf-8")) - len(sample_id))
        next_vis = cur_vis_tok + c_img.estimated_visual_tokens
        next_count = len(cur_batch) + 1
        next_id_extra = cur_id_extra_tok + id_extra
        # Because all chunk candidates live in shared `state`, every question sees `state`.
        est_state_txt = est_state_overhead_tok + next_count * 12 + next_id_extra
        est_per_q = next_vis + est_state_txt + single_max_q_txt + id_extra
        est_per_req = next_vis + est_state_txt + next_count * pair_q_txt + 2 * next_id_extra
        next_bytes = cur_bytes + len(c_img.data)
        if cur_batch and (
            est_per_q > max_q_tok - 256
            or est_per_req > max_req_tok - 512
            or next_bytes > safe_bytes_cap
        ):
            batches.append(cur_batch)
            cur_batch = [item]
            cur_vis_tok = ref_img.estimated_visual_tokens + c_img.estimated_visual_tokens
            cur_bytes = len(ref_img.data) + len(c_img.data)
            cur_id_extra_tok = id_extra
        else:
            cur_batch.append(item)
            cur_vis_tok = next_vis
            cur_bytes = next_bytes
            cur_id_extra_tok = next_id_extra
    if cur_batch:
        batches.append(cur_batch)

    ref_tag = "<img:reference>"
    out: list[CurateBatchRequest] = []
    for chunk_idx, batch in enumerate(batches):
        images: dict[str, PreparedImage] = {ref_tag: ref_img}
        part_names: dict[str, str] = {ref_tag: "part_reference"}
        cand_state: dict[str, str] = {}
        questions: dict[str, dict[str, Any]] = {}
        cand_ids: list[str] = []

        for cand, c_img in batch:
            cid = cand.candidate_id
            cand_ids.append(cid)
            ctag = f"<img:cand:{cid}>"
            images[ctag] = c_img
            part_names[ctag] = f"part_cand_{cid}"
            cand_state[cid] = ctag

            questions[f"is_identical__{cid}"] = {
                "type": "noul",
                "instructions": (
                    f"Is `candidates.{cid}` an exact structural duplicate of `reference`?"
                ),
                "criteria": {
                    "true": (
                        f"`candidates.{cid}` has the exact same silhouette, orientation, "
                        "and internal stroke layout as `reference`."
                    ),
                    "false": (
                        f"`candidates.{cid}` differs structurally from `reference` in "
                        "silhouette, orientation, chirality, internal stroke layout, "
                        "hole count, or occlusion."
                    ),
                },
            }
            questions[f"silhouette_similarity__{cid}"] = {
                "type": "score",
                "instructions": (
                    f"Rate how visually deceptive `candidates.{cid}` is as a near-miss "
                    "lookalike decoy compared to `reference`."
                ),
                "criteria": list(DECOY_SIMILARITY_RUBRIC),
            }

        state = {"reference": ref_tag, "candidates": cand_state}
        req = prepare_request(
            state=state,
            questions=questions,
            images=images,
            part_names=part_names,
            allow_long_context=allow_long_context,
        )
        # Verify single-occurrence Shared-State Packing invariant strictly.
        for rk, count in req.uses_by_ref.items():
            if count != 1:
                raise RuntimeError(
                    f"Shared-state packing violated: {rk!r} referenced {count} times (expected 1)"
                )

        shared_vis = ref_img.estimated_visual_tokens + sum(
            img.estimated_visual_tokens for _, img in batch
        )
        naive_vis = ref_img.estimated_visual_tokens + 2 * sum(
            img.estimated_visual_tokens for _, img in batch
        )
        out.append(
            CurateBatchRequest(
                chunk_idx=chunk_idx,
                candidate_ids=tuple(cand_ids),
                request=req,
                shared_state_visual_tokens=shared_vis,
                naive_instructions_visual_tokens=naive_vis,
            )
        )
    return out


@dataclass(frozen=True)
class CuratedDecoy:
    """Evaluated decoy candidate with duplicate gate, similarity score, and MAD confidence."""

    candidate_id: str
    mutation_type: str
    description: str
    is_control_duplicate: bool
    pixel_diff_l1: float
    is_identical: float
    silhouette_similarity: float
    mad_confidence: float
    status: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CurationResult:
    """Deterministic hard-negative selection result with full audit trail & cost receipt."""

    selected: tuple[CuratedDecoy, ...]
    valid_pool: tuple[CuratedDecoy, ...]
    rejected_duplicates: tuple[CuratedDecoy, ...]
    ambiguous: tuple[CuratedDecoy, ...]
    chunks: int
    packing_savings_visual_tokens: int
    estimated_input_tokens: int
    actual_input_tokens: int | None
    estimated_cost_usd: float
    actual_cost_usd: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "selected": [d.to_dict() for d in self.selected],
            "valid_pool": [d.to_dict() for d in self.valid_pool],
            "rejected_duplicates": [d.to_dict() for d in self.rejected_duplicates],
            "ambiguous": [d.to_dict() for d in self.ambiguous],
            "chunks": self.chunks,
            "packing_savings_visual_tokens": self.packing_savings_visual_tokens,
            "estimated_input_tokens": self.estimated_input_tokens,
            "actual_input_tokens": self.actual_input_tokens,
            "estimated_cost_usd": self.estimated_cost_usd,
            "actual_cost_usd": self.actual_cost_usd,
        }


def select_hard_negatives(
    candidates: Sequence[DecoyCandidate],
    answers: Mapping[str, Any],
    *,
    top_k: int = 5,
    max_identical_prob: float = 0.15,
    min_mad_conf: float = 0.50,
    chunks: int = 1,
    packing_savings_visual_tokens: int = 0,
    estimated_input_tokens: int = 0,
    actual_input_tokens: int | None = None,
) -> CurationResult:
    """Deterministically reject duplicates, flag bimodal ratings, and rank top-K hard negatives."""
    _require_pos_int(top_k, "top_k")
    max_ident = _require_probability(max_identical_prob, "max_identical_prob")
    min_mad = _require_probability(min_mad_conf, "min_mad_conf")

    valid_pool: list[CuratedDecoy] = []
    rejected_duplicates: list[CuratedDecoy] = []
    ambiguous: list[CuratedDecoy] = []

    for cand in candidates:
        cid = cand.candidate_id
        id_key = f"is_identical__{cid}"
        sim_key = f"silhouette_similarity__{cid}"
        if id_key not in answers or sim_key not in answers:
            raise ValueError(f"Missing curation answers for candidate {cid!r}")

        id_ans = answers[id_key]
        sim_ans = answers[sim_key]
        if not isinstance(id_ans, Mapping) or id_ans.get("type") != "noul" or "noul" not in id_ans:
            raise ValueError(f"Invalid noul answer for {id_key!r}")
        if not isinstance(sim_ans, Mapping) or sim_ans.get("type") != "score":
            raise ValueError(f"Invalid score answer for {sim_key!r}")

        p_ident = _require_probability(id_ans["noul"], f"{id_key}.noul")
        sim_probs = _extract_score_probs(sim_ans)
        if len(sim_probs) != 4:
            raise ValueError(f"{sim_key} requires 4 score levels (got {len(sim_probs)})")
        sim_exp = sum(i * p for i, p in enumerate(sim_probs))
        sim_mad = score_mad_confidence(sim_probs)

        if p_ident > max_ident:
            rejected_duplicates.append(
                CuratedDecoy(
                    candidate_id=cid,
                    mutation_type=cand.mutation_type,
                    description=cand.description,
                    is_control_duplicate=cand.is_control_duplicate,
                    pixel_diff_l1=cand.pixel_diff_l1,
                    is_identical=p_ident,
                    silhouette_similarity=sim_exp,
                    mad_confidence=sim_mad,
                    status="rejected_duplicate",
                    reason=f"is_identical={p_ident:.3f} exceeds ceiling {max_ident:.2f}",
                )
            )
        elif sim_mad < min_mad:
            ambiguous.append(
                CuratedDecoy(
                    candidate_id=cid,
                    mutation_type=cand.mutation_type,
                    description=cand.description,
                    is_control_duplicate=cand.is_control_duplicate,
                    pixel_diff_l1=cand.pixel_diff_l1,
                    is_identical=p_ident,
                    silhouette_similarity=sim_exp,
                    mad_confidence=sim_mad,
                    status="ambiguous",
                    reason=f"MAD confidence={sim_mad:.3f} < {min_mad:.2f} (bimodal/spread rating)",
                )
            )
        else:
            valid_pool.append(
                CuratedDecoy(
                    candidate_id=cid,
                    mutation_type=cand.mutation_type,
                    description=cand.description,
                    is_control_duplicate=cand.is_control_duplicate,
                    pixel_diff_l1=cand.pixel_diff_l1,
                    is_identical=p_ident,
                    silhouette_similarity=sim_exp,
                    mad_confidence=sim_mad,
                    status="valid_decoy",
                    reason="passed duplicate ceiling and MAD confidence gate",
                )
            )

    # Rank valid hard negatives: highest deceptive similarity, tie-break lowest duplicate risk.
    valid_pool.sort(
        key=lambda d: (-d.silhouette_similarity, d.is_identical, -d.mad_confidence, d.candidate_id)
    )
    selected = tuple(valid_pool[:top_k])
    return CurationResult(
        selected=selected,
        valid_pool=tuple(valid_pool),
        rejected_duplicates=tuple(rejected_duplicates),
        ambiguous=tuple(ambiguous),
        chunks=chunks,
        packing_savings_visual_tokens=packing_savings_visual_tokens,
        estimated_input_tokens=estimated_input_tokens,
        actual_input_tokens=actual_input_tokens,
        estimated_cost_usd=estimate_cost_usd(estimated_input_tokens),
        actual_cost_usd=(
            estimate_cost_usd(actual_input_tokens) if actual_input_tokens is not None else None
        ),
    )


def load_candidates_from_dir(directory: Path) -> list[DecoyCandidate]:
    """Load external candidate decoy images from a directory sorted deterministically."""
    if not directory.is_dir():
        raise ValueError(f"Candidates directory not found: {directory}")
    allowed_exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
    paths = sorted(
        p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in allowed_exts
    )
    if not paths:
        raise ValueError(f"No supported image files found in {directory}")
    out: list[DecoyCandidate] = []
    for idx, p in enumerate(paths):
        img = normalize_bgr(p)
        out.append(
            DecoyCandidate(
                candidate_id=f"cand_{idx:02d}",
                mutation_type=f"external:{p.stem}",
                description=f"External candidate image {p.name}",
                is_control_duplicate=False,
                image_bgr=img,
                pixel_diff_l1=-1.0,
            )
        )
    return out


def curate_hard_negatives(
    reference: np.ndarray | PILImage.Image | str | Path,
    candidates: Sequence[DecoyCandidate] | None = None,
    *,
    transport: Transport | None = None,
    top_k: int = 5,
    max_identical_prob: float = 0.15,
    min_mad_conf: float = 0.50,
    seed: int = 20261215,
    include_exact_control: bool = True,
    allow_long_context: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run Module C active decoy curation (dry-run or via injected transport)."""
    ref_bgr = normalize_bgr(reference)
    cand_list = (
        list(candidates)
        if candidates is not None
        else generate_decoy_candidates(
            ref_bgr, seed=seed, include_exact_control=include_exact_control
        )
    )
    batches = build_curate_requests(
        ref_bgr, cand_list, allow_long_context=allow_long_context
    )
    total_est_tokens = sum(b.request.estimated_per_request_tokens for b in batches)
    total_saved_vis = sum(b.visual_tokens_saved for b in batches)

    if dry_run or transport is None:
        return {
            "module": "curate",
            "mode": "dry_run",
            "model": MODEL,
            "candidate_count": len(cand_list),
            "candidates": [
                {
                    "candidate_id": c.candidate_id,
                    "mutation_type": c.mutation_type,
                    "description": c.description,
                    "is_control_duplicate": c.is_control_duplicate,
                    "pixel_diff_l1": c.pixel_diff_l1,
                }
                for c in cand_list
            ],
            "chunks": len(batches),
            "packing_savings_visual_tokens": total_saved_vis,
            "batch_summaries": [b.request.summary() for b in batches],
            "sample_request_body": batches[0].request.body,
            "estimated_input_tokens": total_est_tokens,
            "estimated_cost_usd": estimate_cost_usd(total_est_tokens),
            "curation": None,
        }

    merged_answers: dict[str, Any] = {}
    models_seen: list[str] = []
    total_actual_tokens = 0
    all_have_usage = True
    for batch in batches:
        raw_resp = transport(batch.request)
        validated = validate_systemone_response(raw_resp, batch.request.body["questions"])
        obs_model = validated["model"]
        if obs_model not in models_seen:
            models_seen.append(obs_model)
        merged_answers.update(validated["answers"])
        usage_tok = (validated.get("usage") or {}).get("input_tokens")
        if usage_tok is not None:
            total_actual_tokens += int(usage_tok)
        else:
            all_have_usage = False

    curation = select_hard_negatives(
        cand_list,
        merged_answers,
        top_k=top_k,
        max_identical_prob=max_identical_prob,
        min_mad_conf=min_mad_conf,
        chunks=len(batches),
        packing_savings_visual_tokens=total_saved_vis,
        estimated_input_tokens=total_est_tokens,
        actual_input_tokens=total_actual_tokens if all_have_usage else None,
    )
    return {
        "module": "curate",
        "mode": "executed",
        "model": models_seen[-1] if models_seen else MODEL,
        "models_seen": models_seen,
        "candidate_count": len(cand_list),
        "chunks": len(batches),
        "batch_summaries": [b.request.summary() for b in batches],
        "curation": curation.to_dict(),
    }


# ---------------------------------------------------------------------------
# Clean CLI (`python jev_metacog.py`)
# ---------------------------------------------------------------------------


def _add_execution_flags(subparser: argparse.ArgumentParser) -> None:
    mode_group = subparser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Validate requests and print offline plan/cost receipt without calling the API (default).",
    )
    mode_group.add_argument(
        "--live",
        action="store_true",
        default=False,
        help="Explicitly send live requests to api.typesafe.ai using TYPESAFE_API_KEY or --key-file.",
    )
    subparser.add_argument(
        "--key-file",
        type=Path,
        default=None,
        help=(
            "Explicit path to TypeSafe API key file (overrides TYPESAFE_API_KEY; "
            "only read when --live is set)."
        ),
    )
    subparser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write full JSON output.",
    )


def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="jev_metacog.py",
        description=(
            "Jev 1.14 Multimodal Metacognitive Search Controller, Zero-Reference/Hybrid "
            "Semantic Search, and Active Blind-Exam Decoy Curator."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_route = sub.add_parser(
        "route",
        help="Module A: Fuse board overview + reference + OpenCV telemetry to plan search strategy.",
    )
    p_route.add_argument("board", type=Path, help="Path to board image.")
    p_route.add_argument("reference", type=Path, help="Path to reference logo image.")
    p_route.add_argument(
        "--overview-max-side",
        type=int,
        default=896,
        help="Max side in [280, 1568] for board overview image (default: 896).",
    )
    p_route.add_argument(
        "--no-balance-order",
        action="store_true",
        help="Disable reversed-order companion choice questions.",
    )
    _add_execution_flags(p_route)

    p_sem = sub.add_parser(
        "semantic",
        help="Module B: Zero-reference text, reference-only, or hybrid semantic tile search.",
    )
    p_sem.add_argument("board", type=Path, help="Path to board image.")
    p_sem.add_argument("--query", type=str, default=None, help="Text description of target symbol.")
    p_sem.add_argument(
        "--reference", type=Path, default=None, help="Optional path to reference logo image."
    )
    p_sem.add_argument(
        "--where",
        type=str,
        default=None,
        help="Optional semantic predicate (e.g. 'rotated sideways or partially occluded').",
    )
    p_sem.add_argument(
        "--max-tile-side",
        type=int,
        default=640,
        help="Maximum coarse tile side in [280, 1568] (default: 640).",
    )
    p_sem.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Maximum Wave-1 survivors promoted to Wave-2 zoom-refine (default: 3).",
    )
    _add_execution_flags(p_sem)

    p_cur = sub.add_parser(
        "curate",
        help="Module C: Generate and curate hard-negative decoys for Blind Exams.",
    )
    p_cur.add_argument("reference", type=Path, help="Path to reference logo image.")
    p_cur.add_argument(
        "--candidates-dir",
        type=Path,
        default=None,
        help="Optional directory of external decoy images instead of procedural mutations.",
    )
    p_cur.add_argument("--top-k", type=int, default=5, help="Number of hard negatives to select.")
    p_cur.add_argument(
        "--seed",
        type=int,
        default=20261215,
        help="Random seed for deterministic procedural decoy generation.",
    )
    p_cur.add_argument(
        "--no-control",
        action="store_true",
        help="Omit the exact-copy duplicate control from procedural candidates.",
    )
    _add_execution_flags(p_cur)
    return parser


def main(argv: Sequence[str] | None = None, *, transport: Transport | None = None) -> int:
    parser = build_cli_parser()
    args = parser.parse_args(argv)

    owned_transport: LiveJevTransport | None = None
    try:
        is_dry_run = not args.live
        active_transport: Transport | None = None
        if args.live:
            if transport is not None:
                active_transport = transport
            else:
                owned_transport = LiveJevTransport(read_api_key(args.key_file))
                active_transport = owned_transport
        elif transport is not None and not args.dry_run:
            active_transport = transport
            is_dry_run = False

        if args.command == "route":
            result = route_search(
                args.board,
                args.reference,
                transport=active_transport,
                overview_max_side=args.overview_max_side,
                balance_choice_order=not args.no_balance_order,
                dry_run=is_dry_run,
            )
        elif args.command == "semantic":
            sem_query = build_semantic_query(
                query=args.query,
                reference_image=args.reference,
                where=args.where,
            )
            result = semantic_search(
                args.board,
                sem_query,
                transport=active_transport,
                max_tile_side=args.max_tile_side,
                top_k=args.top_k,
                dry_run=is_dry_run,
            )
        elif args.command == "curate":
            cands = (
                load_candidates_from_dir(args.candidates_dir)
                if args.candidates_dir is not None
                else None
            )
            result = curate_hard_negatives(
                args.reference,
                candidates=cands,
                transport=active_transport,
                top_k=args.top_k,
                seed=args.seed,
                include_exact_control=not args.no_control,
                dry_run=is_dry_run,
            )
        else:
            raise ValueError(f"Unknown subcommand: {args.command!r}")

        serialized = json.dumps(result, indent=2, allow_nan=False) + "\n"
        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(serialized, encoding="utf-8")
        print(serialized, end="")
        return 0
    except (ValueError, TypeError, OSError, requests.RequestException) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    finally:
        if owned_transport is not None:
            owned_transport.close()


if __name__ == "__main__":
    raise SystemExit(main())
