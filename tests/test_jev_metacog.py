"""Offline unit, OpenAPI contract, geometry, mock-oracle, and CLI tests for `jev_metacog.py`."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import cv2 as cv
import numpy as np
import requests
from PIL import Image as PILImage

from jev_finder import jev_metacog as jm

REPO_ROOT = Path(__file__).resolve().parent.parent
OPENAPI_PATH = REPO_ROOT / "docs" / "jev" / "openapi.json"
BOARD_FIXTURE = REPO_ROOT / "assets" / "HZicDELakAAsa1W.jpg"
REF_FIXTURE = REPO_ROOT / "assets" / "typesafeLogo.png"


def _validate_openapi(body: dict[str, Any], schema_name: str = "SystemOneRequest") -> None:
    spec = json.loads(OPENAPI_PATH.read_text(encoding="utf-8"))
    if importlib.util.find_spec("jsonschema") is not None:
        from jsonschema import Draft202012Validator

        schema = {
            "components": spec["components"],
            "$ref": f"#/components/schemas/{schema_name}",
        }
        Draft202012Validator(schema).validate(body)

    # Always run lightweight structural checks even without jsonschema installed.
    if schema_name == "SystemOneRequest":
        assert body["model"] == jm.MODEL
        assert isinstance(body["questions"], dict) and len(body["questions"]) >= 1
        for q in body["questions"].values():
            kind = q["type"]
            assert kind in ("noul", "choice", "score", "box")
            if kind == "box":
                assert "criteria" not in q
            elif kind == "score":
                assert isinstance(q["criteria"], list) and 1 <= len(q["criteria"]) <= 10
            elif kind == "choice":
                assert isinstance(q["criteria"], dict) and 1 <= len(q["criteria"]) <= 255


def _assert_prepared_request_contract(req: jm.PreparedRequest) -> None:
    _validate_openapi(req.body, "SystemOneRequest")
    # Strict JSON without NaN/Inf.
    json.dumps(req.body, allow_nan=False)
    has_box = any(q["type"] == "box" for q in req.body["questions"].values())
    if req.images or has_box:
        assert req.headers.get(jm.IMAGES_HEADER_NAME) == "true"
    else:
        assert jm.IMAGES_HEADER_NAME not in req.headers

    assert req.wire_bytes <= jm.MAX_BODY_BYTES
    assert req.expanded_bytes <= jm.MAX_BODY_BYTES
    assert req.estimated_per_request_tokens <= jm.DEFAULT_PER_REQUEST_CONTEXT_TOKENS
    assert req.estimated_per_question_tokens <= jm.DEFAULT_PER_QUESTION_CONTEXT_TOKENS

    # Check every image meets [280, 1568] bounds, pixel area, baseline JPEG / still PNG.
    for ref_key, prep_img in req.images.items():
        assert req.uses_by_ref[ref_key] >= 1
        assert len(prep_img.data) <= jm.MAX_SINGLE_FILE_BYTES
        with PILImage.open(io.BytesIO(prep_img.data)) as pic:
            w, h = pic.size
            assert jm.MIN_SIDE <= w <= jm.MAX_SIDE
            assert jm.MIN_SIDE <= h <= jm.MAX_SIDE
            assert jm.MIN_PIXELS <= w * h <= jm.MAX_PIXELS
            assert (w, h) == (prep_img.width, prep_img.height)
            if prep_img.mime == "image/jpeg":
                assert pic.format == "JPEG"
                assert not pic.info.get("progressive", False)
            else:
                assert pic.format == "PNG"
                assert not getattr(pic, "is_animated", False)

    # Multipart binding: first part is `request`, 1-to-1 part correspondence.
    if req.images:
        parts = jm.build_multipart_parts(req)
        assert parts[0][0] == "request"
        assert parts[0][1][2] == "application/json"
        part_names = [name for name, _ in parts[1:]]
        assert len(part_names) == len(set(part_names))
        assert "request" not in part_names
        asset_parts = {meta["part"] for meta in req.body["assets"].values()}
        assert set(part_names) == asset_parts


def _make_synthetic_logo(side: int = 120) -> np.ndarray:
    """Create a crisp asymmetric geometric logo on a clean light background."""
    img = np.full((side, side, 3), 245, dtype=np.uint8)
    s = side
    cv.rectangle(img, (s // 6, s // 6), (5 * s // 6, 5 * s // 6), (30, 35, 45), 6)
    cv.rectangle(img, (s // 3, s // 3), (2 * s // 3, 2 * s // 3), (30, 35, 45), 5)
    cv.line(img, (s // 6, s // 2), (s // 2, s // 6), (30, 35, 45), 5)
    return img


def _make_score_answer(
    probs: tuple[float, float, float, float], rubric: tuple[str, str, str, str]
) -> dict[str, Any]:
    prob_map = {str(i): p for i, p in enumerate(probs)}
    return {
        "type": "score",
        "score": sum(i * p for i, p in enumerate(probs)),
        "confidence": jm.score_mad_confidence(probs),
        "legend": {str(i): rubric[i] for i in range(4)},
        "probabilities": prob_map,
    }


def _make_choice_answer(probs: dict[str, float]) -> dict[str, Any]:
    summary = jm.summarize_choice_probs(probs)
    return {
        "type": "choice",
        "choice": summary.choice,
        "confidence": summary.confidence,
        "probabilities": dict(probs),
    }


def _make_route_answers(
    *,
    target_present: float = 0.92,
    scene_probs: dict[str, float] | None = None,
    scene_rev_probs: dict[str, float] | None = None,
    mult_probs: dict[str, float] | None = None,
    mult_rev_probs: dict[str, float] | None = None,
    needs_rotation: float = 0.08,
    cv_reliable: float = 0.90,
    diff_probs: tuple[float, float, float, float] = (0.85, 0.12, 0.02, 0.01),
) -> dict[str, Any]:
    s_probs = scene_probs or {
        "clean_isolated_icons": 0.90,
        "dense_or_touching": 0.05,
        "noisy_gradient_or_cluttered": 0.03,
        "extreme_scale_or_tiny": 0.02,
    }
    m_probs = mult_probs or {"none": 0.04, "one": 0.92, "several": 0.04}
    out = {
        "target_present": {"type": "noul", "noul": target_present},
        "scene_regime": _make_choice_answer(s_probs),
        "multiplicity": _make_choice_answer(m_probs),
        "needs_rotation": {"type": "noul", "noul": needs_rotation},
        "cv_shortlist_reliable": {"type": "noul", "noul": cv_reliable},
        "visual_difficulty": _make_score_answer(diff_probs, jm.VISUAL_DIFFICULTY_RUBRIC),
    }
    if scene_rev_probs is not None:
        out["scene_regime_rev"] = _make_choice_answer(scene_rev_probs)
    if mult_rev_probs is not None:
        out["multiplicity_rev"] = _make_choice_answer(mult_rev_probs)
    return out


class OpenAPIAndWireTests(unittest.TestCase):
    def test_all_three_modules_comply_with_openapi_and_image_bounds(self) -> None:
        # Module A on real repo fixtures (1671x941 board, 148x148 alpha PNG reference).
        req_a, tel_a = jm.build_route_request(BOARD_FIXTURE, REF_FIXTURE)
        _assert_prepared_request_contract(req_a)
        self.assertGreater(tel_a.proposals, 0)
        self.assertIn("scene_regime_rev", req_a.body["questions"])
        self.assertIn("multiplicity_rev", req_a.body["questions"])

        req_a_single, _ = jm.build_route_request(
            BOARD_FIXTURE, REF_FIXTURE, balance_choice_order=False
        )
        _assert_prepared_request_contract(req_a_single)
        self.assertNotIn("scene_regime_rev", req_a_single.body["questions"])

        # Module B across ALL 3 query modes: text_only, reference_only, hybrid.
        board_bgr = jm.normalize_bgr(BOARD_FIXTURE)
        tiles = jm.plan_tile_grid((board_bgr.shape[1], board_bgr.shape[0]))
        self.assertGreaterEqual(len(tiles), 4)

        queries = [
            jm.build_semantic_query(
                query="two interlocking isometric hexagons forming an 8-hole vertical prism"
            ),
            jm.build_semantic_query(reference_image=REF_FIXTURE),
            jm.build_semantic_query(
                reference_image=REF_FIXTURE,
                where="rotated sideways or partially occluded",
            ),
        ]
        for q in queries:
            req_w1, _ = jm.build_wave1_tile_request(board_bgr, tiles[0], q, tile_idx=0)
            _assert_prepared_request_contract(req_w1)
            if q.mode == "text_only":
                self.assertEqual(len(req_w1.images), 1)
                self.assertNotIn("reference_image", req_w1.body["state"]["target"])
            else:
                self.assertEqual(len(req_w1.images), 2)
                self.assertIn("reference_image", req_w1.body["state"]["target"])

            req_w2, _ = jm.build_wave2_refine_request(
                board_bgr, (200, 200, 160, 160), q, cand_idx=0
            )
            _assert_prepared_request_contract(req_w2)

        # Module C on procedural decoys generated from real reference fixture.
        decoys = jm.generate_decoy_candidates(REF_FIXTURE, seed=20261215)
        batches = jm.build_curate_requests(REF_FIXTURE, decoys)
        self.assertEqual(len(batches), 1)
        _assert_prepared_request_contract(batches[0].request)
        # Single-occurrence packing: every asset referenced ONCE in shared state.
        for ref_key, count in batches[0].request.uses_by_ref.items():
            self.assertEqual(count, 1, f"Asset {ref_key} referenced {count} times")

    def test_exif_transpose_alpha_matte_and_wire_guardrails(self) -> None:
        # EXIF orientation=6 (90 deg CW): raw 200x400 becomes upright 400x200.
        raw_pil = PILImage.new("RGB", (200, 400), color=(40, 120, 200))
        exif = raw_pil.getexif()
        exif[0x0112] = 6
        buf = io.BytesIO()
        raw_pil.save(buf, format="JPEG", exif=exif.tobytes())
        buf.seek(0)
        with PILImage.open(buf) as loaded_pil:
            prep = jm.prepare_image(loaded_pil, max_side=560, fmt="JPEG")
        self.assertEqual(prep.orig_wh, (400, 200))
        self.assertEqual(prep.width, 400)
        self.assertEqual(prep.height, 280)
        self.assertGreater(prep.frame[1], 0.0)

        # Flat black RGB with silhouette encoded strictly in alpha must matte onto white.
        rgba = np.zeros((100, 100, 4), dtype=np.uint8)
        rgba[25:75, 25:75, 3] = 255
        bgr = jm.normalize_bgr(rgba)
        self.assertGreater(int(bgr[0, 0, 0]), 200)
        self.assertLess(int(bgr[50, 50, 0]), 20)

        # Pure-text request omits TypeSafe-Danger-Zone-Images header.
        text_req = jm.prepare_request(
            state={"note": "hello"},
            questions={"q": {"type": "noul", "instructions": "Is `note` non-empty?"}},
        )
        _assert_prepared_request_contract(text_req)
        self.assertNotIn(jm.IMAGES_HEADER_NAME, text_req.headers)

        # Guardrails: unused asset, overlapping refs, reserved part, depth > 64, NaN, >32 MiB.
        img_ok = jm.prepare_image(np.zeros((280, 280, 3), dtype=np.uint8), fmt="PNG")
        with self.assertRaises(ValueError):
            jm.prepare_request(
                state={"note": "no image ref"},
                questions={"q": {"type": "noul", "instructions": "Check."}},
                images={"<img:a>": img_ok},
            )
        with self.assertRaises(ValueError):
            jm.prepare_request(
                state={"a": "img_1", "b": "img_10"},
                questions={"q": {"type": "noul", "instructions": "Check."}},
                images={"img_1": img_ok, "img_10": img_ok},
            )
        with self.assertRaises(ValueError):
            jm.prepare_request(
                state={"a": "<img:a>"},
                questions={"q": {"type": "noul", "instructions": "Check."}},
                images={"<img:a>": img_ok},
                part_names={"<img:a>": "request"},
            )
        deep: Any = "leaf"
        for _ in range(70):
            deep = {"nested": deep}
        with self.assertRaises(ValueError):
            jm.prepare_request(
                state=deep,
                questions={"q": {"type": "noul", "instructions": "Check."}},
            )
        with self.assertRaises(ValueError):
            jm.prepare_request(
                state={"bad": float("nan")},
                questions={"q": {"type": "noul", "instructions": "Check."}},
            )
        fake_huge = jm.PreparedImage(
            data=b"x" * (12 * 1024 * 1024),
            mime="image/png",
            width=280,
            height=280,
            frame=(0.0, 0.0, 1.0, 1.0),
            orig_wh=(280, 280),
            estimated_visual_tokens=256,
        )
        with self.assertRaises(ValueError):
            jm.prepare_request(
                state={"a": "<img:big>", "b": "<img:big>", "c": "<img:big>"},
                questions={"q": {"type": "noul", "instructions": "Check."}},
                images={"<img:big>": fake_huge},
            )

    def test_validate_systemone_response_rejects_malformed_types_bools_nan_and_inverted_box(
        self,
    ) -> None:
        qs = {
            "p": {"type": "noul", "instructions": "Present?"},
            "c": {"type": "choice", "instructions": "Pick", "criteria": {"a": "A", "b": "B"}},
            "s": {"type": "score", "instructions": "Rate", "criteria": ["l0", "l1", "l2", "l3"]},
            "b": {"type": "box", "instructions": "Locate"},
        }
        valid = {
            "model": jm.MODEL,
            "answers": {
                "p": {"type": "noul", "noul": 0.9},
                "c": _make_choice_answer({"a": 0.8, "b": 0.2}),
                "s": _make_score_answer((0.0, 0.1, 0.2, 0.7), ("l0", "l1", "l2", "l3")),
                "b": {
                    "type": "box",
                    "box": {"left": 0.2, "top": 0.3, "right": 0.5, "bottom": 0.6},
                    "confidence": 0.85,
                },
            },
            "usage": {"input_tokens": 500, "output_tokens": 20},
        }
        _validate_openapi(valid, "SystemOneResponse")
        jm.validate_systemone_response(valid, qs)

        # Bool masquerading as int/float must fail.
        bad_bool_noul = json.loads(json.dumps(valid))
        bad_bool_noul["answers"]["p"]["noul"] = True
        with self.assertRaises(ValueError):
            jm.validate_systemone_response(bad_bool_noul, qs)

        bad_bool_usage = json.loads(json.dumps(valid))
        bad_bool_usage["usage"]["input_tokens"] = True
        with self.assertRaises(ValueError):
            jm.validate_systemone_response(bad_bool_usage, qs)

        # NaN / Inf / out of range.
        bad_nan = json.loads(json.dumps(valid))
        bad_nan["answers"]["p"]["noul"] = float("nan")
        with self.assertRaises(ValueError):
            jm.validate_systemone_response(bad_nan, qs)

        bad_range = json.loads(json.dumps(valid))
        bad_range["answers"]["p"]["noul"] = 1.25
        with self.assertRaises(ValueError):
            jm.validate_systemone_response(bad_range, qs)

        # Inverted box.
        bad_box = json.loads(json.dumps(valid))
        bad_box["answers"]["b"]["box"]["left"] = 0.7
        bad_box["answers"]["b"]["box"]["right"] = 0.4
        with self.assertRaises(ValueError):
            jm.validate_systemone_response(bad_box, qs)

        # Missing question key & mismatched type.
        bad_missing = json.loads(json.dumps(valid))
        del bad_missing["answers"]["b"]
        with self.assertRaises(ValueError):
            jm.validate_systemone_response(bad_missing, qs)

        bad_type = json.loads(json.dumps(valid))
        bad_type["answers"]["p"]["type"] = "choice"
        with self.assertRaises(ValueError):
            jm.validate_systemone_response(bad_type, qs)

        # Missing or empty model, missing ScoreAnswer legend, non-maximal choice, mismatched score.
        bad_no_model = json.loads(json.dumps(valid))
        del bad_no_model["model"]
        with self.assertRaises(ValueError):
            jm.validate_systemone_response(bad_no_model, qs)

        bad_blank_model = json.loads(json.dumps(valid))
        bad_blank_model["model"] = "   "
        with self.assertRaises(ValueError):
            jm.validate_systemone_response(bad_blank_model, qs)

        bad_no_legend = json.loads(json.dumps(valid))
        del bad_no_legend["answers"]["s"]["legend"]
        with self.assertRaises(ValueError):
            jm.validate_systemone_response(bad_no_legend, qs)

        bad_choice_nonmax = json.loads(json.dumps(valid))
        bad_choice_nonmax["answers"]["c"]["choice"] = "b"
        with self.assertRaises(ValueError):
            jm.validate_systemone_response(bad_choice_nonmax, qs)

        bad_score_mismatch = json.loads(json.dumps(valid))
        bad_score_mismatch["answers"]["s"]["score"] = 0.0
        with self.assertRaises(ValueError):
            jm.validate_systemone_response(bad_score_mismatch, qs)

        # TypeError for non-mapping top-level response / answer / box / region / state / answers.
        with self.assertRaises(TypeError):
            jm.validate_systemone_response(["not-a-dict"], qs)
        bad_ans_obj = json.loads(json.dumps(valid))
        bad_ans_obj["answers"]["p"] = "not-a-dict"
        with self.assertRaises(TypeError):
            jm.validate_systemone_response(bad_ans_obj, qs)
        with self.assertRaises(TypeError):
            jm.prepare_request(state=12345, questions={"q": {"type": "noul"}})
        with self.assertRaises(TypeError):
            jm.unmap_box("not-a-box", (0.0, 0.0, 1.0, 1.0), {"left": 0, "top": 0, "right": 1, "bottom": 1})  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            jm.unmap_box(
                {"left": 0.1, "top": 0.1, "right": 0.5, "bottom": 0.5},
                (0.0, 0.0, 1.0, 1.0),
                "not-a-region",  # type: ignore[arg-type]
            )
        with self.assertRaises(TypeError):
            jm.plan_search_strategy(
                "not-a-dict",  # type: ignore[arg-type]
                jm.BoardTelemetry((300, 300), (100, 100), 1, 20.0, 0.9, 0.1, 0.8, 0.9, 0.0),
            )

    def test_prepare_request_openapi_model_entry_types_and_iterative_depth_1500(self) -> None:
        # Reject empty or non-string model.
        with self.assertRaises(ValueError):
            jm.prepare_request(state="ok", questions={"q": {"type": "noul"}}, model="")
        with self.assertRaises(TypeError):
            jm.prepare_request(state="ok", questions={"q": {"type": "noul"}}, model=123)  # type: ignore[arg-type]

        # Reject invalid EntryType scalars in instructions and criteria.
        with self.assertRaises(TypeError):
            jm.prepare_request(
                state="ok", questions={"q": {"type": "noul", "instructions": 12345}}
            )
        with self.assertRaises(TypeError):
            jm.prepare_request(
                state="ok",
                questions={"q": {"type": "score", "criteria": [1, 2]}},
            )
        with self.assertRaises(TypeError):
            jm.prepare_request(
                state="ok",
                questions={"q": {"type": "choice", "criteria": {"a": 123}}},
            )
        with self.assertRaises(TypeError):
            jm.prepare_request(
                state="ok",
                questions={"q": {"type": "noul", "criteria": {"true": 123}}},
            )

        # Depth-1500 nested state must raise ValueError cleanly (never RecursionError!).
        deep: Any = "leaf"
        for _ in range(1500):
            deep = {"nested": deep}
        with self.assertRaises(ValueError):
            jm.prepare_request(
                state=deep,
                questions={"q": {"type": "noul", "instructions": "Check."}},
            )

    def test_live_transport_retries_429_pools_session_rejects_wire_nan_and_key_precedence(
        self,
    ) -> None:
        req = jm.prepare_request(
            state={"note": "offline transport check"},
            questions={"q": {"type": "noul", "instructions": "Check `note`."}},
        )

        class _FakeResp:
            def __init__(self, status: int, raw_json: str, headers: dict[str, str] | None = None):
                self.status_code = status
                self._raw = raw_json
                self.headers = headers or {}

            def json(self, **kwargs: Any) -> dict[str, Any]:
                return json.loads(self._raw, **kwargs)

        ok_raw = json.dumps(
            {
                "model": jm.MODEL,
                "answers": {"q": {"type": "noul", "noul": 0.85}},
                "usage": {"input_tokens": 120, "output_tokens": 8},
            }
        )
        calls: list[dict[str, Any]] = []

        def fake_send(session_self: Any, prepared: Any, **kwargs: Any) -> _FakeResp:
            calls.append(
                {
                    "session_id": id(session_self),
                    "allow_redirects": kwargs.get("allow_redirects"),
                    "headers": dict(prepared.headers),
                }
            )
            if len(calls) == 1:
                return _FakeResp(429, "{}", {"Retry-After": "0.25"})
            return _FakeResp(200, ok_raw)

        sleeps: list[float] = []
        with (
            jm.LiveJevTransport("dummy_placeholder_key_for_unit_test") as transport,
            mock.patch.object(requests.Session, "send", fake_send),
            mock.patch.object(jm.time, "sleep", side_effect=sleeps.append),
        ):
            data1 = transport(req)
            data2 = transport(req)
        self.assertEqual(data1["answers"]["q"]["noul"], 0.85)
        self.assertEqual(data2["answers"]["q"]["noul"], 0.85)
        self.assertEqual(sleeps, [0.25])
        self.assertEqual(transport.requests_sent, 3)
        self.assertEqual(transport.retries, 1)
        self.assertEqual(transport.input_tokens, 240)
        self.assertTrue(all(c["allow_redirects"] is False for c in calls))
        # Pooled session reused across retries and sequential calls.
        self.assertEqual(len({c["session_id"] for c in calls}), 1)

        # Wire-level NaN constant in JSON body must be rejected via parse_constant.
        nan_raw = (
            '{"model":"jev-1.14.0","extra":NaN,'
            '"answers":{"q":{"type":"noul","noul":0.5}},"usage":{"input_tokens":10,"output_tokens":1}}'
        )
        with (
            jm.LiveJevTransport("dummy_placeholder_key_for_unit_test") as nan_transport,
            mock.patch.object(
                requests.Session, "send", lambda *_a, **_k: _FakeResp(200, nan_raw)
            ),
            self.assertRaises(ValueError),
        ):
            nan_transport(req)

        # Excessive Retry-After (>15s) aborts without ignoring server backoff.
        sleeps_long: list[float] = []
        with (
            jm.LiveJevTransport("dummy_placeholder_key_for_unit_test") as long_transport,
            mock.patch.object(
                requests.Session,
                "send",
                lambda *_a, **_k: _FakeResp(429, "{}", {"Retry-After": "60"}),
            ),
            mock.patch.object(jm.time, "sleep", side_effect=sleeps_long.append),
            self.assertRaises(requests.HTTPError),
        ):
            long_transport(req)
        self.assertEqual(sleeps_long, [])

        # Explicit --key-file takes precedence over TYPESAFE_API_KEY; env key strips BOM.
        with tempfile.TemporaryDirectory() as tmp:
            explicit_path = Path(tmp) / "explicit_key.txt"
            explicit_path.write_text("\ufeffexplicit_placeholder_key\n", encoding="utf-8")
            with mock.patch.dict(os.environ, {"TYPESAFE_API_KEY": "\ufeffenv_placeholder_key"}):
                self.assertEqual(jm.read_api_key(None), "env_placeholder_key")
                self.assertEqual(jm.read_api_key(explicit_path), "explicit_placeholder_key")
        parser = jm.build_cli_parser()
        parsed_args = parser.parse_args(["curate", str(REF_FIXTURE)])
        self.assertIsNone(parsed_args.key_file)


class GeometryAndMathTests(unittest.TestCase):
    def test_unmap_box_handles_padded_frames_clipping_misses_and_subpixel_accuracy(self) -> None:
        # Skinny 640x90 crop padded vertically onto 640x280 canvas.
        strip = np.zeros((90, 640, 3), dtype=np.uint8)
        prep = jm.prepare_image(strip, max_side=896, upscale_to=280, fmt="PNG")
        self.assertEqual((prep.width, prep.height), (640, 280))
        fx, fy, fw, fh = prep.frame
        self.assertAlmostEqual(fx, 0.0, places=6)
        self.assertAlmostEqual(fw, 1.0, places=6)
        self.assertAlmostEqual(fy, 95 / 280, places=6)
        self.assertAlmostEqual(fh, 90 / 280, places=6)

        region = (100, 300, 640, 90)
        gt = (240, 320, 48, 36)
        # Convert GT into canvas normalized coordinates.
        norm_box = {
            "left": fx + ((gt[0] - region[0]) / region[2]) * fw,
            "top": fy + ((gt[1] - region[1]) / region[3]) * fh,
            "right": fx + ((gt[0] + gt[2] - region[0]) / region[2]) * fw,
            "bottom": fy + ((gt[1] + gt[3] - region[1]) / region[3]) * fh,
        }
        mapped = jm.unmap_box_xywh(norm_box, prep.frame, region, board_wh=(1000, 600))
        self.assertIsNotNone(mapped)
        assert mapped is not None
        for got, exp in zip(mapped, gt, strict=True):
            self.assertLessEqual(abs(got - exp), 1)

        # Box entirely inside top black padding bar -> returns None.
        miss_box = {"left": 0.1, "top": 0.01, "right": 0.4, "bottom": 0.20}
        self.assertIsNone(jm.unmap_box_xywh(miss_box, prep.frame, region))

        # Box partially overlapping padding -> clipped cleanly to content frame.
        partial = {"left": 0.0, "top": 0.10, "right": 0.5, "bottom": fy + 0.5 * fh}
        clipped = jm.unmap_box_xywh(partial, prep.frame, region)
        self.assertEqual(clipped, (100, 300, 320, 45))

        # Zero-area box -> None; inverted box -> ValueError.
        self.assertIsNone(
            jm.unmap_box_xywh({"left": 0.5, "top": 0.5, "right": 0.5, "bottom": 0.6}, prep.frame, region)
        )
        with self.assertRaises(ValueError):
            jm.unmap_box_xywh(
                {"left": 0.6, "top": 0.5, "right": 0.4, "bottom": 0.6}, prep.frame, region
            )

    def test_mad_confidence_and_choice_separation_edge_cases(self) -> None:
        self.assertAlmostEqual(jm.score_mad_confidence((0.0, 0.0, 0.0, 1.0)), 1.0, places=6)
        self.assertAlmostEqual(jm.score_mad_confidence((0.45, 0.05, 0.05, 0.45)), 0.0, places=6)
        # Mirror symmetry under level reversal.
        left = jm.score_mad_confidence((0.40, 0.40, 0.10, 0.10))
        right = jm.score_mad_confidence((0.10, 0.10, 0.40, 0.40))
        self.assertAlmostEqual(left, right, places=6)

        # p_second == 0.0 must never divide by zero or emit inf.
        pure = jm.summarize_choice_probs({"a": 1.0, "b": 0.0, "c": 0.0})
        self.assertEqual(pure.choice, "a")
        self.assertEqual(pure.p_second, 0.0)
        self.assertIsNone(pure.separation_ratio)
        json.dumps({"sep": pure.separation_ratio}, allow_nan=False)

        normal = jm.summarize_choice_probs({"a": 0.75, "b": 0.15, "c": 0.10})
        self.assertAlmostEqual(normal.separation_ratio or 0.0, 5.0, places=6)


class ModuleARoutingTests(unittest.TestCase):
    def test_extract_board_telemetry_on_real_and_edge_boards(self) -> None:
        tel = jm.extract_board_telemetry(BOARD_FIXTURE, REF_FIXTURE)
        self.assertEqual(tel.board_wh, (1671, 941))
        self.assertEqual(tel.ref_wh, (148, 148))
        self.assertGreater(tel.proposals, 1000)
        # Regression: real logo [1176, 599, 21, 30] must not be dropped by a small-box cap.
        self.assertGreaterEqual(tel.top_corr, 0.95)
        self.assertGreaterEqual(tel.corr_margin, 0.10)
        buckets = tel.semantic_summary()
        self.assertIn(buckets["proposal_density"], ("moderate", "dense", "very_dense"))
        self.assertEqual(buckets["correlation_separation"], "clear")
        json.dumps(tel.to_state_dict(), allow_nan=False)

        # Flat blank board yields zero proposals cleanly.
        blank = np.full((320, 480, 3), 240, dtype=np.uint8)
        tel_blank = jm.extract_board_telemetry(blank, _make_synthetic_logo())
        self.assertEqual(tel_blank.proposals, 0)
        self.assertEqual(tel_blank.semantic_summary()["proposal_density"], "empty")

        # Noisy gradient background lowers bg_uniformity below clean threshold.
        rng = np.random.default_rng(42)
        noisy = rng.integers(0, 255, size=(320, 480, 3), dtype=np.uint8)
        tel_noisy = jm.extract_board_telemetry(noisy, _make_synthetic_logo())
        self.assertLess(tel_noisy.bg_uniformity, 0.55)

    def test_all_six_routing_strategies_and_uncertainty_escalations(self) -> None:
        clean_tel = jm.BoardTelemetry(
            board_wh=(1200, 800),
            ref_wh=(148, 148),
            proposals=10,
            median_px=48.0,
            top_corr=0.91,
            second_corr=0.71,
            corr_margin=0.20,
            bg_uniformity=0.95,
            component_merge_ratio=0.05,
        )

        # 1. early_abstain_verify
        plan_abstain = jm.plan_search_strategy(
            _make_route_answers(
                target_present=0.08,
                mult_probs={"none": 0.94, "one": 0.04, "several": 0.02},
                diff_probs=(0.75, 0.20, 0.04, 0.01),
            ),
            clean_tel,
        )
        self.assertEqual(plan_abstain.strategy, "early_abstain_verify")
        self.assertFalse(plan_abstain.escalated_for_uncertainty)
        self.assertFalse(plan_abstain.enable_rotation_search)

        # 2. single_call_clean
        plan_clean = jm.plan_search_strategy(_make_route_answers(), clean_tel)
        self.assertEqual(plan_clean.strategy, "single_call_clean")
        self.assertEqual(plan_clean.estimated_calls, 2)
        self.assertFalse(plan_clean.escalated_for_uncertainty)

        # 3. fano7_ecc (moderate difficulty & rotated icons)
        plan_fano = jm.plan_search_strategy(
            _make_route_answers(
                diff_probs=(0.05, 0.80, 0.12, 0.03),
                needs_rotation=0.78,
            ),
            clean_tel,
        )
        self.assertEqual(plan_fano.strategy, "fano7_ecc")
        self.assertTrue(plan_fano.enable_rotation_search)
        self.assertEqual(plan_fano.estimated_calls, 8)

        # 4. singer13_ecc (dense/touching regime)
        plan_singer = jm.plan_search_strategy(
            _make_route_answers(
                scene_probs={
                    "clean_isolated_icons": 0.06,
                    "dense_or_touching": 0.86,
                    "noisy_gradient_or_cluttered": 0.05,
                    "extreme_scale_or_tiny": 0.03,
                },
                diff_probs=(0.02, 0.12, 0.78, 0.08),
            ),
            clean_tel,
        )
        self.assertEqual(plan_singer.strategy, "singer13_ecc")
        self.assertEqual(plan_singer.estimated_calls, 14)

        # 5. pure_jev_fovea (noisy/cluttered or unreliable CV)
        plan_fovea = jm.plan_search_strategy(
            _make_route_answers(
                scene_probs={
                    "clean_isolated_icons": 0.04,
                    "dense_or_touching": 0.08,
                    "noisy_gradient_or_cluttered": 0.82,
                    "extreme_scale_or_tiny": 0.06,
                },
                cv_reliable=0.18,
                diff_probs=(0.01, 0.04, 0.25, 0.70),
            ),
            clean_tel,
        )
        self.assertEqual(plan_fovea.strategy, "pure_jev_fovea")
        self.assertGreater(plan_fovea.estimated_calls, 4)

        # 6. multi_target_recursive_split
        plan_multi = jm.plan_search_strategy(
            _make_route_answers(
                target_present=0.94,
                mult_probs={"none": 0.02, "one": 0.08, "several": 0.90},
            ),
            clean_tel,
        )
        self.assertEqual(plan_multi.strategy, "multi_target_recursive_split")

        # Uncertainty escalation 1: Bimodal visual_difficulty (MAD=0.0 < 0.50).
        plan_bimodal = jm.plan_search_strategy(
            _make_route_answers(diff_probs=(0.45, 0.05, 0.05, 0.45)),
            clean_tel,
        )
        self.assertTrue(plan_bimodal.escalated_for_uncertainty)
        self.assertEqual(plan_bimodal.strategy, "singer13_ecc")

        # Uncertainty escalation 2: Low choice separation (0.48 vs 0.45).
        plan_low_sep = jm.plan_search_strategy(
            _make_route_answers(
                scene_probs={
                    "clean_isolated_icons": 0.48,
                    "dense_or_touching": 0.45,
                    "noisy_gradient_or_cluttered": 0.04,
                    "extreme_scale_or_tiny": 0.03,
                }
            ),
            clean_tel,
        )
        self.assertTrue(plan_low_sep.escalated_for_uncertainty)
        self.assertEqual(plan_low_sep.strategy, "singer13_ecc")

        # Uncertainty escalation 3: Forward vs reversed choice order disagreement.
        plan_order = jm.plan_search_strategy(
            _make_route_answers(
                scene_probs={
                    "clean_isolated_icons": 0.72,
                    "dense_or_touching": 0.20,
                    "noisy_gradient_or_cluttered": 0.04,
                    "extreme_scale_or_tiny": 0.04,
                },
                scene_rev_probs={
                    "clean_isolated_icons": 0.25,
                    "dense_or_touching": 0.67,
                    "noisy_gradient_or_cluttered": 0.04,
                    "extreme_scale_or_tiny": 0.04,
                },
            ),
            clean_tel,
        )
        self.assertTrue(plan_order.order_disagreement)
        self.assertTrue(plan_order.escalated_for_uncertainty)
        self.assertEqual(plan_order.strategy, "singer13_ecc")

        # Companion noul safety: multiplicity=none NEVER abstains when target_present=0.88.
        plan_conflict = jm.plan_search_strategy(
            _make_route_answers(
                target_present=0.88,
                mult_probs={"none": 0.90, "one": 0.07, "several": 0.03},
            ),
            clean_tel,
        )
        self.assertNotEqual(plan_conflict.strategy, "early_abstain_verify")
        self.assertTrue(plan_conflict.escalated_for_uncertainty)

        # Tiny-board and heavy-clutter safety: neither early-abstains from overview alone.
        plan_tiny = jm.plan_search_strategy(
            _make_route_answers(
                target_present=0.10,
                scene_probs={
                    "clean_isolated_icons": 0.03,
                    "dense_or_touching": 0.04,
                    "noisy_gradient_or_cluttered": 0.05,
                    "extreme_scale_or_tiny": 0.88,
                },
                mult_probs={"none": 0.90, "one": 0.07, "several": 0.03},
                diff_probs=(0.02, 0.08, 0.25, 0.65),
            ),
            clean_tel,
        )
        self.assertEqual(plan_tiny.strategy, "pure_jev_fovea")

        plan_clutter = jm.plan_search_strategy(
            _make_route_answers(
                target_present=0.10,
                scene_probs={
                    "clean_isolated_icons": 0.04,
                    "dense_or_touching": 0.05,
                    "noisy_gradient_or_cluttered": 0.87,
                    "extreme_scale_or_tiny": 0.04,
                },
                mult_probs={"none": 0.90, "one": 0.06, "several": 0.04},
                diff_probs=(0.10, 0.70, 0.15, 0.05),
            ),
            clean_tel,
        )
        self.assertEqual(plan_clutter.strategy, "pure_jev_fovea")

    def test_route_search_with_injected_mock_transport(self) -> None:
        seen: list[jm.PreparedRequest] = []

        def mock_transport(req: jm.PreparedRequest) -> dict[str, Any]:
            seen.append(req)
            _assert_prepared_request_contract(req)
            s_probs = {
                "clean_isolated_icons": 0.88,
                "dense_or_touching": 0.06,
                "noisy_gradient_or_cluttered": 0.04,
                "extreme_scale_or_tiny": 0.02,
            }
            m_probs = {"none": 0.03, "one": 0.93, "several": 0.04}
            return {
                "model": jm.MODEL,
                "answers": _make_route_answers(
                    scene_probs=s_probs,
                    scene_rev_probs=s_probs,
                    mult_probs=m_probs,
                    mult_rev_probs=m_probs,
                    diff_probs=(0.05, 0.80, 0.12, 0.03),
                ),
                "usage": {"input_tokens": 2150, "output_tokens": 96},
            }

        res = jm.route_search(BOARD_FIXTURE, REF_FIXTURE, transport=mock_transport)
        self.assertEqual(len(seen), 1)
        self.assertEqual(res["mode"], "executed")
        self.assertEqual(res["plan"]["strategy"], "fano7_ecc")
        self.assertEqual(res["usage"]["actual_route_input_tokens"], 2150)
        self.assertGreater(res["usage"]["actual_route_cost_usd"], 0.0)


class ModuleBSemanticSearchTests(unittest.TestCase):
    def _build_board_and_oracle(
        self,
        *,
        gt_box: tuple[int, int, int, int] | None,
        wave2_bimodal: bool = False,
        wave2_miss_frame: bool = False,
    ) -> tuple[np.ndarray, jm.Transport, list[jm.PreparedRequest]]:
        board = np.full((800, 1200, 3), 235, dtype=np.uint8)
        if gt_box is not None:
            gx, gy, gw, gh = gt_box
            # Draw an asymmetric framed icon strictly inside `[gx:gx+gw, gy:gy+gh]`.
            patch = np.full((gh, gw, 3), 235, dtype=np.uint8)
            patch[:3, :] = (30, 35, 45)
            patch[-3:, :] = (30, 35, 45)
            patch[:, :3] = (30, 35, 45)
            patch[:, -3:] = (30, 35, 45)
            patch[gh // 4 : 3 * gh // 4, gw // 4 : 3 * gw // 4] = (30, 35, 45)
            patch[gh // 3 : 2 * gh // 3, gw // 3 : 2 * gw // 3] = 235
            board[gy : gy + gh, gx : gx + gw] = patch

        seen: list[jm.PreparedRequest] = []

        def oracle(req: jm.PreparedRequest) -> dict[str, Any]:
            seen.append(req)
            _assert_prepared_request_contract(req)
            state = req.body["state"]
            is_wave1 = "tile" in state
            img_tag = state["tile"] if is_wave1 else state["zoom_crop"]
            prep_img = req.images[img_tag]

            # Decode the real uploaded bytes and detect the dark logo inside the content frame.
            arr = np.frombuffer(prep_img.data, dtype=np.uint8)
            decoded = cv.imdecode(arr, cv.IMREAD_COLOR)
            assert decoded is not None
            dh, dw = decoded.shape[:2]
            fx, fy, fw, fh = prep_img.frame
            cx0, cy0 = round(fx * dw), round(fy * dh)
            cx1, cy1 = round((fx + fw) * dw), round((fy + fh) * dh)
            content = decoded[cy0:cy1, cx0:cx1]
            gray = cv.cvtColor(content, cv.COLOR_BGR2GRAY)
            ys, xs = np.where(gray < 140)
            detected = len(xs) >= 40

            if not detected:
                # Forced box returns a plausible decoy box, but companion noul is low.
                return {
                    "model": jm.MODEL,
                    "answers": {
                        "present": {"type": "noul", "noul": 0.08},
                        "locate": {
                            "type": "box",
                            "box": {"left": 0.2, "top": 0.2, "right": 0.4, "bottom": 0.4},
                            "confidence": 0.72,
                        },
                        "match_quality": _make_score_answer(
                            (0.82, 0.14, 0.03, 0.01), jm.SEMANTIC_MATCH_RUBRIC
                        ),
                    },
                    "usage": {"input_tokens": 1100, "output_tokens": 40},
                }

            if not is_wave1 and wave2_miss_frame:
                norm_box = {"left": 0.0, "top": 0.0, "right": 0.0, "bottom": 0.0}
            else:
                bx0 = (cx0 + int(xs.min())) / dw
                by0 = (cy0 + int(ys.min())) / dh
                bx1 = (cx0 + int(xs.max()) + 1) / dw
                by1 = (cy0 + int(ys.max()) + 1) / dh
                norm_box = {"left": bx0, "top": by0, "right": bx1, "bottom": by1}
            score_probs = (
                (0.45, 0.05, 0.05, 0.45)
                if (not is_wave1 and wave2_bimodal)
                else (0.01, 0.03, 0.16, 0.80)
            )
            return {
                "model": jm.MODEL,
                "answers": {
                    "present": {"type": "noul", "noul": 0.93},
                    "locate": {"type": "box", "box": norm_box, "confidence": 0.91},
                    "match_quality": _make_score_answer(score_probs, jm.SEMANTIC_MATCH_RUBRIC),
                },
                "usage": {"input_tokens": 1250, "output_tokens": 45},
            }

        return board, oracle, seen

    def test_text_only_reference_only_and_hybrid_locate_within_2px(self) -> None:
        gt = (742, 418, 48, 48)
        logo = _make_synthetic_logo(120)

        modes = [
            jm.build_semantic_query(
                query="nested square frame with an upper-left diagonal brace"
            ),
            jm.build_semantic_query(reference_image=logo),
            jm.build_semantic_query(
                reference_image=logo,
                where="rotated sideways or partially occluded",
            ),
        ]
        for query_obj in modes:
            board, oracle, seen = self._build_board_and_oracle(gt_box=gt)
            res = jm.semantic_search(board, query_obj, transport=oracle)
            self.assertEqual(res["status"], "found")
            self.assertEqual(res["query_mode"], query_obj.mode)
            self.assertEqual(res["waves"], 2)
            self.assertIsNotNone(res["box_xywh"])
            for got, exp in zip(res["box_xywh"], gt, strict=True):
                self.assertLessEqual(abs(got - exp), 2)
            if query_obj.mode == "text_only":
                for req in seen:
                    self.assertEqual(len(req.images), 1)

    def test_absent_abstention_bimodal_uncertainty_and_error_propagation(self) -> None:
        query_obj = jm.build_semantic_query(query="double hexagonal prism")
        # Absent control: skips Wave 2 completely and abstains cleanly.
        board_abs, oracle_abs, seen_abs = self._build_board_and_oracle(gt_box=None)
        res_abs = jm.semantic_search(board_abs, query_obj, transport=oracle_abs)
        self.assertEqual(res_abs["status"], "absent")
        self.assertIsNone(res_abs["box_xywh"])
        self.assertEqual(res_abs["waves"], 1)
        self.assertEqual(len(res_abs["wave2"]), 0)
        self.assertEqual(len(seen_abs), len(res_abs["wave1"]))

        # Bimodal Wave-2 score -> uncertain, box_xywh is None.
        board_bi, oracle_bi, _ = self._build_board_and_oracle(
            gt_box=(740, 420, 48, 48), wave2_bimodal=True
        )
        res_bi = jm.semantic_search(board_bi, query_obj, transport=oracle_bi)
        self.assertEqual(res_bi["status"], "uncertain")
        self.assertIsNone(res_bi["box_xywh"])
        self.assertEqual(res_bi["reason"], "wave2_bimodal_or_low_mad_confidence")

        # Degenerate/missed Wave-2 box -> uncertain, box_xywh is None.
        board_miss, oracle_miss, _ = self._build_board_and_oracle(
            gt_box=(740, 420, 48, 48), wave2_miss_frame=True
        )
        res_miss = jm.semantic_search(board_miss, query_obj, transport=oracle_miss)
        self.assertEqual(res_miss["status"], "uncertain")
        self.assertIsNone(res_miss["box_xywh"])

        # Transport HTTP error must propagate (never coerced to absent).
        def failing_transport(_req: jm.PreparedRequest) -> dict[str, Any]:
            raise requests.HTTPError("Jev API returned HTTP 500")

        with self.assertRaises(requests.HTTPError):
            jm.semantic_search(board_abs, query_obj, transport=failing_transport)

        # Invalid empty semantic query raises ValueError.
        with self.assertRaises(ValueError):
            jm.build_semantic_query(query="   ", reference_image=None)

    def test_semantic_preserves_max_tile_side_1200_and_logs_observed_model(self) -> None:
        big_board = np.full((1200, 1200, 3), 230, dtype=np.uint8)
        query_obj = jm.build_semantic_query(query="hexagonal prism")
        seen: list[jm.PreparedRequest] = []

        def custom_model_oracle(req: jm.PreparedRequest) -> dict[str, Any]:
            seen.append(req)
            _assert_prepared_request_contract(req)
            return {
                "model": "jev-1.14.0-observed",
                "answers": {
                    "present": {"type": "noul", "noul": 0.08},
                    "locate": {
                        "type": "box",
                        "box": {"left": 0.2, "top": 0.2, "right": 0.4, "bottom": 0.4},
                        "confidence": 0.5,
                    },
                    "match_quality": _make_score_answer(
                        (0.85, 0.10, 0.03, 0.02), jm.SEMANTIC_MATCH_RUBRIC
                    ),
                },
                "usage": {"input_tokens": 5000, "output_tokens": 20},
            }

        res = jm.semantic_search(
            big_board, query_obj, transport=custom_model_oracle, max_tile_side=1200
        )
        self.assertEqual(len(seen), 1)
        tile_img = seen[0].images["<img:tile_00>"]
        self.assertEqual((tile_img.width, tile_img.height), (1200, 1200))
        self.assertEqual(res["model"], "jev-1.14.0-observed")
        self.assertEqual(res["models_seen"], ["jev-1.14.0-observed"])


class ModuleCCuratorTests(unittest.TestCase):
    def test_procedural_decoys_determinism_packing_and_auto_chunking(self) -> None:
        cands_a = jm.generate_decoy_candidates(REF_FIXTURE, seed=20261215)
        cands_b = jm.generate_decoy_candidates(REF_FIXTURE, seed=20261215)
        self.assertEqual(len(cands_a), 9)
        self.assertEqual([c.mutation_type for c in cands_a], [c.mutation_type for c in cands_b])
        for ca, cb in zip(cands_a, cands_b, strict=True):
            self.assertTrue(np.array_equal(ca.image_bgr, cb.image_bgr))

        controls = [c for c in cands_a if c.is_control_duplicate]
        self.assertEqual(len(controls), 1)
        self.assertEqual(controls[0].pixel_diff_l1, 0.0)
        for mutated in [c for c in cands_a if not c.is_control_duplicate]:
            self.assertGreater(mutated.pixel_diff_l1, 0.0)

        batches = jm.build_curate_requests(REF_FIXTURE, cands_a)
        self.assertEqual(len(batches), 1)
        b0 = batches[0]
        _assert_prepared_request_contract(b0.request)
        # 9 candidates * 256 visual tokens saved vs repeating in instructions.
        self.assertEqual(b0.visual_tokens_saved, 9 * 256)
        self.assertEqual(b0.shared_state_visual_tokens, 10 * 256)
        self.assertEqual(b0.naive_instructions_visual_tokens, 19 * 256)
        for uses in b0.request.uses_by_ref.values():
            self.assertEqual(uses, 1)

        # Auto-chunking: 120 candidates at 280x280 must split cleanly inside 64k/32k limits.
        tiny_img = _make_synthetic_logo(64)
        many = [
            jm.DecoyCandidate(
                candidate_id=f"cand_{i:03d}",
                mutation_type="synthetic",
                description="Synthetic decoy",
                is_control_duplicate=False,
                image_bgr=tiny_img,
                pixel_diff_l1=0.1,
            )
            for i in range(120)
        ]
        chunked = jm.build_curate_requests(tiny_img, many)
        self.assertGreaterEqual(len(chunked), 2)
        covered_ids = [cid for ch in chunked for cid in ch.candidate_ids]
        self.assertEqual(len(covered_ids), 120)
        self.assertEqual(len(set(covered_ids)), 120)
        for ch in chunked:
            _assert_prepared_request_contract(ch.request)
            for uses in ch.request.uses_by_ref.values():
                self.assertEqual(uses, 1)

        # Regression: candidate_id="ref" and "reference" must NEVER clobber reference tag.
        reserved_like = [
            jm.DecoyCandidate("ref", "ext", "External ref", False, tiny_img, 0.1),
            jm.DecoyCandidate("reference", "ext", "External reference", False, tiny_img, 0.2),
        ]
        iso_batches = jm.build_curate_requests(tiny_img, reserved_like)
        self.assertEqual(len(iso_batches), 1)
        iso_req = iso_batches[0].request
        _assert_prepared_request_contract(iso_req)
        self.assertEqual(
            set(iso_req.images.keys()),
            {"<img:reference>", "<img:cand:ref>", "<img:cand:reference>"},
        )
        for uses in iso_req.uses_by_ref.values():
            self.assertEqual(uses, 1)
        # Generalized criteria.false must not enumerate procedural mutation jargon.
        ident_false = iso_req.body["questions"]["is_identical__ref"]["criteria"]["false"]
        self.assertNotIn("chamfer", ident_false)
        self.assertNotIn("shear", ident_false)

    def test_curate_rejects_duplicates_flags_bimodal_and_ranks_hard_negatives(self) -> None:
        cands = jm.generate_decoy_candidates(REF_FIXTURE, seed=20261215)
        by_id = {c.candidate_id: c for c in cands}

        def curate_oracle(req: jm.PreparedRequest) -> dict[str, Any]:
            _assert_prepared_request_contract(req)
            answers: dict[str, Any] = {}
            for cid in req.body["state"]["candidates"]:
                mtype = by_id[cid].mutation_type
                if mtype == "exact_copy_control":
                    p_ident = 0.97
                    sim = (0.0, 0.0, 0.05, 0.95)
                elif mtype == "interior_hole_fill":
                    p_ident = 0.04
                    sim = (0.01, 0.04, 0.15, 0.80)  # rank #1 hard negative
                elif mtype == "horizontal_mirror":
                    p_ident = 0.06
                    sim = (0.01, 0.05, 0.24, 0.70)  # rank #2 hard negative
                elif mtype == "stroke_break":
                    # Ties orthogonal_bar_perturbation on similarity, lower duplicate risk wins.
                    p_ident = 0.03
                    sim = (0.02, 0.08, 0.70, 0.20)
                elif mtype == "orthogonal_bar_perturbation":
                    p_ident = 0.11
                    sim = (0.02, 0.08, 0.70, 0.20)
                elif mtype == "aspect_shear":
                    # Bimodal score -> must be flagged as ambiguous, never promoted!
                    p_ident = 0.05
                    sim = (0.45, 0.05, 0.05, 0.45)
                elif mtype == "outer_corner_chamfer":
                    # Near-duplicate above 0.15 ceiling -> must be rejected!
                    p_ident = 0.22
                    sim = (0.01, 0.02, 0.12, 0.85)
                else:
                    p_ident = 0.02
                    sim = (0.10, 0.75, 0.12, 0.03)
                answers[f"is_identical__{cid}"] = {"type": "noul", "noul": p_ident}
                answers[f"silhouette_similarity__{cid}"] = _make_score_answer(
                    sim, jm.DECOY_SIMILARITY_RUBRIC
                )
            return {
                "model": "jev-1.14.0-curate-observed",
                "answers": answers,
                "usage": {"input_tokens": 5800, "output_tokens": 180},
            }

        res = jm.curate_hard_negatives(REF_FIXTURE, cands, transport=curate_oracle, top_k=4)
        self.assertEqual(res["model"], "jev-1.14.0-curate-observed")
        self.assertEqual(res["models_seen"], ["jev-1.14.0-curate-observed"])
        cur = res["curation"]
        rej_types = {d["mutation_type"] for d in cur["rejected_duplicates"]}
        amb_types = {d["mutation_type"] for d in cur["ambiguous"]}
        sel_types = [d["mutation_type"] for d in cur["selected"]]

        self.assertEqual(rej_types, {"exact_copy_control", "outer_corner_chamfer"})
        self.assertEqual(amb_types, {"aspect_shear"})
        self.assertEqual(len(sel_types), 4)
        self.assertEqual(sel_types[0], "interior_hole_fill")
        self.assertEqual(sel_types[1], "horizontal_mirror")
        # Tie-break on lowest `is_identical`: stroke_break (0.03) beats orthogonal_bar (0.11).
        self.assertEqual(sel_types[2], "stroke_break")
        self.assertEqual(sel_types[3], "orthogonal_bar_perturbation")
        self.assertEqual(cur["packing_savings_visual_tokens"], 9 * 256)
        self.assertEqual(cur["actual_input_tokens"], 5800)
        self.assertGreater(cur["actual_cost_usd"], 0.0)


class CLITests(unittest.TestCase):
    def _run_cli(self, argv: list[str]) -> tuple[int, dict[str, Any]]:
        out_buf = io.StringIO()
        err_buf = io.StringIO()
        with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
            code = jm.main(argv)
        self.assertEqual(code, 0, f"CLI failed with stderr: {err_buf.getvalue()}")
        return code, json.loads(out_buf.getvalue())

    def test_cli_dry_run_smoke_all_three_subcommands(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            json_out = Path(tmp) / "route_dry.json"
            _, route_data = self._run_cli(
                [
                    "route",
                    str(BOARD_FIXTURE),
                    str(REF_FIXTURE),
                    "--dry-run",
                    "--json-out",
                    str(json_out),
                ]
            )
            self.assertEqual(route_data["mode"], "dry_run")
            _validate_openapi(route_data["request_body"], "SystemOneRequest")
            self.assertTrue(json_out.is_file())
            self.assertEqual(json.loads(json_out.read_text(encoding="utf-8"))["module"], "route")

            _, sem_text = self._run_cli(
                [
                    "semantic",
                    str(BOARD_FIXTURE),
                    "--query",
                    "two interlocking isometric hexagons forming an 8-hole vertical prism",
                    "--dry-run",
                ]
            )
            self.assertEqual(sem_text["mode"], "dry_run")
            self.assertEqual(sem_text["query_mode"], "text_only")
            _validate_openapi(sem_text["sample_wave1_request_body"], "SystemOneRequest")
            _validate_openapi(sem_text["sample_wave2_request_body"], "SystemOneRequest")

            _, sem_hyb = self._run_cli(
                [
                    "semantic",
                    str(BOARD_FIXTURE),
                    "--reference",
                    str(REF_FIXTURE),
                    "--where",
                    "rotated sideways or partially occluded",
                    "--dry-run",
                ]
            )
            self.assertEqual(sem_hyb["query_mode"], "hybrid")
            _validate_openapi(sem_hyb["sample_wave1_request_body"], "SystemOneRequest")

            _, curate_data = self._run_cli(
                ["curate", str(REF_FIXTURE), "--dry-run"]
            )
            self.assertEqual(curate_data["mode"], "dry_run")
            self.assertEqual(curate_data["candidate_count"], 9)
            self.assertEqual(curate_data["packing_savings_visual_tokens"], 9 * 256)
            _validate_openapi(curate_data["sample_request_body"], "SystemOneRequest")


if __name__ == "__main__":
    unittest.main()
