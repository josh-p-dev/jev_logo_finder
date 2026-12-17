"""Exercise blind runs using synthetic PNGs, no labels or live credentials."""

import json
import os
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2 as cv
import numpy as np

from jev_finder import jev_fast, ranking
from scripts import blind_compare as scorer
from scripts import blind_predict as runner


class BlindPredictionTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.output = self.root / "predictions.jsonl"
        self.manifest = self.root / "questions.json"
        images = []
        for radius in [7, 9, 12]:
            pixels = np.zeros((48, 48), np.uint8)
            cv.circle(pixels, (24, 24), radius, 255, 2)
            blob = cv.imencode(".png", pixels)[1].tobytes()
            name = sha256(blob).hexdigest()
            (self.root / f"{name}.png").write_bytes(blob)
            images.append(name)
        self.questions = [
            {
                "id": sha256((images[0] + ref).encode()).hexdigest(),
                "board": images[0],
                "reference": ref,
            }
            for ref in images[1:]
        ]
        self.manifest.write_text(json.dumps(self.questions), encoding="utf-8")

    def records(self):
        return [json.loads(line) for line in self.output.read_bytes().splitlines()]

    def test_wide_is_offline_ordered_and_exclusive(self):
        with (
            patch.object(runner.finder, "read_key") as key,
            patch.object(runner.finder, "find") as find,
        ):
            runner.run(self.root, self.output, "wide")
            with self.assertRaises(FileExistsError):
                runner.run(self.root, self.output, "jev-rank", live=True)
            find.assert_not_called()
            key.assert_not_called()
        meta, *rows = self.records()
        self.assertEqual(
            meta["manifest"], sha256(self.manifest.read_bytes()).hexdigest()
        )
        self.assertEqual(meta["threshold"], runner.WIDE_THRESHOLD)
        self.assertEqual(meta["solver"], runner.source_hashes())
        self.assertEqual([r["id"] for r in rows], [q["id"] for q in self.questions])
        for row in rows:
            self.assertEqual(row["top"], row["pool"][0])
            self.assertEqual(
                row["prediction"],
                row["top"] if row["score"] >= runner.WIDE_THRESHOLD else None,
            )

    def test_preflight_checks_all_inputs_before_paid_work(self):
        original = self.questions[1]
        with patch.object(runner.finder, "read_key") as key:
            for bad in [
                self.questions[0],
                original | {"id": "0" * 64},
                original | {"board": "../board"},
                original | {"truth": None},
            ]:
                self.manifest.write_text(
                    json.dumps([self.questions[0], bad]), encoding="utf-8"
                )
                with self.assertRaises(ValueError):
                    runner.run(self.root, self.output, "jev-rank", live=True)
            self.manifest.write_text(json.dumps(self.questions), encoding="utf-8")
            (self.root / (original["reference"] + ".png")).write_bytes(b"changed")
            with self.assertRaises(ValueError):
                runner.run(self.root, self.output, "jev-rank", live=True)
            key.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_live_is_explicit(self):
        for method, live in [("wide", True), ("jev-rank", False), ("unknown", True)]:
            with self.assertRaises(ValueError):
                runner.run(self.root, self.output, method, live=live)

    def test_rank_passes_only_pixels_and_records_failure_without_retry(self):
        trace = {"box_xywh": None, "status": "uncertain"}
        with (
            patch.object(runner.finder, "read_key", return_value="mock"),
            patch.object(
                runner.finder, "find", side_effect=[trace, ValueError("private detail")]
            ) as find,
            self.assertRaisesRegex(RuntimeError, "Incomplete predictions"),
        ):
            runner.run(self.root, self.output, "jev-rank", live=True)
        self.assertEqual(find.call_count, 2)
        self.assertEqual(find.call_args.kwargs, {"key": "mock", "mode": "rank"})
        self.assertEqual([a.shape for a in find.call_args.args], [(48, 48, 3)] * 2)
        meta, first, last = self.records()
        self.assertIsNone(meta["threshold"])
        self.assertEqual(first["trace"], trace)
        self.assertEqual(last["status"], "error")
        self.assertEqual(last["error"], "ValueError")
        self.assertNotIn("private detail", self.output.read_text(encoding="utf-8"))

    def test_source_hashes_and_metadata_track_native_backend(self):
        expected_files = (
            "jev_finder/jev_fast.py",
            "rust/jev_fast/src/cv.rs",
            "rust/jev_fast/src/lib.rs",
        )
        for rel in expected_files:
            self.assertIn(rel, runner.SOURCES)
        hashes = runner.source_hashes()
        for rel in expected_files:
            expected = sha256(
                (runner.ROOT / rel).read_bytes().replace(b"\r\n", b"\n")
            ).hexdigest()
            self.assertEqual(hashes[rel], expected)

        with patch.dict(os.environ, {"JEV_DISABLE_RUST": "1"}):
            runner.run(self.root, self.output, "wide")
        meta_py, *_ = self.records()
        self.assertEqual(meta_py["backend"], "python")
        self.assertIsNone(meta_py["native_lib_sha256"])
        self.assertFalse(meta_py["nms_f64"])
        self.assertEqual(meta_py["solver"], hashes)

        if jev_fast.available():
            out_rust = self.root / "predictions_rust.jsonl"
            runner.run(self.root, out_rust, "wide")
            meta_rust = json.loads(out_rust.read_bytes().splitlines()[0])
            lib_path = jev_fast.library_path()
            self.assertIsNotNone(lib_path)
            assert lib_path is not None
            self.assertEqual(meta_rust["backend"], "rust")
            self.assertEqual(
                meta_rust["native_lib_sha256"],
                sha256(lib_path.read_bytes()).hexdigest(),
            )
            self.assertEqual(
                meta_rust["nms_f64"],
                hasattr(jev_fast._ensure_loaded(), "jev_nms_xywh_f64"),
            )
            self.assertEqual(meta_rust["solver"], hashes)

    def test_blind_compare_enforces_matching_backend_provenance(self):
        inputs = self.root / "compare_inputs"
        inputs.mkdir()
        pixels = np.zeros((24, 24), np.uint8)
        cv.circle(pixels, (12, 12), 6, 255, 2)
        blob = cv.imencode(".png", pixels)[1].tobytes()
        board = sha256(blob).hexdigest()
        (inputs / f"{board}.png").write_bytes(blob)

        refs = []
        for idx in (1, 2, 3):
            ref_px = np.full((24, 24), idx * 40, np.uint8)
            raw_ref = cv.imencode(".png", ref_px)[1].tobytes()
            ref_id = sha256(raw_ref).hexdigest()
            (inputs / f"{ref_id}.png").write_bytes(raw_ref)
            refs.append(ref_id)

        questions = [
            {"id": sha256((board + ref).encode()).hexdigest(), "board": board, "reference": ref}
            for ref in refs
        ]
        manifest_raw = json.dumps(questions).encode()
        (inputs / "questions.json").write_bytes(manifest_raw)
        manifest_sha = sha256(manifest_raw).hexdigest()

        answers = {
            q["id"]: {
                "family": "test",
                "board": board,
                "truth": None if idx == 2 else [0, 0, 12, 12],
            }
            for idx, q in enumerate(questions)
        }
        labels_raw = json.dumps({"answers": answers, "manifest": manifest_sha}).encode()
        labels_path = self.root / "labels.json"
        labels_path.write_bytes(labels_raw)
        commit_path = self.root / "commitment.txt"
        commit_path.write_text(
            f"Questions 3\nManifest SHA256 {manifest_sha}\nKey SHA256 {sha256(labels_raw).hexdigest()}\n",
            encoding="utf-8",
        )

        wide_rows = [
            {
                "id": q["id"],
                "ms": 1.0,
                "pool": [[0, 0, 12, 12]],
                "score": 0.99 if idx < 2 else 0.1,
                "top": [0, 0, 12, 12],
                "status": "found" if idx < 2 else "abstain",
                "prediction": [0, 0, 12, 12] if idx < 2 else None,
            }
            for idx, q in enumerate(questions)
        ]
        jev_rows = [
            {
                "id": q["id"],
                "ms": 1.0,
                "status": "found" if idx < 2 else "uncertain",
                "prediction": [0, 0, 12, 12] if idx < 2 else None,
                "trace": {
                    "model": scorer.MODEL,
                    "mode": "rank",
                    "requested_mode": "rank",
                    "status": "found" if idx < 2 else "uncertain",
                    "box_xywh": [0, 0, 12, 12] if idx < 2 else None,
                    "max_distance": ranking.MAX_DISTANCE,
                    "shortlist_size": ranking.SHORTLIST,
                    "decision": "verified_rank" if idx < 2 else "no_verified_match",
                    "selected_rank": 1 if idx < 2 else None,
                    "screen": [
                        {
                            "box_xywh": [0, 0, 12, 12],
                            "score": 0.9 if idx < 2 else 0.1,
                            "correlation": 0.99 if idx < 2 else 0.1,
                            "stroke_distance": 1.0 if idx < 2 else 6.0,
                            "rank": 1,
                        }
                    ],
                    "metrics": {"requests": 1, "waves": 1, "retries": 0, "input_tokens": 8},
                },
            }
            for idx, q in enumerate(questions)
        ]
        base_meta = {
            "python": "3.13.0",
            "opencv": "4.13.0",
            "numpy": "2.0.0",
            "pillow": "11.0.0",
            "requests": "2.32.0",
            "manifest": manifest_sha,
            "solver": {"finder.py": "frozen"},
        }
        wide_path = self.root / "wide_cmp.jsonl"
        jev_path = self.root / "jev_cmp.jsonl"

        def write_pair(wide_extra, jev_extra):
            wide_head = {
                **base_meta,
                "method": "wide",
                "threshold": runner.WIDE_THRESHOLD,
                **wide_extra,
            }
            jev_head = {**base_meta, "method": "jev-rank", "threshold": None, **jev_extra}
            wide_path.write_text(
                "\n".join(map(json.dumps, [wide_head, *wide_rows])), encoding="utf-8"
            )
            jev_path.write_text(
                "\n".join(map(json.dumps, [jev_head, *jev_rows])), encoding="utf-8"
            )

        with patch.object(scorer.runner, "source_hashes", return_value={"finder.py": "frozen"}):
            # Legacy headers without backend fields remain accepted.
            write_pair({}, {})
            report = scorer.compare(inputs, labels_path, wide_path, jev_path, commit_path)
            self.assertEqual(report["all"]["same_pool_verified_queries"], 3)

            # Matching backend provenance passes.
            prov = {"backend": "rust", "native_lib_sha256": "a" * 64, "nms_f64": True}
            write_pair(prov, prov)
            report = scorer.compare(inputs, labels_path, wide_path, jev_path, commit_path)
            self.assertEqual(report["environment"]["backend"], "rust")

            # Any mismatch in backend, native_lib_sha256, nms_f64, or presence rejects.
            for bad_jev in (
                {"backend": "python", "native_lib_sha256": None, "nms_f64": False},
                {"backend": "rust", "native_lib_sha256": "b" * 64, "nms_f64": True},
                {"backend": "rust", "native_lib_sha256": "a" * 64, "nms_f64": False},
                {},
            ):
                with self.subTest(bad_jev=bad_jev), self.assertRaisesRegex(
                    ValueError, "Environment mismatch"
                ):
                    write_pair(prov, bad_jev)
                    scorer.compare(inputs, labels_path, wide_path, jev_path, commit_path)

            # Paired headers claiming rust must carry valid 64-hex native_lib_sha256 and bool nms_f64.
            for invalid_pair in (
                {"backend": "rust", "native_lib_sha256": None, "nms_f64": True},
                {"backend": "rust", "native_lib_sha256": "not-hex", "nms_f64": True},
                {"backend": "rust", "native_lib_sha256": "a" * 64, "nms_f64": None},
                {"backend": ""},
            ):
                with self.subTest(invalid_pair=invalid_pair), self.assertRaises(ValueError):
                    write_pair(invalid_pair, invalid_pair)
                    scorer.compare(inputs, labels_path, wide_path, jev_path, commit_path)
