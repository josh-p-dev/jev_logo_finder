"""Exercise the serialized HTTP body without opening a network connection."""

import json
import unittest
from email import message_from_bytes
from email.policy import default
from unittest.mock import Mock, call, patch

import numpy as np
import requests

from jev_finder import jev


def reply(status=200, **fields):
    return Mock(status_code=status, headers={}, **{"json.return_value": fields})


class TransportTests(unittest.TestCase):
    def setUp(self):
        self.client = jev.Jev("offline-fixture")
        self.image = jev.encode(np.zeros((280, 280), np.uint8))
        self.args = (
            {"reference": "img-ref"},
            {"match": {"type": "noul", "instructions": "Same symbol?"}},
            {"img-ref": self.image},
        )
        send = patch("requests.Session.send")
        self.addCleanup(send.stop)
        self.send = send.start()

    @patch("jev_finder.jev.time.sleep")
    def test_retry_preserves_multipart_and_counts_wire_bytes(self, sleep):
        limited = reply(429)
        limited.headers["Retry-After"] = "2"
        ok = reply(answers={"match": {"noul": 0.9}}, usage={"input_tokens": 37})
        self.send.side_effect = [limited, reply(529), ok]
        self.client.ask(*self.args)
        self.assertEqual(sleep.call_args_list, [call(2), call(1)])
        request = self.send.call_args.args[0]
        self.assertEqual(request.url, jev.ENDPOINT)
        self.assertEqual(request.headers["TypeSafe-Danger-Zone-Images"], "true")
        header = f"Content-Type: {request.headers['Content-Type']}\r\n\r\n"
        body = message_from_bytes(header.encode() + request.body, policy=default)
        meta, image = body.iter_parts()
        self.assertEqual(meta["Content-Disposition"].params["name"], "request")
        self.assertEqual(meta.get_content_type(), "application/json")
        info = json.loads(meta.get_payload(decode=True))
        part = image["Content-Disposition"].params["name"]
        self.assertEqual(info["assets"]["img-ref"]["part"], part)
        self.assertEqual(image.get_payload(decode=True), self.image.data)
        for attempt in self.send.call_args_list:
            self.assertEqual(attempt.args[0].body, request.body)
        size = 3 * len(request.body)
        expected = {
            "requests": 3,
            "retries": 2,
            "upload_bytes": size,
            "input_tokens": 37,
        }
        self.assertEqual(self.client.metrics(), expected)

    def test_redirect_rejected_without_reflecting_response_body(self):
        self.send.return_value = reply(307)
        self.send.return_value.text = "untrusted body"
        with self.assertRaises(requests.HTTPError) as error:
            self.client.ask(*self.args)
        self.send.assert_called_once()
        self.assertFalse(self.send.call_args.kwargs["allow_redirects"])
        self.assertNotIn("offline-fixture", str(error.exception))
        self.assertNotIn("untrusted body", str(error.exception))

    @patch("jev_finder.jev.time.sleep")
    def test_retry_after_trims_whitespace_and_rejects_non_ascii_digits(self, sleep):
        first, second = reply(429), reply(529)
        first.headers["Retry-After"] = " 1.25\t"
        second.headers["Retry-After"] = "²"
        self.send.side_effect = [first, second, reply(answers={"match": {"noul": 0.9}})]
        self.client.ask(*self.args)
        self.assertEqual(sleep.call_args_list, [call(1.25), call(1)])

    @patch("jev_finder.jev.time.sleep")
    def test_retry_after_does_not_exceed_budget(self, sleep):
        limited = reply(429)
        limited.headers["Retry-After"] = " 11 "
        self.send.return_value = limited
        with self.assertRaises(requests.HTTPError):
            self.client.ask(*self.args)
        sleep.assert_not_called()
        self.send.assert_called_once()

    def test_asset_references_only_count_in_model_visible_values(self):
        with self.assertRaisesRegex(ValueError, "reserved"):
            self.client.ask("request", self.args[1], {"request": self.image})
        q = {"type": "choice", "criteria": {"img-ref": "first", "other": "second"}}
        for name in ("img-ref", "choice", jev.MODEL):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "Unused"):
                self.client.ask({"img-ref": "text"}, {"img-ref": q}, {name: self.image})
        self.send.assert_not_called()
        q["criteria"]["other"] = {"examples": ["compare img-ref here"]}
        self.assertEqual(len(jev.multipart({}, {"check": q}, self.args[2])), 2)

    def test_validate_before_upload(self):
        for size in [(279, 280), (280, 1569)]:
            with self.assertRaises(ValueError):
                jev.encode(np.zeros(size, np.uint8))
        jpeg = jev.encode(np.zeros((1568, 280), np.uint8), jpeg=True)
        self.assertEqual(jpeg.mime, "image/jpeg")
        with (
            patch.object(jev, "MAX_BODY", 2 * len(self.image.data) - 1),
            self.assertRaises(ValueError),
        ):
            jev.encode(np.zeros((280, 280), np.uint8))
        with (
            patch.object(jev, "MAX_BODY", 2 * len(self.image.data)),
            self.assertRaises(ValueError),
        ):
            self.client.ask({"copies": ["img-ref"] * 3}, *self.args[1:])
        with self.assertRaises(ValueError):
            images = {"img-1": self.image, "img-10": self.image}
            self.client.ask({"ref": "img-10"}, self.args[1], images)
        self.send.assert_not_called()

    def test_malformed_response_is_rejected(self):
        box = {"left": 0.9, "top": 0.3, "right": 0.1, "bottom": 0.7}
        for payload in [reply(answers={}), reply(answers={"match": {"box": box}})]:
            self.send.return_value = payload
            with self.assertRaises(ValueError):
                self.client.ask(self.args[0], {"match": {"type": "box"}}, self.args[2])

    def test_invalid_answers_and_missing_usage(self):
        self.send.return_value = reply(answers={"match": {"type": "box", "noul": 0.8}})
        with self.assertRaisesRegex(ValueError, "answer type"):
            self.client.ask(*self.args)
        for value in [-0.1, 1.1, True, float("nan"), "0.7"]:
            self.send.return_value = reply(answers={"match": {"noul": value}})
            with self.assertRaises(ValueError):
                self.client.ask(*self.args)
        self.send.return_value = reply(answers={"match": {"noul": 0.7}}, usage=None)
        self.client.ask(*self.args)
        self.assertIsNone(self.client.metrics()["input_tokens"])
