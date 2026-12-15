"""Small multipart client for the three Jev vision questions used here."""

import json
import math
import time
from dataclasses import dataclass
from threading import Lock

import cv2 as cv
import requests

MODEL = "jev-1.14.0"
ENDPOINT = "https://api.typesafe.ai/v1/systemone"
MAX_BODY = 32 * 1024 * 1024


@dataclass(frozen=True)
class Image:
    data: bytes
    mime: str


def encode(pixels, *, jpeg=False):
    h, w = pixels.shape[:2]
    if min(w, h) < 280 or max(w, h) > 1568:
        raise ValueError("Each image side must be 280 through 1568 px")
    if jpeg:
        ok, data = cv.imencode(".jpg", pixels, [cv.IMWRITE_JPEG_QUALITY, 90])
    else:
        ok, data = cv.imencode(".png", pixels, [cv.IMWRITE_PNG_COMPRESSION, 1])
    if not ok or data.nbytes > MAX_BODY // 2:
        raise ValueError("Cannot encode an image within the 16 MiB limit")
    return Image(data.tobytes(), "image/jpeg" if jpeg else "image/png")


def _strings(value):
    """Jev substitutes image references in JSON string values, never object keys."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, (list, tuple, dict)):
        for item in value.values() if isinstance(value, dict) else value:
            yield from _strings(item)


def multipart(state, questions, images):
    if any(not name.strip() or name == "request" for name in images):
        raise ValueError("Empty or reserved multipart image name")
    if any(a in b for a in images for b in images if a != b):
        raise ValueError("Overlapping image references")
    assets = {name: {"type": "image", "part": name} for name in images}
    body = {"model": MODEL, "state": state, "questions": questions, "assets": assets}
    payload = json.dumps(body, allow_nan=False, separators=(",", ":")).encode()
    parts = [("request", (None, payload, "application/json"))]
    expanded = len(payload)
    strings = list(_strings(state))
    for q in questions.values():
        strings.extend(_strings((q.get("instructions"), q.get("criteria"))))
    for name, image in images.items():
        uses = sum(text.count(name) for text in strings)
        if uses < 1:
            raise ValueError("Unused Jev image")
        expanded += uses * len(image.data)
        ext = image.mime.split("/")[-1]
        parts.append((name, (name + "." + ext, image.data, image.mime)))
    if expanded > MAX_BODY:
        raise ValueError("Expanded request exceeds 32 MiB")
    return parts


def probability(value):
    if type(value) not in (float, int) or not 0 <= value <= 1:
        raise ValueError("Invalid probability in Jev response")
    return float(value)


class Jev:
    """One client per search. Metrics cover every request, including retries."""

    def __init__(self, key):
        if (
            not key
            or not key.isascii()
            or not key.isprintable()
            or len(key.split()) != 1
        ):
            raise ValueError("Expected a single TypeSafe API key")
        self._key = key
        self._lock = Lock()
        self.requests = self.upload_bytes = self.input_tokens = self.retries = 0
        self._missing_usage = False

    def metrics(self):
        return {
            "requests": self.requests,
            "retries": self.retries,
            "upload_bytes": self.upload_bytes,
            "input_tokens": None if self._missing_usage else self.input_tokens,
        }

    def ask(self, state, questions, images):
        headers = {
            "Authorization": f"Bearer {self._key}",
            "TypeSafe-Danger-Zone-Images": "true",
        }
        request = requests.Request(
            "POST", ENDPOINT, headers=headers, files=multipart(state, questions, images)
        ).prepare()
        if len(request.body) > MAX_BODY:
            raise ValueError("Multipart body exceeds 32 MiB")
        with requests.Session() as session:
            for attempt in range(3):
                with self._lock:
                    self.requests += 1
                    self.upload_bytes += len(request.body)
                    self.retries += int(attempt > 0)
                resp = session.send(request, allow_redirects=False, timeout=(4, 15))
                if resp.status_code not in (429, 529) or attempt == 2:
                    break
                value = resp.headers.get("Retry-After", "").strip()
                delay = (
                    float(value)
                    if value.isascii() and value.replace(".", "", 1).isdigit()
                    else 0.5 * 2**attempt
                )
                if not math.isfinite(delay) or delay > 10:
                    break
                time.sleep(delay)
        if resp.status_code != 200:
            raise requests.HTTPError(f"Jev returned HTTP {resp.status_code}")
        try:
            data = resp.json()
            validate_answers(data["answers"], questions)
            usage = (data.get("usage") or {}).get("input_tokens")
            if usage is not None and (type(usage) is not int or usage < 0):
                raise ValueError("Invalid Jev usage")
        except (KeyError, TypeError, AttributeError, requests.JSONDecodeError):
            raise ValueError("Malformed Jev response") from None
        with self._lock:
            self._missing_usage |= usage is None
            self.input_tokens += usage or 0
        return data


def validate_answers(answers, questions):
    for name, question in questions.items():
        answer = answers[name]
        kind = question["type"]
        if answer.get("type", kind) != kind:
            raise ValueError("Unexpected Jev answer type")
        if kind == "noul":
            probability(answer["noul"])
        elif kind == "choice" and answer["choice"] not in question["criteria"]:
            raise ValueError("Unknown Jev choice")
        elif kind == "box":
            x, y, r, b = [
                probability(answer["box"][edge])
                for edge in ("left", "top", "right", "bottom")
            ]
            if r < x or b < y:
                raise ValueError("Inverted Jev box")
            if answer.get("confidence") is not None:
                probability(answer["confidence"])
