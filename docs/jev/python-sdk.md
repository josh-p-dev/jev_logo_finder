# TypeSafe Python SDK Quick Reference (`typesafe-sdk`)

> Verified against `docs.typesafe.ai/sdk/python/*` and `github.com/typesafe-ai/typesafe-sdk-python`.

## Installation

```sh
pip install "typesafe-sdk[pil,zstd]>=0.7.5"
# Optional for low-concurrency multiplexed HTTP/2:
# pip install "typesafe-sdk[http2]"
# Optional for high-RPS async workloads:
# pip install "httpx-aiohttp[httpx2]"
```

**Environment variables:** `TYPESAFE_API_KEY` (whitespace/newlines auto-stripped), `TYPESAFE_BASE_URL` (default `https://api.typesafe.ai`), `TYPESAFE_DEFAULT_MODEL` (default `jev-latest`), `TYPESAFE_LOG_LEVEL` (`debug|info|warning|error|off`; auth headers are redacted, bodies are NOT).

## Canonical Async Vision Call (Multipart + Compression + Retries Automatic)

The SDK automatically sends requests containing `Image` assets as **`multipart/form-data`** (zero base64 bloat), can compress JSON and multipart bodies with **`zstd`**, and retries **`429`/`529`** with exponential backoff honoring `Retry-After`.

```python
from typesafe_sdk import AsyncTypeSafeClient, Box, Choice, Image, Noul, RetryPolicy

async def evaluate_visual_candidates(
    ref_bytes: bytes, grid_bytes: bytes, crops: dict[str, bytes], *, use_choice: bool = False,
):
    """The grid contains exactly the supplied crops. Prepare all images within API bounds."""
    if not crops:
        raise ValueError("Supply at least one candidate")
    images = {name: Image(data) for name, data in crops.items()}
    questions = {
        "present": Noul(instructions="Does `grid` contain the exact symbol shown in `reference`?"),
        "locate": Box(instructions="the symbol in `grid` matching `reference`"),
    }
    if use_choice:
        questions["pick"] = Choice(
            instructions="Which candidate crop matches `reference`?", criteria=images
        )
    else:
        for name, crop in images.items():
            questions[f"match_{name}"] = Noul(
                instructions=["Does this crop show the exact same symbol as `reference`?", crop]
            )

    async with AsyncTypeSafeClient(
        model="jev-1.16.0",
        headers={"TypeSafe-Danger-Zone-Images": "true"},
        retry=RetryPolicy(max_retries=3, backoff_max=2.0),
        timeout=30.0,
    ) as client:
        res = await client.system_one(
            state={"reference": Image(ref_bytes), "grid": Image(grid_bytes)},
            questions=questions,
        )

    # Gate forced outputs on presence in the caller. Tune thresholds on held-out data.
    return {
        "model": res.model,
        "present": res.nouls["present"].noul,
        "box": res.boxes["locate"].box,
        "box_conf": res.boxes["locate"].confidence,
        "choice": res.choices["pick"] if use_choice else None,
        "matches": {} if use_choice else {
            name: res.nouls[f"match_{name}"].noul for name in images
        },
        "usage": res.usage,
    }
```

## Inline Images Inside Text Strings (`attach_assets`)

When embedding an `Image` inside a formatted string (rather than as a dict value or list element), **wrap the call in `with client.attach_assets(...)`**:

```python
async def compare_crop(client: AsyncTypeSafeClient, ref_img: Image, crop_bytes: bytes):
    """Pass an open client configured for images as above."""
    crop_img = Image(crop_bytes)
    with client.attach_assets(crop_img):
        res = await client.system_one(
            state={"reference": ref_img},
            questions={
                "same": Noul(instructions=f"Does {crop_img} show the exact same symbol as `reference`?")
            },
        )
    return res.nouls["same"].noul
```

Or use explicit named references via `assets={"<crop>": Image(crop_bytes)}` and write `"<crop>"` inside strings.

## Typed Response Accessors & Custom Pydantic Models

Every `SystemOneResponse` provides:
- `res.answers[qid]` — union of all answers
- `res.nouls[qid]`, `res.choices[qid]`, `res.scores[qid]`, `res.boxes[qid]` — type-narrowed dicts!
- `res.scores[qid].probabilities` and `.legend` — keyed by **`int`** in Python SDK (vs string keys in raw HTTP JSON).
- `res.request_id`, `res.model`, `res.usage`, `res.raw_http_response`.
- Optional `response_model=MySubclassOfSystemOneResponse` for full static typing.

## Performance Tuning Rules (High-Concurrency Search)

1. **Reuse clients:** Never instantiate a new `TypeSafeClient` per request (avoids TLS handshake overhead). Default pool keeps up to 100 keep-alive connections open for 30s.
2. **Thread safety:** Under heavy multithreading, use **one `TypeSafeClient` per thread** via `threading.local()`, or prefer **`AsyncTypeSafeClient` + `asyncio.gather()`** (optionally backed by `Httpx2AiohttpClient` for extreme RPS).
3. **HTTP/1.1 vs HTTP/2:** Keep default **HTTP/1.1** for high concurrent burst throughput (parallel connections); use HTTP/2 only for low/moderate concurrency behind connection-limited proxies.
4. **Image buffers.** The [SDK](https://docs.typesafe.ai/sdk/python/api/types/assets) can reuse immutable `bytes` directly. It copies other buffers such as `memoryview(buf)[a:b]` once on first use. `Image.from_pil(pil_img, format="png")` requires `typesafe-sdk[pil]` (default `format="jpeg"` uses quality 95; use `"png"` for crisp monochrome/line-art glyphs or RGBA/palette images).
5. **Forward compatibility:** `extra_headers=...`, `extra_body=...`, and raw question dicts work immediately for new API features.
6. **Error handling:** Catch `TypeSafeAPIError` (`error.status`, `error.request_id`) and `TypeSafeError`.
