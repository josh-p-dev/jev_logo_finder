# *typesafe logo finder

Find one reference symbol in a crowd of tiny icons. OpenCV narrows the search. Jev makes the final call in four differently arranged views, with no access to the original coordinates or similarity scores.

**[Recorded run](example/run.json)** · 1,486 proposals → 4 finalists → 4 concurrent Jev requests. All four Box predictions and all four Choice answers selected the same glyph. The [first release](https://github.com/josh-p-dev/jev_logo_finder/tree/19a6e27) took **415 ms** on this run, including 82 ms for local retrieval. Timings exclude Python startup, file decoding and saving.

![Jev found the same symbol at (1186, 614) in four layouts. Each green rectangle is a returned Box.](example/proof.png)

## Run it

Use Python 3.10+ and either set `TYPESAFE_API_KEY` or put the key on one line in the ignored file `typesafeAPI_key.txt`. Live inference sends the normalized reference and the four rearranged grids to TypeSafe. It can incur API charges.

```sh
python -m pip install -r requirements.txt
python finder.py assets/HZicDELakAAsa1W.jpg assets/typesafeLogo.png
```

Swap the two paths for any board and reference. Use `--key-file PATH` for another key file, `--out DIR` for another output directory, or `--offline` to see the highest-scoring local proposal without contacting Jev.

Add `--quarter-turns` when a logo might be sideways or upside down. The scanner checks four orientations in the same batch and aligns the finalists for Jev. The returned box stays in the original board's coordinate system.

The CLI writes `results/result.json` with the shortlist, grid layouts, model answers and timings. A hit also produces `marked.jpg` and an enlarged `crop.png`. Coordinates are zero-based from the upper left. Boxes use `[x, y, width, height]`. Exit code 2 means no candidates or insufficient agreement. An API failure exits with an error.

To reconstruct the four grids and overlay the actual Jev boxes from the saved run, no key required, run

```sh
python proof.py assets/HZicDELakAAsa1W.jpg assets/typesafeLogo.png example/run.json proof.png
```

## Why shuffle the grid?

A model that always picks the same quadrant gets exactly one vote per candidate across the four layouts. It cannot win by position.

1. **Extract** the foreground from the largest color difference relative to a sampled background. Adaptive thresholding and external contours supply the boxes.
2. **Rank** lightly smoothed, aspect-preserving 24 × 24 thumbnails by normalized cross-correlation in one batch. The four strongest crops are rendered from their original pixels.
3. **Ask** [Jev](https://docs.typesafe.ai/images) three questions per layout. [Box](https://docs.typesafe.ai/primitives/box) locates a glyph, [Choice](https://docs.typesafe.ai/primitives/choice) picks a quadrant, and [Noul](https://docs.typesafe.ai/primitives/noul) estimates whether a match exists.
4. **Undo** the permutations. If median presence is at most 0.5, abstain. Otherwise, accept a unanimous match. A split triggers one extra call with a separate Noul question per finalist. Exactly one candidate with localization support must score above 0.5 or the solver abstains. Votes from the same model are correlated.

Removing the winning glyph and running again produced [median presence 0.11](example/absent.json). Six localization votes favored one decoy, but the presence check stopped it from being returned.

## Checks and limits

```sh
python -m unittest discover -s tests -v
```

Tests generate unrelated symbols across positions, scales, colors, contrast reversals and JPEG compression. A mocked HTTP test decodes the outgoing PNGs, requires four simultaneous workers, and forces the third-ranked candidate to win.

Designed for separated symbols on a mostly flat background. The default assumes upright icons. Touching icons can merge, disconnected marks can split, and a target outside the top four cannot be recovered by Jev. Offline mode always reports a proposal when one exists and does not test presence.

## Agent-native Jev docs

This repo includes a distilled, agent-native reference for **TypeSafe's Jev (`jev-1.14.0`) System One API**—pulled from the live [docs index](https://docs.typesafe.ai/llms.txt), [OpenAPI 3.1.0 schema](https://api.typesafe.ai/openapi.json), and official [`typesafe-ai/skills`](https://github.com/typesafe-ai/skills)—so both coding agents and engineers can build idiomatic System One workflows directly from the repo.

Start at [`AGENTS.md`](AGENTS.md) or [`docs/jev/README.md`](docs/jev/README.md):

| Doc | Contents |
| - | - |
| [`docs/jev/README.md`](docs/jev/README.md) | 60-second Jev 1.14 cheat sheet and progressive-disclosure index |
| [`docs/jev/api-reference.md`](docs/jev/api-reference.md) | Endpoints, Danger-Zone headers, multipart vs base64, gzip/zstd, pricing, context limits, error codes |
| [`docs/jev/primitives-and-confidence.md`](docs/jev/primitives-and-confidence.md) | `noul`, `choice`, `score`, and `box` schemas, structured criteria, exact confidence formulas, gating rules |
| [`docs/jev/images-and-box.md`](docs/jev/images-and-box.md) | Composable images in `state`/`instructions`/`criteria`, `280–1568 px` & `32 MiB` bounds, box unmapping |
| [`docs/jev/patterns-and-cookbooks.md`](docs/jev/patterns-and-cookbooks.md) | All 7 official System One patterns + vision, beam-search, parallel-question, and zoom-refine recipes |
| [`docs/jev/jaggedness-and-craft.md`](docs/jev/jaggedness-and-craft.md) | All 9 documented failure modes & workarounds, prompt-gymnastics flags, anti-benchmaxxing eval discipline |
| [`docs/jev/python-sdk.md`](docs/jev/python-sdk.md) | `typesafe-sdk` async/multipart/zstd/retry usage and high-concurrency tuning |
| [`docs/jev/vision-search-playbook.md`](docs/jev/vision-search-playbook.md) | High-leverage Jev 1.14 visual search designs (Pure-Jev tile beam search, images-in-criteria, single-request Noul fan-out) |
| [`docs/jev/official-skill.md`](docs/jev/official-skill.md) · [`openapi.json`](docs/jev/openapi.json) · [`llms.txt`](docs/jev/llms.txt) | Verbatim upstream TypeSafe skill (MIT), OpenAPI spec, and 155-page URL index |
