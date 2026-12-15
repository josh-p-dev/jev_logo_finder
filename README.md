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
