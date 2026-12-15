# *typesafe logo finder

[![Offline checks](https://github.com/josh-p-dev/jev_logo_finder/actions/workflows/checks.yml/badge.svg)](https://github.com/josh-p-dev/jev_logo_finder/actions/workflows/checks.yml) · [Experiment log](RESEARCH.md) · [Jev integration guide](docs/jev/README.md) · [Review history](https://github.com/josh-p-dev/jev_logo_finder/pulls?q=is%3Apr+is%3Aclosed)

Find one small symbol in a crowded image, or abstain when the evidence is weak. Deterministic code proposes locations, [TypeSafe’s Jev](https://docs.typesafe.ai/images) judges visual matches, and the solver records what it used to decide.

**Download and open offline** · [Switch between two requests](https://github.com/josh-p-dev/jev_logo_finder/releases/download/blind-exam-v2-rc1/Same-pixels.html) · [Replay the one blind miss](https://github.com/josh-p-dev/jev_logo_finder/releases/download/blind-exam-v2-rc1/Rank-five.html) · [Rescore all 144 queries (ZIP)](https://github.com/josh-p-dev/jev_logo_finder/releases/download/blind-exam-v2-rc1/Jev-Round-2.zip)

**1,486 proposals → 2 crops → 1 request.** On the supplied puzzle, auto found the 21 × 30 pixel mark at **(1186, 614)** in all four trials. It used 955 input tokens per search, 83% fewer than the four-grid baseline. [Every trial](example/trials.json) is available, including the slow ones.

![Auto replay showing the exact location, reference, matched pixels and one-request receipt](example/auto.jpg)

## Same pixels, different instructions

Put two copies of the puzzle side by side. Both logos have the same stroke error, **2.20 pixels** on a 64 × 64 canvas. Which one should win?

| Ask Jev for | Left eligibility | Right eligibility | Returned center | Requests |
| --- | ---: | ---: | ---: | ---: |
| [“only the left copy”](example/left.json) | **0.58** | 0.05 | (1186, 614) | 1 |
| [“in the right half of the board”](example/right.json) | 0.03 | **0.84** | (2857, 614) | 1 |

In the first run both visual scores were **0.81**. Jev read the location request in parallel with the visual comparisons. Code used the resulting quadrant scores to break the tie. The [experiment](docs/jev/rank.md) includes both live runs and the first design that failed.

## How much did ranking help?

On [blind Round 2](https://github.com/josh-p-dev/jev_logo_finder/issues/20#issuecomment-7721375647), **Jev cleared 47/48 boards** with one request per query and no location hints. A board required two correct locations and one correct abstention. Jev cleared all 26 boards that the frozen `wide` baseline solved, plus 21 more.

With the same three-crop limit and stroke check, local ranking cleared **31/48**. Letting geometry choose from the entire pool cleared **48/48**. The [one miss](https://github.com/josh-p-dev/jev_logo_finder/releases/download/blind-exam-v2-rc1/Rank-five.html) explains the gap. The correct crop ranked fifth. These were fresh examples from two familiar synthetic families. [Compare all four methods](RESEARCH.md#blind-round-2) or [verify the scores offline](blind_exam/README.md#reproduce-round-2).

These scores belong to [the frozen solver](https://github.com/josh-p-dev/jev_logo_finder/tree/blind-exam-v2-rc1). The current branch includes a newer image retrieval engine. Use the scoring kit to reproduce Round 2.

## Try the recorded search without a key

Use Python 3.10 or later. From the project root, run

```sh
python -m pip install -r requirements.txt
python tools/intent_demo.py
python replay.py assets/HZicDELakAAsa1W.jpg assets/typesafeLogo.png example/pure.json replay.html
```

Open **`results/intent.html`** to switch between the two requests above. The pixels stay fixed while the selection moves.

Open **`replay.html`** for a different experiment. Select a region, use **← →** to move through the search, or **↑ ↓** to compare candidates. On the result, choose **Hide the predicted region**. Jev’s recorded match score fell from **0.85 to 0.04** when that rectangle was covered. The page works offline and contains both input images. Share it only when those images may be shared.

This example uses the experimental Jev-only route. Its prediction was two pixels left and one pixel above the center in the screenshot. Substitute [`example/rank.json`](example/rank.json) to inspect the ranked crops and stroke test, [`example/auto.json`](example/auto.json) for the two-crop search, or [`example/run.json`](example/run.json) to inspect the balanced vote.

## Search a new board

Set `TYPESAFE_API_KEY` in your environment or use a single-line key file at the ignored path `typesafeAPI_key.txt`. Use `--key-file PATH` for a different file. Live searches send image data to TypeSafe and may incur charges. Auto and pure can send tiles containing surrounding pixels.

```sh
python finder.py assets/HZicDELakAAsa1W.jpg assets/typesafeLogo.png --mode auto --replay
```

Replace the two image paths with your board and reference. Use `--out DIR` to keep separate runs. The CLI writes `result.json`, an optional `replay.html`, and on a hit, `marked.jpg` and `crop.png`. Coordinates start at the top left. Boxes use `[x, y, width, height]`. Exit codes are 0 for a result, 2 for abstention and 1 for a search error.

| What you have | Run with | How it decides |
| --- | --- | --- |
| One distinctive mark | `--mode auto` | Ask about two crops in one shared-state request. Widen on ambiguity and fall back to tiles when needed. |
| One request budget | `--mode rank` | Jev orders up to 12 crops. A stroke test checks the first three. No grid calls. |
| Two similar marks | `--mode rank --where "right half"` | Also send the phrase to Jev. Only matching quadrants are eligible. Experimental. |
| Touching marks or detached strokes | `--screen 12` | Mix contours with multiscale windows, then ask one Noul question per crop in parallel. |
| Separated icons | Default | Send four grids concurrently. Each candidate occupies each quadrant once. |
| Unreliable segmentation | `--mode pure` | Ask Jev to localize within overlapping tiles. Zoom and verify against a masked copy. Experimental. |
| Local inspection | `--offline` | Show the best local proposal. This mode cannot verify presence. |

For sideways symbols add `--quarter-turns` to a local retrieval route. For transparent PNGs the solver and replay choose a contrasting black or white background from the visible pixels. The returned coordinates stay in the original image. See the [decision rules](docs/jev/vision-search-playbook.md) for early exits and abstention.

## Puzzle speed and near misses

| Route | Puzzle median | Puzzle requests | Fresh near-miss suite | Failure on that suite |
| --- | ---: | ---: | ---: | --- |
| Auto | 392 ms | 1 | 11/12 | Missed one target |
| Balanced grids | 522 ms | 4 | 11/12 | One false alarm |
| Screen 12 | 708 ms | 1 | 12/12 | None observed |
| Jev-only | 1,084 ms | 13 | Unmeasured | — |

Puzzle times are medians of four live searches per route. The separate 12-board suite has six present and six absent targets. It tests small stroke edits. All targets share a hole count, so these results alone say little about photographs or other logo families. Auto may cost more than the baseline on a difficult board.

A wider screen also scored 16/16 on a letter suite, then **15/16 on repeat**. We [traced the false alarm](https://github.com/josh-p-dev/jev_logo_finder/issues/5) to a near tie, added a regression test, and kept the failed run. The [experiment log](RESEARCH.md) includes the original scores, repeat runs, dataset limitations, prior research and reproduction commands.

## Why rotate the grid?

A model that always chooses one quadrant casts an equal number of votes for every candidate across four layouts. Each layout asks a [Box](https://docs.typesafe.ai/primitives/box) for the location, a [Choice](https://docs.typesafe.ai/primitives/choice) for the quadrant and a [Noul](https://docs.typesafe.ai/primitives/noul) for presence. Removing the target left six votes for a decoy. [Median presence was just 0.11](example/absent.json), so the solver abstained.

<details>
<summary>Inspect the four recorded layouts and returned boxes</summary>

![Green rectangles are Jev's returned boxes in the four shuffled views](example/proof.png)

Regenerate the proof with `python proof.py assets/HZicDELakAAsa1W.jpg assets/typesafeLogo.png example/run.json proof.png`. This grid view requires a successful four-grid report.

</details>

## Verify and extend

```sh
python -m unittest discover -s tests -v
python benchmarks/loops.py
python benchmark.py results/loops/manifest.json
```

These commands need no key. The tests recompute the saved benchmark totals and check transport, geometry, voting, abstention and replay behavior. Paid benchmarking requires an explicit `--live` flag.

## Agent-native Jev docs

Start with [AGENTS.md](AGENTS.md) and the [Jev 1.14 guide](docs/jev/README.md). The [API contract](docs/jev/api-reference.md), [primitives](docs/jev/primitives-and-confidence.md), [image transforms](docs/jev/images-and-box.md), [patterns](docs/jev/patterns-and-cookbooks.md), [failure modes](docs/jev/jaggedness-and-craft.md) and [SDK examples](docs/jev/python-sdk.md) are organized by task. CI validates ten JSON examples against the [OpenAPI snapshot](docs/jev/openapi.json). The [upstream skill](docs/jev/official-skill.md) includes its [MIT notice](docs/jev/LICENSE-typesafe.txt).
