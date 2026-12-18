# When should a visual search spend another request?

The useful unit of work is a decision. On a board of separated icons, two small crops may be enough. When strokes touch, the correct crop might never make a contour shortlist. For that failure, improving the judge alone cannot recover the missing evidence.

The experiments below use Jev `jev-1.14.0`. All search routes see the same board and reference. Only the evaluator receives labels.

## Blind Round 2

We [froze the solver](https://github.com/josh-p-dev/jev_logo_finder/issues/20#issuecomment-7721296005) before a separate Neon session on the same host drew 16 new groups from the two Round 1 families. The evaluator [committed the manifest and answer hashes](https://github.com/josh-p-dev/jev_logo_finder/issues/20#issuecomment-7721319834) before prediction. We [published both log hashes](https://github.com/josh-p-dev/jev_logo_finder/issues/20#issuecomment-7721346038) before opening the answers. No location prompts, retries or grid calls.

A complete board requires both target locations at intersection over union ≥ 0.5 and a correct rejection of the absent reference. Each group reuses three references across three boards. The 144 queries share 16 independent draws.

| Method | Orchard / 24 | Radial / 24 | Boards / 48 | Hits / 96 | Correct rejections / 48 | Queries / 144 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Wide, frozen correlation cutoff | 10 | 16 | 26 | 76 | 45 | 121 |
| Local first three + stroke check | 10 | 21 | 31 | 79 | 48 | 127 |
| **Jev first three + stroke check** | **23** | **24** | **47** | **95** | **48** | **143** |
| Smallest stroke error across the full pool | 24 | 24 | 48 | 96 | 48 | 144 |

**What changed?** All four methods saw the same proposals. Jev recovered 19 targets that wide declined and prevented three false alarms. That fixed 21 whole boards with zero regressions. Changing only the order of the three-crop search from local correlation to Jev gained 16 boards. Scoring the full pool by geometry alone did best on these synthetic marks.

**Where did the limit hurt?** In [the missed Orchard query (frozen Round 2 solver)](https://github.com/josh-p-dev/jev_logo_finder/releases/download/blind-exam-v2-rc1/Rank-five.html), each of the first three crops had a 10 px stroke error. The correct crop had just 1.4 px and 0.941 overlap. It scored 0.14, tied for fifth. The solver abstained. See line 95 of `jev-rank.jsonl` in the [Round 2 scoring kit (frozen Round 2 solver)](https://github.com/josh-p-dev/jev_logo_finder/releases/tag/blind-exam-v2-rc1).

**What did it cost?** The 144 requests used 487,440 input tokens, about `$0.02047` at the [published price](https://docs.typesafe.ai/models). Median query times were 470 ms for Jev and 132 ms for wide. The two jobs overlapped on one machine. [Full results](https://github.com/josh-p-dev/jev_logo_finder/issues/20#issuecomment-7721375647) · [Recompute offline](../blind_exam/README.md#reproduce-round-2)

### After the freeze

Integrating [the faster retrieval engine](https://github.com/josh-p-dev/jev_logo_finder/pull/23) left all 144 wide decisions unchanged in an offline check. The same candidate boxes appeared in the same order on 108 queries. Replaying the saved Jev scores on those 108 reproduced every stroke distance and decision. Of the other 36 queries, 23 reordered the same boxes and 13 changed the set. We skipped all 36. The published live result belongs to [e34a049 (frozen Round 2 solver)](https://github.com/josh-p-dev/jev_logo_finder/tree/blind-exam-v2-rc1). On the hero board, `main`'s `jev_finder/fast_cv.py` yields `1,479` proposals vs `1,486` in the frozen solver with exact Top-1 `[1176, 599, 21, 30]` and Top-4 contour parity (`python finder.py assets/HZicDELakAAsa1W.jpg assets/typesafeLogo.png --offline`).

## Round 1 development replay

On [Round 1](https://github.com/josh-p-dev/jev_logo_finder/issues/16#issuecomment-7720869924), the screen put the correct crop first on 89 of 96 present queries, counting stable order on ties. Only 31 survived the decision rules. We spent 372 grid calls on 93 queries. The new [rank route](jev/rank.md) keeps the crop judgments and replaces those calls with a symmetric stroke check.

| Round 1 method | Evidence | Hits / 96 | Correct rejections / 48 | Complete boards / 48 |
| --- | --- | ---: | ---: | ---: |
| Wide, frozen correlation cutoff | Local | 76 | 46 | 29 |
| Screen 12, original rules | Live | 31 | 47 | 3 |
| Local first three + stroke check | Development replay | 80 | 48 | 34 |
| Jev first three + stroke check | Development replay | 94 | 48 | 46 |
| Smallest stroke error across all twelve | Development replay | 96 | 48 | 48 |

The replay reused the original Noul scores after checking the ordered boxes. We used these cases to choose the rule, then carried both controls into Round 2.

## One board, four budgets

Four live repetitions per route, rotating the starting route each round. [All 16 measurements](../example/trials.json) include the slowest responses. The clock covers retrieval, encoding, inference, retries and decision logic. It excludes Python startup, image decoding and writing results. Latency depends on the network and service load.

| Route | Median ms | Range ms | Median body bytes | Input tokens per run | Requests per run | Exact boxes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Auto | 391.5 | 343–569 | 46,855 | 955 | 1 | 4/4 |
| Balanced grids | 521.7 | 468–1,716 | 320,857 | 5,720 | 4 | 4/4 |
| Screen 12 | 708.2 | 553–1,181 | 185,411 | 3,385 | 1 | 4/4 |
| Jev-only | 1,083.6 | 804–2,633 | 2,157,509 | 31,819 | 13 | 0/4 |

Exact means the same box as the [original recorded localization](../example/run.json), independently checked by visual inspection. This is a repeatability comparison on a known image. The Jev-only boxes all overlap that box by at least 0.5 IoU, ranging from 0.546 to 0.686. A smaller, relocated variant also produced a Jev-only miss in development.

At [TypeSafe's published price](https://docs.typesafe.ai/models) of `$0.042` per million input tokens, the measured pair costs approximately `$0.000040` per search. Four grids cost `$0.000240`. Those estimates concern this input and exclude any other fees. On difficult boards auto can send a pair, a screen, four grids **and** tiles. The total can exceed the baseline.

## Results on other symbols

Each target-present case requires intersection over union (IoU) of at least 0.5 with the labeled box. On a target-absent case only abstention is correct. Wrong locations and abstentions on present cases are misses. HTTP errors stop the run. A low model score on a negative example is not a service failure.

### Letters and numbers

The [16 cases](../scripts/benchmarks/letters.json) have six ordinary boards, six with touching strokes and four absent targets. The generator was prepared separately and the manifest frozen before comparing the first three routes. Auto came later. The rows link to the exact predictions and resource use.

| First comparison | Present hits | Absent rejections | Requests | Input tokens | Median ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Balanced grids](../scripts/benchmarks/runs/sealed/base.json) | 6/12 | 4/4 | 64 | 91,520 | 332 |
| [Screen 12](../scripts/benchmarks/runs/sealed/wide.json) | 12/12 | 4/4 | 40 | 88,480 | 1,100 |
| [Jev-only](../scripts/benchmarks/runs/sealed/pure.json) | 7/12 | 4/4 | 130 | 317,748 | 754 |

**The perfect result did not repeat.** [Auto](../scripts/benchmarks/runs/sealed/auto.json) initially scored 16/16 on these same cases. On the [review rerun](../scripts/benchmarks/runs/review) both auto and screen scored 15/16. On absent case 8, the top two crop scores changed from 0.45 and 0.43 to 0.55 and 0.50 in the wide screen. A split grid then promoted a decoy. [Issue #5](https://github.com/josh-p-dev/jev_logo_finder/issues/5) tracks the correction. A split now needs one supported positive above 0.5, a runner-up at most 0.5, and a margin of at least 0.25. This is an empirical decision rule.

The [post-fix rerun](../scripts/benchmarks/runs/margin) scored 16/16 for both routes and 10/16 for grids. These are development results. All absent boards in this generator share one polarity and a deterministic position in the sequence. The solver sees only image pixels, but the imbalance still limits the conclusions. The first Jev-only run predates the recentering change. Its [later rerun](../scripts/benchmarks/runs/review/pure.json) also scored 11/16.

### Fresh near misses

The [second generator](../scripts/benchmarks/loops.py) draws 70 connected symbols per board and changes individual edges to produce close distractors. The [12-case manifest](../scripts/benchmarks/loops.json) was sealed separately from the margin change. Each route ran once per case. The two later evaluation batches overlapped in time, so use these measurements for correctness and resource accounting. Avoid attributing the timing differences solely to the algorithm.

| Route | Present hits | Absent rejections | Requests | Input tokens | Median ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Balanced grids](../scripts/benchmarks/runs/loops/base.json) | 6/6 | 5/6 | 54 | 77,286 | 522 |
| [Auto](../scripts/benchmarks/runs/loops/auto.json) | 5/6 | 6/6 | 35 | 82,581 | 675 |
| [Screen 12](../scripts/benchmarks/runs/loops/wide.json) | 6/6 | 6/6 | 32 | 69,220 | 814 |

Auto abstained on a real target. The grid solver returned a false alarm. Screen 12 used the fewest tokens here and took the longest. A topology-only classifier could exploit this generator because each target has one enclosed hole and each distractor has zero or two. This tests sensitivity to small stroke edits. It cannot establish reliability on photographs, real brand collections or same-topology distractors. A stronger follow-up would match hole counts, balance contrast independently of presence, and withhold entire symbol families.

## Design decisions and prior work

### Distinctiveness buys a smaller request

For normalized descriptors, squared Euclidean distance is twice one minus normalized cross-correlation. [Lowe's nearest-neighbor ratio](https://people.csail.mit.edu/ruijie/6834/Lowe-SIFT-ijcv04.pdf#page=20) motivates checking how much better the first candidate is than the next. Here the descriptors are small grayscale glyphs. When the nearest squared distance is less than half the runner-up's, auto asks Jev about both crops. Only scores of at least 0.75 and at most 0.25 respectively permit the cheap exit. The threshold is specific to this implementation.

The [TypeSafe image contract](https://docs.typesafe.ai/images) allows a shared reference in state and a separate image per question. [`verify_split`](../jev_finder/finder.py) uses independent yes/no questions that can all say no. The expensive grid alternative balances four spatial positions. [Research on position bias](https://arxiv.org/abs/2503.13792) motivates this control. The views still share a model and their votes are correlated.

### Recover the crop before judging it

Contours fail when adjacent strokes touch or the mark has detached pieces. `jev_finder/windows.py` (merged into [`jev_finder/fast_cv.py`](../jev_finder/fast_cv.py) in `v1.3.0`) searches an image pyramid by normalized correlation and refines only local peaks. A frame around the board can dominate the scale estimate. The estimator walks the contour tree, ignores holes and skips foreground outlines that contain other foreground components. A symbol with a detached internal island can also look like a frame, so this estimate can still be wrong.

For different ink colors, a second representation can separate strokes that share geometry. Inspired by [preconditioned successive projection in hyperspectral unmixing](https://arxiv.org/abs/1406.5286), the finder samples RGB differences, whitens significant directions, identifies a strong residual direction and projects it away before extracting the next. It skips this step when the sample supports only one direction. With three color channels, complex lighting or nearly identical inks can defeat this heuristic. The original contrast image remains available.

### Spend zooms on evidence, then try to disprove the match

[SAHI](https://arxiv.org/abs/2202.06934) motivates overlapping tiles for small objects. [ZoomEye](https://arxiv.org/abs/2411.16044) and [Visual Parallel Search](https://arxiv.org/abs/2609.37002) motivate branching and parallel inspection. [`jev_finder/pyramid.py`](../jev_finder/pyramid.py) uses at most 12 concurrent leaf requests. Large boards first narrow to two promising branches per level. A low coarse score can prune the correct region.

Inspired by [weighted boxes fusion](https://arxiv.org/abs/1910.13302), the engine averages agreeing corners in board space, weighted by tile presence and Box confidence. The views come from one model. Overlap is useful for geometry and does not make neighboring predictions statistically independent. [Work on inference-time boundary refinement](https://arxiv.org/abs/2608.19553) motivates guarding the second box against drift and blending it with the coarse estimate.

[RISE](https://arxiv.org/abs/1806.07421) uses many masks to analyze model behavior. Here a single targeted intervention asks whether the match survives when the proposed rectangle disappears. The [recorded view](../example/pure.json) scored **0.85 visible and 0.04 masked**. Its coarse and refined boxes overlap by 0.341 IoU. That quantity measures agreement between two estimates. The final box overlaps the original reference box by 0.686 IoU. Masking may erase useful context or create a new visual artifact.

![Recorded Jev-only localization and visible versus hidden scores](../example/replay.jpg)

## Reproduce the evidence

Use Python 3.10+ with the [runtime requirements](../requirements.txt). The original image manifests were produced on Windows with Python 3.13 and OpenCV 4.13. OpenCV 4.14 reproduced the same hashes here. Encoded bytes can differ across builds.

```sh
python -m unittest discover -s tests -v
python scripts/benchmarks/letters.py
python scripts/benchmarks/loops.py
python -m jev_finder.benchmark results/letters/manifest.json --out results/local
```

The unit suite recomputes the 14 saved reports from their boxes, times, usage and frozen labels. The last command evaluates local proposals only. Live evaluation sends the generated images to TypeSafe and may incur charges. Run these commands only with a configured key.

```sh
python -m jev_finder.benchmark results/letters/manifest.json --live --screen 12 --out results/letters-wide
python -m jev_finder.benchmark results/loops/manifest.json --live --mode auto --out results/loops-auto
```

The benchmark writes per-case reports in manifest order and a summary. Compare the manifest hash before comparing runs. Treat new responses as new measurements and preserve earlier results.
