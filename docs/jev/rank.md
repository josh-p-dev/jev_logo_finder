# One request, two kinds of evidence

**Which crop is closest?** Jev orders up to twelve possibilities. **Is the shape actually there?** Code checks how far the ink would have to move. A weak visual score can still win. A confident guess can still fail.

## Follow a decision

1. [Retrieve](../../finder.py) a mix of isolated contours and multiscale windows. Keep the crop and the original board coordinates together. No proposals means zero requests.
2. [Ask Jev](../../ranking.py) one Noul per crop in one multipart request. The reference lives in shared state. Each question names one candidate image. Sort by descending Noul, keeping proposal order for ties.
3. Fit each ink mask to a 64 × 64 canvas with a four-pixel margin. Threshold at half its own peak. OpenCV's 5 × 5 L2 distance transform approximates the distance of every pixel to the nearest ink pixel.
4. For every reference ink pixel, look up the distance to candidate ink. Repeat in reverse. The maximum of both sets is the **stroke error**. One direction catches a missing stroke and the other catches an added one.
5. Accept the first of the three highest-ranked eligible crops whose error is at most four pixels. Abstain if none passes or another eligible, geometrically valid crop ties the winner, even outside the first three. Save distances for the full pool so a reviewer can remove Jev and rescore the same proposals.

This approximates the symmetric [Hausdorff distance](https://people.eecs.berkeley.edu/~malik/cs294/Huttenlocher93.pdf) on normalized masks. Four pixels is a [Round 1 development tolerance](../../RESEARCH.md#round-1-development-replay), one sixteenth of the canvas width. It is **not** a calibrated probability of presence. A speck of noise can veto a real match. A pair of subtly different symbols can pass together.

**Inspect the cutoff.** Download the [Round 2 miss (frozen Round 2 solver)](https://github.com/josh-p-dev/jev_logo_finder/releases/download/blind-exam-v2-rc1/Rank-five.html) and open it locally. In the ranked list, compare crop five with the first three. Its 1.4 px error passes the stroke check, but its rank excludes it. This was the only miss in [144 blind queries](../../RESEARCH.md#blind-round-2). The [offline scorer](../../blind_exam/README.md#reproduce-round-2) also checks the full pool without Jev.

## Ask for a place in plain English

Open the [live two-copy comparison](https://josh-p-dev.github.io/jev_logo_finder/intent.html) in your browser (or build the identical offline HTML locally with `python tools/intent_demo.py`, writing `results/intent.html`) to switch between the two requests. To run them live from the project root, use the following commands.

```sh
python -c "import cv2 as cv, numpy as np, imaging; b=imaging.read_image('assets/HZicDELakAAsa1W.jpg'); cv.imwrite('pair.png', np.hstack((b,b)))"
python finder.py pair.png assets/typesafeLogo.png --mode rank --where "only the left copy" --out results/left --replay
python finder.py pair.png assets/typesafeLogo.png --mode rank --where "in the right half of the board" --out results/right --replay
```

The two finder commands require a key and send normalized images and the phrase to TypeSafe. The phrase is shared state, so it can also influence visual scores. The report stores positions and scores and omits the phrase. Use the recorded [left](../../example/left.json) and [right](../../example/right.json) reports with [replay.py](../../replay.py) to avoid a paid call.

Asking once per occupied quadrant (at most four extra text questions alongside the image questions) eliminates repeated position records from every crop prompt — cutting input on the left run from 4,261 to 3,521 tokens. A score above 0.50 makes every crop centered in that quadrant eligible. In the recorded runs, “only the left copy” separated left vs right eligibility by 0.58 vs 0.05 (margin +0.53), and “in the right half of the board” scored 0.03 vs 0.84 (+0.81). Because eligibility is evaluated at coarse quadrant granularity (`top`/`bottom` × `left`/`right`), use broad half or quadrant directions such as “right half”; relative distances, object relationships, and sub-quadrant offsets are outside this feature's scope.

## Audit a fresh deal

For **Round 2** use the [frozen kit](../../blind_exam/README.md#reproduce-round-2). Subsequent versions hash `fast_cv.py` as well. They can produce different candidate crops. Never reuse a live score for a different crop.

The [protocol](https://github.com/josh-p-dev/jev_logo_finder/issues/20) freezes code before a separate evaluator draws new groups. The runner sees only content-addressed images and shuffled queries. It has no location prompt, answer key, group memberships or board-level quota. Use the same Python environment for both logs. Output paths must be new.

```sh
python tools/blind_predict.py inputs wide.jsonl --method wide
python tools/blind_predict.py inputs jev-rank.jsonl --method jev-rank --live
```

Publish both printed SHA-256 digests **before** the evaluator reveals the key. Preserve a partial log on failure. The live command sends the crops to TypeSafe. The following command works offline after reveal.

```sh
python tools/blind_compare.py inputs KEY.json wide.jsonl jev-rank.jsonl --commitment commitment.txt
```

The evaluator's commitment contains the question count, manifest digest and key digest as printed by the [released dealer](https://github.com/josh-p-dev/jev_logo_finder/releases/tag/blind-exam-v1). The scorer checks those commitments, source hashes, environment agreement, query order and matching proposal boxes. Compare the printed log digests to the published ones. A digest binds a file to its contents. It cannot prove who had access to the labels.

A clean board requires two locations at intersection over union ≥ 0.5 plus a correct abstention. Count every regression as well as every fix. The same references recur across boards in a group. Treat the 16 groups as the independent draws.
