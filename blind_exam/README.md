# One board, three queries

## Reproduce Round 2

The [Round 2 release (frozen Round 2 solver)](https://github.com/josh-p-dev/jev_logo_finder/releases/tag/blind-exam-v2-rc1) pairs a fresh draw with the solver frozen at [e34a049](https://github.com/josh-p-dev/jev_logo_finder/commit/e34a049fa6829835718b06146d21acb04cec844e). Download [Jev-Round-2.zip (frozen Round 2 solver)](https://github.com/josh-p-dev/jev_logo_finder/releases/download/blind-exam-v2-rc1/Jev-Round-2.zip) and run these commands inside the extracted `Jev-Round-2` directory with Python 3.12.16. After installation, scoring runs offline. `KEY.json` is the revealed answer sheet.

```sh
python -m pip install numpy==2.3.5 opencv-python-headless==4.14.0.94 Pillow==13.0.0 requests==2.34.2
python tools/blind_compare.py inputs KEY.json wide.jsonl jev-rank.jsonl --commitment commitment.txt
```

Compare the printed log hashes with the [prediction lock](https://github.com/josh-p-dev/jev_logo_finder/issues/20#issuecomment-7721346038) and the output with `score.json`. Under `all`, expect 144 matched proposal pools. Check `clean_boards` for each method. Wide completed 26 boards, local top three 31, Jev top three 47 and full-pool geometry 48. [Full results](https://github.com/josh-p-dev/jev_logo_finder/issues/20#issuecomment-7721375647) · [Deal a fresh test of rank](../docs/jev/rank.md#audit-a-fresh-deal)

## Round 1 protocol and development data

A cryptographically committed, post-submission blind exam protocol for [jev_logo_finder at 48e785b](https://github.com/josh-p-dev/jev_logo_finder/tree/48e785b5d5fc7a786387a341ec3ad8f115ece671). Anyone can deal a fresh round **after** the solver is frozen. The first round includes **every prediction** from two offline local controls. No paid inference was used to produce these scores.

- **Frozen release archive & standalone viewer:** Download `Jev-Blind-Test.zip` (complete Round 1 kit including `round1/` boards, references, answer key, and `local.jsonl` / `wide.jsonl` logs) and `Jev-Challenge.html` from Release [blind-exam-v1](https://github.com/josh-p-dev/jev_logo_finder/releases/tag/blind-exam-v1).
- **Live interactive browser viewer:** Inspect all 48 Round 1 boards and every failure case online at the [interactive Round 1 viewer](https://josh-p-dev.github.io/jev_logo_finder/challenge.html) (served directly from `Jev-Challenge.html` with zero external CDN dependencies).
- **Lean repository layout:** To keep `main` free of binary datasets and per-query prediction dumps, `round1/` (117 PNG/JSON files), `local.jsonl`, and `wide.jsonl` live exclusively in Release [blind-exam-v1](https://github.com/josh-p-dev/jev_logo_finder/releases/tag/blind-exam-v1). This directory contains the verbatim protocol code, SHA-256 commitments ([protocol.sha256](protocol.sha256), [frozen.json](frozen.json), [commitment.txt](commitment.txt)), Round 1 summaries ([local-summary.json](local-summary.json), [wide-summary.json](wide-summary.json)), and offline verification tests ([test_protocol.py](test_protocol.py)). See the [repository root README](../README.md) for the main solver documentation.

## What the first round exposed

Both offline local controls had a correct box in their candidate pool for **96 of 96** present queries. The hard part here was deciding which box to accept and when to decline.

| Local controls | Correct boards | Present hits | Wrong place | Declined a real target | False alarms | Correct rejections |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Contour similarity ([`local-summary.json`](local-summary.json)) | 32/48 | 90/96 | 1 | 5 | 14/48 | 34/48 |
| Wide search by correlation ([`wide-summary.json`](wide-summary.json)) | 29/48 | 76/96 | 1 | 19 | 2/48 | 46/48 |

The first control passed 24/24 Orchard boards and 8/24 Radial boards. The second passed 12/24 and 17/24. Moving to the second fixed 10 whole boards and broke 13 others. Six boards defeated both. These numbers describe two local comparison rules built around the repo’s proposal code. Neither is the default live decision path or the stock offline CLI.

Board 01 is the most useful demo. A missing reference scored 0.96386 against a decoy and cleared the contour cutoff of 0.96311. The other two queries hit the right locations on exactly the same board. Open the [interactive Round 1 viewer](https://josh-p-dev.github.io/jev_logo_finder/challenge.html) (or download `Jev-Challenge.html` from Release [blind-exam-v1](https://github.com/josh-p-dev/jev_logo_finder/releases/tag/blind-exam-v1)) and select **Failed boards** to inspect every failure. The first query on each failed board is a failure when that filter is active.

## Verify protocol integrity and replay boards

All eight core protocol files listed in [protocol.sha256](protocol.sha256) (`control.py`, `deal.py`, `orchard.py`, `predict.py`, `radial.py`, `score.py`, `viewer.py`, and `frozen.json`) are committed bit-for-bit verbatim to match Release [blind-exam-v1](https://github.com/josh-p-dev/jev_logo_finder/releases/tag/blind-exam-v1).

From inside `blind_exam/`, verify checksums and offline protocol checks without downloading any external assets:

```sh
python -m unittest test_protocol -v
```

On Linux or macOS you can also verify the manifest directly:

```sh
sha256sum -c protocol.sha256
```

To deterministically regenerate Round 1 inputs from scratch using [deal.py](deal.py) (with the Round 1 seed recorded in `round1/KEY.json` from the release archive), or to deal a brand-new unseen round:

```sh
# Regenerate Round 1 boards (exact manifest SHA-256 requires the reference environment below)
python deal.py replay --groups 8 --seed 195867158918154912002031180631801783447

# Deal a fresh private blind round with a new 128-bit cryptographic seed
python deal.py fresh --groups 8
```

The manifest hash in [commitment.txt](commitment.txt) (`31ec7509cfbb97cd13b004cef71c3e432abdb1041c4cb9355742f6997a6e4b47`) binds every Round 1 question to its exact PNG bytes, and the answer-key hash (`2c0561170a751a22c1915d6c5d85bdd13f9c3422ede2b44efc4734ec38c56a92`) binds all 144 ground-truth labels. Hashes help spot changes; this self-run has no external timestamp or independent witness. Note that exact PNG byte parity across environments requires the pinned NumPy/OpenCV versions below; other OpenCV versions still produce valid, deterministic boards for that environment.

## Score the released Round 1 archive without a checkout

Download and extract `Jev-Blind-Test.zip` from Release [blind-exam-v1](https://github.com/josh-p-dev/jev_logo_finder/releases/tag/blind-exam-v1). The reference environment used Python 3.12.16, NumPy 2.3.5 and `opencv-python-headless` 4.14.0.94. Run the commands from the extracted folder; artifacts are written locally.

```sh
python -m pip install numpy==2.3.5 opencv-python-headless==4.14.0.94
python -m unittest test_protocol -v
python score.py round1 local.jsonl --html results.html
python score.py round1 wide.jsonl
python compare.py round1 local.jsonl wide.jsonl
```

When `round1/`, `local.jsonl`, and `wide.jsonl` are present in the working directory, `test_protocol.py` runs all Round 1 integrity, scoring, and tamper-rejection checks. When run directly from this repository checkout without the release assets, those Round 1 file tests are skipped cleanly while protocol digest verification, `outcome()`, and `run()` opt-in/routing checks still run.

## Run the frozen solver

Clone a separate checkout at the pinned commit. The solver source stays in its original Git project. The other two pinned dependencies used for this run were `requests` 2.34.2 and `Pillow` 13.0.0. Use a fresh Python environment.

```sh
git clone https://github.com/josh-p-dev/jev_logo_finder.git solver
git -C solver checkout --detach 48e785b5d5fc7a786387a341ec3ad8f115ece671
python -m pip install -r solver/requirements.txt
python replay_veto.py solver
python predict.py solver round1/inputs repeat.jsonl --method local
python predict.py solver round1/inputs repeat-wide.jsonl --method wide
python compare.py round1 repeat.jsonl repeat-wide.jsonl
```

The replay uses only saved responses at the grid decision function. On the original board all eight votes support candidate 0. On the target-removed board six votes favor candidate 1. Forcing the presence answer to yes promotes that decoy at this stage. With the actual median presence of 0.11 the function declines. This isolates one mechanism. Later fallback code could also affect the final result.

## Give a reviewer control of the exam

1. Publish a commit, the protocol digest ([protocol.sha256](protocol.sha256)), chosen primary route, model version, thresholds ([frozen.json](frozen.json)), and scoring rules **before** seeing the new inputs. Preselect `jev-screen` for the clean comparison against `wide`. Keep `auto` separate. If latency or token spend matters, specify the budget in advance.
2. A reviewer runs `python deal.py fresh --groups 8` in private, retains the seed, key, and labels, and publishes the two printed hashes. For the strongest test, the reviewer supplies a completely different symbol family or real images including near misses. New seeds from these known generators only test variation inside these families.
3. Give the run operator only the new `inputs` directory. The reviewer's machine should run the frozen code with no access to the answer key. Each call gets only board and reference pixels. Requests are shuffled. No history, batch-wide ranking, or exploiting the quota across requests. The bundled scripts implement this data flow for the pinned code. A directory split alone cannot police untrusted submissions.
4. Freeze all prediction files and publish their hashes **before** revealing any answer. Include failures and retries. No picking a lucky run. Run both local controls on the same inputs. For a reviewer-controlled live run, use the command below only with permission to send those images to TypeSafe and pay for inference. The operator provides `TYPESAFE_API_KEY` through their environment. A live exception stops the run, preserves the partial log, and cannot count as a correct rejection.
5. Reveal the key and seed. Report both families, whole boards, hit and false-alarm counts, where Jev fixed a decision, where it broke one, total requests, and tokens. Compare like for like. The comparison below checks the actual candidate box sets for every question. A changed pool invalidates that comparison. Freeze the next version against a fresh holdout once any decision is tuned.

```sh
python predict.py solver fresh/inputs fresh-local.jsonl --method local
python predict.py solver fresh/inputs fresh-wide.jsonl --method wide
```

**Optional paid run**. This sends images and may issue many requests. Skip it to stay entirely offline.

```sh
python predict.py solver fresh/inputs fresh-jev.jsonl --method jev-screen --live
```

After reveal, run these on the evaluator's machine alongside the prediction files.

```sh
python score.py fresh fresh-local.jsonl --html fresh.html
python score.py fresh fresh-wide.jsonl
python score.py fresh fresh-jev.jsonl
python compare.py fresh fresh-wide.jsonl fresh-jev.jsonl
```

## Construction and scoring

- Each group crosses three references with three independently arranged boards. Each reference appears twice and is absent once. Each board contains two targets. Across eight groups per family there are 48 boards and 144 queries. Related queries share pixels, repeated references, and rendering code. They are not 144 independent samples.
- Orchard uses 63 distinct six-branch trees. Each has no holes, and five or six single-branch alternatives. Radial uses 80 distinct glyphs per board. All have one hole and five teeth. Close rivals move one tooth. References are independently rasterized at higher resolution. A hole count has no discriminating power within either family.
- A positive query passes at intersection over union of at least 0.5. A negative passes only if the solver declines to mark a box. An error never passes. This measures operational abstention, not certainty that a symbol is absent. A board passes only with all three correct.
- The first control ranks up to 12 contours. The second ranks the actual screen-12 pool by its supplied local correlation scores, mixing contours and sliding windows. Both controls allow abstention. Each threshold was fit once on the existing 16 letters and 12 loops cases, maximizing the average of hit and correct-rejection rates, breaking ties in favor of fewer false alarms. All cutoff values, source digests, and calibration counts are in [frozen.json](frozen.json). The controls leave room for stronger image-only baselines.
- To reproduce calibration, from inside the pinned checkout run `python benchmarks/letters.py` and `python benchmarks/loops.py`. Return to this folder and run `python control.py solver recalculated.json`. The calibration checks the generated images against the older manifests. Prediction refuses modified solver sources for this round.
- All round-one data is now public to the reader. Use it as development evidence. Reliability on unfamiliar logo families, photographs, other resolutions, and live Jev performance remains unmeasured by this round.
