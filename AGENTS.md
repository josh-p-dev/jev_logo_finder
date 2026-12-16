# Agent Instructions (`jev_logo_finder`)

This repository builds a generalizable, ultra-fast visual logo finder powered by **TypeSafe AI's Jev (`jev-1.16.0` LTSafe) System One model**.

## Local Agent-Native Jev Documentation

Before writing, reviewing, or debugging any Jev request or visual search pipeline, read the distilled documentation in [`docs/jev/README.md`](docs/jev/README.md):

- **Start here:** [`docs/jev/README.md`](docs/jev/README.md) — 60-second cheat sheet & progressive-disclosure index.
- **One-request ranking, spatial intent and blind evaluation** — [`docs/jev/rank.md`](docs/jev/rank.md). Keep spatial hints off during the paired evaluation.
- **API, models, headers, errors, limits:** [`docs/jev/api-reference.md`](docs/jev/api-reference.md) + machine-readable [`docs/jev/openapi.json`](docs/jev/openapi.json).
- **Primitives (`noul`, `choice`, `score`, `box`) & confidence math:** [`docs/jev/primitives-and-confidence.md`](docs/jev/primitives-and-confidence.md).
- **Images & `box` localization rules (`280–1568 px`, `32 MiB`, images in `state`/`instructions`/`criteria`):** [`docs/jev/images-and-box.md`](docs/jev/images-and-box.md).
- **Official patterns & vision/search cookbooks:** [`docs/jev/patterns-and-cookbooks.md`](docs/jev/patterns-and-cookbooks.md).
- **Documented jaggedness, failure modes & eval discipline:** [`docs/jev/jaggedness-and-craft.md`](docs/jev/jaggedness-and-craft.md).
- **Python SDK (`typesafe-sdk`) async/multipart/zstd/retries:** [`docs/jev/python-sdk.md`](docs/jev/python-sdk.md).
- **High-leverage visual search architectures (Pure-Jev tile beam search, images-in-criteria, single-request Noul fan-out):** [`docs/jev/vision-search-playbook.md`](docs/jev/vision-search-playbook.md).
- **Upstream TypeSafe skill & full 155-page URL index:** [`docs/jev/official-skill.md`](docs/jev/official-skill.md) and [`docs/jev/llms.txt`](docs/jev/llms.txt) (append `.md` to any `docs.typesafe.ai` path to fetch live Markdown).

## Non-Negotiable Engineering Rules

1. **Judgments from Jev, decisions in code:** Keep geometry, coordinate unmapping, search trees, thresholding, and verification in deterministic code; send narrow, atomic perceptual judgments to Jev.
2. **Images & `box` require `TypeSafe-Danger-Zone-Images: true` and `jev-1.14.0+` (default `jev-1.16.0` LTSafe)** (pin versioned IDs when tuning thresholds).
3. **Never violate image bounds:** Every uploaded image must be PNG or baseline JPEG, `280–1568 px` per side, `78,400–2,458,624` total pixels, EXIF-transposed upright, and within `32 MiB` body/processed/expanded limits. Prefer `multipart/form-data` over base64.
4. **Always pair `choice` and `box` with a companion `noul`** when the target can be absent; never rely on forced-choice confidence alone.
5. **Mitigate option-order bias:** Permute or balance `choice` ordering (or use independent per-candidate `noul` fan-out over shared `state`).
6. **Batch questions over shared `state`:** Output tokens are free; parallel questions in one call pay for `state` once.
7. **Zero overfitting & honest evals:** Never hardcode colors, coordinates, scales, or fixture quirks. Evaluate on blind unseen boards and target-absent controls.
8. **Secret hygiene:** Never read, print, log, or commit `typesafeAPI_key.txt` or `.env*`.
9. **Issues, feature-branch PRs, and green CI only (never direct-push to `main`):** Track every `main` change in a GitHub Issue, implement on a dedicated feature/fix branch, open a Pull Request (`gh pr create --base main`) linking the issue, wait for all GitHub Actions CI checks to pass (plus `python -m jev_finder.jev_gate --base origin/main` PR integrity check where applicable) and peer review, and land cleanly via `gh pr merge`.
