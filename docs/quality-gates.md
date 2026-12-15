# CI Quality Gates

`.github/workflows/quality-gates.yml` complements `.github/workflows/checks.yml` without modifying it while open PRs touch `checks.yml`:

- **`hygiene` job (runs once):** Pins `ruff==0.17.7` and `jsonschema==4.25.1` to match `checks.yml`, runs `ruff check .`, delegates local documentation link and OpenAPI schema validation to [`scripts/check_docs.py`](../scripts/check_docs.py), and runs [`scripts/check_repo_hygiene.py`](../scripts/check_repo_hygiene.py) for complementary repository hygiene (forbidden tracked paths, credential prefix scans, and `example/*.json` telemetry invariants).
- **`matrix` job (`Python 3.11`, `3.12`):** Extends `checks.yml`'s `3.10`/`3.13` coverage to full `3.10`–`3.13` runtime testing (`unittest` + `--offline` smoke check).

## Run locally

```sh
ruff check .
python scripts/check_docs.py
python -m unittest discover -s tests -v
python scripts/check_repo_hygiene.py
python finder.py assets/HZicDELakAAsa1W.jpg assets/typesafeLogo.png --offline
```

## Limits

- Static secret scanning catches accidental credential commits cheaply, not deliberate obfuscation.
- `scripts/check_docs.py` remains the single owner of local Markdown link checks and OpenAPI example validation so the repository never maintains two divergent contracts.
- Once open PRs editing `.github/workflows/checks.yml` land, the `3.11`/`3.12` matrix legs and `check_repo_hygiene.py` step can be consolidated directly into `checks.yml`.
