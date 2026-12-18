# Project PCP Overlay — `jev_logo_finder`

- **Stack & Model Lock:** TypeSafe AI Jev `jev-1.16.0` LTSafe (`TypeSafe-Danger-Zone-Images: true`), Python 3.10+, optional Rust `jev_fast` cdylib (`rust/jev_fast/`).
- **Jev Image Bounds:** PNG or baseline JPEG, `280–1568 px` per side, `78,400–2,458,624` total pixels, EXIF-upright, `<= 32 MiB`. Always pair `choice`/`box` with companion `noul` when target can be absent; mitigate option-order bias.
- **Forbidden Paths & Secrets:** NEVER read, print, log, or commit `typesafeAPI_key.txt`, `.env*`, `.local/saved_api_key.txt`, `*.pem`, `*.key`. Load saved key silently via `LibraryStore.get_saved_api_key()`.
- **Mandatory PR Gate:** GitHub Issue + feature branch + `ruff check .` (mind CI `ruff==0.17.7`) + `scripts/check_docs.py` + `scripts/check_repo_hygiene.py` + `python -m unittest discover -s tests` (never module path; never run `test_installer.py` concurrently with another `jev_fast.dll` reader) + `cargo fmt/clippy/test` + `python -m jev_finder.jev_gate` + GPT-6.3 Astra audit + 7/7 green GitHub Actions CI + `gh pr merge`.
- **Identity Preservation:** Preserve `'07 darkroom CV` Studio aesthetics (obsidian/cyan/magenta/lime, whip zoom, Macro Loupe, stereo SFX, `RiveR - Solo`). Never sanitize unresolved contradictions or invent toy shortcuts.
