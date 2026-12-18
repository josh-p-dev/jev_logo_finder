---
title: "Darkroom Studio Security, Concurrency & Verifiable Replays"
status: "v1.3.0"
owners:
  - "l1-pr4-docs"
  - "l1-pr3"
  - "core-maintainers"
code_anchors:
  - "jev_finder/tui/web_preview.py:WebPreviewServer"
  - "jev_finder/tui/web_preview.py:_load_studio_template"
  - "jev_finder/tui/web_preview.py:_render_html_page"
  - "jev_finder/tui/web_preview.py:_is_allowed_loopback_host"
  - "jev_finder/tui/web_preview.py:_is_allowed_loopback_origin"
  - "jev_finder/tui/web_preview.py:STUDIO_CSP"
  - "jev_finder/tui/hunt_codec.py:epistemic_status"
  - "jev_finder/tui/hunt_codec.py:sanitize_hunt_event"
  - "jev_finder/tui/hunt_codec.py:scrub_secret"
  - "jev_finder/tui/hunt_codec.py:scrub_error_message"
  - "jev_finder/tui/hunt_codec.py:lookup_hidden_from_checks"
  - "jev_finder/tui/hunt_codec.py:logo_rank_check_events"
  - "jev_finder/tui/hunt_runner.py:HuntRunner"
  - "jev_finder/tui/hunt_runner.py:_HuntJob"
  - "jev_finder/tui/library_store.py:LibraryStore"
  - "jev_finder/tui/library_store.py:_safe_child_path"
  - "jev_finder/tui/library_store.py:_is_safe_id"
  - "jev_finder/tui/library_store.py:_resolve_windows_user_principal"
  - "jev_finder/tui/library_store.py:_restrict_windows_acl"
  - "jev_finder/tui/library_store.py:_write_text_atomic"
  - "jev_finder/tui/static/studio.js:clearHuntForBoardChange"
  - "jev_finder/tui/static/studio.js:hasExplicitCausalProof"
  - "jev_finder/tui/static/studio.js:isRankCheckOrItem"
  - "jev_finder/tui/engine.py:payload_from_live_result"
  - "jev_finder/tui/compositor.py:CandidateTelemetry"
  - "jev_finder/tui/app.py:LauncherApp"
  - "jev_finder/replay.py:render"
  - "jev_finder/replay.py:_encode_picture"
  - "jev_finder/replay.py:_extract_native_crops"
  - "jev_finder/replay.py:_remap_comparative_indices"
related:
  - "INDEX.md"
  - "ARCHITECTURE.md"
  - "VERIFICATION.md"
  - "PERFORMANCE.md"
  - "SWARM_PLAYBOOK.md"
  - "ROADMAP.md"
verified_by:
  - "python -m unittest discover -s tests -p test_tui.py"
  - "python -m unittest discover -s tests -p test_evidence.py"
  - "python -m unittest discover -s tests -p test_rank_replay.py"
  - "node --check jev_finder/tui/static/studio.js"
  - "PR 3 Epic #127 live Chromium QA + Astra audit"
---

# Darkroom Studio Security, Concurrency & Verifiable Replays (`docs/STUDIO_AND_REPLAYS.md`)

Architecture, localhost security controls, cancellation/concurrency invariants, and offline replay verification guarantees for the `v1.3.0` Darkroom CV Studio and Terminal TUI.

> [!IMPORTANT]
> **Why Read This / What Breaks If You Skip It:** Studio runs a real localhost HTTP/SSE server holding optional user API keys and executing billable Jev calls on uploaded boards. Weakening Host/Origin/CSRF checks opens DNS-rebinding attacks; writing credentials before ACL hardening leaks keys on shared Windows hosts; and letting stale workers or rank checks overwrite UI state fabricates verification evidence.

## Modular Studio Architecture (`v1.3.0`)

In `v1.3.0` (Epic `#127`, Tickets `#134`–`#136`), the monolithic preview server was split into five focused modules with strict boundaries:

```mermaid
flowchart LR
    UI["static/studio.{html,css,js} (60 FPS Canvas + SSE Client)"] <--> HTTP["tui/web_preview.py (Host/Origin/CSRF/CSP Gate)"]
    HTTP --> RUN["tui/hunt_runner.py (HuntRunner + _HuntJob + Prep Worker)"]
    HTTP --> LIB["tui/library_store.py (LibraryStore + Pre-Write ACL + Thumb Cache)"]
    RUN --> CODEC["tui/hunt_codec.py (Canonical 6-State Codec + Secret Scrubbing)"]
    CODEC --> EVID["jev_finder/evidence.py (classify_epistemic_status)"]
    RUN --> CORE["finder.py / pyramid.py / jev.py (cancel_event + AutoProposalCache)"]
    RUN --> REP["jev_finder/replay.py (Offline HTML + SHA-256 CSP, <3 MB >2K)"]
    TUI["tui/engine.py + compositor.py + app.py"] --> EVID
```

| Module | Exact Responsibility | Key Anchors |
|---|---|---|
| [jev_finder/tui/web_preview.py](../jev_finder/tui/web_preview.py) | Slim HTTP/SSE router, template assembly, loopback Host/Origin/CSRF/CSP enforcement | `WebPreviewServer`, `_load_studio_template`, `_render_html_page`, `_is_allowed_loopback_host`, `_is_allowed_loopback_origin`, `STUDIO_CSP` |
| `jev_finder/tui/hunt_codec.py` | Delegates `epistemic_status` to `evidence.classify_epistemic_status`, scrubs secrets/paths/tracebacks, preserves `None` on rank checks & unknown usage | `epistemic_status`, `sanitize_hunt_event`, `scrub_secret`, `scrub_error_message`, `enrich_metrics`, `lookup_hidden_from_checks`, `logo_rank_check_events`, `normalize_matches`, `normalize_categories_and_matches` |
| `jev_finder/tui/hunt_runner.py` | SSE job execution, coalescing background preview prep (`AutoProposalCache`), monotonic request ordering, cooperative cancellation, offline credential isolation | `HuntRunner`, `_HuntJob`, `_request_gen`, `_client_gens`, `cancel_job`, `schedule_logo_preview` |
| [jev_finder/tui/library_store.py](../jev_finder/tui/library_store.py) | Thread-safe persistent boards/logos/runs under `~/.cache/typesafe-logo-finder`, path containment, atomic writes, pre-write key ACLs | `LibraryStore`, `_safe_child_path`, `_is_safe_id`, `_resolve_windows_user_principal`, `_restrict_windows_acl`, `_write_text_atomic`, `_thumb_gen` |
| `jev_finder/tui/static/studio.{html,css,js}` | Decoupled 60 FPS darkroom CV HTML5 canvas client, Whip Zoom, Macro Loupe, stereo `SfxEngine`, rank non-fabrication gates | `clearHuntForBoardChange`, `boardImgReady`, `hasExplicitCausalProof`, `isRankCheckOrItem`, `SfxEngine` |
| [engine.py](../jev_finder/tui/engine.py), [compositor.py](../jev_finder/tui/compositor.py), [app.py](../jev_finder/tui/app.py) | Terminal launcher & compositor: canonical 6 states, separates `CandidateTelemetry.verified` from `vetoed`, honest `FAILED` / `exit 1` rendering | `CandidateTelemetry`, `LauncherApp`, `_live_generation`, `_live_lock` |

## Localhost Security Architecture (Defense-in-Depth)

| Threat Vector | Defense Control | Verified Implementation Anchor |
|---|---|---|
| **DNS Rebinding** | Strict `Host` header whitelist (`127.0.0.1`, `localhost`, `[::1]`, port `1..65535`; rejects whitespace, slashes, `@`, userinfo) | `web_preview.py:_is_allowed_loopback_host()` |
| **Cross-Origin Forgery (CSRF)** | Strict `Origin` / `Referer` loopback check (`null` rejected) **plus** per-server cryptographic `X-Jev-CSRF` token compared via `hmac.compare_digest` | `web_preview.py:_is_allowed_loopback_origin()`, `WebPreviewServer.csrf_token` |
| **Template Self-Clobbering** | Split-sentinel `"%%" + "JEV_CSRF_TOKEN" + "%%"` in `studio.js` prevents `_render_html_page()` from replacing the JS check literal alongside the injected token | `web_preview.py:_render_html_page()`, `studio.js` |
| **Script / Frame Injection** | `STUDIO_CSP` sets `default-src 'self'`, `connect-src 'self'`, `frame-ancestors 'none'`, `base-uri 'none'`, and scopes `frame-src` strictly to `https://www.youtube.com` / `https://www.youtube-nocookie.com` without adding external origins to `script-src`; skips eager YouTube mount on startup | `web_preview.py:STUDIO_CSP`, `studio.js` |
| **API Key Exposure on Windows / POSIX** | **Pre-Write ACL Lock:** creates 0-byte `O_EXCL` temp file -> resolves current Windows user SID via `whoami /user /fo csv /nh` -> executes `icacls <tmp> /inheritance:r /grant:r "*<SID>:(F)"` (POSIX: `chmod 0o600` + `stat` verify) **BEFORE** writing secret bytes -> fails closed (`OSError`), unlinks 0-byte temp file, preserves pre-existing `saved_api_key.txt` -> atomic `os.replace()` | `library_store.py:save_api_key()`, `_resolve_windows_user_principal()`, `_restrict_windows_acl()` |
| **Path Traversal & Symlink Escape** | Every board/logo/run ID validated by `_is_safe_id()` (`<= 80` safe chars); every path resolved inside its root via `_safe_child_path()` (`is_relative_to`), skipping symlinks during `list_runs` / `_prune_runs_unlocked`; `_thumb_gen` epoch under `self._lock` stops deleted thumbnails from resurrecting | `library_store.py:_safe_child_path()`, `_safe_run_dir()`, `_drop_thumb_unlocked()` |
| **Ambient Credential & Error Leakage** | Offline and demo hunts force `api_key = ""` without reading `TYPESAFE_API_KEY` or `LibraryStore.get_saved_api_key()`; `sanitize_hunt_event()` / `scrub_secret()` strip key/secret/authorization fields and redact key substrings across SSE/JSON events, while `scrub_error_message()` strips secrets, tracebacks, and host filesystem paths from user-facing `ValueError` messages | `hunt_runner.py`, `hunt_codec.py:sanitize_hunt_event()`, `scrub_secret()`, `scrub_error_message()` |

## Concurrency, Lifecycle & Cancellation Invariants

1. **Newest-Request-Wins Ordering (`HuntRunner` & `LauncherApp`):**
   - `HuntRunner` reserves a monotonic `_request_gen` (and tracks per-tab `client_id` + `client_gen` sent by `studio.js` on `/api/search/start`) **before** image decoding starts. Superseded requests are rejected atomically under `self._lock` without cancelling or overwriting newer active jobs.
   - Terminal `LauncherApp` guards in-flight, success, **and** exception publication with monotonic `_live_generation` under `_live_lock` so an older failed search worker can never overwrite a newer verified match.
2. **Cooperative Zero-Dispatch Cancellation:**
   - `_HuntJob.cancel()` sets `cancel_event` (`threading.Event`), appends a canonical `{"type": "cancelled", "epistemic_status": "failed"}` event, and wakes SSE readers immediately.
   - `cancel_event` propagates through `HuntRunner` -> `finder.py` -> `pyramid.py` (`_CancellableClient`) -> `jev.py` (`Jev` / `TypeSafeSDKAdapter`, raising `SearchCancelledError`), preventing subsequent queued Jev dispatches after cancellation (`unit_verified` in `tests/test_tui.py`). *(Cooperative boundary: an already-entered `session.send()` socket call at `jev.py:1006` or a narrow race between the pre-send check and socket transmit finishes within its bounded read timeout before the worker exits.)*
3. **Board State & Missing Logo Discipline:**
   - Switching, uploading, or deleting a board invokes `studio.js:clearHuntForBoardChange()`, resetting stale hit grids and overlays.
   - All canvas overlays (whip zoom, live scan, hit boxes, vetoes) gate strictly on `boardImgReady` with explicit `onerror` recovery.
   - Passing an explicit non-empty `logo_id` absent from `LibraryStore` raises `ValueError` (HTTP `400` on `/api/search/start`), never silently substituting the bundled TypeSafe logo.
4. **Decoupled Replay Rendering:**
   - For Find and offline runs, `HuntRunner` persists run metadata and emits `result` immediately before invoking `replay.render()`, then emits `complete` with `has_replay_html` and `replay_url` once HTML generation finishes.
5. **Honest Rank & Model Telemetry:**
   - `studio.js` gates causal deletion readouts strictly behind `hasExplicitCausalProof()` and `isRankCheckOrItem()`: rank checks render `WAVE 3/3 · RANK VERIFY` / `RANK VERIFIED` (never fabricated `SHOW X% -> HIDE 0%` or `DROP -0%`), display real `hunt.model` (e.g., `jev-1.14.0` on archived Toys receipts), show `— TOK` / `$—` when usage is unknown, and gate `"Auto-saved to Replays."` strictly on `Boolean(ev.saved_run_id && !ev.demo)`.

## Verifiable Offline Replays ([jev_finder/replay.py](../jev_finder/replay.py))

Every search can export a self-contained single-file offline HTML replay requiring zero server or network access:

| Replay Invariant | Enforced Constant / Function | Verification Receipt |
|---|---|---|
| **Compact `< 3.0 MB` Target (`> 2048 px` Standard Reports)** | `MAX_REPLAY_HTML_BYTES = 2_950_000` (`DEFAULT_MAX_OVERVIEW_BYTES = 1_550_000`) targets standard `> 2048 px` JPEG-overview reports by scaling overview dimensions smoothly (holding `Q >= 90`) and trimming reference/secondary crops if needed (note: JSON report metadata is never truncated, so extreme synthetic metadata volumes can still exceed 3 MB); smaller `<= 2048 px` boards (`SMALL_BOARD_MAX_SIDE = 2048`, e.g., Hero `1671x941` at `~4.4 MB`) stay lossless PNG to preserve every pixel | `tests/test_evidence.py` (`test_high_entropy_8k_replay_enforces_3mb_budget_q90_and_exact_primary_crop`, `~1.8 MB` typical 8K replay) |
| **Sharp `Q >= 90` Overview Floor** | `_encode_picture()` embeds lossless PNG for `<= 2048 px` (`SMALL_BOARD_MAX_SIDE`) and baseline JPEG (`<= 3840 px`) with `MIN_OVERVIEW_JPEG_QUALITY = 90` — never degrades below `Q = 90`, scaling dimensions down to `MIN_OVERVIEW_SIDE = 320` instead | Verified via JPEG DQT inspection (`quantization[0][0] <= 3`) |
| **Bounded Native `1:1` Crops** | `_extract_native_crops()` prioritizes winner `box_xywh`, then `matches`, then accepted `checks` (`MAX_NATIVE_CROPS = 12`, `MAX_NATIVE_CROP_SIDE = 512`, lossless PNG) composited directly at native pixel fidelity in the replay loupe | Exact pixel-equality check on primary winner crop |
| **Mandatory `board_sha256` Integrity** | Always recomputes `compute_board_sha256(pixels)` on the input board and raises `ValueError("Board SHA-256 does not match the search record")` if a recorded digest disagrees (catching modified same-size boards) | `tests/test_evidence.py` (`test_replay_rejects_stale_board_sha256_for_modified_same_size_board`) |
| **Strict SHA-256 CSP Hashes** | `<meta http-equiv="Content-Security-Policy" content="default-src 'none'; base-uri 'none'; form-action 'none'; img-src data:; style-src 'sha256-...'; script-src 'sha256-...'">` recomputed over the final assembled `<style>` and `<script>` | Independently hashed & asserted in `tests/test_evidence.py` |
| **Comparative Index & Zero-Hit Isolation** | `_remap_comparative_indices()` remaps `selected_index`, `top_index`, `finalist_indices`, and `candidate_probs` after sorting `screen` by rank; selecting a zero-hit category (e.g., `example/toys_batch.json` `"bright yellow school bus"`) clears `#hide` and blocks winner causal proof from leaking across categories | Verified in real Node.js DOM harness (`tests/test_rank_replay.py`) |

## `'07 Darkroom CV` Visual Identity Lock

> [!TIP]
> **Preserve the Darkroom Aesthetic:** Studio is deliberately engineered as a tactile `'07 darkroom CV` instrument — **not** a rounded pastel SaaS dashboard. Keep sharp 1 px technical borders, monospace telemetry (`Cascadia Mono` / `Consolas`), and zero decorative bloat.

- **Locked Color Tokens (`static/studio.css`):**
  - Void Canvas: `#06060A` (`#090B12` topbar, `#080A11` control rail)
  - Verification Cyan: `#00F0FF`
  - Active Action Magenta: `#FF1E8A`
  - Confirmed Match / Acid Lime: `#CCFF00`
  - Warning / Partial Amber: `#FFB800`
- **Signature Interactions:** 60 FPS GPU-composited whip zoom into hits, pixel-accurate Macro Loupe, stereo procedural WebAudio `SfxEngine`, and local/YouTube-fallback `RiveR - Solo` audio deck (`jev_finder/tui/audio.py`).

## Related Nodes

| Node | Relationship | Jump When You Need... |
|---|---|---|
| [INDEX.md](INDEX.md) | Knowledge Hub | Subsystem routing table and Honesty Ladder ledger |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Core Spoke | Shared `imaging.py` decode and full solver dataflow |
| [VERIFICATION.md](VERIFICATION.md) | Core Spoke | 6-state epistemic machine, comparative odds, and causal proof rules |
| [PERFORMANCE.md](PERFORMANCE.md) | Core Spoke | `AutoProposalCache` pre-warming and Rust glitch/Sixel shaders |
| [SWARM_PLAYBOOK.md](SWARM_PLAYBOOK.md) | Core Spoke | Browser QA rules, test runner commands, and Windows ACL testing |
| [ROADMAP.md](ROADMAP.md) | Core Spoke | Epic `#127` delivery status and `v2.0.0` evolution |
