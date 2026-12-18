"""SSE hunt job execution, cancellation, coalescing preview prep, and run persistence."""

from __future__ import annotations

import contextlib
import inspect
import json
import logging
import os
import tempfile
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from jev_finder import jev, pyramid
from jev_finder.tui.engine import save_live_run_artifacts
from jev_finder.tui.hunt_codec import (
    decode_data_url,
    decode_data_url_bytes,
    decode_image_bgr,
    enrich_metrics,
    epistemic_status,
    extract_result_evidence,
    logo_rank_check_events,
    match_audit,
    normalize_categories_and_matches,
    sanitize_hunt_event,
    scrub_error_message,
)
from jev_finder.tui.library_store import LibraryStore

_LOG = logging.getLogger(__name__)


_TRUE_FLAG_STRINGS = frozenset({"true", "1", "yes"})
_FALSE_FLAG_STRINGS = frozenset({"false", "0", "no", ""})


def parse_strict_bool(value: Any, *, field: str, default: bool = False) -> bool:
    """Strictly parse a boolean request flag; raise ValueError on any unrecognized value."""
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm in _TRUE_FLAG_STRINGS:
            return True
        if norm in _FALSE_FLAG_STRINGS:
            return False
    raise ValueError(
        f"Invalid boolean value for {field!r}: expected true/false, 1/0, or yes/no."
    )


@dataclass
class _HuntJob:
    """Thread-safe append-only SSE event stream with cooperative cancellation."""

    job_id: str
    events: list[dict[str, Any]] = field(default_factory=list)
    done: bool = False
    has_live_board: bool = False
    cond: threading.Condition = field(default_factory=threading.Condition)
    cancelled: bool = False
    cancel_event: threading.Event = field(default_factory=threading.Event)
    client_id: str = ""

    @property
    def is_cancelled(self) -> bool:
        return self.cancel_event.is_set()

    def emit(self, event: dict[str, Any], *, secret: str = "") -> None:
        if self.cancel_event.is_set() and event.get("type") != "cancelled":
            return
        clean = sanitize_hunt_event(event, secret)
        with self.cond:
            if self.done and event.get("type") != "cancelled":
                return
            self.events.append(clean)
            self.cond.notify_all()

    def cancel(self) -> bool:
        """Mark job cancelled, wake any SSE readers immediately, and stop further emits."""
        already_done = False
        with self.cond:
            already_done = self.done
            self.cancel_event.set()
            if not already_done:
                self.cancelled = True
                self.events.append(
                    {
                        "type": "cancelled",
                        "status": "cancelled",
                        "epistemic_status": "failed",
                        "decision": "cancelled",
                    }
                )
                self.done = True
            self.cond.notify_all()
        return not already_done

    def finish(self) -> None:
        with self.cond:
            self.done = True
            self.cond.notify_all()


class HuntRunner:
    """Executes live, offline, and demo Studio hunts with coalescing preview preparation."""

    def __init__(
        self,
        *,
        store: LibraryStore,
        board_path: Path,
        logo_path: Path,
        toys_board_path: Path,
        toys_batch_json: Path,
        decode_image_fn: Callable[..., np.ndarray] = decode_image_bgr,
        save_artifacts_fn: Callable[..., Path] = save_live_run_artifacts,
    ) -> None:
        from jev_finder.finder import AutoProposalCache

        self.store = store
        self.board_path = board_path
        self.logo_path = logo_path
        self.toys_board_path = toys_board_path
        self.toys_batch_json = toys_batch_json
        self._decode_image_fn = decode_image_fn
        self._save_artifacts_fn = save_artifacts_fn

        self.proposal_cache = AutoProposalCache()
        self.preview_lock = threading.Lock()
        self._decode_lock = threading.Lock()
        self._lock = threading.Lock()
        # A running hunt keeps its own reference if the user selects a new board.
        self._decoded_board: tuple[bytes, np.ndarray] | None = None
        self.live_board_bytes: bytes = b""
        self.live_board_ctype: str = "image/jpeg"
        self.live_boards: dict[str, tuple[bytes, str]] = {}
        self.jobs: dict[str, _HuntJob] = {}
        self._active_job_id: str | None = None
        self._active_client_id: str = ""
        self._request_gen: int = 0
        self._active_gen: int = 0
        self._client_gens: dict[str, int] = {}
        self._inflight_client_gens: dict[str, set[int]] = {}

        # Single coalescing background preview prep worker slot
        self._prep_cond = threading.Condition()
        self._prep_gen: int = 0
        self._prep_pending: tuple[int, str, str, threading.Event] | None = None
        self._prep_results: dict[int, bool] = {}
        self._prep_stop = False
        self._prep_worker: threading.Thread | None = None

    def has_toys_batch_assets(self) -> bool:
        return self.toys_board_path.is_file() and self.toys_batch_json.is_file()

    def decode_board(self, raw: bytes) -> np.ndarray:
        """Validate and reuse only byte-identical boards, including EXIF and alpha."""
        with self._decode_lock:
            if self._decoded_board is not None and self._decoded_board[0] == raw:
                return self._decoded_board[1]
            board = self._decode_image_fn(raw)
            board.setflags(write=False)
            self._decoded_board = (raw, board)
            return board

    def prepare_logo_preview(self, board_id: str, logo_id: str) -> bool:
        """Synchronous non-blocking local preview prep (used by direct callers & tests)."""
        if not self.preview_lock.acquire(blocking=False):
            return False
        try:
            board = self.store.resolve_board_bytes(board_id)
            logo = self.store.resolve_logo_bytes(logo_id)
            if not board or not logo:
                return False
            self.proposal_cache.prepare(self.decode_board(board[0]), self._decode_image_fn(logo[0]))
            return True
        finally:
            self.preview_lock.release()

    def _ensure_prep_worker_unlocked(self) -> None:
        if self._prep_worker is not None and self._prep_worker.is_alive():
            return
        self._prep_stop = False
        self._prep_worker = threading.Thread(
            target=self._prep_worker_loop,
            name="jev-preview-prep",
            daemon=True,
        )
        self._prep_worker.start()

    def _prep_worker_loop(self) -> None:
        while True:
            with self._prep_cond:
                while self._prep_pending is None and not self._prep_stop:
                    self._prep_cond.wait(timeout=1.0)
                if self._prep_stop:
                    pending = self._prep_pending
                    self._prep_pending = None
                    if pending is not None:
                        self._prep_results[pending[0]] = False
                        pending[3].set()
                    return
                item = self._prep_pending
                self._prep_pending = None
            if item is None:
                continue
            gen, board_id, logo_id, done_evt = item
            ready = False
            with self._prep_cond:
                stale = gen != self._prep_gen
            if not stale:
                with contextlib.suppress(OSError, ValueError, RuntimeError, cv2.error):
                    board = self.store.resolve_board_bytes(board_id)
                    logo = self.store.resolve_logo_bytes(logo_id)
                    with self._prep_cond:
                        stale = gen != self._prep_gen
                    if board and logo and not stale:
                        with self.preview_lock:
                            with self._prep_cond:
                                stale = gen != self._prep_gen
                            if not stale:
                                self.proposal_cache.prepare(
                                    self.decode_board(board[0]),
                                    self._decode_image_fn(logo[0]),
                                )
                                ready = True
            with self._prep_cond:
                self._prep_results[gen] = ready and (gen == self._prep_gen)
                if len(self._prep_results) > 32:
                    oldest_g = next(iter(self._prep_results))
                    self._prep_results.pop(oldest_g, None)
            done_evt.set()

    def invalidate_logo_preview(self) -> None:
        """Cancel/replace any queued preview prep immediately (e.g., on --where or mode change)."""
        with self._prep_cond:
            self._prep_gen += 1
            if self._prep_pending is not None:
                old_gen, _b, _l, old_evt = self._prep_pending
                self._prep_pending = None
                self._prep_results[old_gen] = False
                old_evt.set()
            self._prep_cond.notify_all()

    def schedule_logo_preview(
        self,
        board_id: str,
        logo_id: str,
        *,
        where: str = "",
        mode: str = "logo",
        cancel: bool = False,
        wait_timeout: float = 15.0,
    ) -> dict[str, Any]:
        """Coalesce rapid preview requests into one worker slot; skip/cancel on --where or non-logo mode."""
        clean_mode = str(mode or "logo").strip().lower()
        clean_where = str(where or "").strip()
        if cancel or clean_where or clean_mode != "logo" or not board_id or not logo_id:
            self.invalidate_logo_preview()
            return {"ready": False, "skipped": True}

        done_evt = threading.Event()
        with self._prep_cond:
            self._prep_gen += 1
            gen = self._prep_gen
            if self._prep_pending is not None:
                old_gen, _b, _l, old_evt = self._prep_pending
                self._prep_results[old_gen] = False
                old_evt.set()
            self._prep_pending = (gen, board_id, logo_id, done_evt)
            self._ensure_prep_worker_unlocked()
            self._prep_cond.notify_all()

        done_evt.wait(timeout=wait_timeout)
        with self._prep_cond:
            ready = bool(self._prep_results.pop(gen, False))
            superseded = gen != self._prep_gen
        return {"ready": ready, "superseded": superseded}

    def get_job(self, job_id: str) -> _HuntJob | None:
        with self._lock:
            return self.jobs.get(job_id)

    def get_live_board(self, job_id: str = "") -> tuple[bytes, str] | None:
        """Return live board bytes. Strictly returns None (404) for unknown/evicted `?job=<id>`."""
        with self._lock:
            if job_id:
                return self.live_boards.get(job_id)
            if not self.live_board_bytes:
                return None
            return self.live_board_bytes, self.live_board_ctype

    def set_latest_live_board(self, raw: bytes, ctype: str) -> None:
        with self._lock:
            self.live_board_bytes = raw
            self.live_board_ctype = ctype

    def _evict_old_jobs_unlocked(self, max_jobs: int = 24) -> None:
        """Evict oldest finished non-active jobs while protecting active/running jobs."""
        if len(self.jobs) <= max_jobs:
            return
        evictable = [
            jid
            for jid, job in self.jobs.items()
            if job.done and jid != self._active_job_id
        ]
        excess = len(self.jobs) - max_jobs
        for jid in evictable[:excess]:
            self.jobs.pop(jid, None)
            self.live_boards.pop(jid, None)

    def _evict_old_jobs(self, max_jobs: int = 24) -> None:
        with self._lock:
            self._evict_old_jobs_unlocked(max_jobs=max_jobs)

    def cancel_job(self, job_id: str | None = None) -> tuple[bool, str]:
        """Cancel a specific hunt job (or the currently active job if `job_id` is omitted)."""
        with self._lock:
            if job_id is None:
                # Also supersede any older request still inside board preparation.
                self._active_gen = max(self._active_gen, self._request_gen)
            target_id = str(job_id or self._active_job_id or "").strip()
            job = self.jobs.get(target_id) if target_id else None
            if target_id and target_id == self._active_job_id:
                self._active_job_id = None
        if job is None:
            return False, target_id
        return job.cancel(), target_id

    def stop(self) -> None:
        self.cancel_job(None)
        with self._lock:
            unfinished = [j for j in self.jobs.values() if not j.done]
        for job in unfinished:
            job.cancel()
        with self._prep_cond:
            self._prep_stop = True
            self._prep_cond.notify_all()

    def _persist_run_now(
        self,
        job: _HuntJob,
        complete_ev: dict[str, Any],
        *,
        mode: str,
        query: str,
        board_name: str,
        board_bytes: bytes,
        board_ext: str,
        logo_name: str = "",
        ref_count: int = 0,
        offline: bool = False,
        model: str = jev.MODEL,
        secret: str = "",
    ) -> str:
        """Persist a run into `LibraryStore` immediately, independent of slow replay export."""
        if complete_ev.get("demo") or not board_bytes:
            return ""
        try:
            with job.cond:
                recorded_events = [ev for ev in job.events if ev.get("type") != "result"]
            sanitized_complete = sanitize_hunt_event(complete_ev, secret)
            recorded_events.append(sanitized_complete)
            meta = self.store.save_run(
                mode=mode,
                query=query,
                board_name=board_name,
                board_bytes=board_bytes,
                board_ext=board_ext,
                events=recorded_events,
                complete_event=sanitized_complete,
                logo_name=logo_name,
                ref_count=ref_count,
                offline=offline,
                model=model,
            )
            return str(meta["id"])
        except (OSError, ValueError, TypeError) as exc:
            _LOG.warning("Could not record completed run replay for mode=%s: %s", mode, exc)
            return ""

    def _attach_replay_from_result(
        self,
        saved_run_id: str,
        board_bgr: np.ndarray,
        logo_path: Path | None,
        result: dict[str, Any],
    ) -> bool:
        """Best-effort compact replay HTML generation & attachment for non-logo runs."""
        if not saved_run_id:
            return False
        try:
            from jev_finder import replay

            html_text = replay.render(board_bgr, logo_path, result)
            return self.store.attach_replay_html(saved_run_id, html_text)
        except (ImportError, OSError, ValueError, KeyError, TypeError, RuntimeError, cv2.error) as exc:
            _LOG.debug("Skipping standalone replay HTML attach for %s: %s", saved_run_id, exc)
            return False

    def create_hunt_job(self, req: dict[str, Any]) -> _HuntJob:
        """Validate a hunt request, decode board synchronously, enforce newest-request-wins, spawn worker."""
        # 1. Validate mode/offline/demo STRICTLY BEFORE credential resolution, key persistence, or worker creation!
        raw_mode_val = req.get("mode")
        raw_mode = str(raw_mode_val).strip().lower() if raw_mode_val is not None else ""
        offline_requested = parse_strict_bool(req.get("offline"), field="offline") or raw_mode == "offline"
        demo_requested = parse_strict_bool(req.get("demo"), field="demo") or raw_mode == "demo"
        if offline_requested:
            if demo_requested:
                raise ValueError("Cannot combine offline mode with demo playback.")
            if raw_mode in ("", "logo", "offline"):
                mode = "logo"
            else:
                raise ValueError(
                    f"Offline mode only supports Logo Match (got mode={raw_mode!r}); live search requires a Jev API key."
                )
            is_offline = True
            is_demo = False
        elif demo_requested:
            if raw_mode and raw_mode not in ("demo", "find", "find_all", "logo"):
                raise ValueError(f"Unsupported demo search mode {raw_mode!r}.")
            mode = raw_mode or "demo"
            is_offline = False
            is_demo = True
        else:
            if raw_mode in ("logo", "find", "find_all"):
                mode = raw_mode
            else:
                raise ValueError(
                    f"Unsupported or missing search mode {raw_mode!r}. Expected 'logo', 'find', 'find_all', or 'demo'."
                )
            is_offline = False
            is_demo = False

        # 2. Enforce per-client monotonic client_gen BEFORE saving API keys, decoding boards, or starting work!
        client_id = str(req.get("client_id") or "").strip()[:64]
        raw_cgen = req.get("client_gen")
        if raw_cgen is not None and (isinstance(raw_cgen, bool) or not isinstance(raw_cgen, int)):
            raise ValueError("Invalid client_gen: expected integer.")
        client_gen = int(raw_cgen) if raw_cgen is not None else None
        tracked_inflight = False
        with self._lock:
            if client_id:
                committed_cgen = self._client_gens.get(client_id)
                inflight_set = self._inflight_client_gens.get(client_id)
                effective_cgen: int | None = committed_cgen
                if inflight_set:
                    top_inflight = max(inflight_set)
                    effective_cgen = (
                        top_inflight
                        if effective_cgen is None
                        else max(effective_cgen, top_inflight)
                    )
                if client_gen is not None:
                    if client_gen <= (effective_cgen if effective_cgen is not None else 0):
                        stale_job = _HuntJob(job_id=uuid.uuid4().hex[:12], has_live_board=False)
                        stale_job.cancel()
                        self.jobs[stale_job.job_id] = stale_job
                        self._evict_old_jobs_unlocked()
                        return stale_job
                    self._inflight_client_gens.setdefault(client_id, set()).add(client_gen)
                    tracked_inflight = True
                elif effective_cgen is not None:
                    stale_job = _HuntJob(job_id=uuid.uuid4().hex[:12], has_live_board=False)
                    stale_job.cancel()
                    self.jobs[stale_job.job_id] = stale_job
                    self._evict_old_jobs_unlocked()
                    return stale_job
            self._request_gen += 1
            my_gen = self._request_gen

        try:
            raw_req_key = ""
            wants_save_key = False
            if is_demo or is_offline:
                # Offline proposals & recorded demos MUST NEVER touch saved or ambient env credentials.
                api_key = ""
            else:
                raw_req_key = str(req.get("api_key") or "").strip()
                wants_save_key = bool(raw_req_key) and parse_strict_bool(req.get("save_key"), field="save_key")
                api_key = (
                    raw_req_key
                    or os.environ.get("TYPESAFE_API_KEY", "").strip()
                    or self.store.get_saved_api_key()
                )
                if not api_key:
                    raise ValueError(
                        "TYPESAFE_API_KEY required for live Jev search (or switch to Logo Match -> Run Offline Logo Match)."
                    )

            job_id = uuid.uuid4().hex[:12]
            board_du = str(req.get("board_data_url") or "").strip()
            board_id = str(req.get("board_id") or "").strip()
            logo_du = str(req.get("logo_data_url") or "").strip()
            logo_id = str(req.get("logo_id") or "").strip()
            preset_name = str(req.get("preset") or "").strip().lower()
            sample_board = str(req.get("sample_board") or "").strip().lower()
            use_sample = bool(req.get("use_sample", False))

            predecoded_board: tuple[bytes, str, str] | None = None
            board_display_name = str(req.get("board_name") or "").strip()
            has_live_board = False
            if board_du:
                raw_board, board_ext, ctype = decode_data_url_bytes(board_du, ".jpg")
                predecoded_board = (raw_board, board_ext, ctype)
                board_display_name = board_display_name or "uploaded_image"
                has_live_board = True
            elif board_id:
                resolved_b = self.store.resolve_board_bytes(board_id)
                if resolved_b is None:
                    raise ValueError("Selected image was not found in the local library.")
                raw_board, board_ext, ctype, b_name = resolved_b
                predecoded_board = (raw_board, board_ext, ctype)
                board_display_name = board_display_name or b_name
                has_live_board = True
            elif (preset_name == "toys_batch" or sample_board == "toys") and self.toys_board_path.is_file():
                raw_board = self.toys_board_path.read_bytes()
                predecoded_board = (raw_board, ".jpg", "image/jpeg")
                board_display_name = board_display_name or "toys_spread.jpg"
                has_live_board = True
            else:
                board_display_name = board_display_name or self.board_path.name

            board_bgr = self.decode_board(predecoded_board[0]) if predecoded_board is not None else None
            predecoded_logo: tuple[bytes, str, str, str] | None = None
            if mode == "logo":
                if logo_du:
                    raw_logo, logo_ext, l_ctype = decode_data_url_bytes(logo_du, ".png")
                    self._decode_image_fn(raw_logo)
                    l_name = str(req.get("logo_name") or f"logo{logo_ext}").strip() or f"logo{logo_ext}"
                    predecoded_logo = (raw_logo, logo_ext, l_ctype, l_name)
                elif logo_id:
                    resolved_l = self.store.resolve_logo_bytes(logo_id)
                    if resolved_l is None:
                        raise ValueError("Selected target logo was not found in the local library.")
                    predecoded_logo = resolved_l

            predecoded_refs: list[tuple[np.ndarray, str]] = []
            if mode in ("find", "find_all") and not is_demo:
                raw_ref_ids = req.get("ref_ids")
                if isinstance(raw_ref_ids, list):
                    seen_refs: set[str] = set()
                    for raw_rid in raw_ref_ids:
                        rid = str(raw_rid or "").strip()
                        if not rid or rid in seen_refs:
                            continue
                        seen_refs.add(rid)
                        resolved_ref = self.store.resolve_logo_bytes(rid)
                        if resolved_ref is None:
                            raise ValueError(f"Selected target image '{rid}' was not found in the local library.")
                        raw_ref, _ref_ext, _ref_ctype, ref_name = resolved_ref
                        ref_bgr = self._decode_image_fn(raw_ref)
                        predecoded_refs.append((ref_bgr, ref_name))
                        if len(predecoded_refs) >= 6:
                            break

            job = _HuntJob(job_id=job_id, has_live_board=has_live_board, client_id=client_id)
            prev_job: _HuntJob | None = None
            superseded = False
            recorded_live_board = predecoded_board is not None
            worker = threading.Thread(
                target=self.run_hunt_job,
                args=(
                    job,
                    req,
                    mode,
                    is_demo,
                    api_key,
                    predecoded_board,
                    is_offline,
                    predecoded_logo,
                    board_display_name,
                    predecoded_refs,
                    board_bgr,
                ),
                name=f"jev-hunt-{job.job_id}",
                daemon=True,
            )
            with self._lock:
                committed_cgen = self._client_gens.get(client_id) if client_id else None
                inflight_set = self._inflight_client_gens.get(client_id) if client_id else None
                latest_cgen = committed_cgen
                if inflight_set:
                    top_inflight = max(inflight_set)
                    latest_cgen = (
                        top_inflight if latest_cgen is None else max(latest_cgen, top_inflight)
                    )
                client_superseded = (
                    bool(client_id)
                    and latest_cgen is not None
                    and (client_gen is None or client_gen < latest_cgen)
                )
                if my_gen <= self._active_gen or client_superseded:
                    superseded = True
                    job.cancel()
                    self.jobs[job.job_id] = job
                    self._evict_old_jobs_unlocked()
                else:
                    # Serialize worker startup atomically with ownership publication so
                    # overlapping startup failures can never corrupt active ownership or
                    # client watermarks.
                    self.jobs[job.job_id] = job
                    if predecoded_board is not None:
                        raw_board, _ext, ctype = predecoded_board
                        if len(self.live_boards) >= 16:
                            evict_b = next(
                                (
                                    jid
                                    for jid in self.live_boards
                                    if jid != self._active_job_id
                                    and jid != job.job_id
                                    and (jid not in self.jobs or self.jobs[jid].done)
                                ),
                                None,
                            )
                            if evict_b is not None:
                                self.live_boards.pop(evict_b, None)
                        self.live_boards[job.job_id] = (raw_board, ctype)
                    try:
                        worker.start()
                    except BaseException:
                        job.cancel()
                        if recorded_live_board:
                            self.live_boards.pop(job.job_id, None)
                        self._evict_old_jobs_unlocked()
                        raise
                    if wants_save_key:
                        self.store.save_api_key(raw_req_key)
                    if self._active_job_id:
                        prev_job = self.jobs.get(self._active_job_id)
                    self._active_gen = my_gen
                    self._active_job_id = job.job_id
                    if client_id:
                        self._active_client_id = client_id
                        if client_gen is not None:
                            prev_comm = self._client_gens.pop(client_id, None)
                            self._client_gens[client_id] = (
                                max(client_gen, prev_comm) if prev_comm is not None else client_gen
                            )
                            protected_clients = {
                                cid
                                for cid in (
                                    self._active_client_id,
                                    client_id,
                                    *self._inflight_client_gens.keys(),
                                    *(j.client_id for j in self.jobs.values() if not j.done),
                                )
                                if cid
                            }
                            while len(self._client_gens) > 64:
                                evict_cid = next(
                                    (k for k in self._client_gens if k not in protected_clients),
                                    None,
                                )
                                if evict_cid is None:
                                    break
                                self._client_gens.pop(evict_cid, None)
                    if predecoded_board is not None:
                        raw_board, _ext, ctype = predecoded_board
                        self.live_board_bytes = raw_board
                        self.live_board_ctype = ctype
                    elif use_sample or not board_du:
                        self.live_board_bytes = b""
                        self.live_board_ctype = "image/jpeg"
                    self._evict_old_jobs_unlocked()
        finally:
            if tracked_inflight and client_id and client_gen is not None:
                with self._lock:
                    cur_set = self._inflight_client_gens.get(client_id)
                    if cur_set is not None:
                        cur_set.discard(client_gen)
                        if not cur_set:
                            self._inflight_client_gens.pop(client_id, None)

        if superseded:
            return job

        if prev_job is not None and not prev_job.done:
            prev_job.cancel()
        return job

    def _run_toys_batch_demo(self, job: _HuntJob, *, fast: bool) -> None:
        """Stream the real recorded multi-category receipt (`example/toys_batch.json`) at 60 FPS."""
        pause = 0.005 if fast else 0.24
        if not self.has_toys_batch_assets():
            job.emit(
                {
                    "type": "error",
                    "status": "failed",
                    "epistemic_status": "failed",
                    "decision": "missing_demo_assets",
                    "preset": "toys_batch",
                    "error": "Recorded Toys Batch demo assets are missing on disk.",
                }
            )
            return
        try:
            data = json.loads(self.toys_batch_json.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise TypeError("Invalid Toys Batch demo receipt format.")
            with Image.open(self.toys_board_path) as im:
                bw, bh = im.size
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            _LOG.warning("Could not load recorded Toys Batch demo assets: %s", exc)
            job.emit(
                {
                    "type": "error",
                    "status": "failed",
                    "epistemic_status": "failed",
                    "decision": "missing_demo_assets",
                    "preset": "toys_batch",
                    "error": "Recorded Toys Batch demo assets could not be loaded.",
                }
            )
            return
        query = str(data.get("query") or ", ".join(c.get("query", "") for c in data.get("categories") or []))
        queries = pyramid.parse_find_queries(query)
        categories, matches, counts = normalize_categories_and_matches(data, queries)
        demo_model = str(data.get("model") or "jev-1.14.0")
        job.emit(
            {
                "type": "init",
                "mode": "find_all",
                "demo": True,
                "recorded": True,
                "preset": "toys_batch",
                "model": demo_model,
                "query": query,
                "categories": [c["query"] for c in categories],
                "size_wh": [bw, bh],
                "stage_label": "RECORDED MULTI-CATEGORY BATCH · STREAMING VERIFIED HITS",
            }
        )
        if job.cancel_event.wait(timeout=pause):
            return
        total_cats = len(categories)
        for c in categories:
            if job.is_cancelled:
                return
            c_idx = int(c["index"])
            c_q = str(c["query"])
            job.emit(
                {
                    "type": "category_start",
                    "category": c_q,
                    "category_index": c_idx,
                    "total_categories": total_cats,
                }
            )
            for idx, m in enumerate(c["matches"]):
                if job.is_cancelled:
                    return
                bx, by, mw, mh = m["box_xywh"]
                tx = max(0, bx - 120)
                ty = max(0, by - 100)
                tw = min(bw - tx, mw + 240)
                th = min(bh - ty, mh + 200)
                job.emit(
                    {
                        "type": "locate_tile",
                        "wave": 1,
                        "category": c_q,
                        "category_index": c_idx,
                        "box_xywh": [tx, ty, tw, th],
                        "proposal": m["box_xywh"],
                        "score": m["score"],
                        "done": idx + 1,
                        "total": max(1, len(c["matches"])),
                    }
                )
                if job.cancel_event.wait(timeout=pause * 0.55):
                    return
                ck_ev: dict[str, Any] = {
                    "type": "causal_check",
                    "wave": 3,
                    "index": idx,
                    "category": c_q,
                    "category_index": c_idx,
                    "region_xywh": [tx, ty, tw, th],
                    "box_xywh": m["box_xywh"],
                    "score": m["score"],
                    "hidden": m["hidden"],
                    "causal_drop": m["causal_drop"],
                    "match_kind": m.get("match_kind") or ("causal" if m.get("hidden") is not None else ""),
                    "accepted": True,
                }
                ck_ev.update(match_audit(m))
                job.emit(ck_ev)
                if job.cancel_event.wait(timeout=pause * 0.85):
                    return
            job.emit(
                {
                    "type": "category_done",
                    "category": c_q,
                    "category_index": c_idx,
                    "count": c["count"],
                    "matches": c["matches"],
                }
            )
        if job.is_cancelled:
            return
        status_str = "found" if matches else "uncertain"
        job.emit(
            {
                "type": "complete",
                "status": status_str,
                "epistemic_status": epistemic_status({"status": status_str, "matches": matches}),
                "decision": str(data.get("decision") or "causal_verified_batch"),
                "demo": True,
                "recorded": True,
                "preset": "toys_batch",
                "model": demo_model,
                "query": query,
                "match_count": len(matches),
                "total_count": len(matches),
                "matches": matches,
                "categories": categories,
                "category_counts": counts,
                "box_xywh": matches[0]["box_xywh"] if matches else None,
                "metrics": enrich_metrics(data.get("metrics"), model=demo_model),
                "search_ms": float(data.get("search_ms") or 0.0),
            }
        )

    def _run_demo_hunt(self, job: _HuntJob, req: dict[str, Any], mode: str) -> None:
        """Stream a 0-key multi-category 4-wave visual hunt using real board geometry."""
        fast = bool(req.get("fast", False))
        preset = str(req.get("preset") or "").strip().lower()
        if preset == "toys_batch":
            self._run_toys_batch_demo(job, fast=fast)
            return

        pause = 0.005 if fast else 0.24
        raw_query = str(req.get("query") or req.get("prompt") or "").strip()
        parsed_q = pyramid.parse_find_queries(raw_query)
        find_all = mode in ("find_all", "demo") or len(parsed_q) >= 2

        if find_all:
            if len(parsed_q) >= 2:
                cat_names = parsed_q[:6]
            elif parsed_q:
                cat_names = [parsed_q[0], "geometric lookalikes", "absent target"]
            else:
                cat_names = ["primary mark", "geometric lookalikes", "absent target"]
            query = ", ".join(cat_names)
        else:
            cat_names = [parsed_q[0] if parsed_q else "primary visual mark"]
            query = cat_names[0]

        bw, bh = 1671, 941
        if self.board_path.is_file():
            with Image.open(self.board_path) as im:
                bw, bh = im.size
        job.emit(
            {
                "type": "init",
                "mode": "find_all" if find_all else "find",
                "demo": True,
                "recorded": False,
                "synthetic_demo": True,
                "query": query,
                "categories": cat_names,
                "size_wh": [bw, bh],
                "stage_label": "0-KEY MULTI-CATEGORY DEMO · SWEEPING OVERLAPPING TILES",
            }
        )
        if job.cancel_event.wait(timeout=pause):
            return

        cat0_name = cat_names[0]
        cat1_name = cat_names[1] if len(cat_names) > 1 else cat0_name
        tiles = [
            ([0, 0, 520, 480], 0.84 if find_all else 0.04, "one" if find_all else "none", 1 if find_all else 0),
            ([440, 0, 520, 480], 0.07, "none", 0),
            ([880, 0, 520, 480], 0.05, "none", 0),
            ([1151, 0, 520, 480], 0.09, "none", 0),
            ([0, 461, 520, 480], 0.86 if find_all else 0.08, "several" if find_all else "none", 1 if find_all else 0),
            ([440, 461, 520, 480], 0.78 if find_all else 0.11, "one" if find_all else "none", 1 if find_all else 0),
            ([880, 461, 520, 480], 0.93, "one", 0),
            ([1151, 461, 520, 480], 0.88 if find_all else 0.12, "one" if find_all else "none", 1 if find_all else 0),
        ]
        for c_idx, c_name in enumerate(cat_names):
            job.emit(
                {
                    "type": "category_start",
                    "category": c_name,
                    "category_index": c_idx,
                    "total_categories": len(cat_names),
                }
            )
        for idx, (tbox, sc, multi, c_idx) in enumerate(tiles, start=1):
            if job.is_cancelled:
                return
            c_idx_safe = min(c_idx, len(cat_names) - 1)
            job.emit(
                {
                    "type": "locate_tile" if sc >= 0.45 else "screen_tile",
                    "wave": 1 if sc >= 0.45 else 0,
                    "category": cat_names[c_idx_safe],
                    "category_index": c_idx_safe,
                    "box_xywh": tbox,
                    "score": sc,
                    "multi": multi,
                    "done": idx,
                    "total": len(tiles),
                }
            )
            if job.cancel_event.wait(timeout=pause * 0.55):
                return

        job.emit(
            {
                "type": "ior_mask",
                "wave": 1,
                "category": cat1_name if find_all else cat0_name,
                "category_index": 1 if (find_all and len(cat_names) > 1) else 0,
                "tile_xywh": [0, 461, 520, 480],
                "masked_boxes": [[1176, 599, 21, 30]],
                "round": 1,
                "score": 0.86 if find_all else 0.09,
                "proposal": [458, 864, 23, 26] if find_all else None,
            }
        )
        if job.cancel_event.wait(timeout=pause * 1.1):
            return

        checks_spec: list[tuple[list[int], float, float, bool, int]] = (
            [
                ([1176, 599, 21, 30], 0.93, 0.04, True, 0),
                ([6, 556, 20, 23], 0.87, 0.08, True, 1 if len(cat_names) > 1 else 0),
                ([285, 184, 24, 25], 0.89, 0.07, True, 1 if len(cat_names) > 1 else 0),
                ([458, 864, 23, 26], 0.84, 0.09, True, 1 if len(cat_names) > 1 else 0),
                ([813, 57, 23, 25], 0.86, 0.08, True, 1 if len(cat_names) > 1 else 0),
                ([520, 444, 34, 34], 0.58, 0.54, False, 2 if len(cat_names) > 2 else 0),
            ]
            if find_all
            else [
                ([1174, 600, 20, 26], 0.85, 0.04, True, 0),
                ([520, 444, 34, 34], 0.10, 0.09, False, 0),
                ([540, 24, 34, 34], 0.08, 0.08, False, 0),
            ]
        )
        for idx, (cbox, sc, _hi, _acc, c_idx) in enumerate(checks_spec):
            if job.is_cancelled:
                return
            job.emit(
                {
                    "type": "refine_candidate",
                    "wave": 2,
                    "index": idx,
                    "category": cat_names[c_idx],
                    "category_index": c_idx,
                    "box_xywh": cbox,
                    "proposal": cbox,
                    "score": sc,
                }
            )
            if job.cancel_event.wait(timeout=pause * 0.42):
                return

        cat_buckets: list[list[dict[str, Any]]] = [[] for _ in cat_names]
        matches: list[dict[str, Any]] = []
        for idx, (cbox, sc, hi, acc, c_idx) in enumerate(checks_spec):
            if job.is_cancelled:
                return
            drop = round(sc - hi, 3)
            c_name = cat_names[c_idx]
            job.emit(
                {
                    "type": "causal_check",
                    "wave": 3,
                    "index": idx,
                    "category": c_name,
                    "category_index": c_idx,
                    "region_xywh": [max(0, cbox[0] - 40), max(0, cbox[1] - 40), cbox[2] + 80, cbox[3] + 80],
                    "box_xywh": cbox,
                    "score": sc,
                    "hidden": hi,
                    "causal_drop": drop,
                    "match_kind": "causal",
                    "accepted": acc,
                }
            )
            if acc:
                rank_in_cat = len(cat_buckets[c_idx]) + 1
                entry = {
                    "box_xywh": cbox,
                    "center_xy": [cbox[0] + cbox[2] // 2, cbox[1] + cbox[3] // 2],
                    "score": sc,
                    "hidden": hi,
                    "causal_drop": drop,
                    "match_kind": "causal",
                    "category": c_name,
                    "category_index": c_idx,
                    "category_rank": rank_in_cat,
                }
                cat_buckets[c_idx].append(entry)
                matches.append(entry)
            if job.cancel_event.wait(timeout=pause * 1.15):
                return

        categories: list[dict[str, Any]] = []
        category_counts: dict[str, int] = {}
        for c_idx, c_name in enumerate(cat_names):
            c_matches = cat_buckets[c_idx]
            category_counts[c_name] = len(c_matches)
            categories.append(
                {
                    "index": c_idx,
                    "query": c_name,
                    "status": "found" if c_matches else "uncertain",
                    "decision": "causal_verified" if c_matches else "no_verified_match",
                    "count": len(c_matches),
                    "peak_visible": max((m["score"] for m in c_matches), default=0.08),
                    "matches": c_matches,
                }
            )
            job.emit(
                {
                    "type": "category_done",
                    "category": c_name,
                    "category_index": c_idx,
                    "count": len(c_matches),
                    "matches": c_matches,
                }
            )

        status_str = "found" if matches else "uncertain"
        job.emit(
            {
                "type": "complete",
                "status": status_str,
                "epistemic_status": epistemic_status({"status": status_str, "matches": matches}),
                "decision": "demo_causal_verified_batch" if len(cat_names) >= 2 else "demo_causal_verified",
                "demo": True,
                "recorded": False,
                "synthetic_demo": True,
                "model": jev.MODEL,
                "query": query,
                "match_count": len(matches),
                "total_count": len(matches),
                "matches": matches,
                "categories": categories,
                "category_counts": category_counts,
                "box_xywh": matches[0]["box_xywh"] if matches else None,
                "metrics": enrich_metrics(
                    {"requests": 6 if find_all else 1, "input_tokens": 8420 if find_all else 3385},
                    model=jev.MODEL,
                ),
                "search_ms": 612.4 if find_all else 366.4,
            }
        )

    def _run_offline_logo_match(
        self,
        job: _HuntJob,
        req: dict[str, Any],
        predecoded_board: tuple[bytes, str, str] | None = None,
        predecoded_logo: tuple[bytes, str, str, str] | None = None,
        board_display_name: str = "",
        board_bgr: np.ndarray | None = None,
    ) -> None:
        """Execute real local Rust + OpenCV deterministic logo proposal (unverified, zero synthetic causal_check)."""
        from jev_finder import finder

        logo_du = req.get("logo_data_url")
        with tempfile.TemporaryDirectory(prefix="jev_offline_") as td:
            tdir = Path(td)
            if predecoded_board is not None:
                raw_board, board_ext, _ctype = predecoded_board
                bp = tdir / f"board{board_ext}"
                bp.write_bytes(raw_board)
            else:
                bp = self.board_path
                raw_board = bp.read_bytes()
                board_ext = bp.suffix or ".jpg"
            if predecoded_logo is not None:
                raw_logo, logo_ext, _l_ctype, logo_disp_name = predecoded_logo
                lp = tdir / f"logo{logo_ext}"
                lp.write_bytes(raw_logo)
            elif logo_du:
                lp = decode_data_url(str(logo_du), ".png", tdir, "logo")
                logo_disp_name = str(req.get("logo_name") or lp.name).strip() or lp.name
            elif str(req.get("logo_id") or "").strip():
                resolved_l = self.store.resolve_logo_bytes(str(req["logo_id"]).strip())
                if resolved_l is None:
                    raise ValueError("Selected target logo was not found in the local library.")
                raw_logo, logo_ext, _l_ctype, logo_disp_name = resolved_l
                lp = tdir / f"logo{logo_ext}"
                lp.write_bytes(raw_logo)
            else:
                lp = self.logo_path
                logo_disp_name = lp.name

            if board_bgr is None:
                board_bgr = self.decode_board(raw_board)
            logo_bgr = self._decode_image_fn(lp.read_bytes(), suffix=lp.suffix)
            bh, bw = board_bgr.shape[:2]
            logo_query = str(req.get("query") or f"logo match ({logo_disp_name})").strip()
            job.emit(
                {
                    "type": "init",
                    "mode": "logo",
                    "demo": False,
                    "offline": True,
                    "model": "offline",
                    "query": logo_query,
                    "categories": [logo_query],
                    "size_wh": [bw, bh],
                    "stage_label": "OFFLINE LOCAL PROPOSAL · RUST + OPENCV (UNVERIFIED)",
                }
            )
            if job.is_cancelled:
                return
            t0 = time.perf_counter()
            off_kwargs: dict[str, Any] = {}
            if "cancel_event" in inspect.signature(finder.find).parameters:
                off_kwargs["cancel_event"] = job.cancel_event
            res = finder.find(board_bgr, logo_bgr, key=None, **off_kwargs)
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            if job.is_cancelled:
                return

            cands = list(res.get("candidates") or [])
            top_box = res.get("box_xywh")
            top_box_list = (
                [int(v) for v in top_box]
                if isinstance(top_box, (list, tuple)) and len(top_box) == 4
                else None
            )
            proposals_count = int(res.get("proposals") or 0)
            matches: list[dict[str, Any]] = []
            shortlist_summary: list[dict[str, Any]] = []
            for cand in cands[:4]:
                cbox = cand.get("box_xywh")
                if not isinstance(cbox, (list, tuple)) or len(cbox) != 4:
                    continue
                cbox_list = [int(v) for v in cbox]
                sc = max(0.0, min(1.0, float(cand.get("correlation", cand.get("score", 0.0)))))
                shortlist_summary.append({"box_xywh": cbox_list, "correlation": sc})
                if top_box_list and cbox_list == top_box_list and not matches:
                    matches.append(
                        {
                            "box_xywh": cbox_list,
                            "center_xy": [cbox_list[0] + cbox_list[2] // 2, cbox_list[1] + cbox_list[3] // 2],
                            "score": sc,
                            "correlation": sc,
                            "match_kind": "offline_proposal",
                            "epistemic_status": "proposal",
                            "verification_method": "offline_local_proposal",
                            "category": logo_query,
                            "category_index": 0,
                            "category_rank": 1,
                        }
                    )
            if top_box_list and not matches:
                top_corr = shortlist_summary[0]["correlation"] if shortlist_summary else 0.0
                matches.append(
                    {
                        "box_xywh": top_box_list,
                        "center_xy": [top_box_list[0] + top_box_list[2] // 2, top_box_list[1] + top_box_list[3] // 2],
                        "score": top_corr,
                        "correlation": top_corr,
                        "match_kind": "offline_proposal",
                        "epistemic_status": "proposal",
                        "verification_method": "offline_local_proposal",
                        "category": logo_query,
                        "category_index": 0,
                        "category_rank": 1,
                    }
                )

            if matches:
                # Honest proposal event: NEVER emit a synthetic causal_check for unverified offline matching.
                job.emit(
                    {
                        "type": "offline_proposal",
                        "wave": 1,
                        "index": 0,
                        "category": logo_query,
                        "category_index": 0,
                        "box_xywh": matches[0]["box_xywh"],
                        "score": matches[0]["score"],
                        "correlation": matches[0]["score"],
                        "proposals": proposals_count,
                        "status": "proposal",
                        "epistemic_status": "proposal",
                        "candidates": shortlist_summary,
                    }
                )

            has_proposal = bool(matches)
            status_str = "proposal" if has_proposal else "no_candidates"
            ep_status = epistemic_status({"status": status_str, "matches": matches}, offline=True)
            cat_list = [
                {
                    "index": 0,
                    "query": logo_query,
                    "status": status_str,
                    "decision": "offline_local_proposal" if has_proposal else "no_candidates",
                    "count": len(matches),
                    "peak_visible": matches[0]["score"] if matches else 0.0,
                    "matches": matches,
                }
            ]
            job.emit(
                {
                    "type": "category_done",
                    "category": logo_query,
                    "category_index": 0,
                    "count": len(matches),
                    "matches": matches,
                }
            )
            outcome: dict[str, Any] = {
                "status": status_str,
                "epistemic_status": ep_status,
                "decision": "offline_local_proposal" if has_proposal else "no_candidates",
                "match_kind": "proposal",
                "demo": False,
                "offline": True,
                "model": "offline",
                "query": logo_query,
                "match_count": len(matches),
                "total_count": len(matches),
                "matches": matches,
                "categories": cat_list,
                "category_counts": {logo_query: len(matches)},
                "box_xywh": matches[0]["box_xywh"] if matches else None,
                "proposals": proposals_count,
                "metrics": enrich_metrics({"requests": 0, "input_tokens": 0}, model="offline"),
                "search_ms": float(res.get("local_ms") or elapsed_ms),
            }
            complete_snapshot = {"type": "complete", **outcome}
            saved_run_id = self._persist_run_now(
                job,
                complete_snapshot,
                mode="logo",
                query=logo_query,
                board_name=board_display_name or bp.name,
                board_bytes=raw_board,
                board_ext=board_ext,
                logo_name=logo_disp_name,
                offline=True,
                model="offline",
            )
            result_ev: dict[str, Any] = {"type": "result", **outcome}
            if saved_run_id:
                result_ev["saved_run_id"] = saved_run_id
            job.emit(result_ev)

            if job.is_cancelled:
                return

            complete_ev: dict[str, Any] = {"type": "complete", **outcome}
            if saved_run_id:
                complete_ev["saved_run_id"] = saved_run_id
                has_replay = self._attach_replay_from_result(saved_run_id, board_bgr, lp, res)
                complete_ev["has_replay_html"] = has_replay
                if has_replay:
                    complete_ev["replay_url"] = f"/api/runs/{saved_run_id}/replay"
            job.emit(complete_ev)

    def run_hunt_job(
        self,
        job: _HuntJob,
        req: dict[str, Any],
        mode: str,
        is_demo: bool,
        api_key: str,
        predecoded_board: tuple[bytes, str, str] | None = None,
        is_offline: bool = False,
        predecoded_logo: tuple[bytes, str, str, str] | None = None,
        board_display_name: str = "",
        predecoded_refs: list[tuple[np.ndarray, str]] | None = None,
        board_bgr: np.ndarray | None = None,
    ) -> None:
        """Execute an offline local logo proposal, demo replay, or live Jev hunt, streaming SSE."""
        try:
            if job.is_cancelled:
                return
            if is_offline:
                self._run_offline_logo_match(job, req, predecoded_board, predecoded_logo, board_display_name, board_bgr)
                return
            if is_demo:
                self._run_demo_hunt(job, req, mode)
                return

            logo_du = req.get("logo_data_url")
            query = str(req.get("query") or req.get("prompt") or "").strip()
            where = str(req.get("where") or "").strip()
            max_matches = max(1, min(200, int(req.get("max_matches") or 48)))
            ref_pairs = list(predecoded_refs or [])
            ref_bgrs = [pair[0] for pair in ref_pairs]
            ref_names = [pair[1] for pair in ref_pairs]
            ref_count = len(ref_bgrs)

            from jev_finder import finder

            with tempfile.TemporaryDirectory(prefix="jev_hunt_") as td:
                tdir = Path(td)
                if predecoded_board is not None:
                    raw_board, board_ext, _ctype = predecoded_board
                    b_name = board_display_name or f"board{board_ext}"
                else:
                    raw_board = self.board_path.read_bytes()
                    board_ext = self.board_path.suffix or ".jpg"
                    b_name = board_display_name or self.board_path.name

                if board_bgr is None:
                    board_bgr = self.decode_board(raw_board)
                bh, bw = board_bgr.shape[:2]

                if mode in ("find", "find_all"):
                    if not query and not ref_bgrs:
                        raise ValueError(
                            "Enter a text query or select at least one target image for Find One / Find All."
                        )
                    queries = pyramid.parse_find_queries(query) if query else []
                    if not queries and not ref_bgrs:
                        raise ValueError(
                            "Enter a text query or select at least one target image for Find One / Find All."
                        )
                    if queries:
                        display_query = query
                    elif len(ref_names) == 1:
                        display_query = f"Visual match ({ref_names[0]})"
                    else:
                        display_query = f"Visual match ({len(ref_names)} images)"
                    norm_queries = queries if queries else [display_query]
                    effective_find_all = mode == "find_all" or len(queries) >= 2
                    sig_params = inspect.signature(finder.find_anything).parameters

                    def _on_event(ev: dict[str, Any]) -> None:
                        if job.is_cancelled or not isinstance(ev, dict):
                            return
                        # Hold back pyramid.py's internal pre-metrics 'complete' event.
                        if ev.get("type") == "complete":
                            return
                        payload_ev = ev
                        if (
                            ev.get("type") == "causal_check"
                            and not ev.get("match_kind")
                            and ev.get("hidden") is not None
                            and ev.get("verification_method") != "logo_rank"
                        ):
                            payload_ev = {**ev, "match_kind": "causal"}
                        job.emit(payload_ev, secret=api_key)

                    kwargs: dict[str, Any] = {}
                    if "find_all" in sig_params:
                        kwargs["find_all"] = effective_find_all
                    if "max_matches" in sig_params:
                        kwargs["max_matches"] = max_matches
                    if "on_event" in sig_params:
                        kwargs["on_event"] = _on_event
                    if "reference_images" in sig_params and ref_bgrs:
                        kwargs["reference_images"] = ref_bgrs
                    if "cancel_event" in sig_params:
                        kwargs["cancel_event"] = job.cancel_event

                    result = finder.find_anything(board_bgr, query, api_key, **kwargs)
                    if job.is_cancelled:
                        return

                    categories, matches, counts = normalize_categories_and_matches(result, norm_queries)
                    eff_model = str(result.get("model") or jev.MODEL)
                    ev_evidence = extract_result_evidence(result)
                    status_str = str(result.get("status") or ("found" if matches else "uncertain"))
                    find_match_kind = (
                        str(matches[0].get("match_kind") or "")
                        if matches
                        else str(result.get("match_kind") or "")
                    )
                    outcome: dict[str, Any] = {
                        "status": status_str,
                        "epistemic_status": epistemic_status({**result, "status": status_str, "matches": matches}),
                        "decision": str(result.get("decision") or ""),
                        "match_kind": find_match_kind,
                        "demo": False,
                        "model": eff_model,
                        "query": display_query,
                        "ref_count": ref_count,
                        "match_count": len(matches),
                        "total_count": len(matches),
                        "matches": matches,
                        "categories": categories,
                        "category_counts": counts,
                        "box_xywh": matches[0]["box_xywh"] if matches else result.get("box_xywh"),
                        "metrics": enrich_metrics(result.get("metrics"), model=eff_model),
                        "search_ms": float(result.get("search_ms") or 0.0),
                        **ev_evidence,
                    }
                    complete_snapshot = {"type": "complete", **outcome}
                    saved_run_id = self._persist_run_now(
                        job,
                        complete_snapshot,
                        mode="find_all" if effective_find_all else "find",
                        query=display_query,
                        board_name=b_name,
                        board_bytes=raw_board,
                        board_ext=board_ext,
                        ref_count=ref_count,
                        model=eff_model,
                        secret=api_key,
                    )
                    # Emit result immediately before slow replay HTML rendering.
                    result_ev: dict[str, Any] = {"type": "result", **outcome}
                    if saved_run_id:
                        result_ev["saved_run_id"] = saved_run_id
                    job.emit(result_ev, secret=api_key)

                    if job.is_cancelled:
                        return

                    complete_ev: dict[str, Any] = {"type": "complete", **outcome}
                    if saved_run_id:
                        complete_ev["saved_run_id"] = saved_run_id
                        has_replay = self._attach_replay_from_result(saved_run_id, board_bgr, None, result)
                        complete_ev["has_replay_html"] = has_replay
                        if has_replay:
                            complete_ev["replay_url"] = f"/api/runs/{saved_run_id}/replay"
                    job.emit(complete_ev, secret=api_key)
                else:
                    if predecoded_logo is not None:
                        raw_logo, logo_ext, _l_ctype, logo_display_name = predecoded_logo
                        lp = tdir / f"logo{logo_ext}"
                        lp.write_bytes(raw_logo)
                    elif logo_du:
                        lp = decode_data_url(str(logo_du), ".png", tdir, "logo")
                        logo_display_name = str(req.get("logo_name") or lp.name).strip() or lp.name
                    elif str(req.get("logo_id") or "").strip():
                        resolved_l = self.store.resolve_logo_bytes(str(req["logo_id"]).strip())
                        if resolved_l is None:
                            raise ValueError("Selected target logo was not found in the local library.")
                        raw_logo, logo_ext, _l_ctype, logo_display_name = resolved_l
                        lp = tdir / f"logo{logo_ext}"
                        lp.write_bytes(raw_logo)
                    else:
                        lp = self.logo_path
                        logo_display_name = str(req.get("logo_name") or lp.name).strip() or lp.name
                    logo_query = where or f"logo match ({logo_display_name})"
                    job.emit(
                        {
                            "type": "init",
                            "mode": "logo",
                            "demo": False,
                            "query": logo_query,
                            "categories": [logo_query],
                            "size_wh": [bw, bh],
                            "stage_label": "LOGO MATCH · SCANNING CANDIDATE SHORTLIST",
                        },
                        secret=api_key,
                    )
                    if job.is_cancelled:
                        return
                    logo_kwargs: dict[str, Any] = {
                        "mode": "rank" if where else "auto",
                        "where": where or None,
                        "proposal_cache": None if where else self.proposal_cache,
                    }
                    if "cancel_event" in inspect.signature(finder.find).parameters:
                        logo_kwargs["cancel_event"] = job.cancel_event
                    result = finder.find(
                        board_bgr,
                        finder.read_image(lp),
                        api_key,
                        **logo_kwargs,
                    )
                    if job.is_cancelled:
                        return
                    categories, matches, counts = normalize_categories_and_matches(result, [logo_query])
                    matched_box = matches[0]["box_xywh"] if matches else None
                    for ck_ev in logo_rank_check_events(result, logo_query=logo_query, matched_box=matched_box):
                        job.emit(ck_ev, secret=api_key)
                    res_box = result.get("box_xywh")
                    res_box_list = (
                        [int(v) for v in res_box]
                        if isinstance(res_box, (list, tuple)) and len(res_box) == 4
                        else None
                    )
                    eff_model = str(result.get("model") or jev.MODEL)
                    ev_evidence = extract_result_evidence(result)
                    status_str = str(result.get("status") or ("found" if matches else "uncertain"))
                    logo_match_kind = (
                        str(matches[0].get("match_kind") or "")
                        if matches
                        else ("rank" if str(result.get("mode") or "").lower() == "rank" else "")
                    )
                    outcome: dict[str, Any] = {
                        "status": status_str,
                        "epistemic_status": epistemic_status({**result, "status": status_str, "matches": matches}),
                        "decision": str(result.get("decision") or ""),
                        "match_kind": logo_match_kind,
                        "demo": False,
                        "model": eff_model,
                        "query": logo_query,
                        "match_count": len(matches),
                        "total_count": len(matches),
                        "matches": matches,
                        "categories": categories,
                        "category_counts": counts,
                        "box_xywh": matches[0]["box_xywh"] if matches else res_box_list,
                        "proposals": int(result.get("proposals") or 0),
                        "window_cache_hit": bool(result.get("window_cache_hit")),
                        "metrics": enrich_metrics(result.get("metrics"), model=eff_model),
                        "search_ms": float(result.get("search_ms") or 0.0),
                        **ev_evidence,
                    }

                    # Persist run immediately when result arrives (decoupled from slow replay HTML export!).
                    complete_snapshot = {"type": "complete", **outcome}
                    saved_run_id = self._persist_run_now(
                        job,
                        complete_snapshot,
                        mode="logo",
                        query=logo_query,
                        board_name=b_name,
                        board_bytes=raw_board,
                        board_ext=board_ext,
                        logo_name=logo_display_name,
                        model=eff_model,
                        secret=api_key,
                    )
                    result_ev: dict[str, Any] = {"type": "result", **outcome}
                    if saved_run_id:
                        result_ev["saved_run_id"] = saved_run_id
                    job.emit(result_ev, secret=api_key)

                    if job.is_cancelled:
                        return

                    saved_dir_str = ""
                    has_replay_html = False
                    export_warning = ""
                    try:
                        board_image = Image.fromarray(cv2.cvtColor(board_bgr, cv2.COLOR_BGR2RGBA))
                        saved = self._save_artifacts_fn(board_bgr, board_image, result, logo_path=lp)
                        saved_dir_str = str(saved)
                        replay_file = Path(saved) / "replay.html"
                        if saved_run_id and replay_file.is_file():
                            has_replay_html = self.store.attach_replay_html(
                                saved_run_id,
                                replay_file.read_text(encoding="utf-8"),
                            )
                    except (OSError, RuntimeError, ValueError, TypeError, cv2.error) as exc:
                        if saved_run_id:
                            _LOG.warning(
                                "Replay artifact export failed (saved run %s preserved): %s",
                                saved_run_id,
                                exc,
                            )
                            export_warning = "Replay export unavailable; run history saved."
                        else:
                            _LOG.warning("Run history save and replay artifact export both failed: %s", exc)
                            export_warning = "Run history and replay export unavailable."

                    final_complete: dict[str, Any] = {"type": "complete", **outcome}
                    if saved_run_id:
                        final_complete["saved_run_id"] = saved_run_id
                    if saved_dir_str:
                        final_complete["saved_dir"] = saved_dir_str
                    final_complete["has_replay_html"] = has_replay_html
                    if has_replay_html and saved_run_id:
                        final_complete["replay_url"] = f"/api/runs/{saved_run_id}/replay"
                    if export_warning:
                        final_complete["export_warning"] = export_warning
                    job.emit(final_complete, secret=api_key)
        except jev.SearchCancelledError:
            return
        except (cv2.error, OSError, RuntimeError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            if not job.is_cancelled:
                job.emit(
                    {
                        "type": "error",
                        "status": "error",
                        "epistemic_status": "failed",
                        "error": scrub_error_message(exc, api_key),
                    },
                    secret=api_key,
                )
        finally:
            with self._lock:
                if self._active_job_id == job.job_id:
                    self._active_job_id = None
            job.finish()
